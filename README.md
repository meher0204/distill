# Distill

Distill is an experimental tool for reducing Bash command histories into smaller sequences that still pass a verification command supplied by the user. Replay and candidate verification run in isolated Docker containers.

## Docker replay prototype and Week 2 cache

The first prototype runs a plain-text command file and a verification command inside a fresh, disposable Docker container. It does not reduce the history yet. The verification command is the experiment's oracle: an exit code of `0` means the replay passed. The oracle runs in a clean privileged-mode Bash child, which ignores imported functions, startup files, traps, and shell options while inheriting the replay's current directory and exported variables.

### Requirements

- Python 3.10 or newer
- Docker installed and running
- A Debian or Ubuntu Docker image (the default is `debian:bookworm-slim`)

### Install

From the repository root, create and activate a virtual environment, then install Distill:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Try a replay

Create a command file with one Bash command per line. For example, `history.txt`:

```text
mkdir -p /tmp/example
printf 'hello\n' > /tmp/example/message.txt
```

Run a verification command that checks the result:

```sh
distill replay --history history.txt --verify 'test "$(cat /tmp/example/message.txt)" = hello'
```

Distill displays the image, network setting, command count, and verification command, then asks you to type `RUN` before it starts Docker. In automated use, pass `--yes` to provide explicit confirmation:

```sh
distill replay --history history.txt --verify "test -f /tmp/example/message.txt" --yes
```

Each Docker execution creates a new named container and removes it when finished. This gives every experiment a fresh filesystem and Bash process state. Cleanup has a separate 10-second grace period; a failed or unconfirmed removal makes the replay fail. The timeout bounds replay, and after a timeout Distill stops its Docker client process group and requests forced container removal. The image is resolved to an immutable local image ID before cache lookup and replay.

Container output streams into the experiment log instead of being buffered in host memory. By default, combined output is limited to 10 MiB and the complete log to 12 MiB. Change these limits with `--max-output-bytes` and `--max-log-bytes`:

```sh
distill replay --history history.txt --verify "make test" --max-output-bytes 2097152 --max-log-bytes 4194304
```

The default container user is non-root (`65534:65534`) and all Linux capabilities are dropped. Use `--container-user 0:0` for histories that install system packages; this restores a limited capability set needed by common package operations. The container remains unprivileged and has no host mounts.

The default Debian image can also be changed to an Ubuntu image, for example:

```sh
distill replay --history history.txt --verify "test -f /tmp/example/message.txt" --image ubuntu:24.04
```

The default experiment timeout is 300 seconds. Set it with `--timeout` (seconds). Network access is enabled by default for package installation and can be disabled with `--network disabled`:

```sh
distill replay --history history.txt --verify "make test" --timeout 600 --network disabled
```

Logs are saved under `.distill/logs/` in the current directory. They include the command history, verification command, container settings, combined output, and final result. Treat logs as sensitive if your commands or their output contain secrets.

### Week 2: offline exact-result cache

For network-disabled runs, Distill can reuse an exact prior result. The default SQLite database is `.distill/cache.sqlite3`; its directory is created with mode `0700` and the database with mode `0600`. The database is on the host and is never mounted into the experiment container. Network-enabled runs always skip cache reads and writes by default because external package sources and services can change.

The key fingerprints the full command sequence, exact verification command, immutable image ID and platform, network mode, container user, working directory, environment, resource limits, timeout, output/log limits, security profile, and runner version. Environment values are canonicalized so their ordering does not change the key. Chained SHA-256 hashes are also recorded for each command prefix; these identify equivalent prefixes but do not restore container state or independently prove that a shorter sequence passes.

Only completed, verified runs with confirmed container cleanup can be stored. Offline oracle failures can be cached as `FAIL` with their nonzero exit code; incomplete runs, timeouts, output-limit stops, Docker errors, or uncertain cleanup are never cached. Cache hits are explicitly labeled `CACHED PASS` or `CACHED FAIL` and get their own log entry. A cache hit means the exact configuration previously completed with that result; it does not rerun the oracle.

Disable cache use for a replay with `--cache disabled`, or clear all entries with:

```sh
distill cache clear
```

Use `--cache-path PATH` on either `replay` or `cache clear` to select another SQLite file. Changing the image contents changes the resolved image ID and invalidates the matching entry. Distill does not automatically refresh an already-present mutable image tag; pull/update the image yourself before running if you want the tag to resolve to newer contents. SQLite is a local convenience cache, not tamper-proof evidence: a person able to modify the cache database can alter its contents. Clear it when you do not trust its provenance.

Docker image commit was evaluated as a feasibility spike only. Its integration test checks whether a filesystem marker survives commit and restore; it does not test preservation of a live Bash session's current directory, exported variables, traps, or other process state. Snapshot reuse is not used during ordinary replay or cache lookup.

### Safety and current limits

- Experiment commands run inside Docker, never directly on the host. Distill does not use privileged containers, host directory mounts, or the Docker socket.
- The container has memory, CPU, and process-count limits, drops Linux capabilities, and defaults to a non-root user. The optional root container user retains only a small capability allowlist for package installation.
- Container output is streamed to a size-limited log. Reaching either configured limit stops the experiment and reports failure.
- Cleanup is bounded by a 10-second grace period. Distill reports failure if Docker does not confirm container removal.
- Network access is enabled by default and is configurable with `--network enabled|disabled`. Enabled network access means commands can contact external services; those services and package sources can change between runs.
- Docker reduces host exposure but should not be treated as a perfect security boundary. Use only histories you are willing to execute in an isolated container.
- Input is plain text with one command per line. Bash multiline constructs are not supported as history entries.
- History runs in one Bash session. The oracle runs in a clean child Bash process and inherits the current directory and exported variables; shell functions, aliases, and other shell-local state do not carry over.
- `distill minimize` reduces a history with delta debugging. Container snapshot reuse, `strace` dependency detection, and generated scripts and Dockerfiles remain out of scope.

### Minimize a history

`distill minimize` first replays the complete original history in a fresh Docker container with the cache disabled. It proceeds only when the supplied oracle passes and container cleanup is confirmed. Every candidate is run or retrieved through the existing Docker experiment runner and is classified using the oracle's exit code and cleanup/verification status. Eligible offline candidates can use the exact-result cache; network-enabled candidates bypass it. The default limit is 1,000 candidate runner calls, including cache hits and excluding the mandatory fresh baseline.

```sh
distill minimize --history history.txt --verify "make test" --output reduced-history.txt
```

Execution requires the same explicit `--yes` confirmation or interactive `RUN` confirmation as replay. The command publishes output only after reduction completes and the final single-record deletion sweep establishes 1-minimality. It refuses to overwrite the input or an existing destination. A result is 1-minimal when removing any one retained command record fails the oracle; this does not prove that the history is globally shortest.

Minimization always prints a concise diagnostic summary with candidate callback, cache-hit, memo-reuse, verified-pass, verified-oracle-failure, and inconclusive counts. Add `--report minimize-report.json` to write a deterministic JSON trace of candidate phases, original physical line numbers, proposed removals, outcomes, and relevant dependency-group reasons. The report does not contain command text or captured output, and—like the reduced history—is published only after complete 1-minimality is established. Neither artifact is written for an incomplete or experiment-limited reduction. The report path must be new and must differ from both the input and reduced-history paths.

#### Shell-state dependency groups

Before reduction, Distill performs bounded, static analysis of the original history. It recognizes common simple forms of:

- `cd`, `pushd`, and `popd`, including relative directory changes and tracked `PWD`/`OLDPWD` use.
- Simple variable assignments, `export`, `unset`, and visible `$NAME` or `${NAME...}` references.
- `HOME` for bare `cd` and `CDPATH` for relative or potentially relative `cd` targets.
- Conventional virtual-environment activation paths such as `source .venv/bin/activate`, their tracked environment variables, related `python`/`pip` commands, and `deactivate`.

Records connected by these recognized dependencies are merged into deterministic reduction groups. During the main delta-debugging stage, a group is removed as a whole, so for example a recognized directory change and a later relative-path command are not initially tested as separate removals. Records with no recognized dependency remain individual reduction units. The final sweep then tests each retained command record individually, including records that belonged to a group. If an individual deletion still passes, Distill removes it and restarts the sweep. This allows safe simplification inside groups and is required before claiming 1-minimality.

The analyzer is deliberately bounded and is not a general Bash parser. It is static: it never executes history commands, expands variables, or reads sourced files. History and oracle commands execute only inside Docker, never on the host. Ambiguous or unsupported constructs (for example arbitrary sourced scripts, `eval`, unsupported directory-stack options, compound syntax, and special parameter references such as `$?`) are marked opaque because the analyzer cannot safely determine all of their effects. Opaque does not mean fully analyzed, and unknown effects are not inferred; marking a record opaque also does not discard dependencies the analyzer explicitly recognizes. For example, a dynamic `cd` target can remain opaque while its visible variable references, relevant `HOME` or `CDPATH` state, and directory context are still linked. Opaque records still go through ordinary candidate verification and may be removed if the oracle passes. Multiline shell syntax is unsupported: histories must contain one complete command per physical line, and detected here-documents, continuations, and other unsupported multiline forms are rejected.

Dependency grouping is a search aid, not proof that the analyzer understands every shell effect. Distill relies on verification being deterministic for a fixed candidate and experiment configuration. Network services, time, randomness, and other external inputs can make outcomes vary; in that case a 1-minimality result may not be reproducible. The final claim is based on completed verified outcomes (including eligible exact cache results), not on a proof that every possible execution behaves identically.

### Tests

Run ordinary unit tests without Docker:

```sh
PYTHONPATH=src python -m unittest discover -s tests/unit -v
```

Run Docker integration tests separately (Docker Engine must be available):

```sh
PYTHONPATH=src python -m unittest discover -s tests/integration -v
```

Run the full suite, including the Docker tests when available:

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```
