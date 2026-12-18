# Distill

Distill is an experimental tool for reducing shell command histories into smaller, reproducible build instructions. Its planned reducer will test command sequences against a verification command supplied by the user.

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

`distill minimize` first replays the complete original history in a fresh Docker container with the cache disabled. It proceeds only when the oracle passes and cleanup is confirmed. Candidate histories use the Week 2 exact-result cache when eligible; network-enabled runs bypass that cache. The default limit is 1,000 candidate checks, in addition to the mandatory baseline.

```sh
distill minimize --history history.txt --verify "make test" --output reduced-history.txt
```

Execution requires the same explicit `--yes` confirmation or interactive `RUN` confirmation as replay. The command publishes output only after the reducer completes its final single-command deletion sweep and establishes 1-minimality. It refuses to overwrite the input or an existing destination. Histories must contain one complete command per physical line; detected here-documents, line continuations, and other unsupported multiline forms are rejected. This is a conservative line-based reducer, not a general Bash parser. Adjust the candidate bound with `--max-experiments N`.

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
