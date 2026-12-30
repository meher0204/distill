# Distill

Distill reduces Bash command histories by testing smaller sequences in disposable Docker containers against a user-supplied verification command.

A recorded setup session often contains retries, exploratory commands and incidental steps. Distill helps identify a smaller sequence that still satisfies a check you choose. It is useful for preparing reproducible examples, investigating build steps and simplifying setup instructions.

## Example

An original history might contain

~~~bash
echo "Starting setup"
mkdir -p /tmp/example
printf 'hello\n' > /tmp/example/message.txt
echo "Setup finished"
~~~

With the oracle `test "$(cat /tmp/example/message.txt)" = hello`, an illustrative reduced history is

~~~bash
mkdir -p /tmp/example
printf 'hello\n' > /tmp/example/message.txt
~~~

A completed reduction is **1-minimal** under the supplied check and execution conditions. Removing any one retained command fails verification. This does not establish the globally shortest history.

## Features

- Replay and minimize histories in disposable Debian or Ubuntu Docker containers.
- Group recognized shell-state dependencies during delta debugging, then check individual deletions.
- Reuse eligible exact results in a local SQLite cache for offline experiments.
- Inspect candidate decisions and original line numbers in an optional JSON report.
- Bound execution time, container resources and captured output.

## Requirements and installation

Use Python 3.10 or newer and a running Docker Engine or Docker Desktop. From the repository root,

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
~~~

## Quickstart

Prepare the image and create a history with one complete Bash command per physical line. The image pull runs through Docker and requires network access. The example uses a new temporary directory to avoid overwriting local files.

~~~sh
docker pull debian:bookworm-slim
cd "$(mktemp -d)"
cat > history.txt <<'HISTORY'
echo "Starting setup"
mkdir -p /tmp/example
printf 'hello\n' > /tmp/example/message.txt
echo "Setup finished"
HISTORY
~~~

Choose new output and report paths. Distill refuses to overwrite existing destinations. The offline run requires the image to be available locally.

~~~sh
distill minimize \
  --history history.txt \
  --verify 'test "$(cat /tmp/example/message.txt)" = hello' \
  --output reduced-history.txt \
  --report minimize-report.json \
  --network disabled
~~~

Type `RUN` when prompted. For an explicitly approved noninteractive invocation, add `--yes`. After a successful reduction, inspect the files

~~~sh
cat reduced-history.txt
python3 -m json.tool minimize-report.json
~~~

If the baseline fails or reduction is incomplete, no reduced history or report is published. If publishing the optional report fails after the history is published, the history remains and the CLI reports the partial publication.

## CLI reference

| Command | Purpose |
|---|---|
| `distill replay` | Execute a history and verify it |
| `distill minimize` | Reduce a passing history and publish the result |
| `distill cache clear` | Clear the selected SQLite result cache |

Replay and minimize require `--history` and `--verify`. Minimize also requires `--output` and accepts `--report` and `--max-experiments` (default 1000 candidate calls, excluding the fresh baseline).

| Shared option | Default |
|---|---|
| `--image` | `debian:bookworm-slim` |
| `--timeout` | 300 seconds per replay |
| `--network` | `enabled` |
| `--container-user` | `65534:65534` |
| `--cache` | `enabled`, for eligible offline results |
| `--cache-path` | `.distill/cache.sqlite3` |
| `--log-dir` | `.distill/logs` |
| `--max-output-bytes` | 10 MiB |
| `--max-log-bytes` | 12 MiB |
| `--yes` | Off |

~~~sh
distill replay --history history.txt --verify 'test -f /tmp/example/message.txt' --network disabled
distill cache clear
distill minimize --help
distill replay --help
~~~

## How it works

Distill first verifies the full history in a fresh container. It uses delta debugging to test smaller histories, grouping recognized shell-state dependencies during the main search. A final individual-record deletion sweep checks every retained command. Candidates pass only when verification and cleanup are confirmed; incomplete experiments stop reduction.

The analyzer recognizes bounded forms of directory changes, assignments, exports, unsets and virtual-environment activation. It can mark ambiguous syntax opaque and does not fully interpret Bash. Offline exact-result caching uses the history, oracle and experiment configuration; network-enabled runs bypass the persistent cache. The baseline is always fresh.

See [architecture](docs/architecture.md) for the lifecycle, classification, cache and publication details.

## Published benchmark

The [benchmark artifacts](benchmarks/results/v1.0.0/) record 15 synthetic fixtures over 3 repetitions, with 135 configuration records. They contain 126 independently verified 1-minimal results, 6 expected timeouts and 3 intentional skips. All 405 independent deletion checks were verified oracle failures.

| Measure | Recorded result |
|---|---:|
| Median command reduction | 62.3529% |
| Aggregate command reduction | 63.7097% |
| Median paired warm vs disabled speedup | 4.88995× |
| Median paired warm vs cold speedup | 4.80520× |
| Warm candidate cache hits | 636/636 |
| Fresh warm candidate attempts | 0 |
| Byte-identical matched groups | 42/42 |
| Executed configurations with confirmed cleanup | 132/132 |

Warm runs still perform mandatory fresh baselines and therefore use Docker. These synthetic measurements do not predict performance for every workload or isolate the effect of shell-state grouping.

The benchmark recorded commit `a650fe881821af1d2dd12252d3b649e38c94195e`, Distill 0.1.0 and a clean working tree on macOS ARM64, Python 3.13.0, Docker 29.4.3 and `debian:bookworm-slim` on Linux ARM64. The [benchmark guide](benchmarks/README.md) explains the methodology and reproduction.

## Security and limitations

- Histories and oracles execute inside Docker, with no host directory mounts or Docker socket. Docker is not a perfect security boundary.
- Containers default to a non-root user, dropped capabilities, no-new-privileges and CPU, memory and process limits. Choosing `0:0` restores a limited capability set for package installation.
- Networking is enabled by default. Disable it for offline work; enabled networking can contact external services and makes results less reproducible.
- Logs can contain full histories, verification commands and output. Keep `.distill/` private. Cache contents can be changed by anyone with database access.
- Histories require one complete command per physical line. Detected multiline constructs are rejected. Shell-state analysis is static and bounded, and opaque commands can have unknown effects.
- Results depend on a sufficiently deterministic oracle and environment. Time, randomness and external services can change outcomes.
- Cleanup can be uncertain after interruption, daemon failure or forced termination. Stop and inspect the reported state before retrying. Never assume a stopped CLI proves container removal.
- Output and report publication are individually exclusive and atomic, but do not form a single transaction. Path-based private directory creation has risks under hostile writable parents.

## Testing

Install pytest in the virtual environment, then run the suites from the repository root

~~~sh
python3 -m pip install pytest
python3 -m pytest tests/unit -q
python3 -m pytest tests/integration -q
python3 -m pytest -q
~~~

Docker integration tests require a running engine and may be skipped when it is unavailable. The reported verification run passed 392 unit tests and 27 Docker integration tests.
