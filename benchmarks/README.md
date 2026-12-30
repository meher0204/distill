# Distill benchmark guide

The benchmark measures minimization, persistent cache reuse and independently checked correctness on synthetic Bash histories. The [published artifacts](results/v1.0.0/) describe one recorded evaluation. The directory name does not indicate a software release.

## Recorded results

The run used 15 fixtures, 3 repetitions and 135 configuration records. It produced 126 independently verified 1-minimal results, 6 expected timeouts and 3 intentional skips. All 405 independent deletion checks were verified oracle failures. Cleanup was confirmed for 132 of 132 executed configurations. The 42 matched groups of successful configurations had byte-identical reduced histories.

| Measure | Result |
|---|---:|
| Median command reduction | 62.3529% |
| Aggregate command reduction | 63.7097% |
| Median paired warm vs disabled speedup | 4.88995× |
| Median paired warm vs cold speedup | 4.80520× |
| Warm candidate cache hits | 636/636 |
| Fresh warm candidate attempts | 0 |

Warm runs still executed a fresh baseline in Docker. The speedups describe these synthetic fixtures and this environment. They do not establish speedups for other workloads or isolate the effect of shell-state grouping.

### Provenance

- Git commit `a650fe881821af1d2dd12252d3b649e38c94195e`, recorded clean working tree
- Distill 0.1.0
- macOS (Darwin 27.0.0), ARM64, Python 3.13.0
- Docker client and server 29.4.3
- `debian:bookworm-slim`, `linux/arm64`
- Image ID `sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c`

The reported test verification passed 392 unit tests and 27 Docker integration tests. These counts describe the reported verification, not tests executed by the benchmark command.

## Artifacts

| File | Contents |
|---|---|
| [measurements.jsonl](results/v1.0.0/measurements.jsonl) | One measurement per configuration identity |
| [metadata.json](results/v1.0.0/metadata.json) | Environment, settings, dataset hash and run identity |
| [run_state.json](results/v1.0.0/run_state.json) | Expected identities and orchestration status |
| [verification.jsonl](results/v1.0.0/verification.jsonl) | Independent replay and deletion-check outcomes |
| [verification_state.json](results/v1.0.0/verification_state.json) | Verification identity, settings fingerprint and input hashes |
| [summary.csv](results/v1.0.0/summary.csv) | Joined per-configuration results and exclusions |
| [summary.json](results/v1.0.0/summary.json) | Aggregates, paired speedups and consistency checks |

## Dataset and method

`cases.json` contains 15 ordered histories with an oracle, timeout and expected retained-line metadata. Cases cover redundant commands, filesystem dependencies, environment variables, directory changes, mixed shell state, an already-minimal history, an empty solution and an intentional timeout. Each history is materialized with LF endings. Expected retained lines describe a plausible solution, not a guarantee of global optimality.

The harness runs configurations serially and alternates their order by repetition.

| Configuration | Persistent cache | Meaning |
|---|---|---|
| A | Disabled | Measure without persistent result reuse |
| B | Enabled, initially cold | Populate a new cache |
| C | Enabled, warm | Reuse eligible results from B |

All three configurations execute the original baseline freshly. In-process memoization is separate from persistent cache hits. Networking is disabled, the default non-root user is used, and image identity is checked around each invocation. I01 intentionally times out during the baseline; its C configuration is skipped because there is no warm cache to evaluate.

## Independent correctness verification

The verifier checks the run identity, settings, dataset and recorded artifact hashes. For each successful result it freshly replays the original and reduced histories, then freshly tests each single-record deletion from the reduced history. A completed oracle failure supports retaining that record. A passing deletion disproves 1-minimality; an inconclusive run cannot establish it.

The verifier checks exact ordered physical records, including blanks and line endings. Identical duplicate records can make the original line number ambiguous. I01 is validated using timeout and cleanup evidence and is excluded from successful minimization aggregates. The verifier does not rerun that timeout.

1-minimality means no single retained command can be removed while preserving the oracle result under the tested conditions. It does not establish the globally shortest history.

## Metrics and exclusions

- **Command reduction** is 100 × (original nonblank commands − reduced nonblank commands) / original nonblank commands. The median is taken over eligible measurements.
- **Aggregate command reduction** is 100 × (sum of original counts − sum of reduced counts) / sum of original counts. This value is calculated from the successful records.
- **Paired speedup** is baseline duration divided by comparison duration for the same case and repetition. The summary reports the median of valid positive-duration ratios.
- **Cache-hit rate** is persistent hits divided by candidate callbacks when the denominator is nonzero.
- **Fresh candidate attempts** are callbacks minus persistent hits. They are attempts, not a count of successfully started containers.
- **Duration** covers the CLI minimization invocation, including the baseline and publication. Independent verification time is recorded separately.

Only completed, independently passed measurements enter verified performance aggregates. Timeouts, skips and other non-passing outcomes remain visible with exclusion reasons. Missing metrics are null in JSON and empty in CSV. Matching output hashes and verification evidence support the recorded byte-identity comparisons.

## Reproduce

Use Python 3.10 or newer, Git, a running Docker Engine and a locally available image. Start from the repository root. The harness does not pull images.

~~~sh
docker pull debian:bookworm-slim
~~~

For a small smoke run, choose new output directories

~~~sh
python3 benchmarks/run.py --cases R01,A01,Z01,I01 --repetitions 1 \
  --image debian:bookworm-slim --output-dir benchmark-smoke
python3 benchmarks/verify.py benchmark-smoke --output-dir verification-smoke
python3 benchmarks/report.py benchmark-smoke \
  --verification-dir verification-smoke --output-dir report-smoke
~~~

For the full benchmark

~~~sh
python3 benchmarks/run.py --repetitions 3 --image debian:bookworm-slim \
  --output-dir benchmark-full
python3 benchmarks/verify.py benchmark-full --output-dir verification-full
python3 benchmarks/report.py benchmark-full \
  --verification-dir verification-full --output-dir report-full
~~~

Each run creates a private temporary workspace containing histories, reports, logs and caches. Independent verification requires that workspace from the **new** benchmark run. The verifier locates it by run ID under the system temporary directory. If it has moved, pass `--workspace PRIVATE_WORKSPACE` to the verifier and, when needed, the reporter. Keep it through reporting. A new run may produce different timings.

## Safety and operational limits

The private workspace and logs can contain full commands, oracle text and output. Keep them private and remove only the specific workspace you no longer need. Publish only the intended public result files. The harness does not automatically delete the workspace.

Result directories must be new. Use trusted parent directories because path-based creation can race with replacement under hostile writable parents. Docker is not a perfect security boundary. The benchmark disables networking and runs serially with resource and output limits.

Check `run_state.json` and `verification_state.json` before interpreting results. Interrupted or safety-aborted runs are not completed runs. Cleanup uncertainty stops further measurements; inspect Docker state and private logs before retrying. Forced termination or daemon failure can leave cleanup uncertain. The harness does not remove unrelated containers. File hashes detect changes relative to recorded hashes and do not authenticate data against an attacker who can rewrite both.
