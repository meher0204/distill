# Benchmark fixtures

`cases.json` contains 15 proposed deterministic histories for evaluating
Distill's reduction behavior. This phase provides data and validation only.
The fixtures have **not yet been validated through real Docker execution**.

The cases cover redundant commands (R), filesystem dependencies (F),
environment variables (E), working directories (D), mixed shell state (M),
an already-minimal history (A), an empty solution (Z), and an intentional
baseline timeout (I).

## Format

Each case has an `id`, `category`, `purpose`, `history` (an ordered list
of physical lines), `oracle`, `expected_status`, `expected_retained_lines`,
and `timeout_seconds`. Materialization joins records with LF and adds a
final LF. Records cannot contain CR or LF. Retained line numbers are
1-based original physical line numbers. An array describes a design
expectation, `[]` means an expected empty solution, and `null` means no
meaningful retained set is specified. These expectations are unmeasured
and do not establish global optimality.

Ordinary cases expect `complete_1_minimal`. The timeout case expects
`baseline_timeout`, has no retained set, and includes the
`bench_oracle_started` marker in its oracle. A timeout must be distinguished
from Docker startup failure.

## Assumptions and limitations

Fixtures target `debian:bookworm-slim`, the default non-root user and
initial `/tmp` working directory, with networking disabled. They use
standard image utilities and need no host mounts or package installation.
Sourced scripts are created inside the disposable container.

R03, F02, F03, E01, D02 and M01 contain expanded workflows with intermediate
artifacts and unrelated preparation work. The smaller cases isolate specific
behaviors. Expected retained lines describe one anticipated result, and
actual verified reductions may differ. Fresh oracle checks and individual
deletion checks are needed to establish 1-minimality.

The validator reads metadata only. It does not execute commands, verify
image contents, or establish that the proposed histories pass their oracles.

## Serial measurement harness

The harness requires Python 3.10+, Git, a running Docker Engine and a
locally available Debian or Ubuntu image. It never pulls images. Prepare the
image separately before running measurements. Docker Desktop is suitable
for the default Linux container workflow.

```sh
python3 benchmarks/run.py --cases R01,F02,I01 --repetitions 1 \
  --image debian:bookworm-slim --output-dir /path/to/new-results
```

The output directory must not exist. Missing parent directories are created
privately. Arguments
include `--cases` (comma-separated IDs, default all), `--repetitions`
(positive integer, default 1), `--image` (default `debian:bookworm-slim`),
`--output-dir` (required), `--outer-timeout` (positive seconds per CLI
invocation, default 900), and `--max-experiments` (nonnegative candidate
callback limit, default 1000).

Each case and repetition runs serially in three configurations. A disables
the persistent cache, B starts with a new cache, and C reuses only B's cache.
The order alternates between A/B/C and B/C/A. The mandatory baseline remains
fresh in every invocation. In-process memoization remains enabled. A failed
cold run skips C. I01 expects a baseline timeout and has no warm run.

The harness explicitly disables container networking and uses the default
non-root UID:GID, fixed output limits and each case's replay timeout. It
checks the local image identity before and after each invocation and stops
comparisons if identity cannot be confirmed. An outer timeout stops the
CLI process group and further measurements because container cleanup cannot
be confirmed. Inspect the private logs and Docker state before retrying.
The harness does not remove unrelated containers.

### Measurements and artifacts

The new result directory contains `metadata.json`, `measurements.jsonl` and
`run_state.json`.
Metadata records the Git commit and dirty state, versions, image identity
and platform, host OS and architecture, settings, selected cases, repetition
count, dataset hash and UTC timestamp. Each JSONL row represents one
configuration, including failures and skips.

Read `run_state.json` before using measurements. Its schema version is 1.
It starts as `incomplete` and lists the expected configuration identities.
After all rows have been checked for missing or duplicate identities it becomes
`completed` or `safety_aborted`. Only `completed` means orchestration
finished, and `all_outcomes_successful` separately describes the outcomes.
A missing state file or an `incomplete` state indicates an interrupted or
uninitialized run. A safety-aborted run can contain skipped rows for every
remaining configuration. State updates are published atomically.

Rows contain physical and nonblank command counts, reduced count and
percentage when available, CLI elapsed seconds, exit status, Distill status,
callback and outcome counters, cache hits and memo reuses. Fresh candidate
execution attempts equal callbacks minus cache hits; this is not a count of
successfully started containers. A successful run has one mandatory fresh
baseline outside the callback count. Cache-hit rate is null for zero
callbacks. Unavailable metrics are null.

The measured duration covers the CLI invocation, including its baseline,
candidate processing and publication. It excludes preflight and future
independent verification. Successful rows require both published artifacts
and consistent complete-report counters. I01 requires an observed oracle
marker, timeout and confirmed cleanup with no published artifacts. Other
failures retain a sanitized status and reason rather than raw output.

The harness retains histories, reduced outputs, Distill reports, caches,
and CLI and experiment logs in a private temporary workspace for Phase 7.2C.
These may contain sensitive data. They are separate from the publishable
measurements and are not automatically deleted by the harness.

The public `run_id` in `metadata.json` identifies the workspace named
`distill-benchmark-<run_id>` under the system temporary directory used
during the run. On Python, `tempfile.gettempdir()` reports the current
temporary directory. The workspace's private `manifest.json` records the
same ID, oracle and settings, and relative artifact paths for each case,
repetition and configuration. The terminal also prints the workspace location.
If the temporary directory has since changed or been cleaned by the OS, look
in the original temporary directory or restore your private artifacts from
backup. Remove that specific workspace manually after verification. The
harness does not stage or commit files.

Independent replay/deletion verification and aggregate reporting remain
pending Phase 7.2C. No benchmark performance has been measured by this
implementation. Image tags can change between identity checks, and Docker
startup or host load can influence timings.

### Failure and cleanup evidence

The harness reads result labels from Distill's stderr, ignoring echoed
verification arguments and container output when classifying failures.
For failed executions it checks the final structured log footers and the
number of logs against the CLI callback count where applicable. I01 also
requires its marker in the output, a replay timeout footer and the CLI timeout
reason. Missing, malformed or ambiguous evidence stops further experiments
unless the failure is known to precede container creation. A CLI process
termination alone cannot establish container cleanup. The harness never removes
containers. Inspect the private logs and Docker state after a safety stop.

New private directories and files are set to 0700 and 0600 respectively,
without changing existing parent permissions or the process umask. As with
other path-based directory creation, a hostile writable parent can permit
directory replacement races. Use a trusted parent for results and temporary
storage.

## Independent verification

Phase 7.2C verifies published reductions separately from the original
minimization. The verifier reads a completed benchmark directory and locates
the private workspace using its `run_id`. It validates the manifest, dataset
hash, settings, measurement identities and required artifacts before replay.
The optional `--workspace` points to a relocated private workspace and must
match the same manifest. Use a new output directory for every verification.

```sh
python3 benchmarks/verify.py RESULTS --output-dir NEW_VERIFICATION
python3 benchmarks/verify.py RESULTS --output-dir NEW_VERIFICATION --workspace PRIVATE_WORKSPACE
```

These commands require Docker and the same locally available image. They
check image identity before and after each fresh experiment. Networking and
persistent caching are disabled, and the runner uses the original oracle,
user, working directory, limits and timeout. No history or oracle executes on
the host. Verification runs serially and stops if cleanup or image identity
cannot be confirmed. It never removes unrelated containers. Inspect Docker
state and the private logs after a safety stop.

The verifier compares exact UTF-8 physical records, including LF/CRLF,
blank records and ordering. It rejects inserted or altered records. Repeated
identical commands are matched to the earliest compatible original occurrence;
the bytes alone cannot distinguish identical occurrences. For each successful
benchmark result it freshly replays the original and reduced history, then
removes each retained nonblank record individually and replays that candidate.
A verified oracle failure supports that record's necessity. A verified pass
shows the history is not 1-minimal. An incomplete replay establishes neither.
An empty reduced history is replayed normally and has zero deletion checks.
The result is 1-minimal under the supplied deterministic oracle and execution
environment. Global shortestness is not established.

I01 is handled separately using the saved oracle-start marker, timeout footer,
CLI diagnostics and confirmed cleanup. Its expected timeout is validated
without repeating the timeout or performing deletion checks. Its warm
configuration is not applicable when skipped. It does not establish a
successful minimization or a verified oracle failure.

The verification directory contains `verification.jsonl` and
`verification_state.json`. Rows distinguish passed, failed, inconclusive,
not verified, not applicable and safety-aborted outcomes. The state starts
incomplete, records the expected identities and input file hashes, and is
published as completed only after identity validation. A safety abort remains
explicit even when remaining rows are recorded. Completion of orchestration
does not imply all outcomes passed. The state and JSONL contain no command
text or raw logs. Verification logs and artifact digests are retained under
`distill-benchmark-<run_id>/verification-<verification_id>/` in the private
workspace. The digest file binds byte comparisons to the histories inspected
during verification. Retain this workspace through reporting.

## Reporting

Reporting reads saved files and does not require Docker:

```sh
python3 benchmarks/report.py RESULTS --verification-dir VERIFICATION --output-dir NEW_REPORT
python3 benchmarks/report.py RESULTS --verification-dir VERIFICATION --output-dir NEW_REPORT --workspace PRIVATE_WORKSPACE
```

Use a new output directory. It receives `summary.json` and `summary.csv`.
The CSV keeps one row per measurement and marks inclusion or exclusion.
The JSON contains per-case/configuration and per-configuration summaries,
paired speedups and outcome consistency. It requires completed benchmark
and verification orchestration with matching identities and input hashes.
Failed, skipped, incomplete and unverified rows are excluded from verified
aggregates. I01 remains visible as expected-timeout evidence.

Command counts and reduction percentages are medians across eligible
measurements. Duration summaries give median, minimum and maximum of the
original minimization times in seconds. Verification time is recorded
separately. Callback, persistent-hit, memo-reuse and fresh-attempt counts are
sums; cache-hit rate is total hits divided by total callbacks when nonzero.
Fresh attempts are callbacks minus persistent hits, not measured Docker
container starts. Missing metrics are null.

Speedups match case and repetition within the same run and settings.
For A/B, A/C and B/C, each positive-duration pair contributes baseline time
divided by comparison time. The reported value is the median of those
ratios, with valid pair counts and exclusions. Reduction effectiveness,
runtime, cache effectiveness and independent verification are separate
measures. Outcome consistency compares reduced counts, percentages,
verification statuses and, when private artifacts and their digests remain
available, exact reduced bytes. Different verified 1-minimal histories are
allowed. No statistical significance or shell-grouping speedup is inferred.

### Suggested later smoke test

With Docker running and `debian:bookworm-slim` already available locally,
choose new paths and run the following in order. These commands are examples
for a future run and have not been executed as part of implementation.

```sh
python3 benchmarks/run.py --cases R01,A01,Z01,I01 --repetitions 1 --output-dir benchmark-smoke
python3 benchmarks/verify.py benchmark-smoke --output-dir verification-smoke
python3 benchmarks/report.py benchmark-smoke --verification-dir verification-smoke --output-dir report-smoke
```

These results depend on deterministic oracles and the continued availability
of the exact local image and private artifacts. A changed image or uncertain
cleanup aborts verification. Temporary workspaces may be removed by the OS;
relocate them with their private permissions intact if necessary. Original
benchmark measurements are never rewritten.

### Artifact integrity and line references

Successful measurements record SHA-256 hashes of the exact original, reduced, and report bytes,
with the run, case, repetition, and configuration identities. Verification rejects missing or
mismatched hashes before replay. Failed or skipped measurements have null hashes when no
validated artifacts are available. These hashes detect changes relative to the recorded
measurement; they do not authenticate provenance against an attacker able to rewrite both
artifacts and measurement records.

Deletion checks identify the reduced-history physical line. An original line is reported only
when the exact subsequence mapping is unambiguous; duplicate records may produce a null
original line. This ambiguity does not invalidate independent deletion verification.
