# Architecture

Distill reduces an ordered Bash history using an oracle supplied by the user. The oracle is a command whose exit code determines whether the resulting environment satisfies the user's check. The reducer seeks a 1-minimal history under that check.

## Components

```mermaid
flowchart TD
    CLI["CLI"] --> History["History records"]
    CLI --> Reduce["Minimizer"]
    Reduce --> State["Shell-state analyzer"]
    Reduce --> Runner["Experiment runner"]
    CLI --> Runner
    Runner --> Fingerprint["Fingerprinting"]
    Runner --> Cache["SQLite result cache"]
    Runner --> Replay["Docker replay"]
    Replay --> Docker["Docker Engine"]
    History --> CLI
    History --> Reduce
    Reduce --> Diagnostics["Decision diagnostics"]
    Diagnostics --> CLI
```

| Component | Responsibility |
|---|---|
| `cli.py` | Validate arguments and paths, confirm execution, orchestrate runs and publish outputs. |
| `history.py` | Read strict UTF-8 and preserve physical LF/CRLF records and indices. |
| `shell_state.py` | Statically identify supported shell-state dependencies and opaque records. |
| `minimize.py` | Build reduction units, run ddmin and the final sweep, classify outcomes and record diagnostics. |
| `runner.py` | Resolve the image, coordinate cache lookup and fresh replay, and store eligible results. |
| `replay.py` | Create and run the disposable container, verify the oracle, bound logs and clean up. |
| `fingerprint.py` | Hash configuration, command prefixes and exact result inputs. |
| `cache.py` | Persist eligible results in SQLite. |

## Records and shell state

History records split only at LF. CRLF, blank records, whitespace and a missing final newline are preserved during reconstruction. Bare CR and invalid UTF-8 are rejected. A blank record contains only spaces or tabs after its line terminator is removed. Identical commands at different physical indices remain distinct. Execution converts CRLF to LF for Bash; cache identity retains the original text.

The supported input format is one complete command per physical line. Minimization preflight rejects clearly detected unsupported multiline forms, including here-documents and continuations. This check is bounded and cannot validate arbitrary Bash.

The static analyzer recognizes simple directory changes, variable assignments, exports and unsets, visible variable references, and conventional virtual-environment activation and deactivation. It tracks relationships such as HOME for bare `cd` and CDPATH for potentially relative targets. Overlapping groups are merged; independent records remain individual units. Opaque syntax can retain explicitly recognized dependencies while other effects remain unknown. The analyzer does not execute commands, expand parameters or read sourced files.

For example, the following records can be linked through the visible variable reference and directory change

~~~bash
export PROJECT_DIR=project
cd "$PROJECT_DIR"
python3 build.py
~~~

## Minimization lifecycle

```mermaid
flowchart TD
    A["Read and validate history"] --> B["Confirm execution"]
    B --> C["Fresh Docker baseline"]
    C --> D{"Verified pass and cleanup?"}
    D -- No --> X["Stop without publishing"]
    D -- Yes --> E["Analyze shell state and build groups"]
    E --> F["Reduce groups with ddmin"]
    F --> G["Individual deletion sweep"]
    F -- Incomplete or limit --> X
    G -- Incomplete or limit --> X
    G --> H{"Sweep complete?"}
    H -- No --> X
    H -- Yes --> I["Publish reduced history"]
    I --> J["Publish optional report"]
```

The baseline bypasses the result cache. A failed or incomplete baseline stops minimization. The main reduction tests subsets and complements of the dependency groups, increasing partition granularity when needed. Candidate histories preserve original record ordering and blank records. Each candidate is evaluated serially through the runner, with eligible exact cache reuse and separate in-process memoization.

An empty-command candidate is tested explicitly. The final sweep tries removing each retained nonblank record, including members of earlier groups. After a passing deletion it restarts against the smaller history. Completing the sweep establishes 1-minimality for the observed deterministic oracle outcomes. It does not establish global shortestness.

| Classification | Meaning | Effect |
|---|---|---|
| Verified pass | Oracle passed and cleanup was confirmed | Accept the smaller candidate. |
| Verified oracle failure | Oracle completed with nonzero exit and cleanup was confirmed | Reject the proposed deletion. |
| Incomplete | Timeout, output limit, infrastructure error, unconfirmed cleanup or missing verification | Abort reduction. |

The candidate limit counts runner callbacks, including persistent cache hits. In-process memo reuses do not consume the limit. The baseline is outside the limit. Diagnostic events record phases, original physical line numbers, proposed removals, outcomes, cache and memo flags, and relevant group reasons. The JSON report omits command text and captured output.

## Cache and candidate evaluation

```mermaid
flowchart TD
    A["History and oracle"] --> C["Exact result key"]
    B["Resolved image and configuration"] --> D["Configuration fingerprint"]
    D --> E["Chained prefix hashes"]
    E --> C
    B --> F{"Offline cache enabled?"}
    F -- No --> I["Run Docker replay"]
    F -- Yes --> G{"Eligible exact result?"}
    C --> G
    G -- Yes --> H["Return cached result"]
    G -- No --> I
    I --> K{"Verified and cleaned up?"}
    K -- Yes --> L["Store if eligible"]
    K -- No --> M["Return incomplete result"]
```

The fingerprint includes the immutable image identity and platform, network mode, user, working directory, environment, resource and output limits, timeout, security profile and runner version. The result key binds the exact history and oracle to that configuration. Prefix hashes are chained identifiers; they do not restore container state or prove that a prefix passes.

Only completed, verified offline results with confirmed cleanup are eligible for persistent storage. Both passes and verified oracle failures can be reused. Network-enabled runs bypass the persistent cache. Changing the image identity, configuration or runner version changes the key. A mutable image tag already present locally is not automatically refreshed. The local database is trusted input and can be altered by a user with filesystem access.

## Docker execution and cleanup

Each fresh experiment starts a disposable container from the resolved local image. The default working directory is `/tmp` and the default user is `65534:65534`. History runs in one Bash session. The oracle runs in a separate clean Bash child that inherits the working directory and exported variables, with startup files and imported shell options excluded. Shell-local functions and aliases do not carry into the oracle.

The container has no host directory mounts or Docker socket. It is not privileged. CPU, memory and process limits apply, capabilities are dropped by default, and no-new-privileges is enabled. The optional root user receives a limited capability allowlist. Docker is not a perfect security boundary.

Output streams to a bounded private log. Timeouts and output limits stop the experiment. Process termination and reaping waits are bounded. Cleanup verifies the experiment ownership label and removes the identified container by ID. Missing or ambiguous evidence, daemon failures, forced termination or interruption can leave cleanup uncertain. Uncertainty cannot establish a verified pass. Benchmark interruption handling uses host-side cleanup records and stops rather than treating uncertain cleanup as success. Inspect Docker state before retrying after an uncertain cleanup.

## Publication and failures

The CLI publishes only a complete 1-minimal history. It writes and flushes a temporary file in the destination directory, then uses an exclusive hard link to publish without overwriting an existing path. The optional JSON report is published separately by the same mechanism. If report publication fails after history publication, the history remains and the CLI reports the partial result. The two files are not a single atomic transaction.

Logs may contain histories, oracle commands and output. Keep them private. Private directory creation preserves existing parent permissions, but path-based operations can race with replacement in hostile writable parents. Use trusted directories.
