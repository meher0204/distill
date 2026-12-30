# Changelog

## 1.0.0

- Replay Bash histories in disposable Docker containers and verify them with a user-supplied oracle.
- Minimize histories with delta debugging and conservative shell-state dependency grouping.
- Check individual deletions to establish 1-minimality under the supplied oracle.
- Reuse eligible exact results through the offline SQLite cache.
- Inspect structured minimization diagnostics and original line references.
- Bound execution and output capture, with explicit cleanup failure handling.
- Report historical benchmark results offline with supported-version validation.

The published synthetic benchmark recorded 126 independently verified
1-minimal results and 405 independent deletion checks, all verified oracle
failures. Median paired warm-cache speedup versus disabled caching was 4.89×,
median command reduction was 62.35%, and the warm candidate cache hit rate
was 100%. Fresh baselines still ran in Docker.

These measurements describe the synthetic benchmark, not general performance
guarantees. The run used Distill 0.1.0 at commit `a650fe8`. See the
[benchmark guide](benchmarks/README.md) for provenance and methodology.
