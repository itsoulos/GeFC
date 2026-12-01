# GeFC Fix 26 — Live monitor
Replace monitor_gefc_stats.py only; no compilation or restart of experiments required.
Run from the project directory:

- `./monitor_gefc_stats.py thyroid` — refresh every 5 seconds.
- `./monitor_gefc_stats.py thyroid --latest` — select latest experiment.
- `./monitor_gefc_stats.py thyroid --all` — monitor all discovered experiments.
- `./monitor_gefc_stats.py thyroid --interval 2` — refresh every 2 seconds.
- `./monitor_gefc_stats.py thyroid --once` — single snapshot.
- `./monitor_gefc_stats.py thyroid --no-color` — disable ANSI colors.
- Legacy directory + dataset syntax remains supported.

Ctrl+C stops monitoring only. GE progress uses recorded index statuses and expected jobs from config.txt; attempted and successful counts are separate. Baseline progress counts available nonempty output triplets, not confirmed exit codes (Fix 24 has no baseline status index). Missing configuration means unknown total. Latest log is based on modification time, not process detection. Metrics retain Fix 25 hierarchical averaging and are provisional. The monitor exits automatically when all expected GE attempts are recorded or all baseline-only output triplets exist. A failed baseline-only experiment may require Ctrl+C. Colors require a compatible terminal. No third-party dependencies.
