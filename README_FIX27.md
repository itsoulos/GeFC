# GeFC live monitor — Fix 27
Replace monitor_gefc_stats.py only. No rebuild or experiment restart needed.

Usage: `./monitor_gefc_stats.py wine` (refresh every 5 seconds). Existing --latest, --all, --once, --interval and --no-color remain supported.

Metrics are transposed for compact display; best mean per metric is green (lower error/MSE/RMSE/MAE, higher other metrics). Error is 100 minus accuracy. Existing fold aggregation and matched baseline comparison are retained. Successful jobs are green; failed/missing jobs red. Elapsed wall time uses config modification time; ETA is a rough extrapolation of attempted jobs, not CPU time. Copied files, pauses and variable job durations affect estimates. Generation progress requires explicit GENERATION=N FITNESS= markers in the latest log; NEW MIN indices are not generations. Log buffering may delay updates. Generation completion does not imply evaluation completion. Older experiments without config have unknown totals.
