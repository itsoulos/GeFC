GeFC scripts fix 18 - isolated experiment results

Replace these four files in your GeFC project:
  runmodel_gefc.sh
  monitor_gefc.sh
  monitor_gefc_stats.py
  report_gefc.py (unchanged, included for convenience)

New default output layout:
  results/<dataset>/<fitness>/<rbf_width>/<create_model>/index.tsv
  results/<dataset>/<fitness>/<rbf_width>/<create_model>/fold01_run001_seed0001/...

Example:
  ./runmodel_gefc.sh --dataset wine --folds 10 --runs 10 --fitness macro_f1 --rbf-width global --create-model rbf
  ./monitor_gefc.sh wine
  ./monitor_gefc_stats.py wine
  python3 report_gefc.py results/wine/macro_f1/global/rbf --out reports/wine_macro_f1_global

When multiple experiments for the same dataset exist, the monitor auto-selects the
most recently updated matching index. Select a specific experiment with:
  ./monitor_gefc.sh wine --dir results/wine/macro_f1/global/rbf
  ./monitor_gefc_stats.py results/wine/macro_f1/global/rbf wine

Safety: Existing index.tsv and job folders are never overwritten. For another
run of the same configuration use --results-dir results/wine/macro_f1/global/rbf_trial2.
If experiments with the same dataset, fitness, width and model but different
parameters run concurrently, supply distinct --results-dir paths.

IMPORTANT: Do not change any files or directories being written by a running
old script. This new layout applies only to newly launched runs. The monitor
can still read legacy results/gefc/index.tsv.
