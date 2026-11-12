#!/usr/bin/env bash
set -euo pipefail
DATASET=${1:-}
[[ -n "$DATASET" && "$DATASET" != -* ]] || { echo 'Usage: ./monitor_gefc.sh DATASET [--once] [--folds N] [--runs N] [--interval N] [--dir PATH]' >&2; exit 2; }
shift
FOLDS=10 RUNS=10 INTERVAL=10 ONCE=0 DIR_OVERRIDE=
while (($#)); do
 case "$1" in
 --once) ONCE=1; shift;;
 --folds) FOLDS=${2:?}; shift 2;;
 --runs) RUNS=${2:?}; shift 2;;
 --interval) INTERVAL=${2:?}; shift 2;;
 --dir) DIR_OVERRIDE=${2:?}; shift 2;;
 *) echo "Unknown option: $1" >&2; exit 2;;
 esac
done
for n in "$FOLDS" "$RUNS" "$INTERVAL"; do [[ $n =~ ^[1-9][0-9]*$ ]] || { echo 'Counts and interval must be positive integers' >&2; exit 2; }; done
# Find the most recently modified index whose dataset column matches the requested name.
latest='' latest_time=-1
if [[ -n $DIR_OVERRIDE ]]; then
  latest="$DIR_OVERRIDE/index.tsv"
  [[ -f $latest ]] || { echo "Missing $latest" >&2; exit 1; }
  if ! awk -F '\t' -v d="$DATASET" 'NR>1 && $1==d {found=1;exit} END{exit !found}' "$latest"; then
    echo "No completed jobs for $DATASET in $latest" >&2; exit 1
  fi
else
  while IFS= read -r -d '' idx; do
    if awk -F '\t' -v d="$DATASET" 'NR>1 && $1==d {found=1;exit} END{exit !found}' "$idx"; then
      t=$(stat -c %Y "$idx")
      if ((t>latest_time)); then latest=$idx; latest_time=$t; fi
    fi
  done < <(find results -name index.tsv -type f -print0 2>/dev/null || true)
fi
if [[ -z "$latest" ]]; then
 echo "No completed jobs for '$DATASET' found in results/**/index.tsv." >&2
 echo 'If the first job is still running, wait until it finishes.' >&2
 exit 1
fi
DIR=${latest%/index.tsv}
latest_time=$(stat -c %Y "$latest")
if [[ -f $DIR/config.txt ]]; then
  configured_folds=$(sed -n 's/^folds=//p' "$DIR/config.txt" | head -1)
  configured_runs=$(sed -n 's/^runs=//p' "$DIR/config.txt" | head -1)
  [[ $configured_folds =~ ^[1-9][0-9]*$ ]] && FOLDS=$configured_folds
  [[ $configured_runs =~ ^[1-9][0-9]*$ ]] && RUNS=$configured_runs
fi
TOTAL=$((FOLDS*RUNS))
format_time() { local s=$1; printf '%02d:%02d:%02d' "$((s/3600))" "$(((s%3600)/60))" "$((s%60))"; }
show() {
 local done_count ok failed missing pending pct now elapsed eta newest='' f
 read -r done_count ok failed missing < <(awk -F '\t' -v d="$DATASET" 'NR>1 && $1==d {n++;if($8=="ok")ok++;else if($8=="missing_output")missing++;else failed++}END{print n+0,ok+0,failed+0,missing+0}' "$latest")
 pending=$((TOTAL-done_count)); ((pending<0)) && pending=0
 pct=$(awk -v a="$done_count" -v b="$TOTAL" 'BEGIN{printf "%.1f",100*a/b}')
 printf '\n%s | Dataset: %s | Results: %s\n' "$(date '+%F %T')" "$DATASET" "$DIR"
 printf 'Jobs: %d/%d (%s%%) | OK: %d | Failed: %d | Missing: %d | Remaining: %d\n' "$done_count" "$TOTAL" "$pct" "$ok" "$failed" "$missing" "$pending"
 now=$(date +%s); elapsed=$((now-latest_time)); ((elapsed<0)) && elapsed=0
 printf 'Since last index update: %s' "$(format_time "$elapsed")"
 # No reliable ETA without a recorded experiment start time.
 printf '\n'
 if ((done_count>0)); then awk -F '\t' -v d="$DATASET" 'NR>1 && $1==d {s="fold " $2 " / run " $3 " / seed " $4 " / " $8}END{if(s!="")print "Last completed: " s}' "$latest"; fi
 shopt -s nullglob
 for f in "$DIR"/fold*_run*_seed*/gefc.log; do
  [[ -f "$f" ]] || continue
  if [[ -z "$newest" || "$f" -nt "$newest" ]]; then newest=$f; fi
 done
 shopt -u nullglob
 if [[ -n "$newest" ]]; then printf 'Latest log: %s\n' "$newest"; tail -n 3 "$newest" | sed 's/^/  /'; fi
 python3 "$(dirname "$(readlink -f "$0")")/monitor_gefc_stats.py" "$DIR" "$DATASET"
 if ((done_count>=TOTAL)); then echo 'All expected jobs recorded.'; fi
}
if ((ONCE)); then show; else while :; do clear 2>/dev/null || true; show; sleep "$INTERVAL"; done; fi
