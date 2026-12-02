#!/usr/bin/env bash
set -uo pipefail

usage() {
cat <<'HELP'
Usage:
  ./runmodel_gefc.sh --dataset ionosphere [options]
  ./runmodel_gefc.sh --dataset ionosphere --folds 10 --runs 10 [options]
  ./runmodel_gefc.sh --train /path/a.train --test /path/a.test [options]

Options:
  --exe PATH             GeFC executable (default ./GeFC)
  --data-dir DIR         Dataset directory (default ~/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding)
  --dataset NAME         Base dataset name; searches NAME.train/NAME.test or NAME.<fold>.train/test
  --train FILE           Explicit training file (requires --test)
  --test FILE            Explicit test file (requires --train)
  --folds N              1 (default) or 10; for 10 search matching fold files
  --runs N               Runs per fold (default 10)
  --seed N               First seed (default 1; incremented each run)
  --results-dir DIR      Explicit output directory (default results/DATASET/FITNESS/WIDTH/MODEL)
  --chromosomes N        Population size (default 500)
  --generations N        Generations (default 500)
  --length N             Chromosome length per feature (default 50)
  --features N           Constructed features (default 1)
  --weights N            Construction model weights (default 10)
  --selection-rate X     Default 0.1
  --mutation-rate X      Default 0.05
  --create-model MODE    rbf, neural or knn (default rbf)
  --fitness MODE         legacy,mse,error,balanced_error,macro_precision,macro_recall,
                         macro_f1,weighted_f1,gmean,mcc,fisher,fisher_diversity,
                         mse_diversity,macro_f1_diversity (default legacy)
  --fc-method MODE       standard,sequential,error_guided (default standard)
  --fc-refinement MODE   yes/no (default no)
  --fc-error-alpha X     Error weight increment (default 1.0)
  --diversity-lambda X   Redundancy penalty (default 0.1)
  --fc-rbf-scale MODE    none or zscore (default none; GE RBF only)
  --rbf-width MODE       global or local (default global)
  --eval-rbf-bfgs MODE    yes or no (default no)
  --rbf-bfgs-maxiters N   default 200
  --rbf-bfgs-tol X        default 1e-6
  --rbf-bfgs-lambda X     default 0
  --eval-runs N          Evaluation repetitions (default 30)
  --class-encoding MODE  scalar or onehot (default scalar)
  --eval-weights N       Evaluation hidden units / neighbors (default 10)
  --eval-neural-scale M  none or zscore (default none; final Neural only)
  --eval-task T          classification or regression (default classification)
  --baseline MODE        yes or no (default yes; original features once per fold)
  --baseline-only MODE   yes or no (default no; run ONLY original-feature baselines; skip GE)
  --help                 Show help

Outputs: per-run logs, *_runs.tsv, *_summary.tsv, *_confusion.tsv,
         and index.tsv (one row per attempted run). Failed runs are reported.
HELP
}

exe=./GeFC
data_dir="$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding"
dataset='' train='' test='' folds=1 runs=10 seed=1 results_dir=
chromosomes=500 generations=500 length=50 features=1 weights=10
selection_rate=0.1 mutation_rate=0.05 create_model=rbf fitness=legacy rbf_width=global
fc_method=standard fc_refinement=no fc_error_alpha=1.0
diversity_lambda=0.1
eval_rbf_bfgs=no rbf_bfgs_maxiters=200 rbf_bfgs_tol=1e-6 rbf_bfgs_lambda=0
class_encoding=scalar
fc_rbf_scale=none
eval_runs=30 eval_weights=10 eval_neural_scale=none eval_task=classification baseline=yes baseline_only=no

while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --*=*) key=${1%%=*}; val=${1#*=}; shift ;;
    --*) key=$1; if (($#<2)); then echo "Missing value: $key" >&2; exit 2; fi; val=$2; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
  case "$key" in
    --exe) exe=$val;; --data-dir) data_dir=$val;; --dataset) dataset=$val;;
    --train) train=$val;; --test) test=$val;; --folds) folds=$val;;
    --runs) runs=$val;; --seed) seed=$val;; --results-dir) results_dir=$val;;
    --chromosomes|--population) chromosomes=$val;; --generations) generations=$val;;
    --length) length=$val;; --features) features=$val;; --weights) weights=$val;;
    --selection-rate) selection_rate=$val;; --mutation-rate) mutation_rate=$val;;
    --fc-method) fc_method=$val;; --fc-refinement) fc_refinement=$val;; --fc-error-alpha) fc_error_alpha=$val;;
    --diversity-lambda) diversity_lambda=$val;; --create-model) create_model=$val;; --fitness) fitness=$val;;
    --eval-rbf-bfgs) eval_rbf_bfgs=$val;; --rbf-bfgs-maxiters) rbf_bfgs_maxiters=$val;; --rbf-bfgs-tol) rbf_bfgs_tol=$val;; --rbf-bfgs-lambda) rbf_bfgs_lambda=$val;;
    --fc-rbf-scale) fc_rbf_scale=$val;;
    --rbf-width) rbf_width=$val;; --class-encoding) class_encoding=$val;; --eval-runs) eval_runs=$val;; --eval-weights) eval_weights=$val;; --eval-neural-scale) eval_neural_scale=$val;; --eval-task) eval_task=$val;; --baseline) baseline=$val;; --baseline-only) baseline_only=$val;;
    *) echo "Unknown option: $key" >&2; exit 2 ;;
  esac
done

for pair in "folds:$folds" "runs:$runs" "seed:$seed" "chromosomes:$chromosomes" "generations:$generations" "length:$length" "features:$features" "weights:$weights" "eval-runs:$eval_runs" "eval-weights:$eval_weights"; do
  val=${pair#*:}; [[ $val =~ ^[0-9]+$ ]] || { echo "Invalid integer: $pair" >&2; exit 2; }
done
((folds==1 || folds==10)) || { echo '--folds must be 1 or 10' >&2; exit 2; }
((runs>0 && seed>0 && seed+runs-1<=2000 && eval_runs>0 && eval_weights>0)) || { echo 'Invalid runs/seeds/evaluation options (GeFC seed max 2000)' >&2; exit 2; }
[[ -n $dataset || ( -n $train && -n $test ) ]] || { usage >&2; exit 2; }
[[ -z $dataset || ( -z $train && -z $test ) ]] || { echo 'Use either --dataset or --train/--test' >&2; exit 2; }
[[ -x $exe ]] || { echo "Executable not found or not executable: $exe" >&2; exit 2; }
case $create_model in rbf|neural|knn);; *) echo 'Invalid --create-model' >&2; exit 2;; esac
case $fc_rbf_scale in none|zscore);; *) echo "Invalid --fc-rbf-scale" >&2; exit 2;; esac
if [[ $fc_rbf_scale == zscore && $create_model != rbf ]]; then echo "--fc-rbf-scale zscore requires --create-model rbf" >&2; exit 2; fi
case $rbf_width in global|local);; *) echo 'Invalid --rbf-width' >&2; exit 2;; esac
case $eval_rbf_bfgs in yes) bfgs_flag=1;; no) bfgs_flag=0;; *) echo "Invalid --eval-rbf-bfgs" >&2; exit 2;; esac
[[ $rbf_bfgs_maxiters =~ ^[1-9][0-9]*$ ]] && ((rbf_bfgs_maxiters<=10000)) || exit 2
for v in "$rbf_bfgs_tol" "$rbf_bfgs_lambda"; do [[ $v =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || exit 2; done
awk -v t="$rbf_bfgs_tol" -v l="$rbf_bfgs_lambda" 'BEGIN {exit !(t>=1e-12 && t<=1 && l>=0 && l<=1000)}' || { echo "Invalid BFGS tolerance or lambda" >&2; exit 2; }
case $baseline in yes|no);; *) echo "Invalid --baseline (yes/no)" >&2; exit 2;; esac
case $baseline_only in yes|no);; *) echo "Invalid --baseline-only (yes/no)" >&2; exit 2;; esac
if [[ $baseline_only == yes ]]; then baseline=yes; fi
case $eval_task in classification|regression);; *) echo "Invalid --eval-task" >&2; exit 2;; esac
case $eval_neural_scale in none|zscore);; *) echo 'Invalid --eval-neural-scale' >&2; exit 2;; esac
case $fc_method in standard|sequential|error_guided);; *) exit 2;; esac
case $fc_refinement in yes|no);; *) exit 2;; esac
[[ $fc_error_alpha =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v x="$fc_error_alpha" 'BEGIN {exit !(x>=0 && x<=1000)}' || exit 2
if [[ $fc_method == error_guided && ( $eval_task != classification || $fitness != error || $create_model == knn ) ]]; then echo 'error_guided requires classification, error fitness and RBF or neural' >&2; exit 2; fi
fc_refinement_int=0; if [[ $fc_refinement == yes ]]; then fc_refinement_int=1; fi
case $class_encoding in scalar|onehot);; *) echo "Invalid class encoding" >&2; exit 2;; esac
if [[ $class_encoding == onehot && $eval_task == regression ]]; then echo "Onehot requires classification" >&2; exit 2; fi
case $fitness in legacy|mse|error|balanced_error|macro_precision|macro_recall|macro_f1|weighted_f1|gmean|mcc|fisher|fisher_diversity|mse_diversity|macro_f1_diversity);; *) echo 'Invalid --fitness' >&2; exit 2;; esac

[[ $diversity_lambda =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] && awk -v x="$diversity_lambda" 'BEGIN {exit !(x>=0 && x<=1000)}' || exit 2
if [[ $eval_task == regression && $fitness =~ ^(fisher|fisher_diversity|macro_f1_diversity)$ ]]; then echo "Classification-only fitness" >&2; exit 2; fi

# GeFC concatenates data_dir + train_file/test_file, so pass absolute filenames
# with data_dir="/"; double leading slashes are valid on Linux.
resolve_file() {
  local name=$1
  if [[ -f $name ]]; then realpath "$name"; elif [[ -f $data_dir/$name ]]; then realpath "$data_dir/$name"; else return 1; fi
}
find_fold() {
  local base=$1 f=$2 ext=$3 candidate
  for candidate in "${base}_${f}.${ext}" "${base}.${f}.${ext}" "${base}-${f}.${ext}" "${base}${f}.${ext}" "${base}_fold${f}.${ext}" "${base}.fold${f}.${ext}"; do
    if resolve_file "$candidate"; then return 0; fi
  done
  return 1
}

declare -a trains=() tests=() fold_ids=()
if [[ -n $train ]]; then
  ((folds==1)) || { echo '--folds 10 requires --dataset' >&2; exit 2; }
  trains+=("$(resolve_file "$train")") || exit 2
  tests+=("$(resolve_file "$test")") || exit 2
  fold_ids+=(1)
elif ((folds==1)); then
  trains+=("$(resolve_file "${dataset}.train")") || { echo "Missing ${dataset}.train" >&2; exit 2; }
  tests+=("$(resolve_file "${dataset}.test")") || { echo "Missing ${dataset}.test" >&2; exit 2; }
  fold_ids+=(1)
else
  # Detect either 1..10 or 0..9 indexing; require every fold before running.
  start=1
  if ! find_fold "$dataset" 1 train >/dev/null || ! find_fold "$dataset" 10 train >/dev/null; then
    if find_fold "$dataset" 0 train >/dev/null && find_fold "$dataset" 9 train >/dev/null; then start=0; fi
  fi
  for ((f=start;f<start+10;f++)); do
    tr=$(find_fold "$dataset" "$f" train) || { echo "Missing train fold $f for $dataset" >&2; exit 2; }
    te=$(find_fold "$dataset" "$f" test) || { echo "Missing test fold $f for $dataset" >&2; exit 2; }
    trains+=("$tr"); tests+=("$te"); fold_ids+=("$f")
  done
fi

# Isolate experiments by dataset, fitness, RBF width and construction model.
# Reject existing job directories: restarting the same configuration must not overwrite results.
if [[ -z $results_dir ]]; then
  safe_dataset=${dataset:-custom}
  [[ $safe_dataset =~ ^[A-Za-z0-9_.-]+$ && $safe_dataset != . && $safe_dataset != .. ]] || { echo 'Invalid dataset name for results path' >&2; exit 2; }
  results_dir="results/$safe_dataset/$fitness/$rbf_width/$create_model"
  if [[ $fc_rbf_scale != none ]]; then results_dir="${results_dir}/fc_rbf_${fc_rbf_scale}"; fi
  if [[ $eval_neural_scale != none ]]; then results_dir="${results_dir}/neural_${eval_neural_scale}"; fi
  if [[ $eval_task == regression ]]; then results_dir="${results_dir}/regression"; fi
  if [[ $eval_rbf_bfgs == yes ]]; then results_dir="${results_dir}/rbf_bfgs"; fi
  if [[ $fc_method != standard ]]; then results_dir="${results_dir}/${fc_method}_f${features}_refine_${fc_refinement}"; fi
  if [[ $class_encoding == onehot ]]; then results_dir="${results_dir}/onehot"; fi
  if [[ $baseline_only == yes ]]; then results_dir="${results_dir}/baseline_only"; fi
fi
if [[ -e $results_dir/index.tsv ]]; then
  echo "Refusing to overwrite an existing experiment: $results_dir/index.tsv" >&2
  echo 'Choose a new --results-dir for a new run; keep existing results intact.' >&2
  exit 2
fi
if [[ -d $results_dir ]] && { compgen -G "$results_dir/fold*_run*_seed*" >/dev/null || compgen -G "$results_dir/baseline/fold*" >/dev/null; }; then
  echo "Refusing to overwrite existing job folders in $results_dir" >&2; exit 2
fi
mkdir -p "$results_dir" || exit 2
results_dir=$(realpath "$results_dir")
index="$results_dir/index.tsv"
# Atomic creation: prevent two concurrent experiments from taking the same output path.
( set -o noclobber; : > "$index" ) 2>/dev/null || { echo "Results already in use: $index" >&2; exit 2; }
# Store the experiment configuration alongside the index for auditability.
printf 'dataset=%s\nfitness=%s\nrbf_width=%s\ncreate_model=%s\nfolds=%s\nruns=%s\nfeatures=%s\nchromosomes=%s\ngenerations=%s\neval_neural_scale=%s\nbaseline=%s\nbaseline_only=%s\neval_task=%s\n' \
  "${dataset:-custom}" "$fitness" "$rbf_width" "$create_model" "$folds" "$runs" "$features" "$chromosomes" "$generations" "$eval_neural_scale" "$baseline" "$baseline_only" "$eval_task" > "$results_dir/config.txt"
printf 'fc_rbf_scale=%s\n' "$fc_rbf_scale" >> "$results_dir/config.txt"
printf 'class_encoding=%s\neval_weights=%s\nweights=%s\n' "$class_encoding" "$eval_weights" "$weights" >> "$results_dir/config.txt"
printf 'fc_method=%s\nfc_refinement=%s\nfc_error_alpha=%s\n' "$fc_method" "$fc_refinement" "$fc_error_alpha" >> "$results_dir/config.txt"
printf 'diversity_lambda=%s\n' "$diversity_lambda" >> "$results_dir/config.txt"
printf 'eval_rbf_bfgs=%s\nrbf_bfgs_maxiters=%s\nrbf_bfgs_tol=%s\nrbf_bfgs_lambda=%s\n' "$eval_rbf_bfgs" "$rbf_bfgs_maxiters" "$rbf_bfgs_tol" "$rbf_bfgs_lambda" >> "$results_dir/config.txt"
printf 'dataset\tfold\trun\tseed\tfitness\tcreate_model\trbf_width\tstatus\tlog\truns_tsv\tsummary_tsv\tconfusion_tsv\n' > "$index"
failed=0
for ((fi=0;fi<${#trains[@]};fi++)); do
  fold=${fold_ids[fi]}
  if [[ $baseline == yes ]]; then
    basefolder=$(printf '%s/baseline/fold%02d' "$results_dir" "$fold")
    mkdir -p "$basefolder"
    baseprefix="$basefolder/evaluation"
    echo "[baseline fold=$fold] Original features; no GE"
    if ! "$exe" \
      "--data_dir=/" \
      "--train_file=${trains[fi]}" "--test_file=${tests[fi]}" \
      "--baseline_only=1" \
      "--class_encoding=$class_encoding" "--eval_rbf_bfgs=$bfgs_flag" "--rbf_bfgs_maxiters=$rbf_bfgs_maxiters" "--rbf_bfgs_tol=$rbf_bfgs_tol" "--rbf_bfgs_lambda=$rbf_bfgs_lambda" "--eval_runs=$eval_runs" "--eval_weights=$eval_weights" \
      "--eval_neural_scale=$eval_neural_scale" \
      "--eval_task=$eval_task" "--rbf-width=$rbf_width" \
      "--eval_prefix=$baseprefix" >"$basefolder/gefc.log" 2>&1; then
      echo "BASELINE FAILED: $basefolder/gefc.log" >&2
      failed=$((failed+1))
    fi
  fi
  if [[ $baseline_only == yes ]]; then continue; fi
  for ((ri=0;ri<runs;ri++)); do
    current_seed=$((seed+ri))
    tag=$(printf 'fold%02d_run%03d_seed%04d' "$fold" "$((ri+1))" "$current_seed")
    folder="$results_dir/$tag"
    mkdir -p "$folder"
    prefix="$folder/evaluation"
    log="$folder/gefc.log"
    echo "[$tag] $fitness / $create_model / $rbf_width"
    if "$exe" \
      "--data_dir=/" \
      "--train_file=${trains[fi]}" "--test_file=${tests[fi]}" \
      "--chromosomes=$chromosomes" "--generations=$generations" \
      "--length=$length" "--features=$features" "--weights=$weights" \
      "--selection_rate=$selection_rate" "--mutation_rate=$mutation_rate" \
      "--fc_method=$fc_method" "--fc_refinement=$fc_refinement_int" "--fc_error_alpha=$fc_error_alpha" "--create_model=$create_model" "--fitness=$fitness" "--diversity_lambda=$diversity_lambda" \
      "--rbf-width=$rbf_width" "--fc_rbf_scale=$fc_rbf_scale" "--seed=$current_seed" \
      "--class_encoding=$class_encoding" "--eval_rbf_bfgs=$bfgs_flag" "--rbf_bfgs_maxiters=$rbf_bfgs_maxiters" "--rbf_bfgs_tol=$rbf_bfgs_tol" "--rbf_bfgs_lambda=$rbf_bfgs_lambda" "--eval_runs=$eval_runs" "--eval_weights=$eval_weights" \
      "--eval_neural_scale=$eval_neural_scale" \
      "--eval_task=$eval_task" \
      "--eval_prefix=$prefix" >"$log" 2>&1; then
      status=ok
    else
      status=failed; failed=$((failed+1)); echo "  FAILED: $log" >&2
    fi
    # Even on exit code 0, require all three outputs.
    if [[ $status == ok && ( ! -s ${prefix}_runs.tsv || ! -s ${prefix}_summary.tsv || ! -s ${prefix}_confusion.tsv ) ]]; then
      status=missing_output; failed=$((failed+1)); echo "  MISSING OUTPUT: $log" >&2
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "${dataset:-custom}" "$fold" "$((ri+1))" "$current_seed" "$fitness" "$create_model" "$rbf_width" "$status" "$log" \
      "${prefix}_runs.tsv" "${prefix}_summary.tsv" "${prefix}_confusion.tsv" >> "$index"
  done
done
if [[ $baseline_only == yes ]]; then
  echo "Finished baseline-only: ${#trains[@]} fold(s), NO GE runs; failures=$failed"
else
  echo "Finished: ${#trains[@]} fold(s) x $runs runs; failures=$failed"
fi
echo "Index: $index"
((failed==0))
