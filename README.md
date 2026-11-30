# GeFC — Grammatical Evolution for Feature Construction

## Experiment runner and monitoring guide

This guide documents `runmodel_gefc.sh` (Fix 24) and `monitor_gefc_stats.py` (Fix 25). GeFC constructs new features using Grammatical Evolution (GE), then evaluates them using Neural (MLP), RBF and KNN models. Original-feature baselines are also supported.

## 1. Build and requirements

Use Linux, Bash, GNU coreutils, a compatible Qt/C++ build environment and Python 3 for monitoring. From the GeFC project directory:

```bash
qmake
make -j$(nproc)
chmod +x runmodel_gefc.sh monitor_gefc_stats.py
./runmodel_gefc.sh --help
```

The executable must support `eval_task`, `eval_neural_scale` and `baseline_only`. Use matching versions of the C++ source and shell scripts.

## 2. Quick start: feature construction

```bash
./runmodel_gefc.sh --dataset texture --folds 10 --runs 10 \
  --generations 500 --chromosomes 500 --features 2 \
  --fitness mse --rbf-width global --create-model rbf \
  --eval-neural-scale zscore --eval-task classification --baseline no
```

This runs 100 GE jobs (10 folds × 10 independent seeds per fold), constructing two features in each job. Each constructed feature set is evaluated by all three final models. `--create-model rbf` selects the model used during feature construction, not the only final evaluation model.

## 3. Complete command-line reference

Both `--option value` and `--option=value` are accepted.

| Option | Default | Description |
|---|---|---|
| `--exe PATH` | `./GeFC` | Executable path |
| `--data-dir DIR` | `$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding` | Dataset directory |
| `--dataset NAME` | — | Dataset base name |
| `--train FILE` | — | Explicit training file; use with `--test` instead of `--dataset` |
| `--test FILE` | — | Explicit test file |
| `--folds N` | `1` | Either 1 or 10; uses existing data splits |
| `--runs N` | `10` | GE runs per fold |
| `--seed N` | `1` | First GE seed; incremented per run and reset for each fold |
| `--results-dir DIR` | automatic | Unique output directory |
| `--chromosomes N` | `500` | Population size |
| `--population N` | `500` | Alias for `--chromosomes` |
| `--generations N` | `500` | Number of generations |
| `--length N` | `50` | Chromosome length per feature |
| `--features N` | `1` | Number of constructed features |
| `--weights N` | `10` | Construction-model size parameter |
| `--selection-rate X` | `0.1` | GE selection rate |
| `--mutation-rate X` | `0.05` | GE mutation rate |
| `--create-model MODE` | `rbf` | `rbf`, `neural`, `knn` |
| `--fitness MODE` | `legacy` | Fitness objective; see below |
| `--rbf-width MODE` | `global` | `global` or `local` |
| `--eval-runs N` | `30` | Neural/RBF final training repetitions |
| `--eval-weights N` | `10` | Final model size / KNN neighbors parameter |
| `--eval-neural-scale MODE` | `none` | `none` or `zscore`; final Neural only |
| `--eval-task TASK` | `classification` | `classification` or `regression` |
| `--baseline MODE` | `yes` | Evaluate original features once per fold |
| `--baseline-only MODE` | `no` | `yes` skips GE entirely and forces baseline on |
| `--help`, `-h` | — | Show usage |

Use positive integer counts. The runner requires `seed + runs - 1 <= 2000`, positive runs and evaluation counts. The C++ executable may impose additional parameter limits. The runner does not offer crossover selection, automatic resume, arbitrary fold counts, SMOTE or stratified splitting.

## 4. Fitness functions

| Fitness | Objective / intended use |
|---|---|
| `legacy` | Original model-dependent GeFC objective |
| `mse` | Mean squared error; suitable for regression and numerical-label classification experiments |
| `error` | Classification error |
| `balanced_error` | Class-balanced error (one minus macro recall) |
| `macro_precision` | Equal-weight mean precision across classes |
| `macro_recall` | Equal-weight mean recall across classes |
| `macro_f1` | Equal-weight mean of class-wise F1 scores |
| `weighted_f1` | F1 weighted by class support |
| `gmean` | Geometric mean of class recalls |
| `mcc` | Matthews correlation coefficient |

The classification objectives guide GE toward better classification performance. They are distinct from the final evaluation task and the model's internal training objective. For example, `--fitness mse --eval-task classification` is valid. For continuous targets use `mse` with regression evaluation rather than classification-specific fitness metrics. The runner accepts combinations syntactically but does not enforce this scientific distinction.

For imbalanced classification, prioritize `macro_f1`, `balanced_error`, `gmean` and `mcc` alongside `mse` and `error`. Balanced error and macro recall express the same mathematical objective under identical class handling; avoid treating them as independent scientific hypotheses without checking implementation details. Weighted F1 can favor majority classes.

## 5. Data files and folds

GeFC expects its native numeric data format: input dimension on line 1, number of patterns on line 2, then one pattern per line containing the input values followed by the target.

For `--folds 1 --dataset wine`, the runner searches `wine.train` and `wine.test`. For ten folds it searches each of the following naming conventions (example fold 1):

```text
wine_1.train    wine.1.train    wine-1.train
wine1.train     wine_fold1.train    wine.fold1.train
```

Matching `.test` files are required. Both 1–10 and 0–9 indexing are supported; all ten pairs must exist before execution. Files are searched relative to the working directory and the configured data directory. No new folds are generated.

To evaluate a specific existing fold independently:

```bash
./runmodel_gefc.sh --train texture_3.train --test texture_3.test \
  --folds 1 --runs 1 --seed 5 --fitness macro_f1 --features 2 \
  --baseline no --results-dir results/debug_texture_fold3_seed5
```

The runner labels an explicit train/test pair as fold 1 internally; the output directory name above preserves its actual source-fold identity.

## 6. Feature construction versus baselines

| Options | Original features | GE feature construction |
|---|---|---|
| Default (`--baseline yes --baseline-only no`) | Yes | Yes |
| `--baseline no` | No | Yes |
| `--baseline-only yes` | Yes | No |

With both enabled, the runner evaluates the original features for a fold, performs all GE runs for that fold, then moves to the next fold. Baseline-only mode ignores the GE loop; `--runs` does not multiply baseline evaluations.

If original-feature baselines have already been collected under matching settings, use `--baseline no` for additional fitness experiments to avoid redundant computation.

### Original-feature baseline only

```bash
./runmodel_gefc.sh --dataset thyroid --folds 10 \
  --baseline-only yes --eval-task classification \
  --eval-neural-scale zscore --rbf-width global \
  --results-dir results/thyroid/original_only
```

### Both baseline and feature construction

```bash
./runmodel_gefc.sh --dataset thyroid --folds 10 --runs 10 \
  --features 2 --fitness macro_f1 --baseline yes \
  --eval-neural-scale zscore --eval-task classification
```

## 7. Regression / data fitting

```bash
./runmodel_gefc.sh --dataset my_regression_dataset --folds 10 --runs 10 \
  --features 2 --fitness mse --create-model rbf --rbf-width global \
  --eval-neural-scale zscore --eval-task regression --baseline yes
```

Replace the dataset name with an existing regression dataset. The final metrics are MSE, RMSE, MAE and R². Lower error is better; higher R² is better. Do not select regression evaluation for classification datasets merely because the GE fitness is MSE.

## 8. Background execution with nohup

Save the following as `run_experiment.sh`:

```bash
#!/usr/bin/env bash
set -eu
DATASET="${1:?Usage: run_experiment.sh DATASET [FITNESS] [TASK]}"
METHOD="${2:-mse}"
TASK="${3:-classification}"
nohup env GEFC_NEURAL_DIAG=1 ./runmodel_gefc.sh \
  --dataset "$DATASET" --folds 10 --runs 10 \
  --generations 500 --chromosomes 500 --features 2 \
  --fitness "$METHOD" --rbf-width global --create-model rbf \
  --eval-neural-scale zscore --eval-task "$TASK" --baseline no \
  > "${DATASET}_${METHOD}_${TASK}_nohup.log" 2>&1 < /dev/null &
echo "Runner PID: $!"
```

```bash
chmod +x run_experiment.sh
./run_experiment.sh texture mse
./run_experiment.sh thyroid macro_f1
./run_experiment.sh my_regression_dataset mse regression
```

Use braces around shell variables adjacent to underscores. `GEFC_NEURAL_DIAG=1` enables optional neural diagnostics in compatible builds. Remove it for less verbose logs. The example deliberately disables repeated baseline evaluation; enable it if required. Avoid launching identical configurations into the same directory or overwriting an active outer log.

## 9. Debugging and live console output

For a single run, skip baseline and use a separate results directory:

```bash
./runmodel_gefc.sh --dataset appendicitis --folds 10 --runs 1 \
  --fitness macro_f1 --features 2 --baseline no \
  --results-dir results/debug_appendicitis_all_folds
```

This is one run **per fold**, not one total run. For exactly one run on a numbered fold use explicit files:

```bash
./runmodel_gefc.sh --train appendicitis_1.train --test appendicitis_1.test \
  --folds 1 --runs 1 --fitness macro_f1 --features 2 --baseline no \
  --eval-neural-scale zscore --results-dir results/debug_appendicitis
```

In another terminal:

```bash
tail -n 30 -F results/debug_appendicitis/fold01_run001_seed0001/gefc.log
```

The runner redirects individual executable output to `gefc.log` even when launched in the foreground. `tail -F` follows the file, including waiting for its creation. Ctrl+C in the tail terminal stops monitoring only. Ctrl+C in the foreground runner terminal may stop the experiment itself. There is no dedicated console-output flag in Fix 24.

For existing jobs:

```bash
pgrep -af 'runmodel_gefc|GeFC' | grep appendicitis
```

The `--eval_prefix` path identifies the active run. `--baseline_only=1` on the executable indicates baseline evaluation; a regular GE job may be in either evolution or final model evaluation. Inspect its log to distinguish phases.

## 10. Output directory structure

Default path:

```text
results/DATASET/FITNESS/WIDTH/MODEL[/neural_zscore][/regression][/baseline_only]/
├── config.txt
├── index.tsv
├── baseline/
│   └── fold01/
│       ├── gefc.log
│       ├── evaluation_runs.tsv
│       ├── evaluation_summary.tsv
│       └── evaluation_confusion.tsv
└── fold01_run001_seed0001/
    ├── gefc.log
    ├── evaluation_runs.tsv
    ├── evaluation_summary.tsv
    └── evaluation_confusion.tsv
```

Optional suffixes appear in the order shown. Baseline directories exist only when enabled; GE directories do not exist in baseline-only mode. Explicit `--results-dir` overrides the entire automatic path.

- `config.txt`: selected experiment configuration (not a complete record of every CLI option).
- `index.tsv`: one row per attempted GE run, appended after execution; baseline-only runs have a header-only index.
- `gefc.log`: executable stdout and stderr.
- `evaluation_runs.tsv`: individual final model evaluations.
- `evaluation_summary.tsv`: aggregated metrics within a job.
- `evaluation_confusion.tsv`: classification confusion information; regression may contain only a header.

GE job status is `ok`, `failed` (nonzero exit) or `missing_output` (required files absent or empty despite zero exit). Baseline failures are reported through the runner log and exit status, not individual index rows. The runner checks baseline exit status but does not perform the same three-file validation for baselines.

The runner refuses to overwrite an existing index or job directories. Use a new results directory when changing parameters, including features, generations, seeds or population size, which are not encoded in the default path. No automatic resume is implemented.

## 11. Monitoring (Fix 25)

```bash
./monitor_gefc_stats.py texture
./monitor_gefc_stats.py texture --latest
./monitor_gefc_stats.py texture --all
./monitor_gefc_stats.py results/texture/mse/global/rbf/neural_zscore texture
```

The dataset-only form shows a selection menu when multiple experiments exist in an interactive terminal; otherwise it selects the latest. `--latest` selects the most recently updated experiment, `--all` shows experiments separately. Discovery is recursive under `results/`; use explicit paths for experiments outside that tree.

To refresh automatically:

```bash
watch -n 30 ./monitor_gefc_stats.py texture --latest
```

The older `monitor_gefc.sh` is GE-index-oriented and may not recognize baseline-only jobs. Prefer the Python monitor for baseline statistics and original-vs-GE comparisons.

**Important:** a monitor heading such as `Original-feature baseline only (NO GE; 1 fold(s))` can also mean that only baseline results are available so far, even while GE is running. Check the command line, `config.txt` (`baseline_only=yes/no`) and current logs before interpreting that heading as the actual execution mode.

## 12. Evaluation and scientific protocol

For each GE job and each original-feature baseline fold, Neural and RBF are evaluated `--eval-runs` times (default 30), while KNN is evaluated once. With ten folds and ten GE runs per fold, this yields 3,000 Neural and 3,000 RBF final evaluations and 100 KNN evaluations for GE, plus 300 Neural, 300 RBF and 10 KNN evaluations if baselines are enabled. These are intended counts; failures may reduce valid results.

The monitor averages internal repetitions within a job, GE jobs within each fold, and then reports mean and sample SD across fold averages. A result marked `n=1` is provisional and has no estimable sample SD. Do not treat internal repetitions or overlapping CV folds as independent datasets.

Classification metrics include accuracy, macro precision, macro recall and macro F1. Classification error is 100 minus accuracy when expressed in percent. Regression metrics are MSE, RMSE, MAE and R². Fitness options such as MCC and G-mean do not imply that these metrics are exported by the final monitor.

`zscore` applies only to final Neural evaluation, using training-fitted scaling for the test data. It does not normalize the original dataset files, GE fitness inputs, RBF or KNN. Use the same Neural scaling for original and constructed features. Keep the same train/test splits, GE settings and evaluation settings when comparing fitness objectives. Use macro metrics and class-wise confusion information for imbalanced datasets, rather than accuracy alone.

## 13. Troubleshooting

| Symptom | Action |
|---|---|
| `Fatal error Parameter eval_task not found` | Check `grep -n eval_task main.cpp`, update matching C++ sources and rebuild; verify executable path. |
| `missing_output` | Inspect the job's `gefc.log`; a zero exit status alone is not proof of success. |
| `Refusing to overwrite an existing experiment` | Use a fresh `--results-dir`; preserve old data. |
| Missing train/test fold | Check `--data-dir`, file naming and all required pairs. |
| Only baseline fold 1 is visible | GE may be executing the first fold's runs before fold 2 begins. |
| No completed jobs in shell monitor | First GE job may still be running, or experiment may be baseline-only. |
| No generation messages in console | Follow the individual `gefc.log` with `tail -F`. |
| Unexpected log filename | Use `"${DATASET}_${METHOD}_nohup.log"`, not `$DATASET_$METHOD_nohup.log`. |

Check active processes and configuration before restarting or stopping a job. Keep failed experiment directories for diagnosis.

## 14. Version scope

This guide is based on the archived Fix 24 runner, Fix 23 C++ evaluation entry point and Fix 25 monitor documentation. It does not assume additional features from an unverified Git revision. Commands are examples, not evidence that a full experiment has been executed on the current machine.
