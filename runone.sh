DATASET=$1

nohup ./runmodel_gefc.sh \
  --dataset "$DATASET" \
  --folds 10 \
  --runs 1 \
  --class-encoding onehot \
  --eval-weights 10 \
  --eval-runs 30 \
  --rbf-width global \
  --eval-neural-scale zscore \
  --eval-task classification \
  --eval-rbf-bfgs yes \
  --rbf-bfgs-maxiters 200 \
  --rbf-bfgs-tol 1e-6 \
  --rbf-bfgs-lambda 0 \
  --baseline-only yes \
  --results-dir "results/onehot_baseline/${DATASET}" \
  > "${DATASET}_onehot_baseline_nohup.log" 2>&1 < /dev/null &
