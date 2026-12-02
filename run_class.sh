#!/bin/bash

DATASET="${1:?Usage: $0 dataset [features]}"
FEATURES="${2:-5}"

nohup ./runmodel_gefc.sh \
  --dataset "$DATASET" \
  --folds 10 \
  --runs 1 \
  --generations 500 \
  --chromosomes 500 \
  --features "$FEATURES" \
  --weights 10 \
  --eval-weights 10 \
  --eval-runs 30 \
  --fitness mse \
  --fc-method standard \
  --class-encoding onehot \
  --fc-rbf-scale zscore \
  --rbf-width global \
  --create-model rbf \
  --eval-neural-scale zscore \
  --eval-task classification \
  --eval-rbf-bfgs yes \
  --rbf-bfgs-maxiters 200 \
  --rbf-bfgs-tol 1e-6 \
  --rbf-bfgs-lambda 0 \
  --baseline no \
  --results-dir "results/CLASS_ZSCORE/${DATASET}/f${FEATURES}" \
  > "${DATASET}_class_zscore_f${FEATURES}.log" 2>&1 < /dev/null &

echo "Started $DATASET | Features: $FEATURES | PID: $!"
