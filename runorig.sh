DATASET=$1
nohup env GEFC_NEURAL_DIAG=1 ./runmodel_gefc.sh \
  --dataset $DATASET \
  --folds 10 \
  --eval-task classification \
  --eval-neural-scale zscore \
  --baseline-only yes \
  --results-dir results/$DATASET/original_only_fix24 \
  > $DATASET_original_only.log 2>&1 < /dev/null &
