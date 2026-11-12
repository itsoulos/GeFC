DATASET=$1
METHOD=mse
nohup env GEFC_NEURAL_DIAG=1 ./runmodel_gefc.sh   --dataset $DATASET   --folds 10   --runs 10   --generations 500   --chromosomes 500   --features 2   --fitness $METHOD   --rbf-width global   --create-model rbf   --eval-neural-scale zscore --eval-task regression    > $DATASET_$METHOD_nohup.log 2>&1 < /dev/null & 
