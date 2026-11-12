# GeFC Fix 21 — MSE fitness

Adds `--fitness mse` to feature evolution. For Neural and RBF, fitness is the mean squared difference between continuous training predictions and numeric training targets (before class rounding). For KNN, fitness is leave-one-out mean squared error using its predicted class labels (consistent with the existing KNN leave-one-out classification fitness). Lower MSE is better; the existing GE maximization uses negative loss.

## Install
Copy `main.cpp`, `GE/nnprogram.cc`, `MLMODELS/model.cc`, `MLMODELS/model.h`, `MLMODELS/knn.cc`, and `runmodel_gefc.sh` into the matching locations of your Fix 20 GeFC source tree, then rebuild with your usual Qt/qmake/make workflow. Do not replace the Fix 20 Neural scaling files.

## Run
```bash
nohup env GEFC_NEURAL_DIAG=1 ./runmodel_gefc.sh \
  --dataset wine --folds 10 --runs 10 \
  --generations 500 --chromosomes 500 --features 2 \
  --fitness mse --rbf-width global --create-model rbf \
  --eval-neural-scale zscore \
  > wine_mse_nohup.log 2>&1 < /dev/null &
```

Results: `results/wine/mse/global/rbf/neural_zscore/`. This is a *feature-evolution fitness* change, not a change to final reported classification metrics. MSE operates on raw numeric labels (e.g. 0, 0.5, 1) and is sensitive to their numeric encoding. Training-only MSE is not a validation/test MSE. No input-data normalization is introduced.
