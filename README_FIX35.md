# Fix 35: RBF construction feature scaling
Apply over Fix 33 (compatible with Fix 34 batch scripts). Rebuild with qmake and make clean && make -j.
`--fc-rbf-scale zscore` enables training-only fitted population-standard-deviation scaling for the RBF used by GE; default `none`. Native option `--fc_rbf_scale=zscore`. Each candidate/stage refits its own statistics. Constant columns use scale 1. Mapped xpoint remains unscaled; RBF predictions transform a copy once. K-means and RBF training use scaled coordinates. Existing mapped-value validity cutoff remains unchanged. Fisher-only fitness does not train RBF. Final evaluation models and original baselines are unchanged; `--eval-neural-scale` remains independent. Results default path and config record the new setting. Use distinct explicit results directories for comparisons.
Standalone test (no Qt):
```
g++ -std=c++17 -O1 -I. tests/test_fc_rbf_scale.cpp MLMODELS/{rbf_model,model,problem,mapper,Rbf,kmeans,rbfsolver,matrix_functions}.cc GE/{fparser,fpoptimizer}.cc -o /tmp/test_fc_rbf_scale
/tmp/test_fc_rbf_scale
```
Test passed on synthetic one-hot training data, constant feature, affine remapping and refit. This is not a generalization test. Bash syntax passed. Full Qt build and real GE experiment not tested.
