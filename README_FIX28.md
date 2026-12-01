# Fix 28: optional RBF-BFGS final evaluator

Copy the supplied files over the current GeFC source tree, then run `qmake` and `make -j$(nproc)` (use qmake6 if appropriate). Rebuild all objects because Model now has a virtual destructor. Existing results are untouched.

Enable with `--eval-rbf-bfgs yes`. Default is no. Options: `--rbf-bfgs-maxiters 200`, `--rbf-bfgs-tol 1e-6`, `--rbf-bfgs-lambda 0`. Both baseline and constructed-feature evaluation use the fourth model, with the same evaluation seeds and hidden-unit count as RBF. GE fitness is unchanged. The monitor discovers the new `rbf_bfgs` classifier automatically. Default results directory gains an `rbf_bfgs` suffix when enabled.

Example: `./runmodel_gefc.sh --dataset wine --folds 10 --runs 1 --features 2 --fitness mse --eval-neural-scale zscore --eval-rbf-bfgs yes --baseline yes`

Full inverse-Hessian BFGS with Armijo backtracking, analytic derivatives, curvature safeguard, training MSE (sum over outputs divided by patterns) plus lambda times squared output weights. Initial centers, variances and weights are obtained from the existing RBF. The global mode optimizes one shared log variance; local mode one per node. No extra bias or normalization. Width floors match the existing predictor. Dense BFGS is capped at 3000 parameters; above this limit the BFGS repetition fails rather than silently switching algorithms. Early line-search termination retains the last accepted iterate; convergence is not guaranteed. Log includes initial/final objective and iteration count. Check valid_runs in evaluation_summary.tsv before comparing models; a job can be marked OK by the existing runner even when individual model repetitions fail.

Tests: standalone C++17 finite-difference gradient and objective reduction tests for global/local widths; syntax check of rbf_model.cc; Bash syntax and Python bytecode checks. Full Qt build and dataset experiments not performed (Qt unavailable in test environment).
