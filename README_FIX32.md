# Fix 32: staged feature construction
Apply files relative to the GeFC directory, on top of Fix 31. Rebuild with qmake and make.

- `--fc-method standard` (default): existing joint evolution.
- `--fc-method sequential`: evolve one new expression per stage, retaining the previous expressions as fixed codons. Evaluate the full prefix plus candidate using the selected fitness.
- `--fc-method error_guided`: classification only, `--fitness error`, RBF or neural construction model. First stage uses ordinary classification error; later stages use weighted training classification error. Weights are reset after each stage to 1 + alpha for misclassified training examples, 1 otherwise. Training itself remains unweighted; only GE selection is weighted. No test data used for weighting. `--fc-error-alpha 1.0` by default.
- `--fc-refinement yes`: optional final joint stage, seeded with the concatenated stage winners, using the unweighted selected fitness. Default no.
- Total generation budget is split across stages (including refinement), not multiplied by feature count. Each stage has a fresh population. Generation logs count globally; stage fitness values need not be comparable across stages.
- No changes to final classifiers or original feature preprocessing. The scalar-label MLP/RBF formulation remains unchanged; multiclass one-hot outputs are a separate future change.
- Mapper resize now releases old parsers before reallocating.

Audit: RBF and MLP use scalar targets in the default build; classification maps scalar outputs to nearest training class. RBF default 10 hidden units may be limiting for 10 classes; no claim that this explains all observed errors. Fisher internally handles scale, but final KNN/RBF still use raw constructed features. MLP final zscore is optional. Compare standard vs sequential with identical fitness, folds, seeds and generation budget. Error-guided vs sequential must both use error fitness. Run preliminary tests before full experiments.

Validation: Bash syntax and C++ syntax of modified non-Qt translation units checked. Qt main and end-to-end execution not tested in this environment.
