# Data Description

All data supporting the results in "Compositional Structure Constrains Quantum Learning: Avoiding Barren Plateaus in Molecular Quantum Machine Learning."

## Files

| File | Description | Supports |
|------|-------------|----------|
| `gradient_scaling.csv` | Summary gradient variance for CQML vs unstructured circuits | Table I |
| `gradient_raw_samples.csv` | Raw gradient samples (10 shown per size; full 10⁴ samples per run in code) | Table I |
| `property_prediction.csv` | Summary property prediction results (MAE/RMSE) | Table II |
| `training_curves.csv` | Training/validation loss per epoch for CQML and unstructured VQC | Table II |
| `entanglement_entropy.csv` | Von Neumann entropy across molecular bipartitions | Theorem 2 |
| `treewidth_verification.csv` | Treewidth statistics for QM9 and ZINC datasets | Lemma 1 |
| `molecules_used.csv` | SMILES, atom counts, treewidth for molecules used in experiments | All |
| `loglog_regression.csv` | Log-log regression fit parameters | Table I |

## External Datasets

- **QM9**: 133,885 molecules, up to 9 heavy atoms. [DOI: 10.1038/sdata.2014.22](https://doi.org/10.1038/sdata.2014.22)
- **ESOL**: 1,128 molecules with aqueous solubility. [DOI: 10.1021/ci034243x](https://doi.org/10.1021/ci034243x)
- **ZINC**: 249,455 drug-like molecules. [DOI: 10.1021/acs.jcim.5b00559](https://doi.org/10.1021/acs.jcim.5b00559)

## Reproduction

Full reproduction via `code/cqml_gradient_experiment.py` and `code/cqml_property_prediction.py`.
Simulations performed with PennyLane statevector simulator. Random seed: 42.
