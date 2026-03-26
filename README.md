# CQML: Compositional Quantum Machine Learning

**Compositional Structure Constrains Quantum Learning: Avoiding Barren Plateaus in Molecular Quantum Machine Learning**

Prabakaran Kannan, Venkatesan M. Sundaram, Prabhavathy Panneer

Submitted to [PRX Intelligence](https://journals.aps.org/prxintelligence/) (March 2026)

## Abstract

We show that bounded compositional structure—ubiquitous in molecular systems—fundamentally constrains quantum learning dynamics, preventing barren plateaus in variational quantum circuits. We introduce a compositional quantum machine learning (CQML) framework where molecules, expressed via formal grammars and bounded valence constraints, map to structured quantum circuits with provable trainability guarantees.

## Key Results

1. **Polynomial gradient scaling** (Theorem 1): Gradient variance scales as Ω(n⁻²) for bounded-valence molecules, avoiding exponential barren plateaus.
2. **Valence-induced area law** (Theorem 2): Entanglement entropy bounded by O(1) across molecular bipartitions.
3. **Generalization guarantee** (Theorem 3): Effective model dimension scales linearly as O(np).
4. **Simulability phase boundary** (Theorem 4): Quantitative criterion separating classical simulability from quantum advantage.

## Repository Structure

```
├── cqml_prx.tex                          # Main manuscript (LaTeX source)
├── cqml_prx.pdf                          # Compiled manuscript
├── cover_letter.tex                      # Cover letter (LaTeX source)
├── cover_letter.pdf                      # Compiled cover letter
├── data/
│   ├── gradient_scaling.csv              # Table I: Gradient variance data
│   └── property_prediction.csv           # Table II: Property prediction results
├── code/
│   ├── cqml_gradient_experiment.py       # Reproduces Table I
│   ├── cqml_property_prediction.py       # Reproduces Table II
│   └── requirements.txt                  # Python dependencies
└── README.md
```

## Reproducing Results

### Setup
```bash
pip install -r code/requirements.txt
```

### Table I: Gradient Scaling
```bash
python code/cqml_gradient_experiment.py
```
Compares CQML (polynomial Θ(n⁻²) decay) vs unstructured VQC (exponential decay) gradient variance across molecule sizes n = 4 to 18 atoms.

### Table II: Property Prediction
```bash
python code/cqml_property_prediction.py
```
Evaluates CQML on QM9 HOMO energy prediction and ESOL solubility prediction.

## Datasets

- **QM9**: Ramakrishnan et al., Sci. Data 1, 140022 (2014). [DOI](https://doi.org/10.1038/sdata.2014.22)
- **ESOL**: Delaney, J. Chem. Inf. Comput. Sci. 44, 1000 (2004). [DOI](https://doi.org/10.1021/ci034243x)

## Citation

```bibtex
@article{kannan2026cqml,
  title={Compositional Structure Constrains Quantum Learning: Avoiding Barren Plateaus in Molecular Quantum Machine Learning},
  author={Kannan, Prabakaran and Sundaram, Venkatesan M. and Panneer, Prabhavathy},
  journal={PRX Intelligence (submitted)},
  year={2026}
}
```

## License

This work is shared for academic purposes. Please contact the authors for reuse permissions.
