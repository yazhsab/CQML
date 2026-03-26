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
├── cqml_prx.tex          # Main manuscript (LaTeX source)
├── cqml_prx.pdf          # Compiled manuscript
├── cover_letter.tex      # Cover letter (LaTeX source)
├── cover_letter.pdf      # Compiled cover letter
└── README.md             # This file
```

## Citation

If you find this work useful, please cite:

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
