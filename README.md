# Ball's Problem 18: Dynamic Kirchhoff--Love Shells — Verification & Numerical Suite

Companion reproducibility repository for:

> **Uniform-in-Thickness Large-Bending Elastodynamics under Constant Rank, and Its Sharp Failure at Branch Points of $\mathcal{I}(S)$**  
> Guilherme H. da Silva and Arcanjo Lenzi  
> Department of Mechanical Engineering, Federal University of Santa Catarina, Florianópolis, Brazil

## Contents
- `src/test_3d_cylinder_legendre_r3.py` — Full 3D spectral-Legendre ($P_0$--$P_3$) elastodynamics solver and thickness-sweep suite (Section 7 of the manuscript), producing `results/cyl_3d_results_r3.json`.
- `src/make_r3_figs.py` — Generates the publication PDF figures (`figs/fig_r3_cutoff.pdf`, `figs/fig_r3_rankjump.pdf`) from `results/cyl_3d_results_r3.json`.
- `verification/verify_manuscript_sympy.py` — 85 symbolic SymPy checks verifying the manuscript's algebraic identities, Christoffel symbols, Cosserat parity reductions, Donnell–Airy operators, and rank-jump/cone/corner scaling laws.
- `verification/verify_cosserat.py` — Symbolic Cosserat expansion check.
- `tests/test_smoke.py` — Quick smoke tests validating result integrity, figure generation, and symbolic verification.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

To regenerate figures from the stored numerical sweep:
```bash
python src/make_r3_figs.py
```

To re-run the full 3D Legendre $P_0$--$P_3$ numerical suite:
```bash
python src/test_3d_cylinder_legendre_r3.py
```

To run all 85 SymPy manuscript checks:
```bash
python verification/verify_manuscript_sympy.py
```
