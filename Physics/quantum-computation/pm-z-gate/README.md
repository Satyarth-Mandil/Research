# Phase-Modulated (PM) Z-Gate Selectivity Reproduction

My numerical recreation of Figure 3(a) from Wang et al., Phys. Rev. Applied 23, 024072 (2025), with a comparison across modulation strengths. I built it as an early-undergraduate self-study project in driven two-level quantum control.

## Model and Method

- **Hamiltonian:** `H(t) = (Ω/2) σ′x + εm cos(ωm t + φm) σz`, with a symmetric `[0, π, π, 0]` phase sequence over four equal blocks.
- **Evolution:** Midpoint time-slicing with matrix exponentiation (`scipy.linalg.expm`).
- **Gate components:** `|ck|²`, where `ck = (1/2) Tr(U σk)`.
- **Gate time:** `T = π/εm`.
- **Checks:** Unitarity and Pauli weight sum at resonance (`Ω = ωm`).

## Results

### Recreation of Figure 3(a), εm = ωm/32

![Recreation of Figure 3(a)](figures/fig3a_selectivity.png)

Compare with the Z-gate plot in the [published paper](https://doi.org/10.1103/PhysRevApplied.23.024072) or its free [arXiv preprint](https://arxiv.org/abs/2310.19741).

At resonance, `|cz|²` is close to 1, so the target qubit receives the Z gate.

### Modulation-strength sweep

![Selectivity for three modulation strengths](figures/eps_m_sweep.png)

All three curves peak near 1 at resonance. As `εm` increases, the peak becomes broader.

> **Note:** Because `T = π/εm`, a larger `εm` means a shorter gate, so peak broadening is expected even within the rotating-wave approximation (RWA). The left-right asymmetry, which grows with `εm`, indicates effects beyond the RWA.

## Files

- `sim_fig3a.py`: recreation of Figure 3(a)
- `sweep_eps_m.py`: modulation-strength sweep
- `figures/`: output plots

## How to Run

```bash
pip install numpy scipy matplotlib
python sim_fig3a.py
python sweep_eps_m.py
```

## Planned Next Steps

- Plot the sweep against `(Ω − ωm)/εm` to separate ordinary broadening from RWA effects.

## Notes and Acknowledgments

I developed this as a self-study exercise before formal coursework in quantum optics. I used AI tools as a conceptual tutor and for Python scaffolding and code cleanup. I independently verified and modified the Hamiltonian, time ordering and unitarity checks.
