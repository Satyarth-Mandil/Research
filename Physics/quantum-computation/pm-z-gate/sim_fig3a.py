import os
import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

# --- Config ---
WM = 1.0
EPS_M = WM / 32.0
PHI_M = 0.0
T_TOTAL = np.pi / EPS_M
PHASES = [0.0, np.pi, np.pi, 0.0]
N_STEPS_BLOCK = 100
RATIOS = np.linspace(0.0, 2.0, 810)

I = np.eye(2, dtype=complex)
sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def evolve_block(Omega, wm, eps_m, phi, phi_m, t_start, T_block, n_steps=N_STEPS_BLOCK):
    dt = T_block / n_steps
    U = I.copy()
    sx_prime = sx * np.cos(phi) + sy * np.sin(phi)
    for k in range(n_steps):
        t_mid = t_start + (k + 0.5) * dt
        H_t = 0.5 * Omega * sx_prime + eps_m * np.cos(wm * t_mid + phi_m) * sz
        U = expm(-1j * H_t * dt) @ U
    return U


def run_sequence(Omega, n_steps=N_STEPS_BLOCK):
    t_cursor = 0.0
    U_total = I.copy()
    block_dur = T_TOTAL / len(PHASES)
    for phi in PHASES:
        U_block = evolve_block(Omega, WM, EPS_M, phi, PHI_M, t_cursor, block_dur, n_steps=n_steps)
        U_total = U_block @ U_total
        t_cursor += block_dur
    return U_total


def pauli_weights(U):
    c0 = 0.5 * np.trace(U)
    cx = 0.5 * np.trace(U @ sx)
    cy = 0.5 * np.trace(U @ sy)
    cz = 0.5 * np.trace(U @ sz)
    return {
        "c0": np.abs(c0) ** 2,
        "cx": np.abs(cx) ** 2,
        "cy": np.abs(cy) ** 2,
        "cz": np.abs(cz) ** 2,
    }


def main():
    os.makedirs("figures", exist_ok=True)

    # Single-point unitarity and Pauli-weight check at resonance (Omega = WM)
    U_res = run_sequence(WM, n_steps=N_STEPS_BLOCK)
    unitarity_err = np.max(np.abs(U_res.conj().T @ U_res - I))
    weights = pauli_weights(U_res)
    print("U_total unitarity err:", f"{unitarity_err:.2e}")
    print("Weights at Omega/wm = 1.0:", {k: round(v, 4) for k, v in weights.items()})
    print("Sum of weights:", round(sum(weights.values()), 6))

    # Selectivity curve sweep
    wx, wy, wz = [], [], []
    for r in RATIOS:
        U_r = run_sequence(r * WM, n_steps=N_STEPS_BLOCK)
        w = pauli_weights(U_r)
        wx.append(w["cx"])
        wy.append(w["cy"])
        wz.append(w["cz"])

    plt.figure(figsize=(7, 4))
    plt.plot(RATIOS, wz, label=r"$|c_z|^2$")
    plt.plot(RATIOS, wx, label=r"$|c_x|^2$")
    plt.plot(RATIOS, wy, label=r"$|c_y|^2$")
    plt.xlabel(r"$\Omega / \omega_m$")
    plt.ylabel("Gate component")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/fig3a_selectivity.png", dpi=200)
    plt.close()
    print("Saved figures/fig3a_selectivity.png")


if __name__ == "__main__":
    main()
