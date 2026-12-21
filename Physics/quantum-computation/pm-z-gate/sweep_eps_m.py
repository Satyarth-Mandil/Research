import os
import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

# --- Config ---
WM = 1.0
PHI_M = 0.0
PHASES = [0.0, np.pi, np.pi, 0.0]
N_STEPS_BLOCK = 100
RATIOS = np.linspace(0.0, 2.0, 201)
DENOMS = [32.0, 16.0, 8.0]  # eps_m = WM / denom

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def evolve_block(omega, wm, eps_m, phi, phi_m, t_start, t_block, n_steps=N_STEPS_BLOCK):
    dt = t_block / n_steps
    u = I2.copy()
    sx_prime = SX * np.cos(phi) + SY * np.sin(phi)
    for k in range(n_steps):
        t_mid = t_start + (k + 0.5) * dt
        h_t = 0.5 * omega * sx_prime + eps_m * np.cos(wm * t_mid + phi_m) * SZ
        u = expm(-1j * h_t * dt) @ u
    return u


def cz_weight(u):
    return np.abs(0.5 * np.trace(u @ SZ)) ** 2


def main():
    os.makedirs("figures", exist_ok=True)
    plt.figure(figsize=(7.2, 4.2))

    for denom in DENOMS:
        eps_m = WM / denom
        t_total = np.pi / eps_m
        block_dur = t_total / len(PHASES)

        wz = []
        for r in RATIOS:
            omega = r * WM
            t_cursor = 0.0
            u_total = I2.copy()
            for phi in PHASES:
                u_block = evolve_block(
                    omega, WM, eps_m, phi, PHI_M, t_cursor, block_dur, N_STEPS_BLOCK
                )
                u_total = u_block @ u_total
                t_cursor += block_dur
            wz.append(cz_weight(u_total))

        plt.plot(RATIOS, wz, label=f"eps_m = wm/{int(denom)}")

    plt.xlabel("Omega / wm")
    plt.ylabel("|c_z|^2")
    plt.title("PM Z-Gate Selectivity Across Modulation Strengths")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/eps_m_sweep.png", dpi=200)
    plt.close()
    print("Saved figures/eps_m_sweep.png")


if __name__ == "__main__":
    main()
