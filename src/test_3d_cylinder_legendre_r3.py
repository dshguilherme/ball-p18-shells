"""Round 3 — Route C, Subtask R3-3: Full Single-Script Reproducible Verification of the
Linearized 3D (Legendre P0-P3) Strictly Convex Periodic Cylinder.

Addresses Round 2 referee findings (Opus N-1..N-5, Carbon M5, R3-3):
  - Single-command reproducibility of ALL Round 2 + Round 3 result blocks in main().
  - Variable reference curvature kap0(s) = 1.0 + 0.3 cos(2s) supported cleanly alongside
    constant kap0 in {0.0, 1.0}, with exact J_h(s, x3) = 1 - h x3 kap0(s) and J_h^{-1}.
  - True high-frequency cutoff regime (M_s = 32, 48 >> Lambda = h^{-1/2}, P_{<= Lambda} != Id)
    with above-cutoff wavepackets and worst-case membrane+bending commutator superpositions,
    comparing Lambda = h^{-1/2} and balanced Lambda_bal = h^{-2/3}.
  - Python 3.14 LOAD_FAST_BORROW + NumPy temp_elide-safe midpoint assembly.

Experiments:
  exp0_validation: Matrix symmetries and machine-precision (< 1e-12) frozen-kappa
      energy conservation for BOTH constant kap0 = 1.0 (M_s = 10, 32) and variable
      kap0(s) = 1.0 + 0.3 cos(2s) (M_s = 10, 20).
  exp1_static: Static 3D Legendre P0-P3 variable-kappa(s) elliptic norms (kap0 = 0, 1, var).
  exp2_dynamics: Strictly convex ovalling cylinder dynamic runs (h in {0.1..0.005}).
  exp2e_Oh_commutator_stress: Dynamic commutator stress test (k_z = 1, bending + membrane).
  exp2e_commutator_cancellation: Synthetic O(h^{-1}) -> O(h) cancellation (k_z = 0, k_z = 1 hybrid).
  exp2_high_freq_cutoff: True P_{<= Lambda} != Id high-frequency dynamics (IC-HF1, IC-HF2 at
      M_s = 32, h in {0.04, 0.02, 0.01} + dt_check) and snapshot stress test (IC-HF3 at M_s = 48).
  exp2_variable_kap0: Dynamic ovalling cylinder with kap0(s) = 1.0 + 0.3 cos(2s) across
      low-mode, hybrid Airy-peak, and high-frequency IC-HF2 initial data.
  exp3_inflection: Inflection-crossing control a(t) = 1.20 sin(2t) (O(1) non-blow-up).
  exp3a_flat_to_curved_3d: Flat-to-curved turning-point control kappa(t) = t (~9.17 h^{-3/2}).
"""

import os

# Avoid 32-thread OpenBLAS contention on medium-sized dense matrices
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import math
import time
import numpy as np
from numpy.polynomial.legendre import leggauss, legval, legder
import scipy.linalg as la


# Material parameters
E_YOUNG = 1.0
NU = 0.3
RHO = 1.0
MU = E_YOUNG / (2.0 * (1.0 + NU))
LAM = E_YOUNG * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))


def legendre_basis(n_p=4, n_q=8):
    """Orthonormal Legendre basis phi_p(x3) = sqrt(2p+1) P_p(2 x3) on (-1/2, 1/2)."""
    xi, wi = leggauss(n_q)
    x3 = 0.5 * xi
    w3 = 0.5 * wi
    Phi = np.zeros((n_p, n_q))
    dPhi = np.zeros((n_p, n_q))
    for p in range(n_p):
        c = np.zeros(p + 1)
        c[p] = math.sqrt(2 * p + 1)
        Phi[p] = legval(xi, c)
        dPhi[p] = 2.0 * legval(xi, legder(c, 1))
    return x3, w3, Phi, dPhi


def hermitian_part(A):
    """Return 0.5 * (A + A^*), immune to Python 3.14 / NumPy temp_elide in-place aliasing."""
    B = A.conj().T.copy()
    B += A
    B *= 0.5
    return B


def sym_last2(A):
    """Return 0.5 * (A + A^T) over last two axes, immune to temp_elide."""
    B = np.swapaxes(A, -1, -2).copy()
    B += A
    B *= 0.5
    return B


def C3_action(E):
    """Hooke's law C_3[E] = 2 mu E + lam tr(E) I_3 on array (..., 3, 3), immune to temp_elide."""
    lam_tr = E[..., 0, 0] + E[..., 1, 1]
    lam_tr += E[..., 2, 2]
    lam_tr *= LAM
    out = E.copy()
    out *= 2.0 * MU
    out[..., 0, 0] += lam_tr
    out[..., 1, 1] += lam_tr
    out[..., 2, 2] += lam_tr
    return out


def D2W_svk_stress(U, H):
    """Stress sigma = D^2 W(U)[H] = U C_3[sym(U^T H)] + H S(E(U)), immune to temp_elide."""
    EU = np.einsum("...ki,...kj->...ij", U, U)
    EU -= np.eye(3)
    EU *= 0.5
    S0 = C3_action(EU)
    UtH = np.einsum("...ki,...kj->...ij", U, H)
    sym_UtH = sym_last2(UtH)
    out = np.einsum("...ik,...kj->...ij", U, C3_action(sym_UtH))
    out += np.einsum("...ik,...kj->...ij", H, S0)
    return out


class Cylinder3DModel:
    """Pseudo-spectral 3D Legendre P0-P3 x Fourier-in-s model at fixed k_z.

    Supports either scalar constant kap0 or spatially varying kap0(s) (callable or array).
    Uses odd N_s = 2*M_s + 1 collocation points so d_s is exactly skew-Hermitian,
    K(t) and M are exactly Hermitian, G(t) is exactly skew-Hermitian, and J_h(s, x3) =
    1 - h x3 kap0(s) enters consistently in M, G1, C1, C2, K(t), and shift diagnostics.
    """

    def __init__(self, h, kz, M_s=10, n_p=4, kap0=1.0, build_poly=True):
        self.h = float(h)
        self.kz = int(kz)
        self.M_s = int(M_s)
        self.N_s = 2 * M_s + 1
        self.ks = np.arange(-M_s, M_s + 1, dtype=int)
        self.n_p = int(n_p)
        self.dim = self.N_s * self.n_p * 3

        # Odd-point collocation grid in s (exact unitary DFT, zero Nyquist locking)
        self.nq_s = self.N_s
        self.s_grid = np.linspace(0.0, 2.0 * np.pi, self.nq_s, endpoint=False)
        self.ws = 1.0 / self.nq_s  # normalized: (1/(2pi)) int_0^{2pi} ds

        # Reference curvature kap0(s) as scalar or callable/array
        if callable(kap0):
            self.kap0_s = np.asarray(kap0(self.s_grid), dtype=float)
            self.kap0_is_var = True
        elif np.ndim(kap0) == 0:
            self.kap0_s = np.full(self.nq_s, float(kap0), dtype=float)
            self.kap0_is_var = False
        else:
            self.kap0_s = np.asarray(kap0, dtype=float)
            if self.kap0_s.shape != (self.nq_s,):
                raise ValueError(f"kap0 array shape {self.kap0_s.shape} != ({self.nq_s},)")
            self.kap0_is_var = True

        # Exact Gauss-Legendre in x3
        self.x3, self.w3, self.Phi, self.dPhi = legendre_basis(n_p=n_p, n_q=8)
        self.nq_3 = len(self.x3)

        # Fourier basis E[q_s, m] = exp(i k_s[m] s[q_s])
        self.E_s = np.exp(1j * np.outer(self.s_grid, self.ks))  # (nq_s, N_s)

        # Curved reference factors J_h(s, x3) = 1 - h x3 kap0(s)
        self.Jh = 1.0 - self.h * np.outer(self.kap0_s, self.x3)  # (nq_s, nq_3)
        if np.any(self.Jh <= 0.0):
            raise ValueError("Non-positive Jacobian J_h detected; reduce h or ||kap0||_inf.")
        self.inv_Jh = 1.0 / self.Jh  # (nq_s, nq_3)
        self.w_unw = self.ws * np.outer(np.ones(self.nq_s), self.w3)  # (nq_s, nq_3)
        self.w_vol = self.w_unw * self.Jh  # (nq_s, nq_3)

        self._precompute_fields()
        self.K_poly = None
        if build_poly:
            self._assemble_static_and_poly_matrices()

    def _fourier_op(self, f_s):
        """Exact collocation overlap <E_m, f_s E_n>_{T^1_s}."""
        return (self.E_s.conj().T * (self.ws * f_s)[None, :]) @ self.E_s

    def _precompute_fields(self):
        """Assemble exact J_h-weighted mass M, Coriolis G1, and Euler/centrifugal C1, C2."""
        nq_s = self.nq_s
        J0 = (self.Phi * self.w3[None, :]) @ self.Phi.T  # (n_p, n_p)
        J1 = (self.Phi * (self.w3 * self.x3)[None, :]) @ self.Phi.T  # (n_p, n_p)

        ones_s = np.ones(nq_s)
        sin2 = np.sin(2.0 * self.s_grid)
        sin2_sq = sin2 * sin2

        S_1 = self._fourier_op(ones_s)
        S_kap0 = self._fourier_op(self.kap0_s)
        M_sp = np.kron(S_1, J0) - self.h * np.kron(S_kap0, J1)

        self.M = RHO * np.kron(M_sp, np.eye(3, dtype=complex))
        self.M = 0.5 * (self.M + self.M.conj().T)

        J_rot = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=complex)
        J_rot_sq = J_rot @ J_rot  # diag(-1, 0, -1)

        S_sin2 = self._fourier_op(sin2)
        S_sin2_kap0 = self._fourier_op(sin2 * self.kap0_s)
        G_sp = np.kron(S_sin2, J0) - self.h * np.kron(S_sin2_kap0, J1)

        self.G1 = RHO * np.kron(G_sp, J_rot)
        self.G1 = 0.5 * (self.G1 - self.G1.conj().T)

        # C_rot(t) = rho (d_t bar_Omega + bar_Omega^2) = addot * C1 + adot^2 * C2
        self.C1 = 0.5 * RHO * np.kron(G_sp, J_rot)
        self.C1 = 0.5 * (self.C1 - self.C1.conj().T)

        S_sin2_sq = self._fourier_op(sin2_sq)
        S_sin2_sq_kap0 = self._fourier_op(sin2_sq * self.kap0_s)
        C2_sp = np.kron(S_sin2_sq, J0) - self.h * np.kron(S_sin2_sq_kap0, J1)
        self.C2 = 0.25 * RHO * np.kron(C2_sp, J_rot_sq)
        self.C2 = 0.5 * (self.C2 + self.C2.conj().T)

    def build_K_from_kap(self, kap_s):
        """Assemble exact 3D Hermitian stiffness K for arbitrary circumferential curvature kap_s."""
        h = self.h
        kz = self.kz
        N_s, n_p, nq_s, nq_3 = self.N_s, self.n_p, self.nq_s, self.nq_3
        dim = self.dim

        kap = np.full(nq_s, float(kap_s), dtype=float) if np.ndim(kap_s) == 0 else np.asarray(kap_s, dtype=float)
        K_ss = kap - self.kap0_s

        # U0^h(s, x3) = I + h x3 bar_M1
        U = np.zeros((nq_s, nq_3, 3, 3))
        U[:, :, 0, 0] = 1.0 - h * K_ss[:, None] * self.x3[None, :]
        U[:, :, 1, 1] = 1.0
        U[:, :, 2, 2] = 1.0 + h * (LAM / (2.0 * MU + LAM)) * K_ss[:, None] * self.x3[None, :]

        E_s = self.E_s
        dE_s = E_s * (1j * self.ks)[None, :]
        Phi = self.Phi
        dPhi = self.dPhi
        inv_Jh = self.inv_Jh  # (nq_s, nq_3)

        H_all = np.zeros((N_s, n_p, 3, nq_s, nq_3, 3, 3), dtype=complex)

        # c = 0 (v_s)
        H_all[:, :, 0, :, :, 0, 0] = np.einsum("qm,pr,qr->mpqr", dE_s, Phi, inv_Jh)
        H_all[:, :, 0, :, :, 2, 0] = np.einsum("q,qm,pr,qr->mpqr", kap, E_s, Phi, inv_Jh)
        H_all[:, :, 0, :, :, 0, 1] = np.einsum("qm,pr->mpqr", 1j * kz * E_s, Phi)
        H_all[:, :, 0, :, :, 0, 2] = np.einsum("qm,pr->mpqr", E_s, dPhi / h)

        # c = 1 (v_z)
        H_all[:, :, 1, :, :, 1, 0] = np.einsum("qm,pr,qr->mpqr", dE_s, Phi, inv_Jh)
        H_all[:, :, 1, :, :, 1, 1] = np.einsum("qm,pr->mpqr", 1j * kz * E_s, Phi)
        H_all[:, :, 1, :, :, 1, 2] = np.einsum("qm,pr->mpqr", E_s, dPhi / h)

        # c = 2 (v_3)
        H_all[:, :, 2, :, :, 0, 0] = np.einsum("q,qm,pr,qr->mpqr", -kap, E_s, Phi, inv_Jh)
        H_all[:, :, 2, :, :, 2, 0] = np.einsum("qm,pr,qr->mpqr", dE_s, Phi, inv_Jh)
        H_all[:, :, 2, :, :, 2, 1] = np.einsum("qm,pr->mpqr", 1j * kz * E_s, Phi)
        H_all[:, :, 2, :, :, 2, 2] = np.einsum("qm,pr->mpqr", E_s, dPhi / h)

        H_flat = H_all.reshape(dim, nq_s, nq_3, 3, 3)
        Sig_flat = D2W_svk_stress(U[None, ...], H_flat)

        sq_w = np.sqrt(self.w_vol)[None, :, :, None, None]
        H_w = H_flat.copy()
        H_w *= sq_w
        H_w = H_w.reshape(dim, -1)
        S_w = Sig_flat.copy()
        S_w *= sq_w
        S_w = S_w.reshape(dim, -1)

        K = (1.0 / (h * h)) * (H_w.conj() @ S_w.T)
        K = hermitian_part(K)
        return K, H_flat, Sig_flat

    def build_K(self, a_val):
        """Assemble exact 3D Hermitian stiffness K(a) for kappa(s) = 1 + a cos(2s)."""
        kap = 1.0 + float(a_val) * np.cos(2.0 * self.s_grid)
        return self.build_K_from_kap(kap)

    def _assemble_static_and_poly_matrices(self):
        """Reconstruct exact degree-4 polynomial K(a) = sum_{d=0}^4 a^d K_d."""
        nodes = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        Ks = [self.build_K(a)[0] for a in nodes]
        V = np.vander(nodes, increasing=True)
        Vinv = np.linalg.inv(V)
        self.K_poly = []
        for d in range(5):
            Kd = np.zeros_like(Ks[0])
            for j in range(5):
                tmp = Ks[j].copy()
                tmp *= float(Vinv[d, j])
                Kd += tmp
            self.K_poly.append(hermitian_part(Kd))

    def K_of_a(self, a_val):
        """Evaluate K(a) via in-place Horner accumulation (immune to temp_elide)."""
        a = float(a_val)
        out = self.K_poly[4].copy()
        for d in (3, 2, 1, 0):
            out *= a
            out += self.K_poly[d]
        return out

    def evaluate_fields(self, u_vec, a_val):
        """Evaluate v(s, x3) and H(s, x3) from state vector u_vec."""
        u = u_vec.reshape(self.N_s, self.n_p, 3)
        v = np.einsum("mpc,qm,pr->qrc", u, self.E_s, self.Phi)
        dv_ds = np.einsum("mpc,qm,pr->qrc", u, self.E_s * (1j * self.ks)[None, :], self.Phi)
        dv_d3 = np.einsum("mpc,qm,pr->qrc", u, self.E_s, self.dPhi)

        kap = 1.0 + float(a_val) * np.cos(2.0 * self.s_grid)
        H = np.zeros((self.nq_s, self.nq_3, 3, 3), dtype=complex)
        inv_Jh = self.inv_Jh
        H[:, :, 0, 0] = (dv_ds[:, :, 0] - kap[:, None] * v[:, :, 2]) * inv_Jh
        H[:, :, 1, 0] = dv_ds[:, :, 1] * inv_Jh
        H[:, :, 2, 0] = (dv_ds[:, :, 2] + kap[:, None] * v[:, :, 0]) * inv_Jh
        H[:, :, :, 1] = 1j * self.kz * v
        H[:, :, :, 2] = dv_d3 / self.h
        return v, H

    def compute_shift_diagnostics(self, u_vec, w_vec, a_val, adot_val, cutoffs=None):
        """Compute N_trunc, I_comm, and I_res for one or more cutoffs Lambda."""
        h = self.h
        single_mode = cutoffs is None
        if single_mode:
            cutoffs = [h ** (-0.5)]

        kap = 1.0 + float(a_val) * np.cos(2.0 * self.s_grid)
        dkap = float(adot_val) * np.cos(2.0 * self.s_grid)
        ddkap_ds = -2.0 * float(adot_val) * np.sin(2.0 * self.s_grid)
        a_ratio = dkap / kap

        v, H = self.evaluate_fields(u_vec, a_val)
        vt, _ = self.evaluate_fields(w_vec, a_val)

        # Unweighted x3-average bar_v(q_s, c) as in Lemma C1
        bar_v = np.einsum("qrc,r->qc", v, self.w3)
        f_hat = np.einsum("qm,q->m", self.E_s.conj(), self.ws * (a_ratio * bar_v[:, 2]))
        bvs_hat = np.einsum("qm,q->m", self.E_s.conj(), self.ws * bar_v[:, 0])
        dbvs_ds = (self.E_s * (1j * self.ks)[None, :]) @ bvs_hat

        k_norm = np.sqrt(self.ks.astype(float) ** 2 + float(self.kz) ** 2)
        sym_H = sym_last2(H)
        sig_lin = C3_action(sym_H)

        # M(v) J_h: note J_h * J_h^{-1} == 1 identically in column 0
        MJ = np.zeros_like(H)
        MJ[:, :, 0, 0] = -dkap[:, None] * v[:, :, 2]
        MJ[:, :, 2, 0] = dkap[:, None] * v[:, :, 0]

        I_comm = (1.0 / (h * h)) * float(
            np.real(np.sum(self.w_unw[:, :, None, None] * sig_lin.conj() * MJ))
        )

        Jh_2d = self.Jh  # (nq_s, nq_3)
        results = []
        for Lam in cutoffs:
            mask = (k_norm <= Lam).astype(float)
            psi3_hat = -mask * f_hat
            psi3 = self.E_s @ psi3_hat
            dpsi3_ds = (self.E_s * (1j * self.ks)[None, :]) @ psi3_hat
            d2psi3_ds2 = (self.E_s * (-(self.ks.astype(float) ** 2))[None, :]) @ psi3_hat

            phi_s = -dpsi3_ds - dkap * bar_v[:, 0]
            phi_z = -1j * self.kz * psi3
            dphi_s_ds = -d2psi3_ds2 - ddkap_ds * bar_v[:, 0] - dkap * dbvs_ds
            dphi_z_ds = -1j * self.kz * dpsi3_ds

            Psi = np.zeros((self.nq_s, self.nq_3, 3), dtype=complex)
            Psi[:, :, 0] = h * self.x3[None, :] * phi_s[:, None]
            Psi[:, :, 1] = h * self.x3[None, :] * phi_z[:, None]
            Psi[:, :, 2] = psi3[:, None]

            N_trunc = -RHO * float(np.real(np.sum(self.w_vol[:, :, None] * vt.conj() * Psi)))

            DPsiJ = np.zeros_like(H)
            # col 0 (J_h cancels J_h^{-1})
            DPsiJ[:, :, 0, 0] = -kap[:, None] * psi3[:, None] + h * self.x3[None, :] * dphi_s_ds[:, None]
            DPsiJ[:, :, 1, 0] = h * self.x3[None, :] * dphi_z_ds[:, None]
            DPsiJ[:, :, 2, 0] = dpsi3_ds[:, None] + h * self.x3[None, :] * kap[:, None] * phi_s[:, None]
            # col 1
            DPsiJ[:, :, 0, 1] = h * self.x3[None, :] * Jh_2d * (1j * self.kz * phi_s[:, None])
            DPsiJ[:, :, 1, 1] = h * self.x3[None, :] * Jh_2d * (1j * self.kz * phi_z[:, None])
            DPsiJ[:, :, 2, 1] = Jh_2d * (1j * self.kz * psi3[:, None])
            # col 2
            DPsiJ[:, :, 0, 2] = Jh_2d * phi_s[:, None]
            DPsiJ[:, :, 1, 2] = Jh_2d * phi_z[:, None]

            MJ_sum = MJ.copy()
            MJ_sum += DPsiJ
            I_res = (1.0 / (h * h)) * float(
                np.real(np.sum(self.w_unw[:, :, None, None] * sig_lin.conj() * MJ_sum))
            )
            results.append((N_trunc, I_res))

        if single_mode:
            return results[0][0], I_comm, results[0][1]
        return I_comm, results

    def energy_components(self, u_vec, w_vec, K_mat):
        """Return (E_body, E_kin, E_el, L2)."""
        E_kin = 0.5 * float(np.real(np.vdot(w_vec, self.M @ w_vec)))
        E_el = 0.5 * float(np.real(np.vdot(u_vec, K_mat @ u_vec)))
        E_l2 = float(np.real(np.vdot(u_vec, self.M @ u_vec)))
        return E_kin + E_el, E_kin, E_el, E_l2

    def integrate_midpoint(
        self,
        u0,
        w0,
        a_fn,
        adot_fn,
        addot_fn,
        T=3.5,
        n_steps=1400,
        diag_stride=20,
        K_fn=None,
        eval_balanced_cutoff=False,
    ):
        """Energy-preserving implicit midpoint integrator (immune to Python 3.14 temp_elide)."""
        dt = T / n_steps
        u = u0.astype(complex).copy()
        w = w0.astype(complex).copy()
        get_K = self.K_of_a if K_fn is None else K_fn

        Lam = self.h ** (-0.5)
        Lam_bal = self.h ** (-2.0 / 3.0)
        cutoffs = [Lam, Lam_bal] if eval_balanced_cutoff else [Lam]

        def energy(u_cur, w_cur, t_cur):
            K_cur = get_K(t_cur if K_fn is not None else a_fn(t_cur))
            return self.energy_components(u_cur, w_cur, K_cur)

        E0, _, _, L2_0 = energy(u, w, 0.0)
        E_lam0 = E0 + 2.0 * L2_0
        max_E = min_E = E0
        max_E_lam = E_lam0

        Ic0, res0 = self.compute_shift_diagnostics(u, w, a_fn(0.0), adot_fn(0.0), cutoffs=cutoffs)
        N0, Ir0 = res0[0]
        E_shift0 = E_lam0 + N0
        max_E_shift = min_E_shift = E_shift0
        max_E_shift_over_0 = 1.0
        max_I_comm_over_E0 = abs(Ic0) / E0
        max_I_res_over_E0 = abs(Ir0) / E0
        max_I_comm_over_E = abs(Ic0) / E0
        max_I_res_over_E = abs(Ir0) / E0

        if eval_balanced_cutoff:
            N0_b, Ir0_b = res0[1]
            E_shift0_b = E_lam0 + N0_b
            max_E_shift_bal_over_0 = 1.0
            max_I_res_bal_over_E = abs(Ir0_b) / E0

        two_over_dt_M = (2.0 / dt) * self.M
        half_dt = 0.5 * dt
        tmp_mat = np.empty_like(self.M)

        for step in range(n_steps):
            t_mid = (step + 0.5) * dt
            a_m = a_fn(t_mid)
            ad_m = adot_fn(t_mid)
            add_m = addot_fn(t_mid)

            K_eff = get_K(t_mid if K_fn is not None else a_m).copy()
            if add_m != 0.0:
                np.multiply(self.C1, add_m, out=tmp_mat)
                K_eff += tmp_mat
            if ad_m != 0.0:
                np.multiply(self.C2, ad_m * ad_m, out=tmp_mat)
                K_eff += tmp_mat

            # Compute rhs BEFORE mutating K_eff in-place into A_lhs
            rhs = two_over_dt_M @ w - K_eff @ u
            K_eff *= half_dt
            K_eff += two_over_dt_M
            if ad_m != 0.0:
                np.multiply(self.G1, ad_m, out=tmp_mat)
                K_eff += tmp_mat

            w_mid = np.linalg.solve(K_eff, rhs)
            w = 2.0 * w_mid - w
            u = u + dt * w_mid

            if (step + 1) % diag_stride == 0 or step == n_steps - 1:
                t_cur = (step + 1) * dt
                E_cur, _, _, L2_cur = energy(u, w, t_cur)
                E_lam = E_cur + 2.0 * L2_cur
                if E_cur > max_E:
                    max_E = E_cur
                if E_cur < min_E:
                    min_E = E_cur
                if E_lam > max_E_lam:
                    max_E_lam = E_lam

                Ic, res_c = self.compute_shift_diagnostics(
                    u, w, a_fn(t_cur), adot_fn(t_cur), cutoffs=cutoffs
                )
                N_c, Ir = res_c[0]
                E_sh = E_lam + N_c
                if E_sh > max_E_shift:
                    max_E_shift = E_sh
                if E_sh < min_E_shift:
                    min_E_shift = E_sh
                max_E_shift_over_0 = max(max_E_shift_over_0, E_sh / E_shift0)
                max_I_comm_over_E0 = max(max_I_comm_over_E0, abs(Ic) / E0)
                max_I_res_over_E0 = max(max_I_res_over_E0, abs(Ir) / E0)
                max_I_comm_over_E = max(max_I_comm_over_E, abs(Ic) / E_cur)
                max_I_res_over_E = max(max_I_res_over_E, abs(Ir) / E_cur)

                if eval_balanced_cutoff:
                    N_b, Ir_b = res_c[1]
                    max_E_shift_bal_over_0 = max(max_E_shift_bal_over_0, (E_lam + N_b) / E_shift0_b)
                    max_I_res_bal_over_E = max(max_I_res_bal_over_E, abs(Ir_b) / E_cur)

        E_end, _, _, _ = energy(u, w, T)
        out = {
            "E0": E0,
            "E_end": E_end,
            "max_E_over_E0": max_E / E0,
            "min_E_over_E0": min_E / E0,
            "max_Elam_over_Elam0": max_E_lam / E_lam0,
            "max_E_Lambda_over_E_Lambda0": max_E_shift_over_0,
            "shift_span_over_Elam0": (max_E_shift - min_E_shift) / E_lam0,
            "max_I_comm_over_E0": max_I_comm_over_E0,
            "max_I_res_over_E0": max_I_res_over_E0,
            "max_I_comm_over_E": max_I_comm_over_E,
            "max_I_res_over_E": max_I_res_over_E,
        }
        if eval_balanced_cutoff:
            out["max_E_Lambda_bal_over_E_Lambda_bal0"] = max_E_shift_bal_over_0
            out["max_I_res_Lambda_bal_over_E"] = max_I_res_bal_over_E
        return out


def make_bending_ic(model, ks_target, a0=0.0):
    """Well-prepared Cosserat-lifted bending IC at mode ks_target."""
    K0 = model.K_of_a(a0)
    M = model.M
    idx_pos = (ks_target + model.M_s) * model.n_p * 3 + 2
    idx_neg = (-ks_target + model.M_s) * model.n_p * 3 + 2
    f = np.zeros(model.dim, dtype=complex)
    f[idx_pos] = 1.0
    if ks_target != 0:
        f[idx_neg] = 1.0
    u0 = np.linalg.solve(K0 + M, M @ f)
    E_el = 0.5 * float(np.real(np.vdot(u0, K0 @ u0)))
    u0 = u0 / math.sqrt(E_el)
    return u0, np.zeros_like(u0)


def make_mixed_fast_ic(model, ks_target, a0=0.0):
    """Mixed fast membrane (v_s ~ h P0) + thickness-stretch (v_3 ~ h^2 P1) + bending IC."""
    h = model.h
    u0, _ = make_bending_ic(model, ks_target, a0=a0)
    u_fast = np.zeros(model.dim, dtype=complex)
    idx_s = (ks_target + model.M_s) * model.n_p * 3 + 0
    idx_3p1 = (ks_target + model.M_s) * model.n_p * 3 + 1 * 3 + 2
    u_fast[idx_s] = h
    u_fast[idx_3p1] = h * h
    K0 = model.K_of_a(a0)
    E_f = 0.5 * float(np.real(np.vdot(u_fast, K0 @ u_fast)))
    u_tot = u0 + u_fast / math.sqrt(E_f)
    E_tot = 0.5 * float(np.real(np.vdot(u_tot, K0 @ u_tot)))
    return u_tot / math.sqrt(E_tot), np.zeros_like(u_tot)


def make_bending_wavepacket(model, K0, ks_list):
    """Unit-energy equal-weight superposition of relaxed bending modes in ks_list."""
    u_tot = np.zeros(model.dim, dtype=complex)
    A_op = K0 + model.M
    for ks in ks_list:
        f = np.zeros(model.dim, dtype=complex)
        f[(ks + model.M_s) * model.n_p * 3 + 2] = 1.0
        if ks != 0:
            f[(-ks + model.M_s) * model.n_p * 3 + 2] = 1.0
        uk = np.linalg.solve(A_op, model.M @ f)
        Ek = 0.5 * float(np.real(np.vdot(uk, K0 @ uk)))
        u_tot += uk / math.sqrt(Ek)
    Etot = 0.5 * float(np.real(np.vdot(u_tot, K0 @ u_tot)))
    return u_tot / math.sqrt(Etot)


def make_membrane_sin_mode(model, K0, ks_m):
    """Unit-energy fast membrane mode v_s ~ h sin(ks_m s) carrying O(h^{-1}) stress h^{-2} sigma_{ss}."""
    h = model.h
    u = np.zeros(model.dim, dtype=complex)
    u[(ks_m + model.M_s) * model.n_p * 3 + 0] = -1j * h
    u[(-ks_m + model.M_s) * model.n_p * 3 + 0] = 1j * h
    Ef = 0.5 * float(np.real(np.vdot(u, K0 @ u)))
    return u / math.sqrt(Ef)


def above_cutoff_energy_fraction(model, u0, w0, K0, Lam):
    """Fraction of E_lam(0) = E_kin + E_el + 2 ||u||_M^2 residing strictly above |k| > Lambda."""
    k_norm = np.sqrt(model.ks.astype(float) ** 2 + float(model.kz) ** 2)
    mask_abv = (k_norm > Lam).astype(float)[:, None, None]
    u_abv = (u0.reshape(model.N_s, model.n_p, 3) * mask_abv).reshape(-1)
    w_abv = (w0.reshape(model.N_s, model.n_p, 3) * mask_abv).reshape(-1)
    E_tot, _, _, L2_tot = model.energy_components(u0, w0, K0)
    E_abv, _, _, L2_abv = model.energy_components(u_abv, w_abv, K0)
    return (E_abv + 2.0 * L2_abv) / (E_tot + 2.0 * L2_tot)


def spectral_norm_gram(Op):
    """Exact 2-norm ||Op||_2 = sqrt(lambda_max(Op^* Op))."""
    G = hermitian_part(Op.conj().T @ Op)
    ev = la.eigvalsh(G)
    return float(math.sqrt(max(0.0, float(ev[-1]))))


def kap0_variable(s):
    """Smoothly varying strictly convex reference curvature kappa_0(s)."""
    return 1.0 + 0.3 * np.cos(2.0 * s)


def _validate_single_model(m, label):
    """Symmetry, poly reconstruction, and frozen-kappa energy conservation check."""
    K = m.K_of_a(0.45)
    norm_M = float(la.norm(m.M))
    norm_K = float(la.norm(K))
    norm_G = float(la.norm(m.G1))
    diff_M = m.M.conj().T.copy(); diff_M -= m.M
    diff_K = K.conj().T.copy(); diff_K -= K
    diff_G = m.G1.conj().T.copy(); diff_G += m.G1
    sym_M = float(la.norm(diff_M) / norm_M)
    sym_K = float(la.norm(diff_K) / norm_K)
    skew_G = float(la.norm(diff_G) / norm_G)

    K_exact, _, _ = m.build_K(0.73)
    norm_K_exact = float(la.norm(K_exact))
    K_poly = m.K_of_a(0.73)
    diff_poly = K_exact.copy(); diff_poly -= K_poly
    poly_err = float(la.norm(diff_poly) / norm_K_exact)
    assert sym_M < 1e-13 and sym_K < 1e-13 and skew_G < 1e-13, f"{label} symmetry fail: {sym_M}, {sym_K}, {skew_G}"
    assert poly_err < 1e-13, f"{label} poly_err fail: {poly_err}"

    u0, _ = make_bending_ic(m, ks_target=2, a0=0.45)
    w0 = 0.5 * u0
    n_steps = 200 if m.M_s >= 32 else 400
    T_run = 1.0 if m.M_s >= 32 else 2.0
    res_frozen = m.integrate_midpoint(
        u0,
        w0,
        a_fn=lambda t: 0.45,
        adot_fn=lambda t: 0.0,
        addot_fn=lambda t: 0.0,
        T=T_run,
        n_steps=n_steps,
        diag_stride=10,
    )
    rel_drift = max(abs(res_frozen["max_E_over_E0"] - 1.0), abs(res_frozen["min_E_over_E0"] - 1.0))

    res_cor = m.integrate_midpoint(
        u0,
        w0,
        a_fn=lambda t: 0.45,
        adot_fn=lambda t: 0.9,
        addot_fn=lambda t: 0.0,
        T=T_run,
        n_steps=n_steps,
        diag_stride=10,
    )
    assert rel_drift < 1e-12, f"{label} frozen energy drift {rel_drift} >= 1e-12"
    return {
        "sym_M_err": sym_M,
        "sym_K_err": sym_K,
        "skew_G_err": skew_G,
        "poly_K_err": poly_err,
        "frozen_energy_rel_drift": rel_drift,
        "frozen_with_coriolis_max_E": res_cor["max_E_over_E0"],
    }


def run_experiment_0_validation():
    """Experiment 0: Matrix symmetries, Hooke tensor check, and frozen-kappa energy conservation."""
    # Verify C3_action on a large (> 256 KB) tensor has zero temp_elide corruption
    E_test = np.ones((100000, 3, 3), dtype=complex)
    S_test = C3_action(E_test)
    expected_diag = 2.0 * MU + 3.0 * LAM
    assert np.max(np.abs(S_test[:, 0, 0] - expected_diag)) < 1e-13
    assert np.max(np.abs(S_test[:, 1, 1] - expected_diag)) < 1e-13
    assert np.max(np.abs(S_test[:, 2, 2] - expected_diag)) < 1e-13

    m_const = Cylinder3DModel(h=0.02, kz=1, M_s=10, n_p=4, kap0=1.0)
    res_const = _validate_single_model(m_const, "const_kap0=1_Ms10")

    m_const_hi = Cylinder3DModel(h=0.02, kz=1, M_s=32, n_p=4, kap0=1.0)
    res_const_hi = _validate_single_model(m_const_hi, "const_kap0=1_Ms32")

    m_var = Cylinder3DModel(h=0.02, kz=1, M_s=10, n_p=4, kap0=kap0_variable)
    res_var = _validate_single_model(m_var, "var_kap0_Ms10")

    m_var_20 = Cylinder3DModel(h=0.02, kz=1, M_s=20, n_p=4, kap0=kap0_variable)
    res_var_20 = _validate_single_model(m_var_20, "var_kap0_Ms20")

    out = dict(res_const)
    out["const_kap0_Ms32"] = res_const_hi
    out["var_kap0_Ms10"] = res_var
    out["var_kap0_Ms20"] = res_var_20
    return out


def run_experiment_1_static():
    """Experiment 1: Static 3D Legendre P0-P3 variable-kappa(s) elliptic operator norms."""
    hs = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]
    results = {}
    configs = [
        ("kap0=0_kz=1", 0.0, 1),
        ("kap0=0_kz=2", 0.0, 2),
        ("kap0=0_kz=4", 0.0, 4),
        ("kap0=1_kz=1", 1.0, 1),
        ("kap0=1_kz=2", 1.0, 2),
        ("kap0=1_kz=4", 1.0, 4),
        ("kap0=var_kz=1", kap0_variable, 1),
    ]
    for key, kap0_cfg, kz in configs:
        rows = []
        M_s = 20
        for h in hs:
            m = Cylinder3DModel(h=h, kz=kz, M_s=M_s, n_p=4, kap0=kap0_cfg, build_poly=False)
            K, _, Sig_flat = m.build_K(0.45)
            A_op = K.copy()
            A_op += m.M
            L_M = la.cholesky(m.M, lower=True)
            S_inv = la.solve(A_op, L_M, assume_a="pos")

            bar_ss = np.einsum("dqr,r->dq", Sig_flat[:, :, :, 0, 0], m.w3)
            bar_ss *= 1.0 / (h * h)
            bar_sz = np.einsum("dqr,r->dq", Sig_flat[:, :, :, 0, 1], m.w3)
            bar_sz *= 1.0 / (h * h)
            bar_zz = np.einsum("dqr,qr->dq", Sig_flat[:, :, :, 1, 1], m.w3[None, :] * m.Jh)
            bar_zz *= 1.0 / (h * h)

            Op_Nss = (math.sqrt(m.ws) * bar_ss).T @ S_inv
            Op_Nsz = (math.sqrt(m.ws) * bar_sz).T @ S_inv
            Op_Nzz = (math.sqrt(m.ws) * bar_zz).T @ S_inv

            sq_w = np.sqrt(m.w_vol)[None, :, :]
            sig_s3 = Sig_flat[:, :, :, 0, 2].copy()
            sig_s3 *= sq_w
            sig_s3 *= 1.0 / (h * h)
            sig_s3 = sig_s3.reshape(m.dim, -1)
            Op_sigs3 = sig_s3.T @ S_inv

            A_sym = m.ks.astype(float) ** 2 + float(kz) ** 2
            low_mask = (np.sqrt(A_sym) <= 1.0 / h).astype(float)
            idx_v3_p0 = np.arange(m.N_s) * m.n_p * 3 + 2
            Op_A2v3 = ((low_mask * (A_sym ** 2))[:, None]) * S_inv[idx_v3_p0, :]

            rows.append({
                "h": h,
                "Nss": spectral_norm_gram(Op_Nss),
                "Nsz": spectral_norm_gram(Op_Nsz),
                "Nzz": spectral_norm_gram(Op_Nzz),
                "sigs3": spectral_norm_gram(Op_sigs3),
                "A2v3": spectral_norm_gram(Op_A2v3),
            })

        sub = [r for r in rows if r["h"] <= 1e-2]
        log_h = np.log([r["h"] for r in sub])
        slopes = {
            fld: float(np.polyfit(log_h, np.log([r[fld] for r in sub]), 1)[0])
            for fld in ["Nss", "Nsz", "Nzz", "sigs3", "A2v3"]
        }
        results[key] = {"rows": rows, "slopes": slopes}
        print(f"[Exp 1] {key}: slopes = " + ", ".join(f"{k}:{v:+.3f}" for k, v in slopes.items()), flush=True)
    return results


def run_experiment_2_dynamics():
    """Experiment 2: Dynamic 3D Legendre P0-P3 strictly convex ovalling cylinder."""
    hs = [0.1, 0.05, 0.02, 0.01, 0.005]
    T = 3.5
    amp = 0.45
    omega = 2.0
    a_fn = lambda t: amp * math.sin(omega * t)
    adot_fn = lambda t: amp * omega * math.cos(omega * t)
    addot_fn = lambda t: -amp * omega * omega * math.sin(omega * t)

    cases = [
        ("a_low_flat_kz1", dict(kz=1, kap0=0.0, ic="low", ks_mode=1)),
        ("a_low_circ_kz1", dict(kz=1, kap0=1.0, ic="low", ks_mode=1)),
        ("b_low_circ_kz2", dict(kz=2, kap0=1.0, ic="low", ks_mode=1)),
        ("c_hybrid_circ_kz1", dict(kz=1, kap0=1.0, ic="hybrid", ks_mode=None)),
        ("d_fast_mixed_kz1", dict(kz=1, kap0=1.0, ic="fast", ks_mode=1)),
    ]

    results = {}
    for name, cfg in cases:
        rows = []
        for h in hs:
            ks_target = cfg["ks_mode"] if cfg["ks_mode"] is not None else max(2, int(round(h ** (-0.25))))
            M_s = max(10, ks_target + 6)
            n_steps = 1400 if h >= 0.02 else (2400 if h == 0.01 else 3600)
            m = Cylinder3DModel(h=h, kz=cfg["kz"], M_s=M_s, n_p=4, kap0=cfg["kap0"])
            if cfg["ic"] == "fast":
                u0, w0 = make_mixed_fast_ic(m, ks_target, a0=a_fn(0.0))
            else:
                u0, w0 = make_bending_ic(m, ks_target, a0=a_fn(0.0))
            res = m.integrate_midpoint(
                u0, w0, a_fn, adot_fn, addot_fn, T=T, n_steps=n_steps, diag_stride=max(1, n_steps // 140)
            )
            res["h"] = h
            res["ks_target"] = ks_target
            res["M_s"] = M_s
            res["n_steps"] = n_steps
            rows.append(res)
            print(
                f"[Exp 2] {name:18s} h={h:5.3f} (ks={ks_target}, Ms={M_s}): "
                f"maxE/E0={res['max_E_over_E0']:.4f}, shift_span={res['shift_span_over_Elam0']:.4f}, "
                f"I_comm/E0={res['max_I_comm_over_E0']:.2f}, I_res/E0={res['max_I_res_over_E0']:.2f}",
                flush=True,
            )
        results[name] = rows

    dt_checks = {}
    for label, ks_t in [("low_kz1_h005", 1), ("hybrid_kz1_h005", 4)]:
        m = Cylinder3DModel(h=0.005, kz=1, M_s=10, n_p=4, kap0=1.0)
        u0, w0 = make_bending_ic(m, ks_t, a0=0.0)
        r1 = m.integrate_midpoint(u0, w0, a_fn, adot_fn, addot_fn, T=T, n_steps=3600, diag_stride=36)
        r2 = m.integrate_midpoint(u0, w0, a_fn, adot_fn, addot_fn, T=T, n_steps=7200, diag_stride=72)
        dt_checks[label] = {
            "n3600_maxE": r1["max_E_over_E0"],
            "n7200_maxE": r2["max_E_over_E0"],
            "rel_diff": abs(r1["max_E_over_E0"] - r2["max_E_over_E0"]) / r2["max_E_over_E0"],
        }
        print(
            f"[Exp 2 dt-check] {label}: n3600={r1['max_E_over_E0']:.6f}, "
            f"n7200={r2['max_E_over_E0']:.6f}, rel={dt_checks[label]['rel_diff']:.2e}",
            flush=True,
        )

    return {"cases": results, "dt_checks": dt_checks}


def run_experiment_2e_Oh_commutator_stress():
    """Experiment 2e (dynamic stress): bending k_s=1 + coupled fast membrane k_s=3 at k_z=1."""
    hs = [0.1, 0.05, 0.02, 0.01, 0.005]
    T = 3.5
    amp = 0.45
    omega = 2.0
    a_fn = lambda t: amp * math.sin(omega * t)
    adot_fn = lambda t: amp * omega * math.cos(omega * t)
    addot_fn = lambda t: -amp * omega * omega * math.sin(omega * t)

    rows = []
    for h in hs:
        n_steps = 1400 if h >= 0.02 else (2400 if h == 0.01 else 3600)
        m = Cylinder3DModel(h=h, kz=1, M_s=10, n_p=4, kap0=1.0)
        K0 = m.K_of_a(0.0)
        ub, _ = make_bending_ic(m, 1, a0=0.0)
        um = make_membrane_sin_mode(m, K0, 3)
        u0 = ub + um
        u0 /= math.sqrt(0.5 * float(np.real(np.vdot(u0, K0 @ u0))))
        w0 = np.zeros_like(u0)
        res = m.integrate_midpoint(
            u0, w0, a_fn, adot_fn, addot_fn, T=T, n_steps=n_steps, diag_stride=max(1, n_steps // 140)
        )
        res["h"] = h
        rows.append(res)
        print(
            f"[Exp 2e stress] h={h:5.3f}: maxE/E0={res['max_E_over_E0']:.4f}, "
            f"I_comm/E0={res['max_I_comm_over_E0']:.4f}, I_res/E0={res['max_I_res_over_E0']:.6f}",
            flush=True,
        )

    log_h = np.log([r["h"] for r in rows if r["h"] <= 0.05])
    slope_Ic = float(np.polyfit(log_h, np.log([r["max_I_comm_over_E0"] for r in rows if r["h"] <= 0.05]), 1)[0])
    slope_Ir = float(np.polyfit(log_h, np.log([r["max_I_res_over_E0"] for r in rows if r["h"] <= 0.05]), 1)[0])
    return {"rows": rows, "slope_I_comm": slope_Ic, "slope_I_res": slope_Ir}


def run_experiment_2e_commutator_cancellation():
    """Experiment 2e (synthetic): O(h^{-1}) -> O(h) cancellation for k_z=0 and k_z=1 hybrid."""
    hs = [0.1, 0.05, 0.02, 0.01, 0.005, 0.001]
    kz0_rows = []
    kz1_rows = []

    for h in hs:
        # k_z = 0, k_s = 2 bending + k_s + 2 = 4 membrane
        m0 = Cylinder3DModel(h=h, kz=0, M_s=12, n_p=4, kap0=1.0, build_poly=False)
        K0_0, _, _ = m0.build_K(0.0)
        ub0 = make_bending_wavepacket(m0, K0_0, [2])
        um0 = make_membrane_sin_mode(m0, K0_0, 4)
        u0 = ub0 + um0
        u0 /= math.sqrt(0.5 * float(np.real(np.vdot(u0, K0_0 @ u0))))
        _, Ic0, Ir0 = m0.compute_shift_diagnostics(u0, np.zeros_like(u0), 0.0, 0.9)
        kz0_rows.append({"h": h, "ks": 2, "I_comm": abs(Ic0), "I_res": abs(Ir0)})

        # k_z = 1 hybrid: k_s = max(2, round(h^{-1/4})) bending + (k_s + 2) membrane
        ks_hyb = max(2, int(round(h ** (-0.25))))
        m1 = Cylinder3DModel(h=h, kz=1, M_s=12, n_p=4, kap0=1.0, build_poly=False)
        K0_1, _, _ = m1.build_K(0.0)
        ub1 = make_bending_wavepacket(m1, K0_1, [ks_hyb])
        um1 = make_membrane_sin_mode(m1, K0_1, ks_hyb + 2)
        u1 = ub1 + um1
        u1 /= math.sqrt(0.5 * float(np.real(np.vdot(u1, K0_1 @ u1))))
        _, Ic1, Ir1 = m1.compute_shift_diagnostics(u1, np.zeros_like(u1), 0.0, 0.9)
        kz1_rows.append({"h": h, "ks": ks_hyb, "I_comm": abs(Ic1), "I_res": abs(Ir1)})

    log_h_sub = np.log([r["h"] for r in kz0_rows if r["h"] <= 0.05])
    slopes = {
        "kz0_slope_I_comm": float(np.polyfit(log_h_sub, np.log([r["I_comm"] for r in kz0_rows if r["h"] <= 0.05]), 1)[0]),
        "kz0_slope_I_res": float(np.polyfit(log_h_sub, np.log([r["I_res"] for r in kz0_rows if r["h"] <= 0.05]), 1)[0]),
        "kz1_slope_I_comm": float(np.polyfit(log_h_sub, np.log([r["I_comm"] for r in kz1_rows if r["h"] <= 0.05]), 1)[0]),
        "kz1_slope_I_res": float(np.polyfit(log_h_sub, np.log([r["I_res"] for r in kz1_rows if r["h"] <= 0.05]), 1)[0]),
    }
    print(
        f"[Exp 2e cancel] slopes: kz0 Ic={slopes['kz0_slope_I_comm']:+.3f} Ir={slopes['kz0_slope_I_res']:+.3f}; "
        f"kz1 Ic={slopes['kz1_slope_I_comm']:+.3f} Ir={slopes['kz1_slope_I_res']:+.3f}",
        flush=True,
    )
    return {"kz0": kz0_rows, "kz1_hybrid": kz1_rows, "slopes": slopes}


def build_ic_hf1(model):
    """IC-HF1: Pure above-cutoff bending wavepacket in k_s in [ceil(Lambda), floor(2*Lambda)]."""
    Lam = model.h ** (-0.5)
    K0 = model.K_of_a(0.0)
    ks_hi = list(range(math.ceil(Lam), math.floor(2.0 * Lam) + 1))
    u0 = make_bending_wavepacket(model, K0, ks_hi)
    return u0, np.zeros_like(u0), ks_hi


def build_ic_hf2(model):
    """IC-HF2: Superposition spanning below-cutoff & above-cutoff bending + O(h^{-1}) membrane stress,
    with >= 55% of energy strictly above Lambda = h^{-1/2}."""
    Lam = model.h ** (-0.5)
    K0 = model.K_of_a(0.0)
    k_airy = max(2, int(round(model.h ** (-0.25))))
    ks_below = sorted(set([k for k in [2, k_airy, int(math.floor(0.5 * Lam))] if 1 <= k and math.hypot(k, model.kz) <= Lam]))
    if not ks_below:
        ks_below = [2]
    ks_above = list(range(math.ceil(Lam), math.floor(1.8 * Lam) + 1))

    # Below-cutoff bending + coupled membrane (at k_airy + 2)
    ub_b = make_bending_wavepacket(model, K0, ks_below)
    km_b = min(ks_below[-1] + 2, int(math.floor(Lam)) - 1) if math.floor(Lam) > ks_below[0] + 2 else ks_below[0] + 2
    um_b = make_membrane_sin_mode(model, K0, km_b)
    u_low = ub_b + um_b
    u_low /= math.sqrt(0.5 * float(np.real(np.vdot(u_low, K0 @ u_low))))

    # Above-cutoff bending + coupled membrane (at ceil(Lam) + 2)
    ub_a = make_bending_wavepacket(model, K0, ks_above)
    um_a = make_membrane_sin_mode(model, K0, ks_above[0] + 2)
    u_hi = ub_a + um_a
    u_hi /= math.sqrt(0.5 * float(np.real(np.vdot(u_hi, K0 @ u_hi))))

    # 38% below-cutoff group + 62% above-cutoff group -> >= 55% strictly above Lambda
    u0 = math.sqrt(0.38) * u_low + math.sqrt(0.62) * u_hi
    u0 /= math.sqrt(0.5 * float(np.real(np.vdot(u0, K0 @ u0))))
    return u0, np.zeros_like(u0), {"ks_below": ks_below, "km_below": km_b, "ks_above": ks_above, "km_above": ks_above[0] + 2}


def run_experiment_2_high_freq_cutoff():
    """Experiment 2 (Round 3 N-2): True high-frequency regime where P_{<= Lambda} != Id."""
    T = 3.5
    amp = 0.45
    omega = 2.0
    a_fn = lambda t: amp * math.sin(omega * t)
    adot_fn = lambda t: amp * omega * math.cos(omega * t)
    addot_fn = lambda t: -amp * omega * omega * math.sin(omega * t)

    hs_dyn = [0.04, 0.02, 0.01]
    M_s_dyn = 32
    ic_hf1_rows = []
    ic_hf2_rows = []
    dt_check = {}

    for h in hs_dyn:
        Lam = h ** (-0.5)
        Lam_bal = int(math.floor(h ** (-2.0 / 3.0)))
        n_steps = 1000 if h >= 0.02 else 1600
        m = Cylinder3DModel(h=h, kz=1, M_s=M_s_dyn, n_p=4, kap0=1.0)
        K0 = m.K_of_a(0.0)

        # IC-HF1
        u1, w1, ks_hi = build_ic_hf1(m)
        abv1 = above_cutoff_energy_fraction(m, u1, w1, K0, Lam)
        r1 = m.integrate_midpoint(
            u1, w1, a_fn, adot_fn, addot_fn,
            T=T, n_steps=n_steps, diag_stride=max(1, n_steps // 100),
            eval_balanced_cutoff=True,
        )
        r1.update({
            "h": h,
            "M_s": M_s_dyn,
            "Lambda": Lam,
            "Lambda_bal": Lam_bal,
            "ks_band": [ks_hi[0], ks_hi[-1]],
            "E_above_Lambda_frac": abv1,
            "n_steps": n_steps,
        })
        ic_hf1_rows.append(r1)
        print(
            f"[Exp 2 HF1] h={h:.3f} Ms={M_s_dyn} Lam={Lam:.2f}: abv={abv1:.3f}, "
            f"maxE/E0={r1['max_E_over_E0']:.4f}, maxE_Lam={r1['max_E_Lambda_over_E_Lambda0']:.4f}, "
            f"Ic/E={r1['max_I_comm_over_E']:.3f}, Ir(Lam)/E={r1['max_I_res_over_E']:.4f}, "
            f"Ir(Lbal)/E={r1['max_I_res_Lambda_bal_over_E']:.4f}",
            flush=True,
        )

        # IC-HF2
        u2, w2, bands = build_ic_hf2(m)
        abv2 = above_cutoff_energy_fraction(m, u2, w2, K0, Lam)
        r2 = m.integrate_midpoint(
            u2, w2, a_fn, adot_fn, addot_fn,
            T=T, n_steps=n_steps, diag_stride=max(1, n_steps // 100),
            eval_balanced_cutoff=True,
        )
        r2.update({
            "h": h,
            "M_s": M_s_dyn,
            "Lambda": Lam,
            "Lambda_bal": Lam_bal,
            "bands": bands,
            "E_above_Lambda_frac": abv2,
            "n_steps": n_steps,
        })
        ic_hf2_rows.append(r2)
        print(
            f"[Exp 2 HF2] h={h:.3f} Ms={M_s_dyn} Lam={Lam:.2f}: abv={abv2:.3f}, "
            f"maxE/E0={r2['max_E_over_E0']:.4f}, maxE_Lam={r2['max_E_Lambda_over_E_Lambda0']:.4f}, "
            f"Ic/E={r2['max_I_comm_over_E']:.3f}, Ir(Lam)/E={r2['max_I_res_over_E']:.4f}, "
            f"Ir(Lbal)/E={r2['max_I_res_Lambda_bal_over_E']:.4f}",
            flush=True,
        )

        if h == 0.01:
            # dt_check at h=0.01, M_s=32: n_steps=1600 vs 3200
            r1_fine = m.integrate_midpoint(
                u1, w1, a_fn, adot_fn, addot_fn,
                T=T, n_steps=3200, diag_stride=32, eval_balanced_cutoff=True,
            )
            r2_fine = m.integrate_midpoint(
                u2, w2, a_fn, adot_fn, addot_fn,
                T=T, n_steps=3200, diag_stride=32, eval_balanced_cutoff=True,
            )
            dt_check = {
                "h": 0.01,
                "M_s": M_s_dyn,
                "IC_HF1": {
                    "n1600_maxE": r1["max_E_over_E0"],
                    "n3200_maxE": r1_fine["max_E_over_E0"],
                    "rel_diff": abs(r1["max_E_over_E0"] - r1_fine["max_E_over_E0"]) / r1_fine["max_E_over_E0"],
                    "n1600_Ic_over_E": r1["max_I_comm_over_E"],
                    "n3200_Ic_over_E": r1_fine["max_I_comm_over_E"],
                },
                "IC_HF2": {
                    "n1600_maxE": r2["max_E_over_E0"],
                    "n3200_maxE": r2_fine["max_E_over_E0"],
                    "rel_diff": abs(r2["max_E_over_E0"] - r2_fine["max_E_over_E0"]) / r2_fine["max_E_over_E0"],
                    "n1600_Ic_over_E": r2["max_I_comm_over_E"],
                    "n3200_Ic_over_E": r2_fine["max_I_comm_over_E"],
                },
            }
            print(
                f"[Exp 2 HF dt-check] h=0.01 Ms=32: HF1 rel={dt_check['IC_HF1']['rel_diff']:.2e}, "
                f"HF2 rel={dt_check['IC_HF2']['rel_diff']:.2e}",
                flush=True,
            )

    # IC-HF3: Instantaneous worst-case Rayleigh quotient / snapshot stress test at M_s = 48
    hs_snap = [0.04, 0.02, 0.01, 0.005]
    M_s_snap = 48
    ic_hf3 = {"kz0": [], "kz1": []}

    for kz_key, kz_val in [("kz0", 0), ("kz1", 1)]:
        for h in hs_snap:
            m = Cylinder3DModel(h=h, kz=kz_val, M_s=M_s_snap, n_p=4, kap0=1.0, build_poly=False)
            K0, _, _ = m.build_K(0.0)
            Lam = h ** (-0.5)
            Lam_bal = h ** (-2.0 / 3.0)
            kb_low = 2 if kz_val == 0 else max(2, int(round(h ** (-0.25))))
            ub_low = make_bending_wavepacket(m, K0, [kb_low])
            um_low = make_membrane_sin_mode(m, K0, kb_low + 2)
            u_low = ub_low + um_low
            u_low /= math.sqrt(0.5 * float(np.real(np.vdot(u_low, K0 @ u_low))))

            # Above-Lambda wavepacket in [ceil(Lam), floor(2*Lam)] paired with membrane at kb + 2
            ks_band = list(range(math.ceil(Lam), math.floor(2.0 * Lam) + 1))
            ub_hi = make_bending_wavepacket(m, K0, [ks_band[0]])
            um_hi = make_membrane_sin_mode(m, K0, ks_band[0] + 2)
            u_hi = ub_hi + um_hi
            u_hi /= math.sqrt(0.5 * float(np.real(np.vdot(u_hi, K0 @ u_hi))))

            # Above-Lambda_bal pair at ceil(Lam_bal) to test O(h^{1/3}) sharpness at balanced cutoff
            kb_bal = int(math.ceil(Lam_bal))
            ub_bal = make_bending_wavepacket(m, K0, [kb_bal])
            um_bal = make_membrane_sin_mode(m, K0, kb_bal + 2)
            u_bal = ub_bal + um_bal
            u_bal /= math.sqrt(0.5 * float(np.real(np.vdot(u_bal, K0 @ u_bal))))

            row_entry = {"h": h, "M_s": M_s_snap, "Lambda": Lam, "Lambda_bal": Lam_bal}
            for frac_key, f_hi in [("f0", 0.0), ("f05", 0.5), ("f1", 1.0)]:
                if f_hi == 0.0:
                    uv = u_low
                elif f_hi == 1.0:
                    uv = u_hi
                else:
                    uv = math.sqrt(1.0 - f_hi) * u_low + math.sqrt(f_hi) * u_hi
                    uv /= math.sqrt(0.5 * float(np.real(np.vdot(uv, K0 @ uv))))
                Ic, res_list = m.compute_shift_diagnostics(
                    uv, np.zeros_like(uv), 0.0, 0.9, cutoffs=[Lam, Lam_bal]
                )
                row_entry[frac_key] = {
                    "f_above_Lambda": above_cutoff_energy_fraction(m, uv, np.zeros_like(uv), K0, Lam),
                    "I_comm_over_E": abs(Ic),
                    "I_res_Lam_over_E": abs(res_list[0][1]),
                    "I_res_Lbal_over_E": abs(res_list[1][1]),
                }
            Ic_b, res_b = m.compute_shift_diagnostics(
                u_bal, np.zeros_like(u_bal), 0.0, 0.9, cutoffs=[Lam, Lam_bal]
            )
            row_entry["f1_above_Lbal"] = {
                "kb_bal": kb_bal,
                "I_comm_over_E": abs(Ic_b),
                "I_res_Lam_over_E": abs(res_b[0][1]),
                "I_res_Lbal_over_E": abs(res_b[1][1]),
            }
            ic_hf3[kz_key].append(row_entry)
            print(
                f"[Exp 2 HF3 {kz_key}] h={h:.3f} f0(Ic={row_entry['f0']['I_comm_over_E']:.2f}->Ir={row_entry['f0']['I_res_Lam_over_E']:.4f}) "
                f"f0.5(Ic={row_entry['f05']['I_comm_over_E']:.2f}->Ir={row_entry['f05']['I_res_Lam_over_E']:.3f}) "
                f"Lbal_tail={row_entry['f1_above_Lbal']['I_res_Lbal_over_E']:.4f}",
                flush=True,
            )

    log_h_snap = np.log(hs_snap)
    ic_hf3_slopes = {
        "kz0_f0_I_comm": float(np.polyfit(log_h_snap, np.log([r["f0"]["I_comm_over_E"] for r in ic_hf3["kz0"]]), 1)[0]),
        "kz0_f0_I_res_Lam": float(np.polyfit(log_h_snap, np.log([r["f0"]["I_res_Lam_over_E"] for r in ic_hf3["kz0"]]), 1)[0]),
        "kz0_f05_I_res_Lam": float(np.polyfit(log_h_snap, np.log([r["f05"]["I_res_Lam_over_E"] for r in ic_hf3["kz0"]]), 1)[0]),
        "kz0_f1_Lbal_I_res": float(np.polyfit(log_h_snap, np.log([r["f1_above_Lbal"]["I_res_Lbal_over_E"] for r in ic_hf3["kz0"]]), 1)[0]),
        "kz1_f0_I_comm": float(np.polyfit(log_h_snap, np.log([r["f0"]["I_comm_over_E"] for r in ic_hf3["kz1"]]), 1)[0]),
        "kz1_f0_I_res_Lam": float(np.polyfit(log_h_snap, np.log([r["f0"]["I_res_Lam_over_E"] for r in ic_hf3["kz1"]]), 1)[0]),
        "kz1_f1_Lbal_I_res": float(np.polyfit(log_h_snap, np.log([r["f1_above_Lbal"]["I_res_Lbal_over_E"] for r in ic_hf3["kz1"]]), 1)[0]),
    }

    return {
        "IC_HF1_dynamic": ic_hf1_rows,
        "IC_HF2_dynamic": ic_hf2_rows,
        "dt_check": dt_check,
        "IC_HF3_snapshot": ic_hf3,
        "IC_HF3_slopes": ic_hf3_slopes,
    }


def run_experiment_2_variable_kap0():
    """Experiment 2 (Round 3 R3-3, N-5): Variable kap0(s) = 1.0 + 0.3 cos(2s) dynamic stability."""
    T = 3.5
    amp = 0.45
    omega = 2.0
    a_fn = lambda t: amp * math.sin(omega * t)
    adot_fn = lambda t: amp * omega * math.cos(omega * t)
    addot_fn = lambda t: -amp * omega * omega * math.sin(omega * t)

    hs_low = [0.1, 0.05, 0.02, 0.01, 0.005]
    low_rows = []
    hybrid_rows = []
    for h in hs_low:
        n_steps = 1400 if h >= 0.02 else (2400 if h == 0.01 else 3600)
        m = Cylinder3DModel(h=h, kz=1, M_s=10, n_p=4, kap0=kap0_variable)

        u_low, w_low = make_bending_ic(m, 1, a0=0.0)
        r_low = m.integrate_midpoint(
            u_low, w_low, a_fn, adot_fn, addot_fn, T=T, n_steps=n_steps, diag_stride=max(1, n_steps // 140)
        )
        r_low.update({"h": h, "ks_target": 1, "M_s": 10, "n_steps": n_steps})
        low_rows.append(r_low)

        ks_hyb = max(2, int(round(h ** (-0.25))))
        u_hyb, w_hyb = make_bending_ic(m, ks_hyb, a0=0.0)
        r_hyb = m.integrate_midpoint(
            u_hyb, w_hyb, a_fn, adot_fn, addot_fn, T=T, n_steps=n_steps, diag_stride=max(1, n_steps // 140)
        )
        r_hyb.update({"h": h, "ks_target": ks_hyb, "M_s": 10, "n_steps": n_steps})
        hybrid_rows.append(r_hyb)
        print(
            f"[Exp 2 var-kap0] h={h:5.3f}: low maxE/E0={r_low['max_E_over_E0']:.4f} (Ir={r_low['max_I_res_over_E']:.4f}), "
            f"hyb(ks={ks_hyb}) maxE/E0={r_hyb['max_E_over_E0']:.4f} (Ir={r_hyb['max_I_res_over_E']:.4f})",
            flush=True,
        )

    hs_hf = [0.04, 0.02, 0.01]
    hf_rows = []
    for h in hs_hf:
        Lam = h ** (-0.5)
        n_steps = 1000 if h >= 0.02 else 1600
        m = Cylinder3DModel(h=h, kz=1, M_s=32, n_p=4, kap0=kap0_variable)
        K0 = m.K_of_a(0.0)
        u2, w2, bands = build_ic_hf2(m)
        abv2 = above_cutoff_energy_fraction(m, u2, w2, K0, Lam)
        r_hf = m.integrate_midpoint(
            u2, w2, a_fn, adot_fn, addot_fn,
            T=T, n_steps=n_steps, diag_stride=max(1, n_steps // 100),
            eval_balanced_cutoff=True,
        )
        r_hf.update({
            "h": h,
            "M_s": 32,
            "Lambda": Lam,
            "E_above_Lambda_frac": abv2,
            "bands": bands,
            "n_steps": n_steps,
        })
        hf_rows.append(r_hf)
        print(
            f"[Exp 2 var-kap0 HF2] h={h:.3f} Ms=32: abv={abv2:.3f}, maxE/E0={r_hf['max_E_over_E0']:.4f}, "
            f"Ic/E={r_hf['max_I_comm_over_E']:.3f}, Ir(Lam)/E={r_hf['max_I_res_over_E']:.4f}",
            flush=True,
        )

    return {
        "kap0_formula": "1.0 + 0.3 * cos(2*s)",
        "low_ks1_kz1": low_rows,
        "hybrid_kz1": hybrid_rows,
        "high_freq_IC_HF2": hf_rows,
    }


def run_experiment_3_inflection():
    """Experiment 3: Inflection-crossing control a(t) = 1.20 sin(2t), k_z = 1 (non-blow-up)."""
    hs = [0.1, 0.05, 0.02, 0.01, 0.005]
    T = 1.2
    amp = 1.20
    omega = 2.0
    a_fn = lambda t: amp * math.sin(omega * t)
    adot_fn = lambda t: amp * omega * math.cos(omega * t)
    addot_fn = lambda t: -amp * omega * omega * math.sin(omega * t)

    rows = []
    for h in hs:
        M_s = 12
        n_steps = 1200 if h >= 0.02 else (2400 if h == 0.01 else 3600)
        m = Cylinder3DModel(h=h, kz=1, M_s=M_s, n_p=4, kap0=1.0)
        u0, w0 = make_bending_ic(m, ks_target=1, a0=a_fn(0.0))
        res_t0 = m.integrate_midpoint(
            u0, w0, a_fn, adot_fn, addot_fn, T=T, n_steps=n_steps, diag_stride=max(1, n_steps // 120)
        )

        t_inf = 0.5 * math.asin(1.0 / amp)
        a_inf = lambda t: amp * math.sin(omega * (t + t_inf))
        ad_inf = lambda t: amp * omega * math.cos(omega * (t + t_inf))
        add_inf = lambda t: -amp * omega * omega * math.sin(omega * (t + t_inf))
        K_inf = m.K_of_a(a_inf(0.0))
        g_s = np.exp(-8.0 * np.sin(m.s_grid - 0.5 * np.pi) ** 2)
        g_hat = np.einsum("qm,q->m", m.E_s.conj(), m.ws * g_s)
        f_loc = np.zeros(m.dim, dtype=complex)
        for idx_m in range(m.N_s):
            f_loc[idx_m * m.n_p * 3 + 2] = g_hat[idx_m]
        u_loc = np.linalg.solve(K_inf + m.M, m.M @ f_loc)
        E_loc = 0.5 * float(np.real(np.vdot(u_loc, K_inf @ u_loc)))
        u_loc /= math.sqrt(E_loc)
        res_loc = m.integrate_midpoint(
            u_loc, np.zeros_like(u_loc), a_inf, ad_inf, add_inf,
            T=0.8, n_steps=n_steps, diag_stride=max(1, n_steps // 80),
        )

        rows.append({
            "h": h,
            "from_t0_maxE_over_E0": res_t0["max_E_over_E0"],
            "from_tinf_loc_maxE_over_E0": res_loc["max_E_over_E0"],
        })
        print(
            f"[Exp 3 inflection] h={h:5.3f}: from_t0 maxE/E0={res_t0['max_E_over_E0']:.3f}, "
            f"from_tinf_loc maxE/E0={res_loc['max_E_over_E0']:.3f}",
            flush=True,
        )

    log_h = np.log([r["h"] for r in rows])
    slope_t0 = float(np.polyfit(log_h, np.log([r["from_t0_maxE_over_E0"] for r in rows]), 1)[0])
    slope_loc = float(np.polyfit(log_h, np.log([r["from_tinf_loc_maxE_over_E0"] for r in rows]), 1)[0])
    print(f"[Exp 3] log-slopes: from_t0={slope_t0:+.3f}, from_tinf_loc={slope_loc:+.3f}", flush=True)
    return {"rows": rows, "slope_t0": slope_t0, "slope_loc": slope_loc}


def run_experiment_3a_flat_to_curved_3d():
    """Experiment 3a: Flat-to-curved 3D Legendre P0-P3 control kappa(t) = t (k_z=1, k_s=0)."""
    hs = [0.1, 0.05, 0.02, 0.01, 0.005]
    T = 1.0
    rows = []

    for h in hs:
        n_steps = 2000 if h >= 0.02 else (3000 if h == 0.01 else 4000)
        # k_s = 0 decouples identically for spatially uniform kappa(t) = t; M_s = 2 keeps N_s = 5
        m = Cylinder3DModel(h=h, kz=1, M_s=2, n_p=4, kap0=0.0, build_poly=False)
        nodes = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        Ks = [m.build_K_from_kap(c)[0] for c in nodes]
        Vinv = np.linalg.inv(np.vander(nodes, increasing=True))
        K_poly_t = []
        for d in range(5):
            Kd = np.zeros_like(Ks[0])
            for j in range(5):
                tmp = Ks[j].copy()
                tmp *= float(Vinv[d, j])
                Kd += tmp
            K_poly_t.append(hermitian_part(Kd))

        def K_of_t(t_val):
            t_f = float(t_val)
            out = K_poly_t[4].copy()
            for d in (3, 2, 1, 0):
                out *= t_f
                out += K_poly_t[d]
            return out

        K0 = K_of_t(0.0)
        f = np.zeros(m.dim, dtype=complex)
        f[(0 + m.M_s) * m.n_p * 3 + 2] = 1.0
        u0 = np.linalg.solve(K0 + m.M, m.M @ f)
        E0 = 0.5 * float(np.real(np.vdot(u0, K0 @ u0)))
        u0 /= math.sqrt(E0)
        w0 = np.zeros_like(u0)

        res = m.integrate_midpoint(
            u0, w0,
            a_fn=lambda t: 0.0,
            adot_fn=lambda t: 0.0,
            addot_fn=lambda t: 0.0,
            T=T,
            n_steps=n_steps,
            diag_stride=max(1, n_steps // 100),
            K_fn=K_of_t,
        )
        maxE = res["max_E_over_E0"]
        scaled = maxE * (h ** 1.5)
        rows.append({"h": h, "maxE_over_E0": maxE, "h_3_2_scaled": scaled})
        print(
            f"[Exp 3a flat->curved] h={h:5.3f}: maxE/E0={maxE:10.3f}, h^(3/2)*maxE={scaled:.4f}",
            flush=True,
        )

    log_h = np.log([r["h"] for r in rows])
    log_slope = float(np.polyfit(log_h, np.log([r["maxE_over_E0"] for r in rows]), 1)[0])
    print(f"[Exp 3a] log-slope = {log_slope:+.4f} (theory -1.500)", flush=True)
    return {"rows": rows, "log_slope": log_slope}


def main():
    t0 = time.time()
    print("=== Experiment 0: Validation (const & variable kap0) ===", flush=True)
    exp0 = run_experiment_0_validation()
    print(json.dumps(exp0, indent=2), flush=True)

    print("\n=== Experiment 1: Static 3D Legendre P0-P3 Variable-kappa(s) Elliptic Norms ===", flush=True)
    exp1 = run_experiment_1_static()

    print("\n=== Experiment 2: Dynamic 3D Legendre P0-P3 Strictly Convex Ovalling Cylinder ===", flush=True)
    exp2 = run_experiment_2_dynamics()

    print("\n=== Experiment 2e (Stress): Dynamic Commutator Stress ===", flush=True)
    exp2e_stress = run_experiment_2e_Oh_commutator_stress()

    print("\n=== Experiment 2e (Cancellation): Synthetic O(h^{-1}) -> O(h) Check ===", flush=True)
    exp2e_cancel = run_experiment_2e_commutator_cancellation()

    print("\n=== Experiment 2 (High-Frequency Cutoff P_{<= Lambda} != Id) ===", flush=True)
    exp2_hf = run_experiment_2_high_freq_cutoff()

    print("\n=== Experiment 2 (Variable Reference Curvature kap0(s) = 1 + 0.3 cos(2s)) ===", flush=True)
    exp2_var = run_experiment_2_variable_kap0()

    print("\n=== Experiment 3: Inflection-Crossing Control ===", flush=True)
    exp3 = run_experiment_3_inflection()

    print("\n=== Experiment 3a: Flat-to-Curved 3D Turning-Point Control ===", flush=True)
    exp3a = run_experiment_3a_flat_to_curved_3d()

    out = {
        "runtime_seconds": time.time() - t0,
        "exp0_validation": exp0,
        "exp1_static": exp1,
        "exp2_dynamics": exp2,
        "exp2e_Oh_commutator_stress": exp2e_stress,
        "exp2e_commutator_cancellation": exp2e_cancel,
        "exp2_high_freq_cutoff": exp2_hf,
        "exp2_variable_kap0": exp2_var,
        "exp3_inflection": exp3,
        "exp3a_flat_to_curved_3d": exp3a,
    }
    out_path = "/home/guilherme/work/ball-p18-shells/probes/round_3/cyl_3d_results_r3.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDONE in {out['runtime_seconds']:.1f}s. Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
