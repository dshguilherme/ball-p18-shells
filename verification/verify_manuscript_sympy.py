#!/usr/bin/env python3
"""
Prong 3 SymPy Verification Script for:
  Uniform-in-Thickness Large-Bending Elastodynamics under Constant Rank,
  and Its Sharp Failure at Branch Points of I(S)

Every identity tested here is extracted directly from:
  manuscript/sections/sec2_ring.tex
  manuscript/sections/sec3_cyl_energy.tex
  manuscript/sections/sec4_cyl_smooth.tex
  manuscript/sections/sec5_cyl_data.tex
  manuscript/sections/sec6_rigid_and_obstructions.tex
"""

import glob
import os
import sys

try:
    import sympy as sp
except ImportError:
    venv_patterns = [
        os.path.expanduser("~/.venv/lib/python*/site-packages"),
    ]
    for pat in venv_patterns:
        for p in sorted(glob.glob(pat)):
            if p not in sys.path:
                sys.path.insert(0, p)
    import sympy as sp

from sympy import (
    Function,
    Matrix,
    Rational,
    Symbol,
    cos,
    det,
    diff,
    expand,
    eye,
    integrate,
    nsimplify,
    pi,
    simplify,
    sin,
    sqrt,
    symbols,
    trigsimp,
    zeros,
)


RESULTS = []


def check(name: str, expr_or_bool, detail: str = "") -> None:
    if isinstance(expr_or_bool, bool):
        ok = expr_or_bool
    elif isinstance(expr_or_bool, (list, tuple)):
        ok = all(simplify(x) == 0 for x in expr_or_bool)
    elif isinstance(expr_or_bool, sp.MatrixBase):
        ok = all(simplify(x) == 0 for x in expr_or_bool)
    else:
        ok = simplify(expr_or_bool) == 0
    status = "PASS" if ok else "FAIL"
    RESULTS.append((name, ok, detail))
    msg = f"[{status}] {name}"
    if detail:
        msg += f" -- {detail}"
    print(msg)
    if not ok:
        print(f"       Residual: {expr_or_bool}")


def symm(M: Matrix) -> Matrix:
    return Rational(1, 2) * (M + M.T)


def skewm(M: Matrix) -> Matrix:
    return Rational(1, 2) * (M - M.T)


def frob_dot(A: Matrix, B: Matrix):
    return sum(A[i, j] * B[i, j] for i in range(A.rows) for j in range(A.cols))


# =============================================================================
# 1. sec3_cyl_energy.tex: Curved-reference geometry, J_h J_h^-1 = 1,
#    commutator M(v), and symm((M(v) + D_h^{\bar{A}} \Psi^h) J_h)
# =============================================================================
def verify_sec3_cyl_energy():
    print("\n=== Group 1: sec3_cyl_energy.tex ===")
    t, s, z, x3, h = symbols("t s z x_3 h", real=True)
    kappa0 = Function("kappa_0")(s)
    theta = Function("theta")(t, s)

    # 1.1 Jacobian & inverse Weingarten (eq:C_Jh, eq:C_grad_div)
    Jh = 1 - h * x3 * kappa0
    L_shape = Matrix([[kappa0, 0], [0, 0]])
    I2_minus_hx3L = eye(2) - h * x3 * L_shape
    check(
        "sec3:eq:C_Jh det(I2 - h x3 L) == J_h",
        det(I2_minus_hx3L) - Jh,
    )
    check(
        "sec3:eq:C_grad_div J_h (I2 - h x3 L)^(-T) == diag(1, J_h)",
        Jh * I2_minus_hx3L.inv().T - Matrix([[1, 0], [0, Jh]]),
    )

    # 1.2 Moving Cosserat frame (eq:C_orientation, eq:C_connections, eq:C_DhA)
    # r1 = (cos(theta), sin(theta), 0), r2 = e3 = (0, 0, 1), n = r1 x e3 = (sin(theta), -cos(theta), 0)
    r1 = Matrix([cos(theta), sin(theta), 0])
    e3_vec = Matrix([0, 0, 1])
    n_vec = r1.cross(e3_vec)
    Rbar = Matrix.hstack(r1, e3_vec, n_vec)
    check("sec3:eq:C_orientation Rbar^T Rbar == I3", trigsimp(Rbar.T * Rbar - eye(3)))
    check("sec3:eq:C_orientation det(Rbar) == 1", trigsimp(det(Rbar) - 1))

    # Signed curvature kappa = -theta_s so that ds(r1) = kappa * n and ds(n) = -kappa * r1
    kappa_sym = -diff(theta, s)
    check("sec3:ds(r1) == kappa * n", trigsimp(diff(r1, s) - kappa_sym * n_vec))
    check("sec3:ds(n) == -kappa * r1", trigsimp(diff(n_vec, s) + kappa_sym * r1))

    A_s_from_R = trigsimp(Rbar.T * diff(Rbar, s))
    A_s_expected = Matrix([[0, 0, -kappa_sym], [0, 0, 0], [kappa_sym, 0, 0]])
    check("sec3:eq:C_connections A_s = Rbar^T d_s Rbar", A_s_from_R - A_s_expected)

    Omega_from_R = trigsimp(Rbar.T * diff(Rbar, t))
    omega_t = -diff(theta, t)
    Omega_expected = Matrix([[0, 0, -omega_t], [0, 0, 0], [omega_t, 0, 0]])
    check("sec3:eq:C_connections Omega = Rbar^T d_t Rbar in so(3)", Omega_from_R - Omega_expected)

    # 1.3 Covariant gradient D_h^{\bar{A}} v == Rbar^T \nabla_h (Rbar v) (eq:C_DhA)
    vs = Function("v_s")(t, s, z, x3)
    vz = Function("v_z")(t, s, z, x3)
    v3 = Function("v_3")(t, s, z, x3)
    v = Matrix([vs, vz, v3])
    w = Rbar * v
    grad_h_w = Matrix.hstack(diff(w, s) / Jh, diff(w, z), diff(w, x3) / h)
    H_from_grad = trigsimp(Rbar.T * grad_h_w)

    kappa = Function("kappa")(t, s)
    A_s = Matrix([[0, 0, -kappa], [0, 0, 0], [kappa, 0, 0]])
    H_formula = Matrix([
        [(diff(vs, s) - kappa * v3) / Jh, diff(vs, z), diff(vs, x3) / h],
        [diff(vz, s) / Jh, diff(vz, z), diff(vz, x3) / h],
        [(diff(v3, s) + kappa * vs) / Jh, diff(v3, z), diff(v3, x3) / h],
    ])
    check(
        "sec3:eq:C_DhA Rbar^T grad_h(Rbar v) == D_h^{bar{A}} v",
        H_from_grad.subs(diff(theta, s), -kappa) - H_formula,
    )

    # 1.4 Covariant divergence IBP identity (eq:C_ibp)
    Sig = Matrix([[Function(f"S_{i}{j}")(t, s, z, x3) for j in range(3)] for i in range(3)])
    eta = Matrix([Function(f"eta_{i}")(t, s, z, x3) for i in range(3)])
    div_cov_Sig = (
        diff(Sig[:, 0], s) + A_s * Sig[:, 0] + diff(Jh * Sig[:, 1], z) + diff(Jh * Sig[:, 2], x3) / h
    ) / Jh
    D_h_eta = Matrix.hstack(
        (diff(eta, s) + A_s * eta) / Jh, diff(eta, z), diff(eta, x3) / h
    )
    total_div = (
        diff(Sig[:, 0].dot(eta), s)
        + diff((Jh * Sig[:, 1]).dot(eta), z)
        + diff((Jh * Sig[:, 2]).dot(eta), x3) / h
    )
    check(
        "sec3:eq:C_ibp J_h*(div_cov(Sig).eta + Sig:D_h(eta)) == total_div",
        expand(Jh * (div_cov_Sig.dot(eta) + frob_dot(Sig, D_h_eta)) - total_div),
    )

    # 1.5 Commutator M(v), J_h J_h^{-1} == 1 cancellation, and T(v) (eq:C_MJh)
    kdot = diff(kappa, t)
    dH_dt = diff(H_formula, t)
    vt = diff(v, t)
    Dh_vt = Matrix.hstack(
        (diff(vt, s) + A_s * vt) / Jh, diff(vt, z), diff(vt, x3) / h
    )
    M_v_computed = expand(dH_dt - Dh_vt)
    M_v_expected = Matrix([
        [-kdot * v3 / Jh, 0, 0],
        [0, 0, 0],
        [kdot * vs / Jh, 0, 0],
    ])
    check("sec3:eq:C_MJh d_t(D_h v) - D_h(d_t v) == M(v)", M_v_computed - M_v_expected)
    M_Jh_expected = Matrix([
        [-kdot * v3, 0, 0],
        [0, 0, 0],
        [kdot * vs, 0, 0],
    ])
    check("sec3:eq:C_MJh M(v)*J_h independent of kappa_0, h", simplify(M_v_computed * Jh - M_Jh_expected))
    T_v_expected = Matrix([
        [-kdot * v3, 0, Rational(1, 2) * kdot * vs],
        [0, 0, 0],
        [Rational(1, 2) * kdot * vs, 0, 0],
    ])
    check("sec3:eq:C_MJh symm(M(v))*J_h == T(v)", simplify(symm(M_v_computed) * Jh - T_v_expected))

    # 1.6 Truncated shift symmetric remainder (eq:C_shift_def, eq:C_sym_rem)
    vbar_s = Function("vbar_s")(t, s, z)
    vbar_3 = Function("vbar_3")(t, s, z)
    vtilde_s = vs - vbar_s
    vtilde_3 = v3 - vbar_3
    # Let P_cut(a vbar_3) = P_av3, and (1 - P)(a vbar_3) = a*vbar_3 - P_av3
    # with a = kdot / kappa
    P_av3 = Function("P_av3")(t, s, z)
    mismatch = (kdot / kappa) * vbar_3 - P_av3  # (1 - P)(a \bar{v}_3)
    psi_3 = -P_av3
    phi_s = -diff(psi_3, s) - kdot * vbar_s
    phi_z = -diff(psi_3, z)
    Psi_h = Matrix([0, 0, psi_3]) + h * x3 * Matrix([phi_s, phi_z, 0])
    Dh_Psi = Matrix.hstack(
        (diff(Psi_h, s) + A_s * Psi_h) / Jh, diff(Psi_h, z), diff(Psi_h, x3) / h
    )
    rem_computed = expand(symm((M_v_expected + Dh_Psi) * Jh))
    rem_expected = Matrix([
        [
            -kappa * mismatch - kdot * vtilde_3 + h * x3 * diff(phi_s, s),
            Rational(1, 2) * h * x3 * (diff(phi_z, s) + Jh * diff(phi_s, z)),
            Rational(1, 2) * kdot * vtilde_s + Rational(1, 2) * h * x3 * (kappa - kappa0) * phi_s,
        ],
        [
            Rational(1, 2) * h * x3 * (diff(phi_z, s) + Jh * diff(phi_s, z)),
            h * x3 * Jh * diff(phi_z, z),
            0,
        ],
        [
            Rational(1, 2) * kdot * vtilde_s + Rational(1, 2) * h * x3 * (kappa - kappa0) * phi_s,
            0,
            0,
        ],
    ])
    check("sec3:eq:C_sym_rem symm((M(v) + D_h Psi^h) J_h)", simplify(rem_computed - rem_expected))

    # 1.7 Isotropic bending matrix C_3[Mbar_1] (line 61)
    mu, lam = symbols("mu lambda", positive=True)
    Kss = kappa - kappa0
    Mbar1 = Matrix.diag(-Kss, 0, lam / (2 * mu + lam) * Kss)
    C3_Mbar1 = 2 * mu * symm(Mbar1) + lam * Mbar1.trace() * eye(3)
    E_Yp = 4 * mu * (mu + lam) / (2 * mu + lam)
    nu_P = lam / (2 * (mu + lam))
    check(
        "sec3:line61 C_3[Mbar_1] == diag(-E_Y' K_ss, -nu_P E_Y' K_ss, 0)",
        simplify(C3_Mbar1 - Matrix.diag(-E_Yp * Kss, -nu_P * E_Yp * Kss, 0)),
    )

    # 1.8 SO(3) identity (Q - I_3)_{33} = -1/2 |(Q - I_3)_{:,3}|^2 (line 379)
    # Parameterize SO(3) via Cayley transform Q = (I - K)(I + K)^{-1} for skew K
    k1, k2, k3 = symbols("k1 k2 k3", real=True)
    K_skew = Matrix([[0, -k3, k2], [k3, 0, -k1], [-k2, k1, 0]])
    Q_so3 = (eye(3) - K_skew) * (eye(3) + K_skew).inv()
    col3_diff = (Q_so3 - eye(3))[:, 2]
    check(
        "sec3:line379 (Q - I3)_33 == -1/2 |(Q - I3)_{:,3}|^2",
        simplify((Q_so3 - eye(3))[2, 2] + Rational(1, 2) * col3_diff.dot(col3_diff)),
    )

    # 1.9 x_3-parity integrals (lines 248, 259, 414)
    check(
        "sec3:line414 int_{-1/2}^{1/2} x_3(1 - h x_3 kappa_0) dx_3 == -h kappa_0 / 12",
        simplify(integrate(x3 * (1 - h * x3 * kappa0), (x3, Rational(-1, 2), Rational(1, 2))) + h * kappa0 / 12),
    )
    check(
        "sec3:line259 (1/2) int_{-1/2}^{1/2} x_3(1 - h x_3 kappa_0) dx_3 == -h kappa_0 / 24",
        simplify(Rational(1, 2) * integrate(x3 * (1 - h * x3 * kappa0), (x3, Rational(-1, 2), Rational(1, 2))) + h * kappa0 / 24),
    )

    # 1.10 Z = Z_6 + Z_{grad vbar_s} split (eq:C_Z_split)
    Z_tot = expand(M_v_expected + Dh_Psi)
    Z_grad_vs = Matrix([
        [-h * x3 * kdot * diff(vbar_s, s) / Jh, -h * x3 * kdot * diff(vbar_s, z), 0],
        [0, 0, 0],
        [0, 0, 0],
    ])
    Z_6 = simplify(Z_tot - Z_grad_vs)
    has_dvs_bar = any(
        Z_6[i, j].has(diff(vbar_s, s)) or Z_6[i, j].has(diff(vbar_s, z))
        for i in range(3)
        for j in range(3)
    )
    check("sec3:eq:C_Z_split Z_6 free of grad_tan(vbar_s)", not has_dvs_bar)

    # 1.11 Frame-indifference identity D^2 W(M0)[A M0] = A P(M0) (eq:C_frame_id)
    M0 = Matrix([[symbols(f"m{i}{j}") for j in range(3)] for i in range(3)])
    A_so3 = Matrix([[0, -k3, k2], [k3, 0, -k1], [-k2, k1, 0]])
    # Build general cubic frame-indifferent W(F) = 1/2 E : C[E] + alpha_c tr(E^3) + beta_c tr(E)^3
    alpha_c, beta_c = symbols("alpha_c beta_c", real=True)
    def W_3d(F):
        E = Rational(1, 2) * (F.T * F - eye(3))
        return (
            mu * frob_dot(E, E)
            + Rational(1, 2) * lam * (E.trace() ** 2)
            + alpha_c * (E * E * E).trace()
            + beta_c * (E.trace() ** 3)
        )
    F3_sym = Matrix([[symbols(f"F3_{i}{j}") for j in range(3)] for i in range(3)])
    P3_sym = Matrix([[diff(W_3d(F3_sym), F3_sym[i, j]) for j in range(3)] for i in range(3)])

    def P_3d(F):
        return P3_sym.subs({F3_sym[i, j]: F[i, j] for i in range(3) for j in range(3)})

    def D2W_3d(F, X):
        eps = Symbol("eps_fd")
        return diff(P_3d(F + eps * X), eps).subs(eps, 0)

    check(
        "sec3:eq:C_frame_id D^2 W(M0)[A M0] == A P(M0) for A in so(3)",
        expand(D2W_3d(M0, A_so3 * M0) - A_so3 * P_3d(M0)),
    )


# =============================================================================
# 2. sec2_ring.tex: 1D shift, (h, x3) -> (-h, -x3) parity, Cosserat invariants,
#    and Kirchhoff symmetry identities
# =============================================================================
def verify_sec2_ring():
    print("\n=== Group 2: sec2_ring.tex ===")
    t, s, x3, h = symbols("t s x_3 h", real=True)
    kappa = Function("kappa")(t, s)
    kappa0 = Function("kappa_0")(s)
    kdot = diff(kappa, t)

    # 2.1 1D right-inverse (eq:ring_shift_psi) on periodic trigonometric series
    # Test on general truncated Fourier mode k_s, L_period
    L_per = Symbol("L", positive=True)
    c_e0, c_e1, s_e1 = symbols("c_e0 c_e1 s_e1", real=True)
    # Test with general non-constant curvature kappa(s) = k0 + k1*cos(2*pi*s/L) + k2*sin(4*pi*s/L)
    # (sign-changing when |k1| > |k0|!)
    k0_c, k1_c, k2_c = symbols("k0_c k1_c k2_c", real=True)
    kap_s = k0_c + k1_c * cos(2 * pi * s / L_per) + k2_c * sin(4 * pi * s / L_per)
    E0_s = c_e0 + c_e1 * cos(2 * pi * s / L_per) + s_e1 * sin(2 * pi * s / L_per)
    int_kap2 = simplify(integrate(kap_s**2, (s, 0, L_per)))
    int_E0 = simplify(integrate(E0_s, (s, 0, L_per)))
    c_val = int_E0 / int_kap2
    psi3_val = -c_val * kap_s
    integrand_psi1 = E0_s - c_val * kap_s**2
    check(
        "sec2:eq:ring_shift_psi zero-mean condition int(E_0 - c kappa^2) ds == 0",
        simplify(integrate(integrand_psi1, (s, 0, L_per))),
    )
    psi1_raw = integrate(integrand_psi1, s)
    psi1_val = psi1_raw - integrate(psi1_raw, (s, 0, L_per)) / L_per
    check(
        "sec2:eq:ring_shift_psi periodicity psi_1(L) == psi_1(0)",
        simplify(psi1_val.subs(s, L_per) - psi1_val.subs(s, 0)),
    )
    check(
        "sec2:eq:ring_shift_psi L_gamma(psi_1, psi_3) == E_0",
        simplify(diff(psi1_val, s) - kap_s * psi3_val - E0_s),
    )

    # 2.2 L_gamma L_gamma^* = -d_s^2 + kappa^2 (eq:ring_LLstar)
    q = Function("q")(s)
    L_star_q = Matrix([-diff(q, s), -kappa * q])
    L_Lstar_q = diff(L_star_q[0], s) - kappa * L_star_q[1]
    check(
        "sec2:eq:ring_LLstar L_gamma L_gamma^* q == (-d_s^2 + kappa^2) q",
        expand(L_Lstar_q - (-diff(q, s, 2) + kappa**2 * q)),
    )

    # 2.3 1D shift O(1) symmetric cancellation (eq:ring_phi1, eq:ring_sym_cancel)
    v1 = Function("v_1")(t, s, x3)
    v3 = Function("v_3")(t, s, x3)
    vbar1 = Function("vbar_1")(t, s)
    vbar3 = Function("vbar_3")(t, s)
    # Arbitrary psi_1, psi_3 solving d_s psi_1 - kappa psi_3 = kdot * vbar_3
    psi3_sym = Function("psi_3")(t, s)
    d_psi1_ds = kdot * vbar3 + kappa * psi3_sym
    psi1_sym = Function("psi_1")(t, s)
    phi1_sym = -diff(psi3_sym, s) - kappa * psi1_sym - kdot * vbar1
    Psi_1d = Matrix([psi1_sym + h * x3 * phi1_sym, psi3_sym])
    A_2d = Matrix([[0, -kappa], [kappa, 0]])
    Jh = 1 - h * x3 * kappa0
    D_h_Psi_1d = Matrix.hstack((diff(Psi_1d, s) + A_2d * Psi_1d) / Jh, diff(Psi_1d, x3) / h)
    M_vbar_1d = Matrix.hstack(diff(A_2d, t) * Matrix([vbar1, vbar3]) / Jh, Matrix([0, 0]))
    sum_at_h0 = (D_h_Psi_1d + M_vbar_1d).subs(h, 0).subs(diff(psi1_sym, s), d_psi1_ds)
    check(
        "sec2:eq:ring_sym_cancel (D_h Psi_t(v) + M(vbar))|_{h=0} == [[0, phi1], [-phi1, 0]]",
        expand(sum_at_h0 - Matrix([[0, phi1_sym], [-phi1_sym, 0]])),
    )
    check(
        "sec2:eq:ring_sym_cancel symm((D_h Psi_t + M(vbar))|_{h=0}) == 0",
        expand(symm(sum_at_h0)),
    )

    # 2.4 Explicit M^{(1)}(u) decomposition (prop:ring_M1, line 486)
    u1 = Function("u_1")(t, s, x3)
    u3 = Function("u_3")(t, s, x3)
    ubar1 = Function("ubar_1")(t, s)
    ubar3 = Function("ubar_3")(t, s)
    utilde = Matrix([u1 - ubar1, u3 - ubar3])
    D_h_Psi_u = Matrix.hstack((diff(Psi_1d, s) + A_2d * Psi_1d) / Jh, diff(Psi_1d, x3) / h)
    M_u = Matrix.hstack(diff(A_2d, t) * Matrix([u1, u3]) / Jh, Matrix([0, 0]))
    M1_u = (D_h_Psi_u + M_u).subs(vbar1, ubar1).subs(vbar3, ubar3)
    phi1_u = -diff(psi3_sym, s) - kappa * psi1_sym - kdot * ubar1
    M_skew_bar = Matrix([[0, phi1_u], [-phi1_u, 0]])
    M_tilde = Matrix.hstack(diff(A_2d, t) * utilde, Matrix([0, 0]))
    D1_phi = diff(Matrix([phi1_u, 0]), s) + A_2d * Matrix([phi1_u, 0])
    M_rem_expected = M_tilde + h * x3 * Matrix.hstack(D1_phi, Matrix([0, 0])) + (1 / Jh - 1) * (
        Matrix([[0, 0], [-phi1_u, 0]]) + M_tilde + h * x3 * Matrix.hstack(D1_phi, Matrix([0, 0]))
    )
    check(
        "sec2:prop:ring_M1 M^(1)(u) == M_skew_bar + M_rem^(1)(u)",
        simplify((M1_u - (M_skew_bar + M_rem_expected)).subs(diff(psi1_sym, s), kdot * ubar3 + kappa * psi3_sym)),
    )

    # 2.5 Exact algebraic shift invariant Z(u)^(1) (eq:ring_Z_inv, line 644)
    # u in ker L_gamma => d_s u_1 = kappa * u_3
    n_tilde_u = Matrix([-(diff(ubar3, s) + kappa * ubar1), 0])
    Z_u = h**2 * Matrix([ubar1, ubar3]) + h**3 * x3 * n_tilde_u
    # u^(1) = d_t u - psi(u), where psi(u) = (psi1_sym, psi3_sym)
    u1_next = diff(Matrix([ubar1, ubar3]), t) - Matrix([psi1_sym, psi3_sym])
    Z_u_next = diff(Z_u, t) - h**2 * Psi_1d.subs(vbar1, ubar1).subs(vbar3, ubar3)
    n_tilde_u_next = Matrix([-(diff(u1_next[1], s) + kappa * u1_next[0]), 0])
    Z_u_next_expected = h**2 * u1_next + h**3 * x3 * n_tilde_u_next
    check(
        "sec2:eq:ring_Z_inv Z(u)^(1) == h^2 u^(1) + h^3 x_3 n_tilde(u^(1))",
        expand(Z_u_next - Z_u_next_expected),
    )

    # 2.6 (h, x_3) -> (-h, -x_3) parity invariance (lem:ring_parity_inv, thm:ring_parity)
    # Test on arbitrary formal expansion y(t, s, x_3; h) = sum_{k=0}^4 h^k y_{[k]}(t, s, x_3)
    # with y_{[k]}(s, -x_3) = (-1)^k y_{[k]}(s, x_3)
    y_fun = [Matrix([Function(f"y{k}_1")(t, s, x3), Function(f"y{k}_3")(t, s, x3)]) for k in range(5)]
    def apply_T_expr(expr):
        # T f(s, x3; h) = f(s, -x3; -h)
        return expr.subs({x3: -x3, h: -h})

    # Item 1: J_{-h}(s, -x_3) == J_h(s, x_3)
    check("sec2:lem:ring_parity_inv(1) J_{-h}(s, -x_3) == J_h(s, x_3)", expand(apply_T_expr(Jh) - Jh))

    # Item 2: grad_h(T y)(s, x_3; h) == T(grad_h y)(s, x_3; h)
    # Note: sec2_ring.tex line 184 has a typographical subscript \nabla_{-h}(T y) and an extra minus sign
    # in (-h)^{-1}(-\partial_3 y); the true commuting relation matching item (3) is \nabla_h(T y) == T(\nabla_h y).
    y_h = sum((h**k * y_fun[k] for k in range(5)), zeros(2, 1))
    Ty_h = apply_T_expr(y_h)
    grad_h_y = Matrix.hstack(diff(y_h, s) / Jh, diff(y_h, x3) / h)
    grad_h_Ty = Matrix.hstack(diff(Ty_h, s) / Jh, diff(Ty_h, x3) / h)
    check(
        "sec2:lem:ring_parity_inv(2) grad_h(T y) == T(grad_h y) [typo: line 184 writes grad_{-h}]",
        simplify(grad_h_Ty - apply_T_expr(grad_h_y)),
    )

    # Item 3: div_h^{cov}(T Pi) == T(div_h^{cov} Pi)
    Pi_mat = Matrix([[Function(f"Pi_{i}{j}")(t, s, x3, h) for j in range(2)] for i in range(2)])
    div_h_Pi = (diff(Pi_mat[:, 0], s) + diff(Jh * Pi_mat[:, 1], x3) / h) / Jh
    TPi = apply_T_expr(Pi_mat)
    div_h_TPi = (diff(TPi[:, 0], s) + diff(Jh * TPi[:, 1], x3) / h) / Jh
    check(
        "sec2:lem:ring_parity_inv(3) div_h^{cov}(T Pi) == T(div_h^{cov} Pi)",
        simplify(div_h_TPi - apply_T_expr(div_h_Pi)),
    )

    # Item 4: y_KL^h = gamma + h x_3 n is T-invariant
    g1, g3, n1, n3 = symbols("g1 g3 n1 n3", real=True)
    y_KL = Matrix([g1, g3]) + h * x3 * Matrix([n1, n3])
    check("sec2:lem:ring_parity_inv(4) T(y_KL^h) == y_KL^h", expand(apply_T_expr(y_KL) - y_KL))

    # 2.7 Monoclinic z -> -z decoupling (rem:ring_scope and sec4 eq:cyl_monoclinic)
    S3_mono = Matrix.diag(1, 1, -1)
    S2_mono = Matrix.diag(1, -1, 1)
    f11, f13, f31, f33, fzz = symbols("f11 f13 f31 f33 fzz", real=True)
    F_ps = Matrix([[f11, f13, 0], [f31, f33, 0], [0, 0, fzz]])
    check("sec2:rem:ring_scope S3 F_ps S3 == F_ps", S3_mono * F_ps * S3_mono - F_ps)
    P_gen = Matrix([[symbols(f"P_{i}{j}") for j in range(3)] for i in range(3)])
    mono_P3 = S3_mono * P_gen * S3_mono - P_gen
    sol_P3 = sp.solve(list(mono_P3), list(P_gen))
    check(
        "sec2:rem:ring_scope S3 P S3 == P forces P_{z1}=P_{z3}=P_{1z}=P_{3z}=0",
        [sol_P3[P_gen[2, 0]], sol_P3[P_gen[2, 1]], sol_P3[P_gen[0, 2]], sol_P3[P_gen[1, 2]]],
    )
    F_cyl_inv = Matrix([[f11, 0, f13], [0, fzz, 0], [f31, 0, f33]])
    check("sec4:eq:cyl_monoclinic S2 F_cyl S2 == F_cyl", S2_mono * F_cyl_inv * S2_mono - F_cyl_inv)
    mono_P2 = S2_mono * P_gen * S2_mono - P_gen
    sol_P2 = sp.solve(list(mono_P2), list(P_gen))
    check(
        "sec4:eq:cyl_monoclinic S2 P S2 == P forces P_{sz}=P_{zs}=P_{z3}=P_{3z}=0",
        [sol_P2[P_gen[0, 1]], sol_P2[P_gen[1, 0]], sol_P2[P_gen[1, 2]], sol_P2[P_gen[2, 1]]],
    )

    # Verify also on an explicit 3D monoclinic polynomial W_3D(F) (even in z-off-diagonals)
    mu_m, lam_m, c_mono = symbols("mu_m lam_m c_mono", real=True)
    def W_3d_mono(F):
        E = Rational(1, 2) * (F.T * F - eye(3))
        # Monoclinic z->-z invariant energy (isotropic + orthotropic E_ss^2 + E_zz^2 + E_ss E_zz + ...)
        return mu_m * frob_dot(E, E) + Rational(1, 2) * lam_m * E.trace() ** 2 + c_mono * E[0, 2] ** 2
    F3_m = Matrix([[symbols(f"Fm_{i}{j}") for j in range(3)] for i in range(3)])
    P3_m = Matrix([[diff(W_3d_mono(F3_m), F3_m[i, j]) for j in range(3)] for i in range(3)])
    P3_ps = P3_m.subs({F3_m[i, j]: F_ps[i, j] for i in range(3) for j in range(3)})
    P3_cyl = P3_m.subs({F3_m[i, j]: F_cyl_inv[i, j] for i in range(3) for j in range(3)})
    check("sec2:rem:ring_scope explicit W_3D monoclinic P(F_ps) off-diag == 0", [P3_ps[2, 0], P3_ps[2, 1], P3_ps[0, 2], P3_ps[1, 2]])
    check("sec4:eq:cyl_monoclinic explicit W_3D monoclinic P(F_cyl) off-diag == 0", [P3_cyl[0, 1], P3_cyl[1, 0], P3_cyl[1, 2], P3_cyl[2, 1]])

    # 2.8 Skew-asymmetry splitting (eq:ring_skew_equiv) & 1D balance (eq:ring_NQM, eq:ring_Q_eq)
    F31_bar, F13_bar = symbols("F31_bar F13_bar", real=True)
    # Let Ftilde_13 = a1 * x3 + a2 * (x3^2 - 1/12) (any zero-mean function in x_3)
    a1, a2 = symbols("a1 a2", real=True)
    Ftilde_13 = a1 * x3 + a2 * (x3**2 - Rational(1, 12))
    Ftilde_31 = symbols("b1") * x3 + symbols("b2") * (x3**2 - Rational(1, 12))
    F31_tot = F31_bar + Ftilde_31
    F13_tot = F13_bar + Ftilde_13
    lhs_skew = integrate(F31_tot - (1 - h * x3 * kappa0) * F13_tot, (x3, Rational(-1, 2), Rational(1, 2))) / h**2
    rhs_skew = 2 * ((F31_bar - F13_bar) / 2) / h**2 + (kappa0 / h) * integrate(
        x3 * Ftilde_13, (x3, Rational(-1, 2), Rational(1, 2))
    )
    check("sec2:eq:ring_skew_equiv skew-asymmetry integral identity", simplify(lhs_skew - rhs_skew))

    # eq:ring_Q_eq from eq:ring_NQM
    N_fn = Function("N")(s)
    Q_fn = Function("Q")(s)
    f1_fn = Function("f1_til")(s)
    f3_fn = Function("f3_til")(s)
    u1_bar_Jh = Function("Jhu1_bar")(s)
    u3_bar_Jh = Function("Jhu3_bar")(s)
    Lam = Symbol("Lambda", real=True)
    kap_1d = Function("kap_1d")(s)
    eq1 = -diff(N_fn, s) + kap_1d * Q_fn + Lam * u1_bar_Jh - f1_fn
    eq2 = -diff(Q_fn, s) - kap_1d * N_fn + Lam * u3_bar_Jh - f3_fn
    elim = expand(diff(eq2, s) - kap_1d * eq1)
    expected_Q_lhs = -(diff(Q_fn, s, 2) + kap_1d**2 * Q_fn) - diff(kap_1d, s) * N_fn
    expected_Q_rhs = diff(f3_fn - Lam * u3_bar_Jh, s) - kap_1d * (f1_fn - Lam * u1_bar_Jh)
    check("sec2:eq:ring_Q_eq elimination of d_s N", expand(elim - (expected_Q_lhs - expected_Q_rhs)))

    # 2.9 Kirchhoff symmetry identities & D^2 W, D^3 W (eq:ring_D2W, eq:ring_D3W, eq:ring_kirch_d1, eq:ring_kirch_d2)
    # Build general 2D frame-indifferent polynomial W(F) = W_hat(E(F)) with arbitrary anisotropic C and cubic tensor!
    c11, c12, c13, c22, c23, c33 = symbols("c11 c12 c13 c22 c23 c33", real=True)
    # Symmetric Voigt basis for 2x2 symmetric matrices: e11 -> (1,0,0), e22 -> (0,1,0), 2*e12 -> (0,0,1)
    def voigt2(E):
        return Matrix([E[0, 0], E[1, 1], 2 * E[0, 1]])
    C_voigt = Matrix([[c11, c12, c13], [c12, c22, c23], [c13, c23, c33]])
    # General cubic invariant in E (e.g. a*tr(E)^3 + b*tr(E^2)*tr(E) + d*E_11^3 + e*E_11*E_12^2)
    ca, cb, cd, ce = symbols("ca cb cd ce", real=True)
    def W_hat_2d(E):
        vE = voigt2(E)
        quad = Rational(1, 2) * (vE.T * C_voigt * vE)[0, 0]
        cub = (
            ca * E.trace() ** 3
            + cb * frob_dot(E, E) * E.trace()
            + cd * E[0, 0] ** 3
            + ce * E[0, 0] * E[0, 1] ** 2
        )
        return quad + cub

    def W_2d(F):
        return W_hat_2d(Rational(1, 2) * (F.T * F - eye(2)))

    F_2d = Matrix([[symbols(f"F{i}{j}") for j in range(2)] for i in range(2)])
    A_2d_dir = Matrix([[symbols(f"A{i}{j}") for j in range(2)] for i in range(2)])
    X_2d = Matrix([[symbols(f"X{i}{j}") for j in range(2)] for i in range(2)])
    Y_2d = Matrix([[symbols(f"Y{i}{j}") for j in range(2)] for i in range(2)])
    Z_2d = Matrix([[symbols(f"Z{i}{j}") for j in range(2)] for i in range(2)])

    P2_sym = Matrix([[diff(W_2d(F_2d), F_2d[i, j]) for j in range(2)] for i in range(2)])

    def P_2d(F):
        return P2_sym.subs({F_2d[i, j]: F[i, j] for i in range(2) for j in range(2)})

    def D2W_2d(F, A):
        eps = Symbol("eps_2d")
        return diff(P_2d(F + eps * A), eps).subs(eps, 0)

    def D3W_2d(F, A, B):
        eps1, eps2 = symbols("eps1_2d eps2_2d")
        return diff(diff(P_2d(F + eps1 * A + eps2 * B), eps1), eps2).subs({eps1: 0, eps2: 0})

    # Verify Kirchhoff symmetry P(F) F^T in Sym(2)
    P_F = P_2d(F_2d)
    check("sec2:kirchhoff P(F) F^T in Sym(2)", expand(skewm(P_F * F_2d.T)))

    # Verify eq:ring_kirch_d1: D^2 W(F)[A] F^T + P(F) A^T in Sym(2)
    d1_kirch = D2W_2d(F_2d, A_2d_dir) * F_2d.T + P_F * A_2d_dir.T
    check("sec2:eq:ring_kirch_d1 D^2W(F)[A]F^T + P(F)A^T in Sym(2)", expand(skewm(d1_kirch)))

    # Verify eq:ring_kirch_d2: D^3 W(F)[X, X] F^T + 2 D^2 W(F)[X] X^T in Sym(2)
    d2_kirch = D3W_2d(F_2d, X_2d, X_2d) * F_2d.T + 2 * D2W_2d(F_2d, X_2d) * X_2d.T
    check("sec2:eq:ring_kirch_d2 D^3W(F)[X,X]F^T + 2 D^2W(F)[X]X^T in Sym(2)", expand(skewm(d2_kirch)))

    # Verify eq:ring_D2W
    eps_x, eps_y = symbols("eps_x eps_y")
    E_F = Rational(1, 2) * (F_2d.T * F_2d - eye(2))
    # Use a general symmetric test matrix for D^2 W_hat(E)[sym(F^T X), sym(F^T Y)]
    E_sym = Matrix([[symbols("e00"), symbols("e01")], [symbols("e01"), symbols("e11")]])
    E_pert = E_sym + eps_x * symm(F_2d.T * X_2d) + eps_y * symm(F_2d.T * Y_2d)
    D2What_val = diff(diff(W_hat_2d(E_pert), eps_x), eps_y).subs({eps_x: 0, eps_y: 0, symbols("e00"): E_F[0,0], symbols("e01"): E_F[0,1], symbols("e11"): E_F[1,1]})
    # Wait: differentiate W_hat(E_F + eps_x H1 + eps_y H2) directly using fresh dummy matrix
    H1_s = symm(F_2d.T * X_2d)
    H2_s = symm(F_2d.T * Y_2d)
    D2What_val = diff(diff(W_hat_2d(E_F + eps_x * H1_s + eps_y * H2_s), eps_x), eps_y).subs({eps_x: 0, eps_y: 0})
    S_EF = Matrix([
        [diff(W_hat_2d(E_sym), E_sym[0, 0]), Rational(1, 2) * diff(W_hat_2d(E_sym), E_sym[0, 1])],
        [Rational(1, 2) * diff(W_hat_2d(E_sym), E_sym[0, 1]), diff(W_hat_2d(E_sym), E_sym[1, 1])],
    ]).subs({E_sym[0, 0]: E_F[0, 0], E_sym[0, 1]: E_F[0, 1], E_sym[1, 1]: E_F[1, 1]})
    lhs_D2W = frob_dot(D2W_2d(F_2d, X_2d), Y_2d)
    rhs_D2W = frob_dot(S_EF, X_2d.T * Y_2d) + D2What_val
    check("sec2:eq:ring_D2W exact Hessian identity", expand(lhs_D2W - rhs_D2W))

    # Verify eq:ring_D3W at F = I_2
    eps_z = Symbol("eps_z")
    def C_lin(E_in):
        return Matrix([
            [diff(W_hat_2d(E_in), E_in[0, 0]), Rational(1, 2) * diff(W_hat_2d(E_in), E_in[0, 1])],
            [Rational(1, 2) * diff(W_hat_2d(E_in), E_in[0, 1]), diff(W_hat_2d(E_in), E_in[1, 1])],
        ]).subs({E_in[0, 0]: E_in[0, 0], E_in[0, 1]: E_in[0, 1], E_in[1, 1]: E_in[1, 1]})

    def C_quad_only(M_in):
        vM = voigt2(M_in)
        res_v = C_voigt * vM
        return Matrix([[res_v[0], res_v[2]], [res_v[2], res_v[1]]])

    lhs_D3W = frob_dot(D3W_2d(eye(2), X_2d, Y_2d), Z_2d)
    D3What_0 = diff(
        diff(diff(W_hat_2d(eps_x * symm(X_2d) + eps_y * symm(Y_2d) + eps_z * symm(Z_2d)), eps_x), eps_y), eps_z
    ).subs({eps_x: 0, eps_y: 0, eps_z: 0})
    rhs_D3W = (
        frob_dot(C_quad_only(symm(X_2d)), symm(Y_2d.T * Z_2d))
        + frob_dot(C_quad_only(symm(Y_2d)), symm(Z_2d.T * X_2d))
        + frob_dot(C_quad_only(symm(Z_2d)), symm(X_2d.T * Y_2d))
        + D3What_0
    )
    check("sec2:eq:ring_D3W exact cubic structure at I_2", expand(lhs_D3W - rhs_D3W))

    # Verify B_13 e_3 == A_33 e_1 and E_eff minimization (lines 51-55)
    e1_2d = Matrix([1, 0])
    e3_2d = Matrix([0, 1])
    A33_2d = Matrix.hstack(
        C_quad_only(symm(e1_2d * e3_2d.T)) * e3_2d,
        C_quad_only(symm(e3_2d * e3_2d.T)) * e3_2d,
    )
    B13_2d = Matrix.hstack(
        C_quad_only(symm(e1_2d * e1_2d.T)) * e3_2d,
        C_quad_only(symm(e3_2d * e1_2d.T)) * e3_2d,
    )
    check("sec2:line51 B_13 e_3 == A_33 e_1", expand(B13_2d * e3_2d - A33_2d * e1_2d))
    b13 = B13_2d * e1_2d
    a_opt = -A33_2d.inv() * b13
    E_tot_opt = e1_2d * e1_2d.T + symm(a_opt * e3_2d.T)
    E_eff_min = simplify(frob_dot(C_quad_only(E_tot_opt), E_tot_opt))
    E_eff_formula = simplify(C_quad_only(e1_2d * e1_2d.T)[0, 0] - b13.dot(A33_2d.inv() * b13))
    check("sec2:line53 E_eff == C[e1 x e1]_11 - b13 . A33^-1 b13", simplify(E_eff_min - E_eff_formula))

    # Isotropic plane strain specialization: c11=c22=2*mu+lam, c12=lam, c33=mu, c13=c23=0
    mu_p, lam_p = symbols("mu_p lam_p", positive=True)
    iso_subs = {c11: 2 * mu_p + lam_p, c22: 2 * mu_p + lam_p, c12: lam_p, c33: mu_p, c13: 0, c23: 0}
    check(
        "sec2:line55 isotropic E_eff == 4 mu (mu + lam)/(2 mu + lam)",
        simplify(E_eff_formula.subs(iso_subs) - 4 * mu_p * (mu_p + lam_p) / (2 * mu_p + lam_p)),
    )

    # Verify hat_u_2 formula in sec2_ring.tex line 204:
    # uhat_2 = -1/2 (x_3^2 - 1/12) (kappa_0 - kappa) Rbar A33^-1 b13
    # In body frame (Rbar^T y), F_[1] = x_3 (kappa_0 - kappa) e1 x e1 + d_3 uhat_2 x e3
    # and P_[1] = C[F_[1]] must have P_[1],:,3 == 0 and int_{-1/2}^{1/2} uhat_2 dx_3 == 0.
    # Wait: (kappa_0 - kappa) is -K_{ss} = +1 * (-K_{ss}), wait: let's check sign of F_[1] in sec2_ring!
    # In sec2_ring: y_KL = gamma + h x_3 n, grad_h y_KL = (J_h^-1 (r1 + h x_3 (-kappa r1)), n)
    # = ((1 + h x_3 kappa_0 + O(h^2))(1 - h x_3 kappa) r1, n) = Rbar (I2 + h x_3 (kappa_0 - kappa) e1 x e1 + O(h^2))!
    # Yes! So F_[1],body = x_3 (kappa_0 - kappa) e1 x e1 + d_3 uhat_2 x e3!
    uhat2_body = -Rational(1, 2) * (x3**2 - Rational(1, 12)) * (kappa0 - kappa) * A33_2d.inv() * b13
    F_1_body = x3 * (kappa0 - kappa) * (e1_2d * e1_2d.T) + diff(uhat2_body, x3) * e3_2d.T
    P_1_body = C_quad_only(symm(F_1_body))
    check("sec2:line204 int_{-1/2}^{1/2} uhat_2 dx_3 == 0", simplify(integrate(uhat2_body, (x3, Rational(-1, 2), Rational(1, 2)))))
    check("sec2:line204 P_{[1],:,3} == 0 for uhat_2", simplify(P_1_body[:, 1]))

    # Also verify 3D Kirchhoff symmetry and its 1st/2nd directional derivatives
    F3_k = Matrix([[symbols(f"Fk_{i}{j}") for j in range(3)] for i in range(3)])
    A3_k = Matrix([[symbols(f"Ak_{i}{j}") for j in range(3)] for i in range(3)])
    X3_k = Matrix([[symbols(f"Xk_{i}{j}") for j in range(3)] for i in range(3)])
    c_k1, c_k2, c_k3 = symbols("c_k1 c_k2 c_k3", real=True)
    def W_3d_kirch(F):
        E = Rational(1, 2) * (F.T * F - eye(3))
        return c_k1 * frob_dot(E, E) + c_k2 * E.trace() ** 2 + c_k3 * (E * E * E).trace()
    P3_k_sym = Matrix([[diff(W_3d_kirch(F3_k), F3_k[i, j]) for j in range(3)] for i in range(3)])
    def P3_k(F):
        return P3_k_sym.subs({F3_k[i, j]: F[i, j] for i in range(3) for j in range(3)})
    def D2W3_k(F, A):
        ep = Symbol("ep_3d")
        return diff(P3_k(F + ep * A), ep).subs(ep, 0)
    def D3W3_k(F, A, B):
        ep1, ep2 = symbols("ep1_3d ep2_3d")
        return diff(diff(P3_k(F + ep1 * A + ep2 * B), ep1), ep2).subs({ep1: 0, ep2: 0})
    check("sec4:kirchhoff3d P(F) F^T in Sym(3)", expand(skewm(P3_k(F3_k) * F3_k.T)))
    check("sec4:kirchhoff3d D^2W(F)[A]F^T + P(F)A^T in Sym(3)", expand(skewm(D2W3_k(F3_k, A3_k) * F3_k.T + P3_k(F3_k) * A3_k.T)))
    check("sec4:kirchhoff3d D^3W(F)[X,X]F^T + 2 D^2W(F)[X]X^T in Sym(3)", expand(skewm(D3W3_k(F3_k, X3_k, X3_k) * F3_k.T + 2 * D2W3_k(F3_k, X3_k) * X3_k.T)))


# =============================================================================
# 3. sec4_cyl_smooth.tex & sec5_cyl_data.tex: Airy compatibility, Donnell-Airy
#    operator, T_Airy symbol, spatial shift, and initial 3D Poisson jet
# =============================================================================
def verify_sec4_sec5_airy_and_shift():
    print("\n=== Group 3: sec4_cyl_smooth.tex & sec5_cyl_data.tex ===")
    s, z, x3, h = symbols("s z x_3 h", real=True)
    E_Y = Symbol("E_Y", positive=True)
    nu = Symbol("nu", real=True)
    mu, lam = symbols("mu lam", positive=True)
    kappa = Function("kappa")(s)
    kappa0 = Function("kappa_0")(s)

    def curl_curl(S_mat):
        # curl curl S = d_z^2 S_ss - 2 d_s d_z S_sz + d_s^2 S_zz
        return diff(S_mat[0, 0], z, 2) - 2 * diff(diff(S_mat[0, 1], s), z) + diff(S_mat[1, 1], s, 2)

    def cof_hess(Phi):
        return Matrix([
            [diff(Phi, z, 2), -diff(diff(Phi, s), z)],
            [-diff(diff(Phi, s), z), diff(Phi, s, 2)],
        ])

    def C2_inv(N_mat):
        return ((1 + nu) * N_mat - nu * N_mat.trace() * eye(2)) / E_Y

    def C2_op(e_mat):
        return (E_Y / (1 - nu**2)) * ((1 - nu) * e_mat + nu * e_mat.trace() * eye(2))

    # 3.1 Airy compatibility identities (sec4 line 347)
    u_s = Function("u_s")(s, z)
    u_z = Function("u_z")(s, z)
    grad_u = Matrix([[diff(u_s, s), diff(u_s, z)], [diff(u_z, s), diff(u_z, z)]])
    def_u = symm(grad_u)
    check("sec4:line347 curl curl (def_tan u) == 0", expand(curl_curl(def_u)))

    Phi = Function("Phi")(s, z)
    N_Airy = cof_hess(Phi)
    div_N_Airy = Matrix([diff(N_Airy[0, 0], s) + diff(N_Airy[0, 1], z), diff(N_Airy[1, 0], s) + diff(N_Airy[1, 1], z)])
    check("sec4:line347 div_tan(cof grad^2 Phi) == 0", expand(div_N_Airy))

    A_Phi = -(diff(Phi, s, 2) + diff(Phi, z, 2))
    A2_Phi = -(diff(A_Phi, s, 2) + diff(A_Phi, z, 2))
    check(
        "sec4:line347 curl curl (C_2^-1[cof grad^2 Phi]) == (1/E_Y) A^2 Phi",
        simplify(curl_curl(C2_inv(N_Airy)) - A2_Phi / E_Y),
    )

    # 3.2 Donnell-Airy equation derivation (lines 347-356) on Fourier mode (ks, kz)
    ks, kz = symbols("k_s k_z", real=True)
    A_sym = ks**2 + kz**2
    w_hat = Symbol("w_hat")
    kap_bar_w = Symbol("K_w")  # Fourier mode of kappa * ubar_3 (for constant kappa check)
    # Check M^Don = -1/12 C2[grad^2 w] => -div div M^Don == D A^2 w
    w_fn = Function("w_fn")(s, z)
    hess_w = Matrix([[diff(w_fn, s, 2), diff(diff(w_fn, s), z)], [diff(diff(w_fn, s), z), diff(w_fn, z, 2)]])
    M_Don = -Rational(1, 12) * C2_op(hess_w)
    divdiv_M_Don = diff(M_Don[0, 0], s, 2) + 2 * diff(diff(M_Don[0, 1], s), z) + diff(M_Don[1, 1], z, 2)
    D_bend = E_Y / (12 * (1 - nu**2))
    Aw = -(diff(w_fn, s, 2) + diff(w_fn, z, 2))
    A2w = -(diff(Aw, s, 2) + diff(Aw, z, 2))
    check(
        "sec4:line353 -div_tan div_tan M^Don(w) == D A^2 w",
        simplify(-divdiv_M_Don - D_bend * A2w),
    )

    # Check the shear compliance tensor identity in line 324:
    # C2[symm grad_tan (div_tan M^Don(w))] == - E_Y' A M^Don(w), where E_Y' = E_Y / (1 - nu^2)
    div_M_Don = Matrix([diff(M_Don[0, 0], s) + diff(M_Don[0, 1], z), diff(M_Don[1, 0], s) + diff(M_Don[1, 1], z)])
    grad_div_M = Matrix([[diff(div_M_Don[0], s), diff(div_M_Don[0], z)], [diff(div_M_Don[1], s), diff(div_M_Don[1], z)]])
    lhs_sh = C2_op(symm(grad_div_M))
    A_M_Don = -(diff(M_Don, s, 2) + diff(M_Don, z, 2))
    E_Y_prime = E_Y / (1 - nu**2)
    check(
        "sec4:eq:shear_compliance C2[symm grad_tan(div_tan M^Don)] == -E_Y' A M^Don",
        simplify(lhs_sh + E_Y_prime * A_M_Don),
    )
    # Also check the x_3-moment integrals related to shear compliance (line 322):
    w_poiseuille = 6 * (Rational(1, 4) - x3**2)
    sigma_parab = Rational(3, 2) * (1 - 4 * x3**2)
    check(
        "sec4:line322 int 6(1/4 - x3^2) dx3 == 1 and int 6(1/4-x3^2)*3/2*(1-4x3^2) dx3 == 6/5",
        [
            integrate(w_poiseuille, (x3, Rational(-1, 2), Rational(1, 2))) - 1,
            integrate(w_poiseuille * sigma_parab, (x3, Rational(-1, 2), Rational(1, 2))) - Rational(6, 5),
        ],
    )

    # Check Phi_Don and N_ss^{Airy} sign and power (lines 349-354)
    # curl curl (- (1/h^2) K_w e_s x e_s) = -(1/h^2) d_z^2 K_w = +(k_z^2 / h^2) K_w
    Phi_Don_hat = (E_Y / h**2) * kz**2 / A_sym**2 * kap_bar_w
    check(
        "sec4:line349 (1/E_Y) A^2 Phi_Don == (k_z^2 / h^2) (kappa ubar_3)",
        simplify((A_sym**2 / E_Y) * Phi_Don_hat - (kz**2 / h**2) * kap_bar_w),
    )
    N_ss_Airy_hat = -kz**2 * Phi_Don_hat
    check(
        "sec4:line351 N_ss^{Airy,Don} == -(E_Y / h^2) k_z^4 A^{-2} (kappa ubar_3)",
        simplify(N_ss_Airy_hat + (E_Y / h**2) * kz**4 / A_sym**2 * kap_bar_w),
    )

    # 3.3 Order-0 multiplier T_Airy = k_z^2 A^{-2} curl curl (line 358)
    Sss, Ssz, Szz = symbols("S_ss S_sz S_zz", real=True)
    S_fourier = Matrix([[Sss, Ssz], [Ssz, Szz]]) * sp.exp(sp.I * (ks * s + kz * z))
    cc_S = simplify(curl_curl(S_fourier) / sp.exp(sp.I * (ks * s + kz * z)))
    T_Airy_sym = kz**2 / A_sym**2 * cc_S
    T_Airy_expected = kz**2 / (ks**2 + kz**2) ** 2 * (-(kz**2) * Sss + 2 * ks * kz * Ssz - ks**2 * Szz)
    check("sec4:line358 Fourier symbol of T_Airy", simplify(T_Airy_sym - T_Airy_expected))
    # Verify algebraic positivity of (ks^2 + kz^2)^2 - 2 |ks| |kz|^3 via SOS decomposition:
    # For x=|ks|>=0, y=|kz|>=0: (x^2+y^2)^2 - 2 x y^3 = x^4 + x^2 y^2 + y^2 (x - y)^2 >= 0!
    x_pos, y_pos = symbols("x_pos y_pos", nonnegative=True)
    check(
        "sec4:line358 (x^2+y^2)^2 - 2 x y^3 == x^4 + x^2 y^2 + y^2 (x-y)^2 >= 0",
        expand((x_pos**2 + y_pos**2) ** 2 - 2 * x_pos * y_pos**3 - (x_pos**4 + x_pos**2 * y_pos**2 + y_pos**2 * (x_pos - y_pos) ** 2)),
    )

    # 3.4 Airy stress interpolation identities (line 368)
    W_abs = Symbol("W_abs", positive=True)
    kz_p, ks_p, h_p = symbols("k_z k_s h", positive=True)
    A_p = ks_p**2 + kz_p**2
    X_abs = (kz_p**4 / h_p**2) * A_p ** (-2) * W_abs
    Y_abs = A_p**2 * W_abs
    lhs_interp1 = (kz_p**2 * ks_p**2) * W_abs / (h_p**2 * A_p**2)
    rhs_interp1 = (ks_p**2 / A_p) * (1 / (kz_p * sqrt(h_p))) * X_abs ** Rational(3, 4) * Y_abs ** Rational(1, 4)
    check("sec4:line368 |k_z^2 k_s^2| interpolation", simplify(lhs_interp1 - rhs_interp1))
    lhs_interp2 = (kz_p**3 * ks_p) * W_abs / (h_p**2 * A_p**2)
    rhs_interp2 = (ks_p / sqrt(A_p)) * (1 / (sqrt(kz_p) * h_p ** Rational(1, 4))) * X_abs ** Rational(7, 8) * Y_abs ** Rational(1, 8)
    check("sec4:line368 |k_z^3 k_s| interpolation", simplify(lhs_interp2 - rhs_interp2))

    # 3.5 Exact J_h-zero-mean split for x3-odd Piece-1 source (sec4 line 111)
    g_src = Symbol("g_src")
    Jh_s = 1 - h * x3 * kappa0
    f_odd = (x3 / h) * g_src
    f_reg = -(kappa0 / 12) * g_src
    f_zm = (x3 / h + kappa0 / 12) * g_src
    check("sec4:line111 f_odd == f_reg + f_zm", expand(f_odd - (f_reg + f_zm)))
    check(
        "sec4:line111 int_{-1/2}^{1/2} J_h f_zm dx3 == 0",
        simplify(integrate(Jh_s * f_zm, (x3, Rational(-1, 2), Rational(1, 2)))),
    )

    # 3.6 Spatial shift 3D matrix (sec4:prop:spatial_shift_cyl, line 184)
    w_s = Function("w_s")(s, z, x3)
    w_z = Function("w_z")(s, z, x3)
    w_3 = Function("w_3")(s, z, x3)
    wbar_s = Function("wbar_s")(s, z)
    wbar_3 = Function("wbar_3")(s, z)
    w_vec = Matrix([w_s, w_z, w_3])
    wtilde_s = w_s - wbar_s
    wtilde_3 = w_3 - wbar_3
    P_asw3 = Function("P_asw3")(s, z)
    kprime = diff(kappa, s)
    mismatch_s = (kprime / kappa) * wbar_3 - P_asw3
    psi_s_3 = -P_asw3
    phi_s_s = -diff(psi_s_3, s) - kprime * wbar_s
    phi_s_z = -diff(psi_s_3, z)
    Psi_s_vec = Matrix([0, 0, psi_s_3]) + h * x3 * Matrix([phi_s_s, phi_s_z, 0])
    A_s_1 = Matrix([[0, 0, -kappa], [0, 0, 0], [kappa, 0, 0]])
    Dh_Psi_s = Matrix.hstack((diff(Psi_s_vec, s) + A_s_1 * Psi_s_vec) / Jh_s, diff(Psi_s_vec, z), diff(Psi_s_vec, x3) / h)
    M_s_shift = Matrix.hstack(diff(A_s_1, s) * w_vec / Jh_s, zeros(3, 1), zeros(3, 1))
    mat_184 = expand((Dh_Psi_s + M_s_shift) * Jh_s)
    expected_184 = Matrix([
        [-kappa * mismatch_s - kprime * wtilde_3 + h * x3 * diff(phi_s_s, s), h * x3 * Jh_s * diff(phi_s_s, z), Jh_s * phi_s_s],
        [h * x3 * diff(phi_s_z, s), h * x3 * Jh_s * diff(phi_s_z, z), Jh_s * phi_s_z],
        [-phi_s_s + kprime * wtilde_s + h * x3 * kappa * phi_s_s, -Jh_s * phi_s_z, 0],
    ])
    check("sec4:line184 (D_h Psi_s + (J_h^{-1} d_s A_s w,0,0)) J_h", simplify(mat_184 - expected_184))

    # 3.7 3D initial Cosserat Poisson jet cancellation (sec5 lines 80-83)
    # Leading linear stress at F = I_3 + h (H_tan + n_tilt x e_3) must have P_{:,3}^{(0)} == 0!
    eta_s = Function("eta_s")(s, z)
    eta_z = Function("eta_z")(s, z)
    eta_3 = Function("eta_3")(s, z)
    e_mem = symm(Matrix([[diff(eta_s, s), diff(eta_s, z)], [diff(eta_z, s), diff(eta_z, z)]])) - kappa * eta_3 * Matrix([[1, 0], [0, 0]])
    nu_lam = lam / (2 * (mu + lam))
    n_tilde_3d = Matrix([-(diff(eta_3, s) + kappa * eta_s), -diff(eta_3, z), 0])
    n3_Poiss = -(nu_lam / (1 - nu_lam)) * e_mem.trace()
    # Linearized gradient H_0 = (D_s^{A} eta, d_z eta, n_tilde_3d + n3_Poiss e_3)
    H0_jet = Matrix([
        [diff(eta_s, s) - kappa * eta_3, diff(eta_s, z), n_tilde_3d[0]],
        [diff(eta_z, s), diff(eta_z, z), n_tilde_3d[1]],
        [diff(eta_3, s) + kappa * eta_s, diff(eta_3, z), n3_Poiss],
    ])
    sig_jet = 2 * mu * symm(H0_jet) + lam * H0_jet.trace() * eye(3)
    check(
        "sec5:lines80-83 O(h^0) normal stress C_3[H_0]_{:,3} == 0",
        simplify(sig_jet[:, 2]),
    )


# =============================================================================
# 4. sec2_ring.tex & sec5_cyl_data.tex: Degree-7 Hermite 32 jet conditions
# =============================================================================
def verify_degree7_hermite():
    print("\n=== Group 4: Degree-7 Hermite 32 Jet Conditions ===")
    x3 = Symbol("x_3", real=True)

    # Form A from sec2_ring.tex eq:ring_hermite_poly (lines 608-609)
    chi1_p_sec2 = Rational(1, 64) * (2 * x3 - 1) * (2 * x3 + 1) ** 4 * (20 * x3**2 - 28 * x3 + 11)
    chi3_p_sec2 = Rational(1, 768) * (2 * x3 - 1) ** 3 * (2 * x3 + 1) ** 4

    # Form B from sec5_cyl_data.tex (lines 98-99)
    chi1_p_sec5 = (x3 + Rational(1, 2)) ** 4 * (x3 - Rational(1, 2)) * (
        1 - 4 * (x3 - Rational(1, 2)) + 10 * (x3 - Rational(1, 2)) ** 2
    )
    chi3_p_sec5 = Rational(1, 6) * (x3 + Rational(1, 2)) ** 4 * (x3 - Rational(1, 2)) ** 3

    check("hermite: sec2 chi_1^+ == sec5 chi_1^+", simplify(chi1_p_sec2 - chi1_p_sec5))
    check("hermite: sec2 chi_3^+ == sec5 chi_3^+", simplify(chi3_p_sec2 - chi3_p_sec5))

    chi1_m = -chi1_p_sec2.subs(x3, -x3)
    chi3_m = -chi3_p_sec2.subs(x3, -x3)

    basis = {("+", 1): chi1_p_sec2, ("+", 3): chi3_p_sec2, ("-", 1): chi1_m, ("-", 3): chi3_m}
    for key, poly in basis.items():
        check(f"hermite: degree(chi_{key[1]}^{key[0]}) == 7", sp.Poly(poly, x3).degree() == 7)

    # All 32 jet conditions: d_3^j chi_m^sigma(tau/2) == delta_{j,m} delta_{sigma,tau}
    pts = {"+": Rational(1, 2), "-": Rational(-1, 2)}
    count = 0
    all_ok = True
    for sigma, m in [("+", 1), ("+", 3), ("-", 1), ("-", 3)]:
        poly = basis[(sigma, m)]
        for tau, pt in pts.items():
            for j in range(4):
                val = simplify(diff(poly, x3, j).subs(x3, pt))
                target = 1 if (j == m and sigma == tau) else 0
                ok = val == target
                if not ok:
                    all_ok = False
                    print(f"  FAIL: d^{j} chi_{m}^{sigma}({pt}) = {val}, expected {target}")
                count += 1
    check(f"hermite: all {count} jet conditions d_3^j chi_m^sigma(tau/2) == delta_jm delta_sigma_tau", all_ok)


# =============================================================================
# 5. sec6_rigid_and_obstructions.tex: Cartan identity, K<0 cone speed,
#    Saint-Venant/Airy membrane symbol, and Williams 90-deg corner equation
# =============================================================================
def verify_sec6_rigid_and_obstructions():
    print("\n=== Group 5: sec6_rigid_and_obstructions.tex ===")
    t, u1, u2 = symbols("t u_1 u_2", real=True)

    # 5.1 Cartan zero-curvature identity (eq:cartan_nablaA):
    # Test on any smooth family of SO(3) matrices R(t, u1, u2) via ZYZ Euler angles
    phi = Function("phi")(t, u1, u2)
    th = Function("th")(t, u1, u2)
    psi = Function("psi")(t, u1, u2)
    Rz1 = Matrix([[cos(phi), -sin(phi), 0], [sin(phi), cos(phi), 0], [0, 0, 1]])
    Ry = Matrix([[cos(th), 0, sin(th)], [0, 1, 0], [-sin(th), 0, cos(th)]])
    Rz2 = Matrix([[cos(psi), -sin(psi), 0], [sin(psi), cos(psi), 0], [0, 0, 1]])
    R_gen = Rz1 * Ry * Rz2
    Omega_gen = trigsimp(R_gen.T * diff(R_gen, t))
    A_eul = trigsimp(diff(R_gen, t) * R_gen.T)
    W_1 = trigsimp(R_gen.T * diff(R_gen, u1))
    lhs_cartan = trigsimp(R_gen.T * diff(A_eul, u1) * R_gen)
    rhs_comm = trigsimp(diff(Omega_gen, u1) + (W_1 * Omega_gen - Omega_gen * W_1))
    rhs_dtW = trigsimp(diff(W_1, t))
    check("sec6:line143 R^T (d_alpha A) R == d_alpha Omega + [W_alpha, Omega]", lhs_cartan - rhs_comm)
    check("sec6:line143 R^T (d_alpha A) R == d_t W_alpha", lhs_cartan - rhs_dtW)

    # 5.2 Moving asymptotic cones on K<0 shells (eq:Kneg_cone_speed)
    a, b = symbols("a b", positive=True)
    p, q, r = symbols("p q r", real=True)
    # det(II_y) = K is time-independent => a r - b p = 0 => r = b p / a
    dII = Matrix([[p, q], [q, b * p / a]])
    cof_dII = Matrix([[dII[1, 1], -dII[0, 1]], [-dII[1, 0], dII[0, 0]]])
    k_plus = Matrix([sqrt(a), sqrt(b)])
    k_minus = Matrix([sqrt(a), -sqrt(b)])
    speed_plus = simplify((k_plus.T * cof_dII * k_plus)[0, 0])
    speed_minus = simplify((k_minus.T * cof_dII * k_minus)[0, 0])
    check("sec6:eq:Kneg_cone_speed k_+ . cof(d_t II) k_+ == 2 b p - 2 q sqrt(a b)", speed_plus - (2 * b * p - 2 * q * sqrt(a * b)))
    check("sec6:eq:Kneg_cone_speed k_- . cof(d_t II) k_- == 2 b p + 2 q sqrt(a b)", speed_minus - (2 * b * p + 2 * q * sqrt(a * b)))
    sol_null = sp.solve([speed_plus, speed_minus], [p, q])
    check("sec6:eq:Kneg_cone_speed simultaneous vanishing forces p=q=0", sol_null[p] == 0 and sol_null[q] == 0)

    # 5.3 Saint-Venant/Airy membrane minimization (eq:turning_ode, line 186)
    k1, k2, kap, v3_hat = symbols("k_1 k_2 kappa v3_hat", real=True)
    E11, E12, E22 = symbols("E_11 E_12 E_22", real=True)
    E_Y, nu_P = symbols("E_Y nu_P", real=True)
    # Membrane tensor E = sym(grad_tan v) - kappa v3 e1 x e1 in Fourier mode (k1, k2):
    # -k2^2 E11 + 2 k1 k2 E12 - k1^2 E22 = k2^2 kappa v3_hat
    # Minimize Q2(E) = E_Y/(1 - nu_P^2) * (E11^2 + E22^2 + 2 nu_P E11 E22 + 2(1 - nu_P) E12^2)
    # subject to compatibility constraint
    constraint = -k2**2 * E11 + 2 * k1 * k2 * E12 - k1**2 * E22 - k2**2 * kap * v3_hat
    E22_sub = sp.solve(constraint, E22)[0]
    Q2 = (E_Y / (1 - nu_P**2)) * (E11**2 + E22**2 + 2 * nu_P * E11 * E22 + 2 * (1 - nu_P) * E12**2)
    Q2_red = Q2.subs(E22, E22_sub)
    stat_pts = sp.solve([diff(Q2_red, E11), diff(Q2_red, E12)], [E11, E12])
    Q2_min = factor_val = simplify(Q2_red.subs(stat_pts))
    expected_Q2_min = E_Y * (k2**4 / (k1**2 + k2**2) ** 2) * kap**2 * v3_hat**2
    check("sec6:line186 min Q_2(E) == E_Y k_2^4/(k_1^2+k_2^2)^2 kappa^2 v3^2", simplify(Q2_min - expected_Q2_min))

    # 5.4 Williams / Dempsey-Sinclair 90-deg corner equation (eq:williams_eq, line 229)
    alpha, nuP = symbols("alpha nu_P", real=True)
    kap_kol = 3 - 4 * nuP
    det_cond = (kap_kol**2 + 1 + 2 * kap_kol * cos(pi * alpha)) - 4 * alpha**2
    williams_lhs = (3 - 4 * nuP) * sin(pi * alpha / 2) ** 2 + alpha**2 - 4 * (1 - nuP) ** 2
    check(
        "sec6:eq:williams_eq det_cond == -4 * ((3-4*nu_P)sin^2(pi*alpha/2) + alpha^2 - 4(1-nu_P)^2)",
        trigsimp(det_cond + 4 * williams_lhs),
    )
    # Check numerical roots at nu_P = 0.30 and nu_P -> 0.5^-
    root_030 = sp.nsolve(williams_lhs.subs(nuP, Rational(3, 10)), alpha, 0.71)
    root_050 = sp.nsolve(williams_lhs.subs(nuP, Rational(1, 2)), alpha, 0.59)
    check("sec6:line214 alpha_corner(0.30) == 0.71117...", abs(float(root_030) - 0.71117) < 1e-4)
    check("sec6:line229 alpha_corner(0.5^-) == 0.59461...", abs(float(root_050) - 0.59461) < 1e-4)


def main():
    verify_sec3_cyl_energy()
    verify_sec2_ring()
    verify_sec4_sec5_airy_and_shift()
    verify_degree7_hermite()
    verify_sec6_rigid_and_obstructions()

    total = len(RESULTS)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = total - passed
    print(f"\n=== SUMMARY: {passed}/{total} checks PASS, {failed} FAIL ===")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
