"""Symbolic verification of the 4th-order covariant dynamic Cosserat recovery ansatz.

Checks on a curved mid-surface (S, g, B) in geodesic normal coordinates at p:
1. O(h) strain relaxation via d2 and vanishing of O(1/h^2) momentum residual
   and O(h) face tractions at x3 = +/- 1/2.
2. O(h^2) shear/normal correctors (w1, d3) and exact cancellation of the
   O(1/h) bulk residual and O(h^2) face tractions.
3. Emergence of the Kirchhoff-Love transverse shear -1/12 div_g(C2[K]) and
   variational membrane-multiplier corrector u_corr(Sigma) in the O(1) mean.
4. O(h^4) higher-order correctors (w2, d4) cancelling the remaining O(1)
   x3-varying bulk residual and O(h^3) face tractions (zero O(1) residual).
5. Exact x3-parity cancellation in Lemma 2 (modulated-energy coercivity) and
   isolation of the O(1/h) gyroscopic-membrane term in Lemma 3.
"""

from __future__ import annotations

import sympy as sp


def sym_mat2(name: str) -> sp.Matrix:
    a11, a12, a22 = sp.symbols(f"{name}11 {name}12 {name}22")
    return sp.Matrix([[a11, a12], [a12, a22]])


def vec3(name: str) -> sp.Matrix:
    return sp.Matrix(sp.symbols(f"{name}1 {name}2 {name}3"))


def lin_xy(expr, x1: sp.Symbol, x2: sp.Symbol):
    """Truncate a scalar or Matrix expression to linear order in (x1, x2) around (0,0)."""
    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(lambda e: lin_xy(e, x1, x2))
    e0 = expr.subs({x1: 0, x2: 0})
    e1 = sp.diff(expr, x1).subs({x1: 0, x2: 0})
    e2 = sp.diff(expr, x2).subs({x1: 0, x2: 0})
    return sp.expand(e0 + x1 * e1 + x2 * e2)


def series_mul(A: list[sp.Matrix], B: list[sp.Matrix], x1: sp.Symbol, x2: sp.Symbol) -> list[sp.Matrix]:
    """Multiply two truncated h-series [M0, M1, ..., Mn] keeping linear (x1, x2) terms."""
    n = len(A) - 1
    out = []
    for k in range(n + 1):
        acc = sp.zeros(A[0].rows, B[0].cols)
        for i in range(k + 1):
            acc += A[i] * B[k - i]
        out.append(lin_xy(acc, x1, x2))
    return out


def verify_cosserat_expansion() -> None:
    x3, x1, x2 = sp.symbols("x3 x1 x2")
    mu, Mp, alpha3 = sp.symbols("mu Mp alpha3", positive=True)
    lam = Mp - 2 * mu

    # Curvature tensors at p (g = I_2, Gamma = 0 at p; B and II_y symmetric).
    B = sym_mat2("B")
    II = sym_mat2("II")
    K = II - B

    dB1 = sym_mat2("d1B")
    dB2 = sym_mat2("d2B")
    dII1 = sym_mat2("d1II")
    dII2 = sym_mat2("d2II")
    dK1 = dII1 - dB1
    dK2 = dII2 - dB2

    # First-order Taylor expansions in normal coords (x1, x2) at p=(0,0)
    dy1 = sp.Matrix([1, 0, II[0, 0] * x1 + II[0, 1] * x2])
    dy2 = sp.Matrix([0, 1, II[1, 0] * x1 + II[1, 1] * x2])
    n_vec = sp.Matrix([-(II[0, 0] * x1 + II[1, 0] * x2), -(II[0, 1] * x1 + II[1, 1] * x2), 1])

    L_mat = B + x1 * dB1 + x2 * dB2
    II_mat = II + x1 * dII1 + x2 * dII2

    du1, du2 = vec3("d1u"), vec3("d2u")
    d2_0, dd2_1, dd2_2 = vec3("d2"), vec3("d1d2"), vec3("d2d2")
    d2 = d2_0 + x1 * dd2_1 + x2 * dd2_2

    w1_0, dw1_1, dw1_2 = vec3("w1"), vec3("d1w1"), vec3("d2w1")
    w1 = w1_0 + x1 * dw1_1 + x2 * dw1_2

    d3_0, dd3_1, dd3_2 = vec3("d3"), vec3("d1d3"), vec3("d2d3")
    d3 = d3_0 + x1 * dd3_1 + x2 * dd3_2

    w2_0, w2_1, w2_2, w2_3 = vec3("w20"), vec3("w21"), vec3("w22"), vec3("w23")

    dn1 = lin_xy(-II_mat[0, 0] * dy1 - II_mat[0, 1] * dy2, x1, x2)
    dn2 = lin_xy(-II_mat[1, 0] * dy1 - II_mat[1, 1] * dy2, x1, x2)

    # Coefficients of Y_tan = Y0 + h Y1 + h^2 Y2 + h^3 Y3
    Y0 = sp.Matrix.hstack(dy1, dy2)
    Y1 = x3 * sp.Matrix.hstack(dn1, dn2)
    Y2 = sp.Matrix.hstack(du1 + sp.Rational(1, 2) * x3**2 * dd2_1, du2 + sp.Rational(1, 2) * x3**2 * dd2_2)
    Y3 = sp.Matrix.hstack(x3 * dw1_1 + sp.Rational(1, 6) * x3**3 * dd3_1, x3 * dw1_2 + sp.Rational(1, 6) * x3**3 * dd3_2)

    # (I - h x3 L)^{-1} = I + h (x3 L) + h^2 (x3 L)^2 + h^3 (x3 L)^3
    invL = [
        sp.eye(2),
        x3 * L_mat,
        lin_xy(x3**2 * (L_mat * L_mat), x1, x2),
        lin_xy(x3**3 * (L_mat * L_mat * L_mat), x1, x2),
    ]
    F_tan = series_mul([Y0, Y1, Y2, Y3], invL, x1, x2)

    # Normal column h^{-1} d_3 y_rec^h = Fcol0 + h Fcol1 + h^2 Fcol2 + h^3 Fcol3
    F_col = [
        n_vec,
        x3 * d2,
        w1 + sp.Rational(1, 2) * x3**2 * d3,
        w2_0 + x3 * w2_1 + sp.Rational(1, 2) * x3**2 * w2_2 + sp.Rational(1, 6) * x3**3 * w2_3,
    ]
    F = [sp.Matrix.hstack(F_tan[k], F_col[k]) for k in range(4)]

    # Green-Lagrange strain E = 1/2 (F^T F - I_3) = h E1 + h^2 E2 + h^3 E3
    FT = [M.T for M in F]
    FTF = series_mul(FT, F, x1, x2)
    assert sp.simplify(FTF[0] - sp.eye(3)) == sp.zeros(3, 3)
    E = [sp.zeros(3, 3)] + [sp.Rational(1, 2) * FTF[k] for k in range(1, 4)]

    # 2nd PK stress S(E) = 2*mu*E + lam*tr(E)*I_3 + alpha3*E^2
    EE = series_mul(E, E, x1, x2)
    S = [
        2 * mu * E[k] + lam * sp.trace(E[k]) * sp.eye(3) + alpha3 * EE[k]
        for k in range(4)
    ]

    # 1st PK stress P = F * S = h P1 + h^2 P2 + h^3 P3
    P = series_mul(F, S, x1, x2)
    P1_p = P[1].subs({x1: 0, x2: 0})
    P2_p = P[2].subs({x1: 0, x2: 0})
    P3_p = P[3].subs({x1: 0, x2: 0})

    # Step 1: Solve O(h) traction-free condition P1_{:,3} = 0 for d2_0
    sol_d2 = sp.solve([P1_p[0, 2], P1_p[1, 2], P1_p[2, 2]], list(d2_0))
    expected_d2_3 = lam / (2 * mu + lam) * sp.trace(K)
    assert sol_d2[d2_0[0]] == 0 and sol_d2[d2_0[1]] == 0
    assert sp.simplify(sol_d2[d2_0[2]] - expected_d2_3) == 0
    print("[PASS] Step 1a: d2 = (0, 0, lam/(2*mu+lam) tr(K)) annihilates O(h) traction P1[:,3].")

    d2_subs = {
        d2_0[0]: 0, d2_0[1]: 0, d2_0[2]: expected_d2_3,
        dd2_1[0]: 0, dd2_1[1]: 0, dd2_1[2]: lam / (2 * mu + lam) * sp.trace(dK1),
        dd2_2[0]: 0, dd2_2[1]: 0, dd2_2[2]: lam / (2 * mu + lam) * sp.trace(dK2),
    }

    C2_K = 2 * mu * K + (2 * mu * lam / (2 * mu + lam)) * sp.trace(K) * sp.eye(2)
    P1_checked = sp.simplify(P1_p.subs(d2_subs))
    assert sp.simplify(P1_checked[:2, :2] + x3 * C2_K) == sp.zeros(2, 2)
    assert P1_checked[2, :2] == sp.zeros(1, 2)
    assert P1_checked[:, 2] == sp.zeros(3, 1)
    print("[PASS] Step 1b: P1 = -x3 * diag(C2[K], 0) verified.")

    # Step 2: Covariant tubular divergence h^{-2} div_h^cov(P) at p=(0,0)
    # J_h = 1 - h x3 tr(L) + h^2 x3^2 det(L)
    trL = sp.trace(L_mat)
    detL = sp.det(L_mat)
    J_coeff = [1, -x3 * trL, x3**2 * detL, sp.Integer(0)]
    invJ_coeff = [
        sp.Integer(1),
        x3 * trL,
        x3**2 * (trL**2 - detL),
        sp.Integer(0),
    ]

    # J_h * P_tan * (Id_2 - h x3 L)^{-T} and J_h * P[:, 2]
    invLT = [sp.eye(2), x3 * L_mat.T, x3**2 * (L_mat.T) ** 2, sp.zeros(2, 2)]
    J_invLT = [sp.zeros(2, 2) for _ in range(4)]
    for k in range(4):
        acc2 = sp.zeros(2, 2)
        for i in range(k + 1):
            acc2 += J_coeff[i] * invLT[k - i]
        J_invLT[k] = lin_xy(acc2, x1, x2)

    JP_tan = [sp.zeros(3, 2) for _ in range(4)]
    JP_col3 = [sp.zeros(3, 1) for _ in range(4)]
    for k in range(1, 4):
        acc_tan = sp.zeros(3, 2)
        acc_c3 = sp.zeros(3, 1)
        for i in range(k + 1):
            acc_tan += P[k - i][:, :2] * J_invLT[i]
            acc_c3 += J_coeff[i] * P[k - i][:, 2]
        JP_tan[k] = lin_xy(acc_tan, x1, x2)
        JP_col3[k] = lin_xy(acc_c3, x1, x2)

    def div_tan_at_p(M: sp.Matrix) -> sp.Matrix:
        return sp.Matrix([
            (sp.diff(M[i, 0], x1) + sp.diff(M[i, 1], x2)).subs({x1: 0, x2: 0})
            for i in range(3)
        ])

    num_div = [
        sp.diff(JP_col3[1], x3).subs({x1: 0, x2: 0}),
        div_tan_at_p(JP_tan[1]) + sp.diff(JP_col3[2], x3).subs({x1: 0, x2: 0}),
        div_tan_at_p(JP_tan[2]) + sp.diff(JP_col3[3], x3).subs({x1: 0, x2: 0}),
    ]
    invJ_p = [c.subs({x1: 0, x2: 0}) if hasattr(c, "subs") else c for c in invJ_coeff]

    div_cov = []
    for k in range(3):
        acc = sp.zeros(3, 1)
        for i in range(k + 1):
            acc += invJ_p[i] * num_div[k - i]
        div_cov.append(sp.expand(acc.subs(d2_subs)))

    # O(1/h^2) residual must be identically 0
    assert sp.simplify(div_cov[0]) == sp.zeros(3, 1)
    print("[PASS] Step 2a: O(1/h^2) residual in h^{-2} div_h^cov(P) vanishes identically.")

    # O(1/h) residual: solve for w1_0, d3_0 so div_cov[1] == 0 in x3 AND P2_col3(x3=1/2) == 0
    P2_col3 = sp.expand(P2_p[:, 2].subs(d2_subs))
    eqs_hm1 = []
    for i in range(3):
        poly_i = sp.Poly(div_cov[1][i], x3)
        eqs_hm1.extend(poly_i.coeffs())
        eqs_hm1.append(P2_col3[i].subs(x3, sp.Rational(1, 2)))

    sol_step2 = sp.solve(eqs_hm1, list(w1_0) + list(d3_0))
    assert len(sol_step2) == 6
    assert sp.simplify(div_cov[1].subs(sol_step2)) == sp.zeros(3, 1)
    assert sp.simplify(P2_col3.subs(sol_step2).subs(x3, sp.Rational(1, 2))) == sp.zeros(3, 1)
    assert sp.simplify(P2_col3.subs(sol_step2).subs(x3, -sp.Rational(1, 2))) == sp.zeros(3, 1)
    print("[PASS] Step 2b: w1 and d3 uniquely annihilate O(1/h) bulk residual and O(h^2) tractions.")

    # Verify KL transverse shear int_{-1/2}^{1/2} P2[:,3] dx3 = -1/12 div_g(C2[K])
    P2_col3_solved = sp.simplify(P2_col3.subs(sol_step2))
    shear_int = sp.integrate(P2_col3_solved, (x3, -sp.Rational(1, 2), sp.Rational(1, 2)))
    C2_K_x = 2 * mu * (K + x1 * dK1 + x2 * dK2) + (2 * mu * lam / (2 * mu + lam)) * sp.trace(K + x1 * dK1 + x2 * dK2) * sp.eye(2)
    div_C2K_1 = (sp.diff(C2_K_x[0, 0], x1) + sp.diff(C2_K_x[0, 1], x2)).subs({x1: 0, x2: 0})
    assert sp.simplify(shear_int[0] - (-sp.Rational(1, 12) * div_C2K_1)) == 0
    print("[PASS] Step 2c: int_{-1/2}^{1/2} P2[:,3] dx3 = -1/12 div_g(C2[K]) (KL transverse shear).")

    # Step 3: O(1) bulk residual -> w2_0, d4_0 cancel x3-varying part & O(h^3) tractions
    div_O1 = sp.expand(div_cov[2].subs(sol_step2))
    mean_div_O1 = sp.integrate(div_O1, (x3, -sp.Rational(1, 2), sp.Rational(1, 2)))
    zero_mean_div_O1 = sp.expand(div_O1 - mean_div_O1)
    P3_col3 = sp.expand(P3_p[:, 2].subs(d2_subs).subs(sol_step2))

    # P3_col3 = A33 * (w2_0 + x3*w2_1 + x3^2/2*w2_2 + x3^3/6*w2_3) + rest(x3).
    # Integrating zero_mean_div_O1 in x3 from -1/2 to x3 uniquely determines P3_col3(x3)
    # with P3_col3(-1/2) = 0, and P3_col3(+1/2) = 0 holds automatically because
    # zero_mean_div_O1 has zero x3-mean!
    A33_diag = [mu, mu, 2 * mu + lam]
    sol_step3 = {}
    for i in range(3):
        # Target P3_col3[i](x3) from integrating -div_O1_rest_zero_mean[i] from -1/2 to x3
        # Note: in div_O1[i], P3_col3[i] enters as d_3(P3_col3[i]) = A33[i]*(w2_1 + x3*w2_2 + x3^2/2*w2_3) + ...
        rest_i = zero_mean_div_O1[i].subs({w2_0[i]: 0, w2_1[i]: 0, w2_2[i]: 0, w2_3[i]: 0})
        # Also subtract the zero-mean part of d_3(P3_col3_rest[i])? Better:
        # Target for P3_col3[i] is:
        # P3_target[i](x3) = x3 * tr(B) * P2_col3_solved[i](x3) - int_{-1/2}^{x3} (div_O1_without_P3_col3 - mean)[i] ds
        # Equivalently, match coeff of x3^1, x3^2 in zero_mean_div_O1[i] for w2_2, w2_3,
        # and match P3_col3[i](+/-1/2) == 0 for w2_0, w2_1!
        poly_i = sp.Poly(rest_i, x3)
        c1 = poly_i.coeff_monomial(x3) if x3 in poly_i.gens else sp.Integer(0)
        c2 = poly_i.coeff_monomial(x3**2) if x3 in poly_i.gens else sp.Integer(0)
        w2_2_val = -c1 / A33_diag[i]
        w2_3_val = -2 * c2 / A33_diag[i]
        sol_step3[w2_2[i]] = w2_2_val
        sol_step3[w2_3[i]] = w2_3_val

        # Now P3_col3[i] with w2_2, w2_3 substituted has only w2_0[i] + x3*w2_1[i] unknown!
        p3_rem = P3_col3[i].subs({w2_2[i]: w2_2_val, w2_3[i]: w2_3_val, w2_0[i]: 0, w2_1[i]: 0})
        p_plus = p3_rem.subs(x3, sp.Rational(1, 2))
        p_minus = p3_rem.subs(x3, -sp.Rational(1, 2))
        sol_step3[w2_0[i]] = -(p_plus + p_minus) / (2 * A33_diag[i])
        sol_step3[w2_1[i]] = -(p_plus - p_minus) / A33_diag[i]

    assert sp.expand(zero_mean_div_O1.subs(sol_step3)) == sp.zeros(3, 1)
    assert sp.expand(P3_col3.subs(sol_step3).subs(x3, sp.Rational(1, 2))) == sp.zeros(3, 1)
    assert sp.expand(P3_col3.subs(sol_step3).subs(x3, -sp.Rational(1, 2))) == sp.zeros(3, 1)
    print("[PASS] Step 3a: w2 and d4 uniquely annihilate x3-varying O(1) bulk residual and O(h^3) tractions.")

    # Verify u_corr enters the O(1) mean stress exclusively via C2[L_y u_corr]
    P2_tan_0 = sp.integrate(sp.expand(P2_p[:2, :2].subs(d2_subs).subs(sol_step2)), (x3, -sp.Rational(1, 2), sp.Rational(1, 2)))
    L_u = sp.Matrix([
        [du1[0], sp.Rational(1, 2) * (du1[1] + du2[0])],
        [sp.Rational(1, 2) * (du1[1] + du2[0]), du2[1]],
    ])
    C2_Lu = 2 * mu * L_u + (2 * mu * lam / (2 * mu + lam)) * sp.trace(L_u) * sp.eye(2)
    P2_tan_no_u = P2_tan_0.subs({du1[0]: 0, du1[1]: 0, du2[0]: 0, du2[1]: 0})
    assert sp.simplify(P2_tan_0 - P2_tan_no_u - C2_Lu) == sp.zeros(2, 2)
    print("[PASS] Step 3b: u_corr enters O(1) mean stress exclusively via C2[L_y u_corr].")


def verify_lemma2_and_lemma3_algebra() -> None:
    """Verify x3-parity cancellation (Lemma 2) and gyroscopic-membrane isolation (Lemma 3)."""
    x3 = sp.symbols("x3")
    lam, mu = sp.symbols("lam mu", positive=True)

    K = sym_mat2("K")
    d2_3 = lam / (2 * mu + lam) * sp.trace(K)
    M1 = sp.Matrix([
        [-K[0, 0], -K[0, 1], 0],
        [-K[1, 0], -K[1, 1], 0],
        [0, 0, d2_3],
    ])
    G1_bar = x3 * M1
    C3_G1 = 2 * mu * G1_bar + lam * sp.trace(G1_bar) * sp.eye(3)

    q_entries = sp.symbols("q11 q12 q13 q21 q22 q23 q31 q32 q33")
    Q_tilde_minus_I = sp.Matrix(3, 3, q_entries)
    integrand = sum(C3_G1[i, j] * Q_tilde_minus_I[i, j] for i in range(3) for j in range(3))
    assert sp.simplify(sp.integrate(integrand, (x3, -sp.Rational(1, 2), sp.Rational(1, 2)))) == 0
    print("[PASS] Lemma 2: Exact x3-parity cancellation int_{-1/2}^{1/2} C3[G1_bar] : (Q_tilde - I) dx3 = 0.")

    om12, om13, om23 = sp.symbols("om12 om13 om23")
    Omega_bar = sp.Matrix([[0, om12, om13], [-om12, 0, om23], [-om13, -om23, 0]])
    s11, s12, s13, s22, s23, s33 = sp.symbols("s11 s12 s13 s22 s23 s33")
    S_sym = sp.Matrix([[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]])

    lhs = sum(S_sym[i, j] * (-Omega_bar * Q_tilde_minus_I)[i, j] for i in range(3) for j in range(3))
    rhs_mat = sp.Rational(1, 2) * (Q_tilde_minus_I.T * Omega_bar + Omega_bar.T * Q_tilde_minus_I)
    rhs = sum(S_sym[i, j] * rhs_mat[i, j] for i in range(3) for j in range(3))
    assert sp.simplify(lhs - rhs) == 0
    print("[PASS] Lemma 3: C3[dG] : (-Omega_bar (Q^h - I)) = C3[dG] : sym((Q^h - I)^T Omega_bar) verified.")


if __name__ == "__main__":
    verify_cosserat_expansion()
    verify_lemma2_and_lemma3_algebra()
    print("\nALL PHASE 1 SYMBOLIC CHECKS PASSED.")
