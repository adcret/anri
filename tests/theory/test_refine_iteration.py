"""Independent proofs and coefficient checks for the joint refinement step in refiner.rst."""

from __future__ import annotations

import numpy as np
import sympy as sp

from tests.theory.common import agree, cayley, evaluate, is_zero, rank, rz, skew, tol, vec

_IJ = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _mat(name):
    return sp.Matrix(3, 3, sp.symbols(name + "0:9"))


def _sym(z):
    x, y, z, a, b, c = z
    return sp.Matrix([[x, c, b], [c, y, a], [b, a, z]])


def _entries(c):
    return sp.Matrix([c[i, j] for i, j in _IJ])


def test_central_moments():
    """rf-central-moments. The argument for a finite sum uses only linearity of the integral."""
    # For arbitrary M expand the integrand and then substitute the three integrals.
    v = sp.Symbol("v", positive=True)
    f, m = _mat("f"), _mat("m")
    d = _sym(sp.symbols("d0:6"))
    assert is_zero((f - m).T * (f - m) - (f.T * f - m.T * f - f.T * m + m.T * m))
    y, q = v * m, v * (m.T * m + d)
    assert is_zero((q - m.T * y - y.T * m + v * m.T * m) / v - d)
    back = sp.Matrix([v, *y, *_entries(q)])
    jac = back.jacobian([v, *m, *_entries(d)])
    assert jac.is_lower and jac.det() == v**15


def _projection(g):
    v, m, d = sp.Symbol("v"), _mat("m"), _sym(sp.symbols("d0:6"))
    return sp.Matrix([v, *(m * g), g.dot(d * g)]).jacobian([v, *m, *_entries(d)])


def test_central_response():
    """rf-central-response. Taylor coefficients of the windowed features for a centred population."""
    # E[x] = l, E|x|^2 = l.l + d after the shift. Differentiate the projected moments.
    h, k, v = sp.symbols("h k v")
    c, l, a = vec("c"), vec("l"), vec("a")
    n2 = c.dot(c)
    x = l + h * a
    f = sp.Matrix([1, *((x - c) / sp.sqrt(n2)), (x.dot(x) - n2) / n2])
    # Only the first jet in k and the second in h enter, so use arbitrary Taylor coefficients.
    w, p, s, ph, phh = (a + k * b for a, b in zip(sp.symbols("a0:5"), sp.symbols("b0:5")))
    # A displacement with mean zero and variance s, plus the independent metric residual d.
    # A sum of rank-one displacements gives every covariance by linearity in s.
    d = sp.Symbol("d")
    windowed = (p + h * ph + h**2 * phh / 2) * f
    t = v * w * (windowed.subs(h, 0) + windowed.diff(h, 2).subs(h, 0) * s / 2)
    t[4] += v * w * p * d / n2
    g, dm, dd = vec("g"), _mat("m"), _sym(sp.symbols("e0:6"))
    dv = sp.Symbol("dv")
    z = sp.Matrix([dv, *dm, *_entries(dd)])
    du = _projection(g) * z
    assert is_zero(du - sp.Matrix([dv, *(dm * g), g.dot(dd * g)]))
    # k is any one linear form on g. General directions follow by superposition.
    b = vec("b")
    step = sp.Symbol("t")
    moved = t.subs({v: v + step * dv, k: k + step * b.dot(dm * g), d: d + step * g.dot(dd * g)})
    lhs = moved.diff(step).subs({step: 0, k: 0})
    rhs = t.jacobian([v, k, d]).subs(k, 0) * sp.Matrix([dv, b.dot(du[1:4, 0]), du[4]])
    assert is_zero(lhs - rhs)


def test_joint_rank():
    """rf-joint-rank. Differentiate the five isolated integrals before and after division by counts."""
    v, d, n = sp.symbols("v d n", positive=True)
    l, c = vec("l"), vec("c")
    # w includes the window, beam and structure factor, with arbitrary dependence on l.
    z = v * sp.Function("weight")(*l)
    p = z * sp.Matrix([1, *((l - c) / n), (l.dot(l) - n**2 + d) / n**2])
    normalised = sp.Matrix([p[0], *(p[1:, 0] / p[0])])
    j = normalised.jacobian([v, *l, d])
    assert is_zero(j.det() - z / (v * n**5))
    a, b, c = [sp.eye(3)[:, i] for i in range(3)]
    H = sp.Matrix.vstack(*[_projection(g) for g in [a, b, c, a + b, b + c, a + c]])
    assert rank(H) == 16 and rank(H[:-5, :]) == 15
    assert rank(sp.Matrix.hstack(H, H)) == 16
    assert is_zero(sp.Matrix.hstack(H, H) * sp.Matrix.vstack(sp.eye(16), -sp.eye(16)))
    x = vec("x")
    rows = [_mat("a"), _mat("b")]
    assert is_zero(x.dot(sum((r.T * r for r in rows), sp.zeros(3)) * x) - sum((r * x).dot(r * x) for r in rows))


def test_joint_step():
    """rf-joint-step. Expand the residual, add the step cost and use the exact stationary equations."""
    a = sp.Matrix(3, 2, sp.symbols("a0:6"))
    r = vec("r")
    x = sp.Matrix(sp.symbols("x y"))
    lam = sp.Symbol("l", nonnegative=True)
    g = a.T * a
    scaled = sp.diag(*g.diagonal())
    cost = (r - a * x).dot(r - a * x)
    damped = cost + lam * x.dot(scaled * x)
    assert is_zero(sp.Matrix([sp.diff(damped, v) for v in x]) / 2 - ((g + lam * scaled) * x - a.T * r))
    assert is_zero(r.dot(r) - cost - 2 * x.dot(a.T * r) + x.dot(g * x))
    assert is_zero(2 * x.dot((g + lam * scaled) * x) - x.dot(g * x) - (a * x).dot(a * x) - 2 * lam * x.dot(scaled * x))
    # For a full-column-rank A, H^-1 H = I. Reduce A P A^T A P A^T in the two-dimensional column space.
    h, i, j = sp.symbols("h i j")
    H = sp.Matrix([[h, i], [i, j]])
    p = H.inv()
    assert is_zero(p - p.T) and is_zero(p * H * p - p)
    assert is_zero(r.dot(a * p * a.T * r) - (a.T * r).dot(p * a.T * r))


def test_central_gaussian():
    """rf-central-gaussian. Complete the square in the product of the two densities."""
    # The linear and quadratic terms in the centred variable x give the tilted precision and mean.
    x, b, c = vec("x"), vec("b"), vec("c")
    s = _sym(sp.symbols("s:6"))
    p = _sym(sp.symbols("p:6"))
    q = _sym(sp.symbols("q:6"))  # inverse of s
    cost = (x - b).dot(q * (x - b)) + x.dot(p * x)
    h = sp.hessian(cost, x) / 2
    rhs = -sp.Matrix([cost.diff(u) for u in x]).subs(dict.fromkeys(x, 0)) / 2
    assert is_zero(s * h - s * q - s * p) and is_zero(s * rhs - s * q * b)
    # Substitute s*q = I. At the stationary point h*y = q*b the remaining exponent is b.T*p*y.
    y = vec("y")
    rem = cost.subs(dict(zip(x, y))) - y.dot(h * y - rhs)
    assert is_zero(rem - b.dot(p * y) + b.dot(h * y - rhs))
    z = vec("z")
    metric = (c + y + z).dot(c + y + z) - c.dot(c)
    assert is_zero(metric - y.dot(2 * c + y) - 2 * (c + y).dot(z) - sp.trace(z * z.T))


def test_central_response_code():
    """rf-central-gaussian. Differentiate the independent information form of the Gaussian integral."""
    import jax.numpy as jnp

    from anri.maths.utils import float64
    from anri.refine import _iterate

    r = sp.Rational
    g0 = sp.Matrix([1, 2, -2]) / 3
    c = sp.Matrix([1, 2, -1]) / 2
    P = sp.Matrix([[4, 1, 0], [1, 3, 1], [0, 1, 5]])
    v, d = sp.symbols("v d")
    g = vec("g")
    b = sp.Matrix([2, -1, 3])
    # Independent first jets of the landing, weight and covariance, including off-diagonal entries.
    l = sp.Matrix([4, 7, -5]) / 8 + g + g.dot(b) * c / 3
    weight = r(2, 3) + g.dot(c)
    S = sp.eye(3) / 12 + g.dot(c) * b * b.T / 20
    z = sp.Matrix([v, *g, d])
    vals = dict(zip(z, [r(7, 3), r(-1, 10), r(1, 8), r(1, 10), r(1, 20)]))
    # Work in absolute coordinates, with unnormalised Gaussian densities. For each column
    # substitute the exact inputs before differentiating in one direction.
    step = sp.Symbol("t")
    columns = []
    for i, u in enumerate(z):
        along = {**vals, u: vals[u] + step}
        A = S.subs(along).inv()
        m = l.subs(along)
        cov = (A + P).inv()
        centre = cov * (A * m + P * c)
        offset = m.dot(A * m) + c.dot(P * c) - centre.dot((A + P) * centre)
        mass = sp.sqrt(A.det() * cov.det()) * sp.exp(-offset / 2)
        mean = (centre - c) / sp.sqrt(c.dot(c))
        norm = (centre.dot(centre) + sp.trace(cov) + along[d]) / c.dot(c) - 1
        value = along[v] * weight.subs(along) * mass * sp.Matrix([1, *mean, norm])
        if i == 0:
            columns.append(value.subs(step, 0))
        columns.append(value.diff(step).subs(step, 0))
    jac = sp.Matrix.hstack(*columns[1:]) * _projection(g0)
    expected = evaluate(columns[0].row_join(jac), {})

    def call():
        cast = lambda a: jnp.asarray(evaluate(a, vals))
        response = cast(weight), cast(l).ravel(), cast(S)
        tangent = cast(sp.Matrix([weight]).jacobian(g)).ravel(), cast(l.jacobian(g)), cast(
            sp.Matrix(list(S)).jacobian(g)
        ).reshape(3, 3, 3)
        p, j = _iterate._pair(cast(z).ravel(), cast(g0).ravel(), cast(c).ravel(), cast(P), response, tangent)
        return jnp.column_stack((p, j))

    # Three-term products, a 3x3 adjugate solve and its differentiated solve,
    # then the mass, trace and scaled metric. Bound cancellation in the final projections.
    cond = np.linalg.cond(evaluate(sp.eye(3) + S * P, vals))
    bound = np.abs(evaluate(sp.Matrix.hstack(*columns[1:]), {})) @ np.abs(evaluate(_projection(g0), {}))
    with float64():
        agree(expected, call, **tol(max(bound.max(), np.abs(expected).max()) * cond**2, 128))


def test_frame_tail():
    """rf-frame-tail. Take absolute Fourier coefficients in x/h and v/h^2 and bound successive ratios."""
    j = sp.Symbol("j", integer=True, positive=True)
    a, v = sp.symbols("a v", positive=True)
    damp = sp.exp(-2 * sp.pi**2 * v * j**2)
    for coefficient in [1 / (sp.pi * j), 1 / (sp.pi * j) ** 2, 2]:
        for c in [coefficient, coefficient * (2 * sp.pi * j), -sp.diff(coefficient * damp, v) / damp]:
            # j >= 1. Divide by the common j^2 before taking the maximum.
            ratio = sp.cancel(c / j**2)
            assert ratio.as_powers_dict()[j] <= 0
            assert ratio.subs(j, 1) <= 4 * sp.pi**2
    term = j**2 * sp.exp(-a * j**2)
    r = (1 + 1 / j) ** 2 * sp.exp(-a * (2 * j + 1))
    assert is_zero((term.subs(j, j + 1) / term - r).simplify())
    assert sp.diff(r, j).is_negative
    z = sp.Symbol("z", positive=True)
    assert is_zero(sp.summation(z**j, (j, 0, sp.oo)).args[0][0] - 1 / (1 - z))
    limit = {j: 65, a: sp.Rational(64, 65**2)}
    assert r.subs(limit) < 1 and 4 * sp.pi**2 * (term / (1 - r)).subs(limit) < sp.Rational(1, 2**52)


def test_effective_stretch():
    """Work from the direct deformation of two sub-volumes with independent proper rotations."""
    a, b, d = sp.symbols("a b d", positive=True)
    orientation = rz(sp.Symbol("t", real=True))
    U = orientation * sp.diag(a, b, d) * orientation.T
    weights = sp.symbols("w:2", positive=True)
    # From the deformed direct and reciprocal bases' duality D.T F = I.
    metrics = []
    for axis in (sp.Matrix([1, 2, 0]), sp.Matrix([0, 1, -2])):
        R = cayley(axis)
        F = R * orientation * sp.diag(1 / a, 1 / b, 1 / d) * orientation.T
        assert is_zero((R * U).T * F - sp.eye(3))
        metrics.append(F.T * F)
    C = sum((v * c for v, c in zip(weights, metrics)), sp.zeros(3)) / sum(weights)
    assert is_zero(U * C * U - sp.eye(3))  # U is SPD, hence the unique inverse positive square root


def test_effective_stretch_code():
    """rf-effective-stretch. The mean is shortened by two opposite turns, the metric is unchanged."""
    from anri.refine import _iterate

    r = sp.Rational
    R = cayley(sp.Matrix([r(1, 13), r(1, 7), -r(1, 19)]))
    Z = cayley(sp.Matrix([r(1, 3), 0, r(1, 7)]))
    U = Z * sp.diag(r(1003, 1000), r(99, 100), r(1001, 1000)) * Z.T
    # Symmetric turns about a principal axis commute with U, so the mean's polar factor is R.
    T = Z * cayley(sp.Matrix([r(1, 9), 0, 0])) * Z.T
    f = [(R * turn * U).inv().T for turn in (T, T.T)]
    m = (f[0] + f[1]) / 2
    D = sum(((a - m).T * (a - m) for a in f), sp.zeros(3)) / 2
    x = evaluate(sp.Matrix([r(7, 5), *m, *_entries(D)]), {}).reshape(1, -1)
    expected = evaluate(R.col_join(R * U * R.T - sp.eye(3)), {})
    # SVD and symmetric eigenproblem on 3x3 matrices, followed by two 3-term contractions.
    # Inversion of the square root costs at most 1/(2 min_eigenvalue**1.5).
    scale = np.linalg.cond(np.array(m, float)) * float(U.norm()) ** 3
    agree(expected, lambda x: np.vstack([np.asarray(a)[0] for a in _iterate._readout(x)]), x, **tol(scale, 64))


def test_phase_start():
    """rf-phase-start. A grid shift maps any given diffraction angle to a uniform offset."""
    a, b, t = sp.symbols("a b t", real=True)
    h = sp.Symbol("h", positive=True)
    k = sp.Symbol("k", integer=True, positive=True)
    z = 2 * sp.pi * k * (t + a) / h
    for f, m in [(sp.sin(z), 0), (sp.cos(z), 0), (t**2, h**2 / 12)]:
        assert is_zero(sp.integrate(f, (t, -h / 2, h / 2)) / h - m)
    # E[u^2] - E[u]^2 = E[(u-E[u])^2], for an arbitrary conditional first and second moment.
    assert is_zero((b - 2 * a * a + a**2) - (b - a**2))


def test_profile_pilot():
    """rf-profile-pilot. The second moment sets a trial scale independently of the indexed spread."""
    h = sp.Symbol("h", positive=True)
    t = sp.Symbol("t", real=True)
    a, b, c = sp.symbols("a b c", real=True)
    mu = sp.integrate(t, (t, -h / 2, h / 2)) / h
    var = sp.integrate((t - mu)**2, (t, -h / 2, h / 2)) / h
    # Mixed moments factor for the three independent displacements.
    cov = sp.Matrix(3, 3, lambda i, j: var if i == j else mu**2)
    assert is_zero(cov - h**2 * sp.eye(3) / 12)
    n = sp.Matrix([a, b, c])
    cross = sp.Matrix.hstack(*(e.cross(n) for e in sp.eye(3).columnspace()))
    assert is_zero(cross * cov * cross.T - h**2 * (n.dot(n) * sp.eye(3) - n * n.T) / 12)


def test_phase_start_code():
    """rf-phase-start. Differentiate the reading itself in degrees and form its feature covariance."""
    from anri.refine import _iterate

    R = cayley(sp.Matrix([1, 2, 0]))
    g, c = sp.Matrix([2, -1, 4]), sp.Matrix([1, -3, 5])
    x = sp.Symbol("x")
    light = R.T * rz(sp.pi * x / 180) * R * g
    feature = sp.Matrix([1, *((light - c) / c.norm()), light.dot(light) / c.dot(c) - 1])
    slope = 27 * feature.diff(x).subs(x, 0)
    expected = evaluate(slope * slope.T / (12 * 20**2), {})[None]
    stats = np.array([[27, 0, 0, 0, 0]])
    agree(expected, _iterate._initial_variance, stats, np.zeros_like(expected), np.array(c.T, float),
          np.array(g.T, float), np.array(R[2, :], float).ravel(), 1 / 20, **tol(np.max(np.abs(expected)), 24))


def test_rounded_coordinates():
    """rf-rounded-coordinates. Project a scalar reading on its Gaussian coordinate first."""
    t, m = sp.symbols("t m", real=True)
    s = sp.Symbol("s", positive=True)
    density = sp.exp(-((t - m) / s) ** 2 / 2) / (s * sp.sqrt(2 * sp.pi))
    assert is_zero(s**2 * density.diff(m) - (t - m) * density)
    # Condition on X_i. E[X_j-m_j | X_i] = c (X_i-m_i)/s_i^2.
    c, k, l, w, z = sp.symbols("c k l w z", real=True)
    assert is_zero(c / s**2 * (k * s**2) - c * k)
    # Joint covariance in the order X_i, X_j, u_i, u_j. The bottom block is initially arbitrary.
    a, b = sp.symbols("a b", positive=True)
    v = sp.Matrix([[s**2, c], [c, a]])
    K = sp.diag(k, l)
    e = sp.Matrix([[w, z], [z, b]])
    joint = v.row_join(v * K).col_join((K * v).row_join(e))
    residual = (-K).row_join(sp.eye(2))
    assert is_zero((joint * residual.T)[:2, :])
    rem = residual * joint * residual.T
    assert is_zero(rem - (e - K * v * K))
    recorded = sp.eye(2).row_join(-sp.eye(2))
    assert is_zero(recorded * joint * recorded.T - ((sp.eye(2) - K) * v * (sp.eye(2) - K) + rem))
    # For any centred conditional means A, B, minimise E[(A-t B)^2] >= 0 in t.
    assert is_zero((a - 2 * t * c + b * t**2).subs(t, c / b) - (a * b - c**2) / b)
    # The conditional projection subtracts its squared norm from the second moment.
    assert is_zero(sp.expand(w + k**2 * s**2 - 2 * k * (k * s**2)) - (w - k**2 * s**2))
    n = sp.Symbol("n", integer=True, positive=True)
    term = sp.exp(-a * n**2) / n
    assert is_zero(term.subs(n, n + 1) / term - n * sp.exp(-a * (2 * n + 1)) / (n + 1))
    i = sp.Symbol("i", integer=True, nonnegative=True)
    assert (2 * n + 1 - 3).subs(n, i + 1).is_nonnegative
    assert (1 - n / (n + 1)).cancel().is_positive


def test_rounded_coordinates_code():
    """rf-rounded-coordinates. Integrate the Gaussian in discrete cells directly, without Fourier series."""
    _check_rounded(0)


def test_restore_phase_code():
    """rf-restore-phase. Subtract the translated grid's shift from its discrete readout."""
    _check_rounded(sp.Rational(1, 16))


def _check_rounded(extra):
    import jax.numpy as jnp

    from anri.refine import _iterate

    r = sp.Rational
    steps = sp.diag(1, 1, r(1, 20))
    m = sp.Matrix([r(1, 4), -r(3, 16), r(1, 8)])
    C = sp.Matrix([[r(1, 4), r(1, 18), 0], [r(1, 18), r(1, 9), r(-1, 45)], [0, r(-1, 45), r(1, 16)]])
    means, variances, derivatives = [], [], []
    for idx, (mu, v) in enumerate(zip(m, C.diagonal())):
        shift = extra if idx == 2 else 0
        v += shift
        # Omitted edges are over 24 standard deviations away. Even the second moment
        # of those tails is below 2*(25+1/24)*exp(-24**2/2), by integration by parts.
        edges = [(i + r(1, 2) - mu) / sp.sqrt(v) for i in range(-13, 13)]
        F = [sp.N(sp.erf(z / sp.sqrt(2)), 40) / 2 for z in edges]
        p = [b - a for a, b in zip(F, F[1:])]
        mean = sum(i * w for i, w in enumerate(p, -12))
        means.append(mean)
        variances.append(sum(i**2 * w for i, w in enumerate(p, -12)) - mean**2)
        derivatives.append(sum(sp.N(sp.exp(-z**2 / 2) / sp.sqrt(2 * sp.pi * v), 40) for z in edges))
        # Q = round(X + delta). Var(Q - delta) = Var(Q) + Var(delta) - 2 Cov(Q, delta).
        # Conditional Gaussian regression times the integrated first moment at each bin edge.
        variances[-1] += shift * (1 - 2 * derivatives[-1])
    tilted = sp.diag(*derivatives) * C * sp.diag(*derivatives)
    for i, v in enumerate(variances):
        tilted[i, i] = v
    expected = evaluate((steps * sp.Matrix(means)).row_join(steps * tilted * steps), {})

    def call(mu, cov, h):
        point, covariance, valid = _iterate._rounded(mu, cov, 0.0, h, float(extra) * h**2)
        assert bool(valid)
        return jnp.column_stack((point, covariance))

    # Each series has 64 terms with exponential damping and at most one frame of phase here.
    scale = max(float(C.norm()), float(m.norm()), max(map(float, derivatives)))
    agree(expected, call, evaluate(steps * m, {}).ravel(), evaluate(steps * C * steps, {}), 0.05, **tol(scale, 144))


def test_read_curvature():
    """rf-read-curvature. A centred displacement along any direction suffices by polarisation."""
    t = sp.Symbol("t")
    a, b, d = (vec(k) for k in ("a", "b", "d"))
    v, w, z = sp.symbols("v w z", positive=True)
    g = a + t * b + t**2 * d / 2
    weight = v + t * w + t**2 * z / 2

    def mean(x):
        return (x + x.subs(t, -t)) / 2

    q = mean(weight)
    centre = mean(weight * g) / q
    cov = mean(weight * (g * g.T)) / q - centre * centre.T
    assert is_zero(q.diff(t, 2) - z)
    assert is_zero(centre.diff(t, 2).subs(t, 0) - (d + 2 * w * b / v))
    assert is_zero(cov.diff(t, 2).subs(t, 0) - 2 * b * b.T)


def test_read_curvature_code():
    """rf-read-curvature. Average products of polynomials before normalising the coefficients."""
    import jax.numpy as jnp

    from anri.refine import _iterate

    def read(x):
        a, b, c = x
        return (a + b * c, c - a**2, a * b - c**2), 5 + a * c - b

    origin = sp.Matrix([1, 2, -1])
    t = sp.Symbol("t")
    directions = [sp.Matrix([1, 2, 0]), sp.Matrix([2, -1, 1]), sp.Matrix([0, 3, 1])]
    M = sum((x * x.T for x in directions), sp.zeros(3)) / 3
    moment = sp.zeros(4, 1)
    for x in directions:
        g, v = read(origin + t * x)
        moment += sp.Matrix([v, *(v * sp.Matrix(g))]) / 3
    second = sp.zeros(3)
    for x in directions:
        g, v = read(origin + t * x)
        second += v * sp.Matrix(g) * sp.Matrix(g).T / 3
    # Symmetric points. Odd powers integrate to zero before any ratios.
    coeff = lambda x, i: x.diff(t, i).subs(t, 0) / sp.factorial(i)
    v0, v2 = coeff(moment[0], 0), coeff(moment[0], 2)
    g0 = coeff(moment[1:, 0], 0) / v0
    g2 = (coeff(moment[1:, 0], 2) - v2 * g0) / v0
    cov = (coeff(second, 2) - v2 * g0 * g0.T) / v0 - g0 * g2.T - g2 * g0.T
    out = sp.Matrix([v0 + v2, *(g0 + g2), *cov])

    def call(mu, covariance):
        val, g, s = _iterate._weighted_reading(lambda x: (jnp.stack(read(x)[0]), read(x)[1]), mu, covariance)
        return jnp.concatenate((val[None], g, s.ravel()))

    # Nine terms in the Hessian contraction, two three-term products and normalisation.
    size = abs(v0) + abs(v2) + g0.norm() + g2.norm() + cov.norm()
    agree(evaluate(out, {}).ravel(), call, evaluate(origin, {}).ravel(), evaluate(M, {}), **tol(float(size), 32))


def test_conditional_volume():
    """rf-conditional-volume. Differentiate and expand the quadratic directly, at arbitrary volumes."""
    w, s = sp.symbols("w s", positive=True)
    coef = sp.Matrix(3, 2, sp.symbols("p0:6"))
    v, u = (sp.Matrix(sp.symbols(k + ":2")) for k in ("v", "u"))
    data = vec("t")
    W = sp.diag(w, s, w + s)
    N, b = coef.T * W * coef, coef.T * W * data
    residual = coef * v - data
    f = residual.dot(W * residual) / 2
    z = sp.Matrix([f.diff(x) for x in v])
    assert is_zero(z - (N * v - b))
    assert is_zero(f.subs(dict(zip(v, v + u))) - f - z.dot(u) - (coef * u).dot(W * (coef * u)) / 2)
    assert is_zero(u.dot(N * u) - sum(W[i, i] * x**2 for i, x in enumerate(coef * u)))
    L = sp.Matrix([[w, 0], [sp.Symbol("l"), s]])
    rhs = sp.Matrix(sp.symbols("b:2"))
    r = L.T * v - L.inv() * rhs
    assert is_zero((r.dot(r) - (L.inv() * rhs).dot(L.inv() * rhs)) / 2 - v.dot(L * L.T * v) / 2 + v.dot(rhs))
    q = sp.symbols("q:15")
    signal = v[0] * sp.Function("p")(*q)
    assert all(signal.diff(a).subs(v[0], 0) == 0 for a in q)


def test_working_weight():
    """rf-working-weight. Any plug-in covariance is a Gram matrix of photon contributions."""
    a = sp.Matrix(3, 5, sp.symbols("a:15"))
    x = sp.Matrix(sp.symbols("x:5"))
    t, c = sp.symbols("t c", positive=True)
    D = c * sp.diag(1, t, t, t, 2 * t**2)
    assert D.det().is_positive
    assert is_zero(x.dot((a.T * a + D**2) * x) - (a * x).dot(a * x) - (D * x).dot(D * x))
    s = sp.diag(*sp.symbols("s:3", positive=True))
    u = cayley(vec("v"))
    z = sp.diag(*sp.symbols("q:3", positive=True))
    L = z.inv() * u.T * s.inv()
    assert is_zero(L.T * L * s * u * z**2 * u.T * s - sp.eye(3))


def test_working_weight_code():
    """rf-working-weight. The columns of the inverse metric come from an exact linear solve."""
    from anri.refine import solve

    a = sp.Matrix(5, 3, range(1, 16)) / 9
    cov = a * a.T
    count, t = 2 * cov[0, 0], sp.Rational(1, 2)
    c = cov[0, 0] / count
    K = cov + (c * sp.diag(1, t, t, t, 2 * t**2)) ** 2

    def call():
        L = solve.whiteners(evaluate(cov, {})[None], np.array([[float(count), 0, 0, 0, 0]]),
                            np.array([[2, 0, 0]]), np.eye(3)[None])[0]
        return L.T @ L

    # A symmetric eigensolve of order 5 plus two 5-term contractions. The inverse
    # amplifies backward error by at most cond(K).
    scale = np.linalg.cond(evaluate(K, {})) * float(K.inv().norm())
    agree(evaluate(K.inv(), {}), call, **tol(scale, 40))


def test_readout_probes():
    """rf-readout-probes. Differentiate independent paths Q(t), U(t) and R(t), including repeated eigenvalues."""
    t = sp.Symbol("t")
    Q = cayley(sp.Matrix([1, 0, 2]))
    turn = vec("w")
    # The Cayley map has angular velocity twice its argument at zero.
    path = Q * cayley(turn * (t / 2))
    velocity = path.diff(t).subs(t, 0)
    assert is_zero(Q.T * velocity - skew(turn))
    assert is_zero(velocity * Q.T - skew(Q * turn))
    U = _sym(sp.symbols("u:6"))
    dU = _sym(sp.symbols("v:6"))
    M = path * (U + t * dU)
    dM = M.diff(t).subs(t, 0)
    assert is_zero(Q.T * dM - dM.T * Q - U * skew(turn) - skew(turn) * U)
    R = sp.diag(*sp.symbols("r:3", positive=True))
    dR = _sym(sp.symbols("s:6"))
    A = R.inv()
    dA = -A * dR * A
    assert is_zero(R * dA + dR * A)
    dC = ((R + t * dR)**2).diff(t).subs(t, 0)
    assert is_zero(dC - dR * R - R * dR)
    assert all(is_zero(dC[i, j] / (R[i, i] + R[j, j]) - dR[i, j]) for i, j in _IJ)
    E = path * (A + t * dA - sp.eye(3)) * path.T
    assert is_zero(E.diff(t).subs(t, 0) - Q * (skew(turn) * A - A * skew(turn) + dA) * Q.T)


def test_readout_probes_code():
    """rf-readout-probes. Generate moment displacements from prescribed physical changes."""
    from anri.refine import _iterate

    q = sp.Rational
    Q = cayley(sp.Matrix([q(1, 9), 0, q(-1, 5)]))
    Y = cayley(sp.Matrix([0, q(1, 6), q(-1, 3)]))
    dU = _sym([1, 2, -3, 0, -2, 1]) / 17
    dE = _sym([-2, 1, 0, 3, 1, 2]) / 13
    w = sp.Matrix([1, -3, 4]) / 11
    rows, dr = [], []
    for S in (sp.eye(3), Y * sp.diag(q(4, 5), q(4, 5), q(10, 9)) * Y.T):
        # C = Q.T (I+E)^-2 Q from the direct stretch. U can differ from C^1/2.
        U = Y.T * S * Y
        M = Q * U
        dQ = skew(w) * Q
        dM = dQ * U + Q * dU
        B = S.inv()
        dB = -B * dE * B
        C = Q.T * B**2 * Q
        dC = dQ.T * B**2 * Q + Q.T * B**2 * dQ + Q.T * (B * dB + dB * B) * Q
        rows.append([1, *M, *_entries(C - M.T * M)])
        dr.append([2, *dM, *_entries(dC - dM.T * M - M.T * dM)])
    x, dx = [evaluate(sp.Matrix(a), {}) for a in (rows, dr)]
    expected = evaluate(sp.Matrix([*w, *_entries(dE)]), {}).ravel()
    expected = np.tile(expected, (2, 1, 1))
    # Two order-three decompositions and up to eight 3-term contractions. Each Sylvester
    # inverse costs at most 1/(2 min eigenvalue), including the repeated case.
    scale = np.linalg.norm(dx) * max(np.linalg.cond(evaluate(S, {})), np.linalg.cond(evaluate(U, {})))**3
    agree(expected, _iterate._readout_probes, x, dx[:, None, :], **tol(scale, 144))


def test_weight_score():
    """rf-weight-score. Shift the Poisson series and solve the updated linear system."""
    n = sp.Symbol("n", integer=True, positive=True)
    mu = sp.Symbol("mu", positive=True)

    def pmf(k):
        return mu**k * sp.exp(-mu) / sp.factorial(k)

    assert sp.simplify(n * pmf(n) - mu * pmf(n - 1)) == 0
    # W a = b. No entry of the positive definite starting K is assumed diagonal.
    a = sp.Matrix(sp.symbols("a:2"))
    k, t, d = sp.symbols("k t d")
    K = sp.Matrix([[k, t], [t, d]])
    b = K.inv() * a
    influence = a.dot(b)
    updated = K + a * a.T
    z = updated.inv() * a
    assert is_zero(updated * (b / (1 + influence)) - a)
    J = sp.Matrix(2, 3, sp.symbols("j:6"))
    assert is_zero(mu * J.T * (z - b) + mu * (J.T * b) * influence / (1 + influence))
    # For weights independent of N, the shifted and unshifted inverses coincide.
    assert is_zero(J.T * (b * mu - mu * b))


def test_secant():
    """rf-secant. Derive the inverse correction from the quadratic form on a perpendicular subspace."""
    x = sp.symbols("x:2")
    r = sp.Matrix([sp.Function(f"f{i}")(*x) for i in range(3)])
    phi = r.dot(r) / 2
    J = r.jacobian(x)
    assert is_zero(sp.Matrix([phi.diff(t) for t in x]) - J.T * r)
    assert is_zero(sp.hessian(phi, x) - J.T * J - sum((f * sp.hessian(f, x) for f in r), sp.zeros(2)))
    s, y, z = (sp.Matrix(sp.symbols(k + ":2")) for k in ("s", "y", "z"))
    a, b, c = sp.symbols("a b c")
    B = sp.Matrix([[a, b], [b, c]])
    d = s.dot(y)
    alpha = sp.solve(s.dot(z - sp.Symbol("t") * y), sp.Symbol("t"))[0]
    q = z - alpha * y
    assert is_zero(s.dot(q))
    # Symmetry and the secant leave just q^T B q and alpha^2 s^T y in the new form.
    # For B positive definite and d > 0, equality requires both q=0 and alpha=0.
    assert is_zero(z - q - alpha * y)
    form = (q.dot(B * q) + alpha**2 * d) / 2
    update = sp.hessian(form, z)
    assert is_zero(update - update.T) and is_zero(update * y - s)
    assert is_zero((update * z) - (B * q + s * (alpha - y.dot(B * q) / d)))
    assert is_zero(q.dot(update * q) - q.dot(B * q))
    h, lam = sp.symbols("h lam", positive=True)
    t = sp.Symbol("t")
    assert is_zero(sp.solve(h * t + lam * t - b, t)[0] - b / h * h / (h + lam))


def test_secant_code():
    """rf-secant. Compare both scans with explicit, successively updated full inverses."""
    from anri.refine import _iterate

    scale = sp.diag(2, 1, 4)
    U = sp.Matrix([[3, -4, 0], [4, 3, 0], [0, 0, 5]]) / 5
    D = sp.diag(1, 4, 2)
    B = (scale * U * D * U.T * scale).inv()
    steps = sp.Matrix([[0, 0, 0], [1, 0, -1], [1, 1, 0], [1, 0, 1]])
    changes = sp.Matrix([[0, 0, 0], [2, 1, -1], [-1, -1, 1], [1, 2, 2]])
    rhs = sp.Matrix([2, -3, 1])
    bound = abs(B)
    for i in range(steps.rows):
        s, y = steps.row(i).T, changes.row(i).T
        d = s.dot(y)
        if d > 0:
            V = sp.eye(3) - s * y.T / d
            B = V * B * V.T + s * s.T / d
            # Bound without cancellation in either loop, including the addition at each update.
            W = sp.eye(3) + abs(s) * abs(y.T) / d
            bound = W * bound * W.T + abs(s) * abs(s.T) / d
    expected = evaluate(B * rhs, {}).ravel()
    arrays = [evaluate(a, {}) for a in (scale.diagonal(), D.diagonal(), U, rhs, steps, changes)]
    # Two positive updates, each with three length-3 products, two divisions and four sums,
    # and two length-3 products and three divisions for the central solve.
    magnitude = float(max(bound * abs(rhs)))
    d, lam, axes, *args = (a.ravel() if 1 in a.shape else a for a in arrays)
    # The same two products can use separate eigensystems inside the two scans.
    for u in (axes, (axes[:2, :2], axes[2:, 2:])):
        agree(expected, _iterate._secant, d, lam, u, *args, **tol(magnitude, 2 * (3 * 6 + 6) + 2 * 6 + 3))


def test_width_readout():
    """rf-width-readout. Rotate coordinates so the relative rotation is about z, preserving the norm."""
    angle, t = sp.symbols("theta t", real=True)
    q = rz(angle)
    delta = q - sp.eye(3)
    assert sp.trigsimp(sp.trace(delta.T * delta) / 2 - 4 * sp.sin(angle / 2)**2) == 0
    a, b = vec("a"), vec("b")
    path = cayley(t * a / 2) * q - cayley(t * b / 2)
    assert is_zero(path.diff(t).subs(t, 0) - (skew(a) * q - skew(b)))
    # Paired second moment, including the negative cross term. This holds entry by entry.
    assert is_zero((a - b).dot(a - b) - a.dot(a) - b.dot(b) + 2 * a.dot(b))
    assert is_zero(sp.trace(skew(a).T * skew(a)) / 2 - a.dot(a))


def test_width_readout_code():
    """rf-width-readout. Finite changes and independently differentiated directions."""
    from anri.refine import _iterate

    t = sp.Symbol("t")
    q = sp.Rational
    a = cayley(sp.Matrix([q(1, 2), 0, 0]))
    b = rz(sp.pi / 3) * a
    e, f = _sym([1, 2, 0, 3, 5, 2]) / 11, _sym([0, 1, 1, 1, 0, 1]) / 13
    u = sp.Matrix(2, 9, range(1, 19)) / 19
    v = sp.Matrix(2, 9, range(18, 0, -1)) / 17
    total = sp.zeros(7, 1)
    for i in range(2):
        paths = []
        for g, k in ((a, u), (b, v)):
            paths.append(cayley(t * k[i, :3].T / 2) * g)
        diff = (paths[1] - paths[0]).diff(t).subs(t, 0)
        total += sp.Matrix([sp.trace(diff.T * diff) / 2, *[(v[i, j] - u[i, j])**2 for j in range(3, 9)]])
    change = sp.Matrix([1, *_entries(f - e)])
    expected = evaluate(change.row_join((total / 2).applyfunc(sp.sqrt)).T, {})[None]
    # Matrix products of size three, nine squares and the average of two probes.
    arrays = (evaluate(arg, {})[None] for arg in (a, e, u, b, f, v))
    agree(expected, _iterate._width_change, *arrays, **tol(float((a.norm() + b.norm()) * (u.norm() + v.norm())), 32))


def test_scale_diagnostic():
    """rf-scale-diagnostic. Turn the reciprocal vector at the crossing before reading its motion."""
    g, a, b, v = (vec(k) for k in ("g", "a", "b", "v"))
    t = sp.Symbol("t")
    dg = (cayley(t * v / 2) * g).diff(t).subs(t, 0)
    assert is_zero(dg + skew(g) * v)
    u = b.cross(g)
    assert is_zero(-b.dot(dg) - u.dot(v))
    assert is_zero(b.dot(a.cross(g)) + u.dot(a))
    assert is_zero(u.dot(u) * v.dot(v) - u.dot(v)**2 - u.cross(v).dot(u.cross(v)))
    # Window displacement in a diagonal basis. The maximum is reached on its last axis.
    W = _sym(sp.symbols("w:6"))
    assert is_zero(dg.dot(W * dg) - v.dot(skew(g).T * W * skew(g) * v))
    h, k, m = sp.symbols("h k m", positive=True)
    p = sp.diag(h, h + k, h + k + m)
    assert is_zero(p[2, 2] * v.dot(v) - v.dot(p * v) - (k + m) * v[0]**2 - m * v[1]**2)
    # Untilting puts the beam along x, the axis along z.
    L = sp.Symbol("L", positive=True)
    K, Z = sp.Matrix([L, 0, 0]), sp.Matrix([0, 0, 1])
    cross = g.cross(K + g)
    assert is_zero(cross.dot(cross) * g[1]**2 - (g[1]**2 + g[2]**2) * (K + g).dot(Z.cross(g))**2)


def test_scale_diagnostic_code():
    """rf-scale-diagnostic. Known Ewald geometry with a tilted sample basis, precision in lab axes."""
    from anri.refine import boxes

    # In laboratory coordinates k_in=(5,0,0), k_out=(4,9/5,12/5), hence |sin eta|=3/5.
    q = sp.Rational
    A = cayley(sp.Matrix([q(1, 2), 0, q(-1, 3)]))
    g = sp.Matrix([-1, q(9, 5), q(12, 5)])
    pos = sp.Matrix([3, 4, -1])
    # The tangent spectrum in the lab is from two independent directions perpendicular to g.
    first = sp.Matrix([0, 4, -3]) / 5
    second = first.cross(g) / sp.sqrt(10)
    P = sp.eye(3) + 3 * first * first.T + 8 * second * second.T
    assert is_zero(P * first - 4 * first) and is_zero(P * second - 9 * second)
    geom = {"k_in_lab": np.array([1., 0., 0.]), "wavelength": 0.2, "sig_beam": 2.,
            "frame": {"R_A": evaluate(A, {}), "R_L": np.eye(3)}}
    a, b = q(1, 20), q(1, 15)
    beam = a * 5 * q(5, 3) / 2
    expected = evaluate(sp.Matrix([q(5, 3), 3 * sp.sqrt(10), beam,
                                  3 * sp.sqrt(10) * sp.sqrt(a**2 + b**2), 5 * beam**2]), {}).ravel()
    arrays = (evaluate(A.T * g, {}).ravel(), 0., evaluate(A.T * P * A, {}), evaluate(A.T * pos, {}).ravel())
    # Orthogonal basis changes, two cross products, one dot denominator and a symmetric eigensolve.
    agree(expected, boxes._scales, *arrays, float(a), float(b), 100., geom, **tol(float(P.norm() * g.norm()), 64))


def test_frozen_loss():
    """rf-frozen-loss. Sum two cells with arbitrary dependence, then specialise to independent signs."""
    mean, light, predicted, noise = (sp.Matrix(sp.symbols(k + ":2")) for k in ("m", "l", "d", "n"))
    f = sp.Matrix(3, 2, sp.symbols("f:6"))
    raw = mean + noise
    estimate = f * (raw + predicted)
    expectation = estimate.subs(dict.fromkeys(noise, 0))
    assert is_zero(expectation - f * light - f * (predicted - (light - mean)))
    centred = estimate - expectation
    assert is_zero(centred * centred.T - f * (noise * noise.T) * f.T)
    v, w = sp.symbols("v w", positive=True)
    total = sp.zeros(3)
    for i, j in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        z = f * sp.Matrix([i * sp.sqrt(v), j * sp.sqrt(w)])
        total += z * z.T / 4
    assert is_zero(total - f * sp.diag(v, w) * f.T)
    # A pure cut of one removes a count only at N = 1.
    lam = sp.Symbol("lam", positive=True)
    lost = sp.exp(-lam) * lam / sp.factorial(1)
    assert is_zero(lost.diff(lam) - (1 - lam) * sp.exp(-lam))
    assert is_zero(lost.subs(lam, 1) - 1 / sp.E)


def test_frozen_loss_code():
    """rf-frozen-loss. A 3-4-5 ray, a cut of one, unequal monitor readings, and two shared probes."""
    from anri.refine import reading

    geom = {
        "frame": {"R_A": np.eye(3), "R_L": np.eye(3)},
        "wavelength": 1.0,
        "k_in_lab": np.array([1.0, 0.0, 0.0]),
        "det_trans": np.eye(3),
        "beam_cen_shift": np.zeros(3),
        "x_distance_shift": np.array([4.0, 3.0, 0.0]),
        "pol_factor": 1.0,
    }
    # For outgoing direction (4,3,0)/5 the Lorentz and polarisation factors are 5/3 and 16/25.
    # c=(-1,0,0), g=(-1,3,0)/5. Centre the unit covariance window one width away.
    grid = reading._row_grid(np.array([[-1., 0., 0.]]), np.eye(3)[None], np.ones(1, np.int32), 2.)
    a = sp.exp(-sp.Rational(1, 2)) * sp.Rational(15, 16) * sp.Matrix([5, 4, 3, 0, -3]) / 5
    mean, lost, covariance, probes = sp.zeros(5, 1), sp.zeros(5, 1), sp.zeros(5), sp.zeros(5, 2)
    signs = sp.Matrix([[1, 1], [1, -1]])
    cells = []
    for i, (l, flux) in enumerate(((2, 1), (3, 2))):
        missing = l * sp.exp(-l)
        var = l**2 + l - missing - (l - missing)**2
        cells.append([0, 0, 0, sp.Rational(l, flux), l, missing, var])
        mean += l * a / flux
        lost += missing * a / flux
        covariance += var * a * a.T / flux**2
        probes += sp.sqrt(var) * a * signs.row(i) / flux
    upper = [covariance[i, j] for i, j in zip(*np.triu_indices(5))]
    expected = evaluate(sp.Matrix([*mean, *upper, *probes.row_join(lost)]), {}).T
    # Three-term products, normalisations and a cross product for LP, five features,
    # one exponential, count scaling and the two-cell sum. The two positive terms bound cancellation.
    agree(expected, reading._read_block, evaluate(sp.Matrix(cells).T, {}), geom, grid, 4., np.array(signs, np.int8),
          **tol(float(mean.norm() + covariance.norm() + probes.norm()), 64))


def test_restore_phase():
    """rf-restore-phase. Independent Gaussian grid translation followed by rounding in that grid."""
    v, w, h = sp.symbols("v w h", positive=True)
    k = sp.Symbol("k", positive=True, integer=True)
    scale = 2 * sp.pi**2 / h**2
    rho = sp.exp(-scale * w)
    assert is_zero(sp.exp(-scale * k**2 * (v + w)) - sp.exp(-scale * k**2 * v) * rho**(k**2))
    # For Y=X+delta jointly Gaussian with X, projection leaves an independent normal error.
    # Derive the projection from the two independent coordinates.
    x, shift, u = sp.symbols("x shift u")
    q = sp.Symbol("q")
    y = x + shift
    coeff = sp.solve((x - q * y).expand().coeff(x) * v + (x - q * y).expand().coeff(shift) * w, q)[0]
    slope, var = sp.symbols("slope var")
    cov = coeff * (v + w) * slope
    assert is_zero(v + var - 2 * cov - (v * (1 - 2 * slope) + var))
    # Q = Y - u. For the independent code check use Var(Q - delta).
    assert is_zero((y - u) - shift - (x - u))
    assert is_zero((v + w) * (1 - 2 * slope) + var + w - 2 * w * (1 - slope) - v - var + 2 * cov)


def test_second_rank():
    """rf-second-rank. Build the map from the products of the entries of a single deformation."""
    f, g = _mat("f"), vec("g")
    products = [(u, v) for u in range(9) for v in range(u, 9)]
    monomials = [f[u] * f[v] for u, v in products]
    # The coefficient of a product is the same before and after integrating over the sample.
    def coefficients(expr):
        polynomial = sp.Poly(expr, *f)
        return [polynomial.coeff_monomial(item) for item in monomials]

    a = f * g
    projection = sp.Matrix([coefficients(x) for x in _entries(a * a.T)])
    metric = sp.Matrix([coefficients(x) for x in _entries(f.T * f)])
    assert is_zero(sum((projection[i, :] for i in range(3)), sp.zeros(1, 45))
                   - sp.Matrix([g[i] * g[j] * (1 if i == j else 2) for i, j in _IJ]).T * metric)
    invisible = []
    for i, j in _IJ[3:]:
        for p, q in _IJ[3:]:
            minor = f[i, p] * f[j, q] - f[i, q] * f[j, p]
            invisible.append(coefficients(minor))
    basis = sp.Matrix(invisible).T
    assert rank(basis) == 9 and is_zero(projection * basis)
    axes = [sp.eye(3)[:, i] for i in range(3)]
    design = sp.zeros(0, 45)
    first = sp.zeros(0, 9)
    for k, (i, j) in enumerate(_IJ):
        h = axes[i] if i == j else axes[i] + axes[j]
        design = design.col_join(projection.subs(dict(zip(g, h))))
        first = first.col_join((f * h).jacobian(list(f)))
        assert rank(design) == 6 * (k + 1)
    assert rank(design.col_join(metric)) == 36 and rank(metric) == 6
    assert rank(sp.diag(sp.eye(1), first, design.col_join(metric))) == 46


def test_isolate():
    """rf-isolate. Parameterise every point by the image of the unit ball."""
    c, u, v, y = map(vec, ("c", "u", "v", "y"))
    r = sp.Symbol("r", positive=True)
    b = _mat("b")
    d = v - u
    point = c + 2*r*b*y
    difference = (point-v).dot(point-v) - (point-u).dot(point-u)
    z = b.T*d
    assert is_zero(difference - d.dot(v+u-2*c) + 4*r*z.dot(y))
    # Cauchy-Schwarz, with equality at z/||z||, and z.z = d^T W d.
    p = vec("p")
    assert is_zero(p.dot(p)*y.dot(y)-p.dot(y)**2 - p.cross(y).dot(p.cross(y)))
    assert is_zero(z.dot(z)-d.dot((b*b.T)*d))
    # If v is at least as close as u, triangle inequalities give ||v-c|| <= 2||point-c||+||u-c||.
    step, length = sp.symbols("step length", nonnegative=True)
    assert is_zero(step + (length + step) - length - 2*step)


def test_isolate_code():
    """rf-isolate. Compare to the farthest projection in the original coordinates without a tree."""
    from anri.refine import _iterate

    u = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [5, 0, 1], [1, 3, 0]])
    centre = u.copy()
    centre[2, 1] = 2
    b = sp.Matrix([[1, 0, 0], [1, 2, 0], [0, 0, 1]])
    cov = np.tile(np.array(b*b.T, float), (len(u), 1, 1))
    v = np.array([[-4, 0, 0], [1, -6, 8], [0, 14, 0], [15, 0, 0]])
    box = {"centre": centre, "g0": u, "wcov": cov}
    for other in (v, v[:1], v[:0], u):
        expected = []
        for x, c in zip(u, centre):
            x, c = sp.Matrix(x), sp.Matrix(c)
            valid = True
            for a in map(sp.Matrix, other):
                d = b.T*(a-x)
                p = c + (2*b*d/d.norm() if d.norm() else sp.zeros(3, 1))
                valid &= bool((p-x).norm() < (p-a).norm())
            expected.append(valid)
        np.testing.assert_array_equal(_iterate._isolated(box, other, 1.), expected)


def test_profile_screen():
    """rf-profile-screen. Recover the full-trial condition from a residual norm, including the scalar limit."""
    a = sp.Matrix(3, 2, sp.symbols("a0:6"))
    p = sp.Matrix(sp.symbols("p0:2"))
    r = vec("r")
    loss = (r - a*p).dot(r - a*p) / 2
    gradient = sp.Matrix([loss.diff(v) for v in p])
    zero = dict.fromkeys(p, 0)
    b = -gradient.subs(zero)
    h = gradient.jacobian(p)
    slack = loss - loss.subs(zero) - gradient.subs(zero).dot(p)/4
    assert is_zero(4*slack - 2*p.dot(h*p) + 3*b.dot(p))
    assert is_zero((loss - loss.subs(zero) + b.dot(p)/2)*2 - p.dot(h*p-b))
    u = sp.Matrix(2, 2, sp.symbols("u0:4"))
    d = sp.diag(*sp.symbols("d0:2"))
    root = sp.diag(*sp.symbols("l0:2"))
    transformed = root * u.T * d * p
    assert is_zero(p.dot(d*u*root**2*u.T*d*p) - transformed.dot(transformed))
    t, k, ratio, score = sp.symbols("t k ratio score", positive=True)
    target = sp.sqrt(k) * t * ratio * score / k
    residual = score / sp.sqrt(k)
    phi = (residual - target)**2/2
    gap = phi - phi.subs(t, 0) - t*phi.diff(t).subs(t, 0)/4
    assert is_zero(4*k*gap - t*ratio*score**2*(2*t*ratio-3))
    assert sp.Rational(1, 128) < sp.Rational(3, 256) < sp.Rational(1, 64)


def test_profile_screen_code():
    """rf-profile-screen. Along a principal axis the last secant alone fixes the proposed step."""
    from anri.maths.utils import float64
    from anri.refine import _iterate

    scale = np.array([1., 4.])
    axes = np.array([[0., -1.], [1., 0.]])
    lam = np.array([0.5, 2.])
    rhs = np.array([0., 8.])
    memory = (np.zeros((2, 2)),) * 2
    # H = diag(2, 8), giving the normal step (0, 1). For gradient change (0, 8)
    # the secant gives the last step. All operations on these inputs are dyadic.
    with float64():
        for ratio in (0.5, 1.5, 2., 128.):
            for screen in (True, False):
                delta = np.array([[0., ratio]])
                volume = np.array([4.]) if screen else None
                step, info, _ = _iterate._direction(scale, lam, axes, rhs, 2*rhs, delta, memory, volume)
                want = 1. if screen and ratio > 1.5 else ratio
                np.testing.assert_array_equal(step, [[0., want]])
                np.testing.assert_array_equal(info, [0.5, 2., 8., 8.*want, 0.])


def test_profile_scale():
    """rf-profile-scale. Project the last displacement onto H inverse times the gradient change."""
    b, c, d, g, a = sp.symbols("b c d g a", positive=True)
    s = sp.Matrix(sp.symbols("s:2"))
    y = sp.Matrix(sp.symbols("y:2"))
    h = sp.Matrix([[b, c], [c, d]])
    v = h.inv()*y
    loss = (s-g*v).dot(h*(s-g*v))
    f = s.dot(y)/y.dot(v)
    assert is_zero(loss.diff(g).subs(g, f))
    assert is_zero(loss.diff(g, 2)/2 - y.dot(v))
    # With curvature aH the gradient difference follows directly by differentiation.
    x = sp.Matrix(sp.symbols("x:2"))
    r = sp.Matrix(sp.symbols("r:2"))
    objective = a*x.dot(h*x)/2 - r.dot(x)
    grad = sp.Matrix([objective.diff(z) for z in x])
    yy = grad.subs(dict(zip(x, x+s))) - grad
    assert is_zero(a*s.dot(yy) - yy.dot(h.inv()*yy))
    inverse = h.inv()/a
    proj = sp.eye(2) - s*yy.T/s.dot(yy)
    assert is_zero(proj*inverse*proj.T + s*s.T/s.dot(yy) - inverse)
    assert is_zero(grad.subs(dict(zip(x, x-inverse*grad)), simultaneous=True))
    u = sp.Matrix(2, 2, sp.symbols("u:4"))
    z = sp.diag(b, c)
    t = sp.diag(a, d)
    val = t.inv()*u.T*z.inv()*y
    assert is_zero(val.dot(val)-y.dot(z.inv()*u*t**-2*u.T*z.inv()*y))
    trial, descent, curvature = sp.symbols("trial descent curvature", positive=True)
    change = -trial*descent + trial**2*curvature/2
    assert is_zero(4*(change + trial*descent/4) - trial*(2*trial*curvature - 3*descent))


def test_profile_scale_code():
    """rf-profile-scale. Last pair fixes x, and the complementary y reveals the scaled background inverse."""
    from anri.maths.utils import float64
    from anri.refine import _iterate

    scale = np.array([4., 1.])
    axes = np.eye(2)
    lam = np.array([0.5, 2.])
    rhs = np.array([0., 4.])
    memory = (np.zeros((2, 2)),) * 2
    # H = diag(8, 2), s = (1, 0), last change (8*a, 0). The y step is 2*gamma.
    # No rounding in these powers of two. A negative secant is discarded.
    with float64():
        for a, expected in ((4., 0.5), (0.25, 2.), (-2., 2.)):
            delta = np.array([[1., 0.]])
            previous = np.array([8*a, 4.])
            volume = np.array([1.])
            for vol, adjust, value in ((None, False, 2.), (volume, False, 2.), (volume, True, expected)):
                p, info, _ = _iterate._direction(scale, lam, axes, rhs, previous, delta, memory, vol, adjust)
                np.testing.assert_array_equal(p, [[0., value]])
                np.testing.assert_array_equal(info, [0.5, 2., 8., 4*value, 0.])
        # Two blocks. Let s=(1,1) and y=4 H s. Then gamma=1/4 from both
        # projections combined. The scaled inverse already fulfils the secant.
        blocks = (axes[:1, :1], axes[1:, 1:])
        got = _iterate._secant(scale, lam, blocks, np.array([8., -8.]), np.array([[1., 1.]]),
                               np.array([[32., 8.]]), True)
        np.testing.assert_array_equal(got, [0.25, -1.])


def test_profile_measured():
    """rf-profile-measured. Compute the exact local Hessian before comparing the two inverse proposals."""
    x, u, v, a, b = sp.symbols("x u v a b", nonzero=True, real=True)
    r = sp.Matrix([u*x, a + v*x*x/2])
    h = r.diff(x).dot(r.diff(x)).subs(x, 0)
    k = (r.dot(r)/2).diff(x, 2).subs(x, 0)
    assert h == u**2 and is_zero(k - h - a*v)
    z, s, t = sp.symbols("z s t", nonzero=True)
    q = k*z*z/2 - b*z
    y = q.diff(z).subs(z, s) - q.diff(z).subs(z, 0)
    inv = sp.solve(t*y - s, t)[0]
    p = inv*b
    assert is_zero(q.diff(z).subs(z, p))
    assert is_zero(h*p**2/(b*p) - h/k) and is_zero(k*p**2 - b*p)
    # The tangent screen rejects this exact step for H/K > 3/2.
    # Conversely a sufficient decrease on the tangent can fail the true test.
    e = b/h
    assert is_zero(4*(q.subs(z, p) - q.subs(z, 0) + b*p/4) + b*p)
    assert is_zero(4*(q.subs(z, e) - q.subs(z, 0) + b*e/4) - b*e*(2*k/h - 3))


def test_profile_measured_code():
    """rf-profile-measured. Dyadic eigenbasis and updates, including a volume that must be guarded."""
    from anri.maths.utils import float64
    from anri.refine import _iterate

    scale = np.array([1., 4.])
    axes = np.array([[0., -1.], [1., 0.]])
    lam = np.array([0.5, 2.])
    memory = (np.zeros((2, 2)),) * 2
    # H=diag(2,8). In both examples b is also the measured gradient change.
    with float64():
        for rhs, delta, expected, damp in (([0., 8.], [0., 4.], [0., 4.], 0.), ([4., 0.], [4., 0.], [1., 0.], 2.)):
            b = np.array(rhs)
            p, info, _ = _iterate._direction(scale, lam, axes, b, 2*b, np.array([delta]), memory,
                                            np.array([2.]), True, True)
            np.testing.assert_array_equal(p, [expected])
            np.testing.assert_array_equal(info, [0.5, 2., 8., b @ expected, damp])


def test_profile_shorter():
    """rf-profile-shorter. Fit an unknown polynomial using the observed values and directional derivative."""
    z, c0, ct, a, b, c = sp.symbols("z c0 ct a b c", real=True)
    t, d, k, gap = sp.symbols("t d k gap", positive=True)
    p = a + b*z + c*z*z
    cond = [p.subs(z, 0) - c0, p.diff(z).subs(z, 0) + 2*d, p.subs(z, t) - ct]
    model = p.subs(sp.solve(cond, [a, b, c]))
    assert is_zero(model - c0 + 2*d*z - (ct-c0+2*d*t)*z**2/t**2)
    ratio = sp.solve(model.diff(z), z)[0] / t
    assert is_zero(ratio - t*d/(ct-c0+2*d*t))
    rejected = {ct: c0 - t*d/2 + gap}
    assert sp.simplify(model.diff(z, 2).subs(rejected)).is_positive
    bound = sp.factor(ratio.subs(rejected))
    assert bound.is_positive and sp.factor(sp.Rational(2, 3) - bound).is_positive
    q = c0 - 2*d*t + k*t*t
    assert is_zero(q.diff(t).subs(t, t*ratio.subs(ct, q)))


def test_profile_shorter_code():
    """rf-profile-shorter. Binary inputs with exact clipped ratios, including nonfinite loss."""
    from anri.refine import _iterate

    for after, expected in ((18., 1/16), (9., 1/8), (130., 1/64), (10., 1/8), (np.inf, 1/8)):
        assert _iterate._shorter(0.25, 16., 10., after) == expected


def test_profile_volume_step():
    """rf-profile-volume-step. Differentiate the damped objective and bound its solution by sums of squares."""
    k, m, l, gap, t = sp.symbols("k m l gap t", positive=True)
    s = sp.diag(k, m)
    u = sp.Matrix([[1-t**2, -2*t], [2*t, 1-t**2]]) / (1+t**2)
    h = s*u*sp.diag(l, l+gap)*u.T*s
    assert is_zero(u.T*u-sp.eye(2))
    b = sp.Matrix(sp.symbols("b0:2"))
    p = sp.Matrix(sp.symbols("p0:2"))
    r = sp.Symbol("r", nonnegative=True)
    f = p.dot(h*p)/2 - p.dot(b) + r*(s*p).dot(s*p)/2
    grad = sp.Matrix([f.diff(q) for q in p])
    a = u.T*s.inv()*b
    z = sp.diag(1/(l+r), 1/(l+gap+r))*a
    trial = s.inv()*u*z
    assert is_zero(grad.subs(dict(zip(p, trial))))
    assert is_zero(p.dot(grad) - p.dot(h*p) + p.dot(b) - r*(s*p).dot(s*p))
    assert is_zero((s*p).dot(s*p) - k**2*p[0]**2 - m**2*p[1]**2)
    assert is_zero((s*trial).dot(s*trial) - z.dot(z))
    assert is_zero(a.dot(a) - (l+r)**2*z.dot(z) - gap*(2*(l+r)+gap)*z[1]**2)
    # rf-profile-shift. Extract the second eigencomponent from the physical solution.
    q = l + gap
    mode = (u.T*s*trial)[1]
    ratio = mode.subs(r, l)/mode.subs(r, 0)
    assert is_zero(ratio - sp.S.Half - gap/(2*(q+l)))
    assert is_zero(ratio - mode.subs(r, 1)/mode.subs(r, 0) - q*(1-l)/((q+l)*(q+1)))


def test_profile_volume_step_code():
    """rf-profile-volume-step. Solve the coupled system directly in physical coordinates."""
    from anri.maths.utils import float64
    from anri.refine import _iterate

    h = sp.Matrix([[4, 4], [4, 16]])
    rhs = sp.Matrix([-3, 0])
    step = h.inv()*rhs
    scale = np.array([2., 4.])
    axes = np.array([[1., 1.], [-1., 1.]])/np.sqrt(2.)
    lam = np.array([0.5, 1.5])
    b = axes.T@(np.array(rhs, float).ravel()/scale)
    with float64():
        for v in (4, sp.Rational(3, 2), 1, sp.Rational(3, 4), sp.Rational(1, 4)):
            expected, r = step, 0
            while 2*abs(expected[0]) > v:
                r = 2*r if r else sp.S.Half
                expected = (h+r*sp.diag(4, 16)).inv()*rhs
            got, damp = _iterate._volume_step(np.array(step, float).ravel(), np.array([float(v)]), scale, lam, axes, b)
            assert sp.Rational(float(damp)) == r
            # One root, a division, a projection and a back transform of two terms.
            # Per entry the absolute sum is bounded by the first entry (scale ratio two).
            np.testing.assert_allclose(got, np.array(expected, float).ravel(), **tol(abs(float(expected[0])), 12))


def test_pilot_tail():
    """rf-pilot-tail. Derive the combinatorial bound and shifted first two moments from Poisson counts."""
    n, j = sp.symbols("n j", integer=True, nonnegative=True)
    l = sp.Symbol("l", positive=True)
    def prob(i):
        return sp.exp(-l) * l**i / sp.factorial(i)

    # Every count n+j supplies at least one subset. Sum the right hand side over n >= 0.
    assert sp.simplify(sp.binomial(n+j, j)*prob(n+j)/prob(n) - l**j/sp.factorial(j)) == 0
    assert sp.simplify((n+1)*prob(n+1)/prob(n) - l) == 0
    assert sp.simplify((n+2)*(n+1)*prob(n+2)/prob(n) - l**2) == 0
    assert is_zero(n*(n-1)+n-n**2)
    c = sp.Symbol("c", positive=True, integer=True)
    raw = l**2*l**(c-1)/sp.factorial(c-1) + l*l**c/sp.factorial(c)
    assert sp.simplify(raw - (c+1)*l*l**c/sp.factorial(c)) == 0
    # Conditional on an affected neighbour, the central second moment before the cut
    # is l + l^2. The two central means are both at most l.
    p, q = sp.symbols("p q")
    assert is_zero(p**2-q**2-(p-q)*(p+q))
    assert is_zero(l+l**2+2*l*l-(l+3*l**2))
    assert (2*2+1)**2 - 1 == 24


def test_pilot_tail_code():
    """rf-pilot-tail. One retained connected triple and a separate cell exactly at the tail threshold."""
    from anri.maths.utils import float64
    from anri.refine import reading

    scan = {"det_shape": (3, 5), "omega": np.array([[8., 7.]])}
    frame, pixel = np.array([0, 0, 1, 0]), np.array([0, 1, 14, 2])
    raw = np.array([1., 4., 2.**-13, 6.])
    with float64():
        pieces = list(reading._recording_chunks([(0, frame, pixel, raw)], scan, 4, 3, 2))
    light, loss, var = [np.concatenate(t) for t in zip(*(piece[1:] for piece in pieces))]
    np.testing.assert_array_equal(light, raw)
    assert loss[2] == raw[2] and var[2] == 0
    # For no grouping, a count just above the threshold has strictly positive variance.
    with float64():
        pair = np.array([2.**-13, 2.**-12])
        block = next(reading._recording_chunks([(0, frame[:2], pixel[:2], pair)], scan, 4, 1, 2))
    assert block[3][0] == 0 < block[3][1]
    # Each member requires both others to exceed four. Sum probabilities independently.
    def above(u, j):
        return 1-sp.exp(-u)*sum(u**k/sp.factorial(k) for k in range(j))

    triple = [1, 4, 6]
    for i, u in zip((0, 1, 3), triple):
        others = sp.prod(above(q, 5) for q in triple if q != u)
        m1 = others * u * above(u, 4)
        m2 = others * (u*u*above(u, 3) + u*above(u, 4))
        expected = [float(a.evalf(30)) for a in (u-m1, m2-m1**2)]
        # Eight ring products of <= 12 factors, probability complements and final
        # subtraction. Bound by the uncut second raw moment and square of the mean.
        np.testing.assert_allclose([loss[i], var[i]], expected, **tol(u+2*u*u, 8*16+8))


def test_profile_fractions():
    """rf-profile-fractions. Start with two linear volumes in a log-light Jacobian."""
    v = sp.Matrix(sp.symbols("v0:2", positive=True))
    m = sp.Matrix(2, 2, sp.symbols("m0:4", positive=True))
    w = sp.diag(*sp.symbols("w0:2", positive=True))
    mu = m*v
    j = mu.applyfunc(sp.log).jacobian(v)
    f = j*sp.diag(*v)
    b = j.T*w*j
    d = sp.diag(*[(b*v)[i]/v[i] for i in range(2)])
    assert is_zero(f*sp.ones(2, 1) - sp.ones(2, 1))
    assert is_zero(sp.diag(*v)*d*v - f.T*w*sp.ones(2, 1))
    a = sp.Matrix(sp.symbols("a0:2"))
    assert is_zero(a.dot((d-b)*a) - b[0, 1]*v[0]*v[1]*(a[0]/v[0]-a[1]/v[1])**2)
    # When a clip is active the excess in the direction of the clipped change gives the slack.
    k, t, e = sp.symbols("k t e", positive=True)
    for sign in (-1, 1):
        clipped, raw = sign*t, sign*(t+e)
        assert is_zero(k*clipped*(raw-clipped) - k*t*e)
    # Expand the quadratic with a general measured lattice column.
    g = sp.Matrix(sp.symbols("g0:2"))
    c = sp.Matrix(sp.symbols("c0:2"))
    h, z = sp.symbols("h z")
    H = b.row_join(c).col_join(c.T.row_join(sp.Matrix([[h]])))
    p = a.col_join(sp.Matrix([z]))
    q = a.col_join(sp.Matrix([-z]))
    gain = 2*(g.dot(a) + z*(c.dot(a)+h*z)) - p.dot(H*p)
    base = a.dot(d*a) + h*z*z
    assert is_zero(gain - base - 2*a.dot(g-d*a) - a.dot((d-b)*a))
    assert is_zero(2*base - p.dot(H*p) - q.dot(H*q) - 2*a.dot((d-b)*a))
    # For ordinary Poisson counts the score equals the counts minus mu and w=diag(mu).
    r = sp.Symbol("r", positive=True)
    observed = (r-1)*mu
    assert is_zero(j.T*observed - (r-1)*j.T*sp.diag(*mu)*j*v)
    assert is_zero(c.dot(observed) - c.dot(sp.diag(*mu)*j*((r-1)*v)))


def test_profile_fractions_code():
    """rf-profile-fractions. Clip a coupled volume update, then solve for both lattices independently of the code."""
    from anri.maths.utils import float64
    from anri.refine import _iterate

    # The lattice normal is twice the identity. The two volume divisions by five
    # have binary-exact quotients for these scores, including those that clip.
    design = sp.Matrix([[1, 1, 1, 0], [1, 0, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1]])
    h = design.T*design
    assert rank(h) == 4
    x = sp.Matrix([[1, 0], [1, 0]])
    slots = [0, 2]
    shapes = [1, 3]
    b = h[slots, slots]
    assert b*sp.ones(2, 1) == sp.Matrix([5, 5])
    with float64():
        for g in ([10, 2, -10, 4], [sp.Rational(5, 4), 1, 0, -1]):
            rhs = sp.Matrix(g)
            vol = sp.Matrix([max(-sp.S.Half, min(sp.S.Half, rhs[i]/5)) for i in slots])
            geom = h[shapes, shapes].inv()*(rhs[shapes, :] - h[shapes, slots]*vol)
            step = _iterate._fraction_step(evaluate(x, {}), evaluate(h, {}), evaluate(rhs, {}).ravel())
            np.testing.assert_array_equal(step, evaluate(vol.row_join(geom), {}))


def test_profile_share_start():
    """rf-profile-share-start. Derive the fraction from independent intensities and bound the simultaneous step."""
    a, b, u, v, s, t = sp.symbols("a b u v s t", positive=True)
    m = sp.Matrix([[a, b], [s, t]])
    mu = m * sp.Matrix([u, v])
    j = mu.applyfunc(sp.log).jacobian([u, v])
    w = sp.diag(*sp.symbols("w:2", positive=True))
    h = j.T*w*j
    f = j*sp.diag(u, v)
    for i, vol in enumerate([u, v]):
        d = (h * sp.Matrix([u, v]))[i]/vol
        assert is_zero(vol**2*h[i, i] - f[:, i].dot(w*f[:, i]))
        assert is_zero(vol**2*(d-h[i, i]) - f[:, i].dot(w*f[:, 1-i]))
    # Write r = q.y > 0 and k = y.A.y > 0. Check each region of the clipped line minimiser.
    r, k, z = sp.symbols("r k z", positive=True)
    gain = 2*r*z - k*z*z
    assert is_zero(gain.diff(z).subs(z, r/k))
    assert is_zero((gain-k*z*z).subs(z, r/k))
    assert is_zero((gain-k*z*z).subs(z, 1) - 2*(r-k))
    # With a and z the proposed increments, C the off-block, the excess over
    # the exact-lattice-solve gain bound is twice the nonnegative slack.
    g, p, c, q, d = sp.symbols("g p c q d")
    full = 2*(g*p + (q + c*p)*z) - (d*p*p + 2*c*p*z + k*z*z)
    assert is_zero(full - (2*g*p-d*p*p+k*z*z) - 2*(q*z-k*z*z))


def test_profile_share_start_code():
    """rf-profile-share-start. Exact dyadic blocks, including simultaneous motion and zero residual."""
    from anri.maths.utils import float64
    from anri.refine import _iterate

    B = sp.Matrix([[3, 1], [1, 3]])
    eye = sp.eye(2)
    x = np.array([[1., 0.], [1., 0.]])
    order = [0, 2, 1, 3]
    with float64():
        for b, a, g in [(eye, B, [0, 0, 3, 3]), (eye, B, [0, 0, 3, -3]),
                        (B, eye, [2, -2, 2, 1]), (B, eye, [0, 0, 0, 0])]:
            c = eye/2
            h = b.row_join(c).col_join(c.row_join(a))
            assert h.is_positive_definite
            d = b*sp.ones(2, 1)
            dv = sp.Matrix([g[i]/d[i] for i in range(2)])
            q = sp.Matrix(g[2:]) - c.T*dv
            y = sp.Matrix([b[i, i]*q[i]/(d[i]*a[i, i]) for i in range(2)])
            z = y*min(1, y.dot(q)/y.dot(a*y)) if any(y) else y
            got = _iterate._fraction_step(x, evaluate(h[order, order], {}), np.array(g, float)[order], True)
            np.testing.assert_array_equal(got, evaluate(dv.row_join(z), {}))
