"""Exact checks for the simulation-only profile comparison."""

import numpy as np
import sympy as sp

from tests.theory.common import agree, evaluate, is_zero, rank, skew, tol, vec


def _adjacent(i, j):
    return i != j and abs(i % 3 - j % 3) <= 1  # only two rows


def _recorded(kept, size):
    """Definition by transitive closure, independent of the sparse perimeter algorithm."""
    result = set()
    for i in kept:
        component = {i}
        for _ in range(len(kept)):
            component |= {j for j in kept if any(_adjacent(k, j) for k in component)}
        if len(component) >= size:
            result |= component
    return result


def _settings():
    for mask in range(64):
        yield mask, {i for i in range(6) if mask & (1 << i)}


def test_profile_neighbour():
    """rf-profile-neighbour. Toggle the central pixel at fixed incident states of every other pixel."""
    for size in (1, 2, 3):
        for _, kept in _settings():
            observed = _recorded(kept, size)
            for i in range(6):
                without = _recorded(kept - {i}, size)
                assert without == _recorded(observed - {i}, size)
                assert without == _recorded(_recorded(kept | {i}, size) - {i}, size)
                eligible = any(_adjacent(i, j) for j in without)
                if eligible:
                    assert (i in observed) == (i in kept)
                if i not in observed:
                    assert eligible == any(_adjacent(i, j) for j in observed)


def test_profile_neighbour_code():
    """rf-profile-neighbour. All patterns in consecutive frames, touching every detector edge."""
    from anri.refine import _profile

    for size in (1, 2, 3):
        expected, present = {}, []
        for f, kept in _settings():
            observed = _recorded(kept, size)
            for i in range(6):
                eligible = any(_adjacent(i, j) for j in _recorded(kept - {i}, size))
                if i in observed:
                    present.append((f, i, 9 + i))
                if i in observed or eligible:
                    expected[f, i] = (9 + i if i in observed else 0, not eligible)
        frame, pixel, counts = np.asarray(present[::-1]).T
        indices = _profile._neighbours(frame, pixel, counts, (2, 3), size)
        assert len(indices[0]) == len(expected)
        assert {(f, i): (y, t) for f, i, y, t in zip(*indices)} == expected


def test_profile_score():
    """rf-profile-score. Differentiate the two tails by telescoping the Poisson series."""
    mu, y = sp.symbols("mu y", positive=True)
    j, c = sp.symbols("j c", integer=True, nonnegative=True)

    def pmf(k):
        return mu**k * sp.exp(-mu) / sp.factorial(k)

    assert sp.simplify(pmf(j + 1).diff(mu) - pmf(j) + pmf(j + 1)) == 0
    assert is_zero(pmf(0).diff(mu) + pmf(0))
    assert sp.simplify((j + 1) * pmf(j + 1) - mu * pmf(j)) == 0
    # q' = -p_c, (1-q)'=p_c by the first two identities. Chain rule on the three arguments.
    p, q = sp.symbols("p q", positive=True)

    def derivative(f):
        return mu * f.diff(mu) + (c - mu) * p * f.diff(p) - mu * p * f.diff(q)

    assert is_zero(derivative(p).subs(p, pmf(c)) - mu * pmf(c).diff(mu))
    b = mu * p / q
    a = mu + mu * p / (1 - q)
    log = y * sp.log(mu) - mu
    for term, score, curvature in (
        (log, y - mu, mu), (sp.log(q), -b, b * (c + 1 - mu + b)),
        (log - sp.log(1 - q), y - a, mu + (a - mu) * (c + 1 - a)),
    ):
        assert is_zero(derivative(term) - score)
        assert is_zero(-derivative(score) - curvature)
    # Shift the summation index once for E[N 1(N>c)] and twice for the second factorial moment.
    first = mu * (1 - q + p)
    second = mu**2 * (1 - q + p + c * p / mu) + first
    assert is_zero(first - mu * (1 - q) - b * q)
    assert is_zero(first - a * (1 - q))
    assert is_zero(second / (1 - q) - a**2 - derivative(a))
    # A conditional term may be negative. Split signed twice-costs
    # into positive and negative parts before comparing sums.
    pos, neg, photons, v, err = sp.symbols("pos neg photons v err", nonnegative=True)
    assert is_zero(pos + neg - (pos - neg) - 2*neg)
    # v = n*u. Insert computed + err for the exact sum in the bound
    # for fixed summands, then collect the error on the left.
    computed = sp.Symbol("computed", real=True)
    gap = err - v*(computed + 4*photons + err)/(1 - v)
    assert is_zero((1 - v)*gap - (1 - 2*v)*err + v*(computed + 4*photons))


def test_profile_score_code():
    """rf-profile-score. Evaluate independent finite lower-tail sums, then differentiate the log probabilities."""
    from anri.refine import _profile

    x = sp.Symbol("x", positive=True)
    for cut in (0, 1, 4):
        cases = [(j, c, t) for j in (sp.Rational(1, 2), 5, 28)
                 for c, t in ((0, False), (cut + 2, False), (cut + 1, True))]
        below = sum(x**j / sp.factorial(j) for j in range(cut + 1)) * sp.exp(-x)
        expected = []
        for mu, y, conditional in cases:
            if y:
                log = y * sp.log(x / y) - x + y
                if conditional:
                    log -= sp.log(1 - below)
            else:
                log = sp.log(below)
            score = x * log.diff(x)
            expected.append(evaluate(sp.Matrix([-log, score, -x * score.diff(x)]), {x: mu}).ravel())
        inputs = np.asarray(cases, float)
        # At these arguments the positive series is used at mu <= 5, with fewer than 48
        # terms to machine precision. Include the two tail evaluations and the d*a product.
        agree(np.array(expected).T, _profile._terms, inputs[:, 0], inputs[:, 1], inputs[:, 2].astype(bool), cut,
              **tol(max(28., (cut + 2.)**2), 128))


def test_profile_rank():
    """rf-profile-rank. Rotation propagation, integrated cells and the full joint design."""
    g, turn = vec("g"), vec("u")
    # Differentiate the first-order rotation. Every centroid derivative acts on this same product.
    assert is_zero(((sp.eye(3) + skew(turn)) * g).jacobian(turn) + skew(g))
    mean = sp.Matrix(3, 3, sp.symbols("m0:9"))
    s = sp.symbols("s0:6")
    cov = sp.Matrix([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
    v = sp.Symbol("v")
    parameters = [v, *mean, *s]
    # The design at the identity, with nonzero covariance. Weight and centroid are visible separately.
    values = {**dict(zip(mean, sp.eye(3))), **dict(zip(s, [1, 1, 2, 0, 0, 0])), v: 1}
    design = sp.zeros(0, 16)
    for i in range(3):
        h = mean[:, i]
        projected = ((sp.eye(3) + skew(turn)) * h).jacobian(turn)
        response = sp.Matrix([v, *h, *(projected * cov * projected.T)])
        design = design.col_join(response.jacobian(parameters).subs(values))
        if i == 1:
            block = design[:, 10:]
            assert rank(block) == 5 and block[:, -1] == sp.zeros(block.rows, 1)
    assert rank(design) == 16 and rank(design[:, :10]) == 10
    assert rank(design.row_join(design)) == 16
    # Polynomial columns on the log density at a diagonal Gaussian.
    x = sp.Symbol("x")
    a, d = sp.symbols("a d", positive=True)
    lo, hi = sp.symbols("l h")
    # First moment of the upper bin is strictly positive by the antiderivative.
    assert is_zero((-sp.exp(-x**2 / 2)).diff(x) - x * sp.exp(-x**2 / 2))
    t = sp.Matrix([[1, -a, hi], [1, 0, lo], [1, a, hi]])
    assert is_zero(t.det().subs(hi, lo + d) - 2 * a * d)
    tensor = sp.kronecker_product(t, t, t).subs({a: 1, hi: 2, lo: 1})
    columns = [i for i in range(27) if i // 9 + (i // 3) % 3 + i % 3 <= 2]
    assert len(columns) == rank(tensor[:, columns]) == 10
    # Curvature contraction after summing repeated contributions to the same cell.
    z = sp.Matrix(sp.symbols("z0:2"))
    r, u = sp.Matrix([1, 2]), sp.Matrix([3, 4])
    mu = sp.exp(z.dot(r)) + sp.exp(z.dot(u))
    row = sp.Matrix([sp.log(mu)]).jacobian(list(z))
    assert is_zero(row * mu - (sp.exp(z.dot(r)) * r + sp.exp(z.dot(u)) * u).T)
    assert is_zero((z.T * row.T * row * z)[0] - (row * z)[0]**2)


def test_profile_normal_code():
    """rf-profile-rank and rf-profile-columns. Add repeated sources before forming the joint product."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    mu, score, weights = [sp.Matrix(t) for t in ((2, 5, 3, 0), (3, -1, 2, 0), (4, 2, 1, 0))]
    rows = sp.Matrix([[2, 4], [4, -1], [1, 1], [2, -1], [4, 3], [3, 2]])
    pop = np.array([0, 0, 2, 0, 2, 1], np.int32)
    cells = ((0, 1, 2), (3, 4), (5,), ())
    matches = np.full((4, 3), -1, np.int32)
    j = sp.zeros(4, 6)
    for i, ids in enumerate(cells):
        for k, idx in enumerate(ids):
            matches[i, k] = idx
            start = 2 * pop[idx]
            j[i, start:start + 2] += rows[idx, :] / mu[i]
    normal = j.T * sp.diag(*weights) * j
    rhs = j.T * score
    # Up to two contributions, two divisions and a weighted dot of four terms per element.
    bound = j.applyfunc(abs)
    hm = float((bound.T * sp.diag(*weights) * bound).norm())
    bm = float((bound.T * score.applyfunc(abs)).norm())
    with float64():
        for active in (None, np.array([[2, 0], [1, 0]], np.int32)):
            h, b = _profile._normal(evaluate(rows, {}), pop, matches.reshape(2, 2, 3),
                                    *(evaluate(t, {}).ravel() for t in (mu, score, weights)), 3, 3, active)
            np.testing.assert_allclose(h, evaluate(normal, {}), **tol(hm, 16))
            np.testing.assert_allclose(b, evaluate(rhs, {}).ravel(), **tol(bm, 16))


def test_profile_batch():
    """rf-profile-batch. Inverse rule, copied parameters and the bounds on log terms."""
    t = sp.Symbol("t")
    u = sp.Matrix(3, 3, sp.symbols("u0:9"))
    m = sp.Matrix(3, 3, sp.symbols("m0:9"))
    dm = sp.Matrix(3, 3, sp.symbols("d0:9"))
    # d(UBI M) vanishes. Multiply by the adjugate to avoid any assumptions on the signs of its elements.
    assert is_zero(u * dm * m.det() - u * dm * m.adjugate() * m)
    x = sp.symbols("x0:2")
    response = [sp.Function(f"f{i}") for i in range(3)]
    owner = [1, 0, 1]
    copies = [f(x[k] + t) for f, k in zip(response, owner)]
    for k in range(2):
        together = sum(copies).subs(t, 0).diff(x[k])
        separate = sum(c.diff(t).subs(t, 0) for c, j in zip(copies, owner) if j == k)
        assert is_zero(together - separate)
    mu, eps, d, y = sp.symbols("mu eps d y", positive=True)
    def pmf(k):
        return mu**k * sp.exp(-mu) / sp.gamma(k + 1)

    assert sp.simplify(mu * pmf(d - 1) - d * pmf(d)) == 0
    z = sp.Symbol("z", positive=True)
    assert is_zero(sp.integrate(1 + (y + d) / z, (z, mu, mu + eps)) - eps - (y + d) * sp.log(1 + eps / mu))


def test_profile_tail():
    """rf-profile-tail. Divide out the first included count, bound the rest by geometric moments."""
    mu, t, d, y = sp.symbols("mu t d y", positive=True)
    def log(j, x):
        return j * sp.log(x) - x - sp.log(sp.gamma(j + 1))

    direct = log(y, y) - log(y, mu) + log(d, mu) + sp.log(t)
    assert is_zero(direct - (y * (sp.log(y) - 1) - (y - d) * sp.log(mu) - sp.log(sp.gamma(d + 1)) + sp.log(t)))
    z = sp.Symbol("z", nonnegative=True)
    g = 1 / (1 - z)
    first = z * g.diff(z)
    second = z * first.diff(z)
    assert is_zero(first - z / (1 - z)**2) and is_zero(second - z * (1 + z) / (1 - z)**3)
    # Substitute z = u/(8(1+u)) to prove each rational difference nonnegative by its coefficients.
    u = sp.Symbol("u", nonnegative=True)
    for low, high in ((z * (1 - z), first), (z * (1 - z) - first**2, second)):
        for f in (low - z + 8 * z**2, z + 8 * z**2 - high):
            a, b = sp.fraction(sp.cancel(f.subs(z, u / (8 * (1 + u)))))
            assert min(sp.Poly(a, u).all_coeffs() + sp.Poly(b, u).all_coeffs()) >= 0
            assert f.subs(z, sp.Rational(1, 8)) >= 0
    # Integrate the derivative bounds from zero to z for the logs.
    assert is_zero((sp.log(1 + z) - z).diff(z) + z / (1 + z))
    assert is_zero((-sp.log(1 - z) - z).diff(z) - z / (1 - z))
    assert 1 / (1 - sp.Rational(1, 8)) < 8


def test_profile_tail_code():
    """rf-profile-tail. The conditional score at the smallest possible positive count must remain negative."""
    from anri.refine import _profile

    mu = sp.Rational(1, 10**32)
    # Cut 1. For a conditional count of 2 the Poisson factorial and two powers cancel.
    t = 2 * (sp.exp(mu) - 1 - mu) / mu**2
    a = mu + 2 / t
    variance = mu + (a - mu) * (2 - a)
    expected = np.array([float(sp.N(v, 120)) for v in
                         (2 * sp.log(2) - 2 - sp.log(2) + sp.log(t), 2 - a, variance)])
    from anri.maths.utils import float64

    with float64():
        got = np.array(_profile._terms(np.array([float(mu)]), np.array([2.]), np.array([True]), 1)).ravel()
    # The log factorial is a gamma function and there are two differences. For score and
    # variance only division rounds and the 8 z^2 remainder is below one ulp here.
    np.testing.assert_allclose(got[0], expected[0], **tol(2., 32))
    np.testing.assert_allclose(got[1:], expected[1:], **tol(float(mu), 4))


def test_profile_scale_check():
    """rf-profile-scale-check. Allow arbitrary correlation and a nonzero bias."""
    a, b, c, d, f, u, v, s, t = sp.symbols("a b c d f u v s t", real=True)
    mean = sp.Matrix([s, t])
    y = mean + sp.Matrix([u, v])
    cov = sp.Matrix([[a, b], [b, c]])
    w = sp.Matrix([[d, f], [f, sp.Symbol("w")]])
    # Expand before replacing the five moments of the two centred errors.
    moments = {u**2: a, u*v: b, v**2: c, u: 0, v: 0}
    expected = sp.expand(y.dot(w*y)).subs(moments, simultaneous=True)
    assert sp.expand(expected - (w*cov).trace() - mean.dot(w*mean)) == 0
    # Build the covariance from correlated innovations with unit second moments.
    h, k, l, n = sp.symbols("h k l n", positive=True)
    m = sp.Symbol("m", real=True)
    lower = sp.Matrix([[h, 0], [m, k]])
    scale = sp.diag(l, n)
    C = scale * lower * lower.T * scale
    solved = lower.lower_triangular_solve(scale.inv() * y)
    assert sp.cancel(solved.dot(solved) - y.dot(C.inv()*y)) == 0
    e = mean + scale * lower * sp.Matrix([u, v])
    q = sp.expand(sp.cancel(e.dot(C.inv()*e))) / 2
    average = q.subs({u**2: 1, v**2: 1, u*v: 0, u: 0, v: 0}, simultaneous=True)
    assert sp.cancel(average - 1 - mean.dot(C.inv()*mean)/2) == 0


def test_profile_draw_check():
    """rf-profile-draw-check. Factor independent moments, allowing arbitrary errors within each map."""
    a, b = sp.symbols("a b", real=True)
    mu, second = sp.symbols("mu second", real=True)
    c = sp.Symbol("c", positive=True)
    moments = (1, mu, second)

    def expectation(f):
        return sum(coeff*moments[i]*moments[j] for (i, j), coeff in sp.Poly(f, a, b).terms())

    # One component. Summing uses linearity alone, without independent sites.
    diff = (a-b)**2 / (2*c)
    bias = a*b/c
    assert is_zero(diff + bias - (a**2+b**2)/(2*c))
    assert is_zero(expectation(diff) - (second-mu**2)/c)
    assert is_zero(expectation(bias) - mu**2/c)
    assert bias.subs({a: -1, b: 1}) < 0
    # In the square of a sum of K independent pair statistics, each ordered pair
    # of different labels has expectation E[ab]. Equal labels instead give E[a²].
    k = sp.Symbol("K", integer=True, positive=True)
    square = k*expectation(a**2) + k*(k-1)*expectation(a*b)
    variance = square/k**2 - expectation(a)**2
    centred = k*expectation(a**2) - square/k
    assert is_zero(variance - (second-mu**2)/k)
    assert is_zero(centred/(k*(k-1)) - variance)


def test_profile_frames():
    """rf-profile-frames. Arbitrarily correlated coordinates within a frame, independent between frames."""
    # The response is a linear map A. Each frame has arbitrary columns multiplying centred, unit-noise sources.
    a = sp.Matrix(2, 3, sp.symbols("a0:6"))
    x = sp.Matrix(3, 2, sp.symbols("x0:6"))
    y = sp.Matrix(3, 2, sp.symbols("y0:6"))
    u = sp.Matrix(sp.symbols("u0:4"))
    z = [a * x * u[:2, :], a * y * u[2:, :]]
    total = sum(z, sp.zeros(2, 1))
    cross = total * total.T - sum((v * v.T for v in z), sp.zeros(2))
    # Every remaining monomial is a product of centred sources from two different frames.
    for entry in cross:
        for powers in sp.Poly(entry, *u).monoms():
            assert sum(powers[:2]) == sum(powers[2:]) == 1
    assert is_zero(a * x.row_join(y) * x.row_join(y).T * a.T - a * (x * x.T + y * y.T) * a.T)


def test_profile_frames_code():
    """rf-profile-frames. With dyadic light all additions and divisions are exact."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    # Every column probes a different entry of a separate population.
    pairs = [(1, 0), (1, 1), (2, 0), (0, 0), (2, 1), (0, 1), (1, 0)]
    jac = np.arange(14, dtype=float).reshape(-1, 2)
    cell, pop = np.asarray(pairs).T
    frame = np.array([2, 2, 0])
    light = np.array([4., 1., 2.])
    score = np.array([3., 1., -2.])
    expected = np.zeros((3, 2, 2))
    for (i, j), row in zip(pairs, jac):
        expected[frame[i], j] += row * score[i] / light[i]
    with float64():
        got = _profile._scores(jac, pop, cell, frame, light, score, 2, 3)
    np.testing.assert_array_equal(got, expected.reshape(3, 4))


def test_profile_frame_parts():
    """rf-profile-frame-parts. Differentiate the count terms before grouping by frame and region."""
    x, y = sp.symbols("x y", positive=True)
    var = sp.Matrix([x, y])
    # Each tuple is (frame, region, sources, recorded count). One frame has two near cells.
    terms = [(0, 0, (x, y), 5), (0, 1, (x**2,), 7), (0, 0, (x*y,), 3),
             (1, 0, (y,), 2), (1, 1, (y**2, 2*x), 1)]
    weights = sp.symbols("t0:4")
    objective = 0
    direct = [sp.zeros(2, 1) for _ in range(2)]
    normal = sp.zeros(2)
    point = {x: 2, y: 1}
    for r, k, sources, count in terms:
        rate = sum(sources)
        probability = sp.exp(-rate)*rate**count/sp.factorial(count)
        objective -= (1+weights[2*r+k])*sp.log(probability)
        j = sp.Matrix([sp.log(rate)]).jacobian(var).T.subs(point)
        normal += j*j.T*rate.subs(point)
        direct[r] += j*(count-rate.subs(point))
    assert normal.det() > 0 and normal[0, 1] != 0
    output = sp.Matrix([[2, -1], [1, 3]])
    response = -output * normal.inv() * sp.Matrix([objective]).jacobian(var).T.subs(point)
    parts = response.jacobian(weights)
    near, far = parts[:, ::2], parts[:, 1::2]
    full = output * normal.inv() * sp.Matrix.hstack(*direct)
    assert is_zero(full-near-far)
    assert is_zero(full*full.T-near*near.T-far*far.T-near*far.T-far*near.T)

    a, d = (sp.Matrix(sp.symbols(s+"0:3")) for s in ("a", "d"))
    squares = sum((a[i]*d[j]-a[j]*d[i])**2 for i in range(3) for j in range(i))
    assert sp.expand(a.dot(a)*d.dot(d)-a.dot(d)**2-squares) == 0
    assert sp.expand(a.dot(a)+d.dot(d)+2*a.dot(d)).subs(dict(zip(d, -a))).expand() == 0


def test_profile_frame_parts_code():
    """rf-profile-frame-parts. Accumulate pairs of individual cell responses in the same frame."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    # Small integers give exact sums. No mixed contribution between frames or between sites.
    cells = [(0, 0, [1, 2]), (0, 1, [4, -1]), (0, 0, [2, 1]),
             (1, 0, [3, 5]), (1, 1, [-3, -5]), (2, 1, [-4, 0])]
    near = np.zeros((2, 3, 2))
    total = np.zeros_like(near)
    expected = np.zeros((3, 2, 2, 2))
    for f, a, p in cells:
        v = np.stack((p, p[::-1]))
        total[:, f] += v
        if not a:
            near[:, f] += v
        for g, b, q in cells:
            if f == g:
                w = np.stack((q, q[::-1]))
                expected[a if a == b else 2] += v[:, :, None]*w[:, None, :]
    with float64():
        got = _profile._frame_parts(total, near)
    np.testing.assert_array_equal(np.asarray(got), expected)


def test_profile_cone():
    """rf-profile-cone. Eliminate free coordinates from the constrained quadratic and bound the optimum."""
    # Complete the square using an invertible factor of the normal, with arbitrary cross terms.
    v, c, e = sp.symbols("v c e")
    f = sp.Matrix([[1, v, c], [0, 1, e], [0, 0, 1]])
    n = f.T * f
    b, x = vec("b"), vec("x")
    r = sp.Matrix([[0, 1, 0], [0, 0, 1]])
    z, y = sp.Matrix(sp.symbols("z0:2")), sp.Matrix(sp.symbols("y0:2"))
    free = sp.Symbol("w")
    p = sp.Matrix([free, *(z - r * x)])
    q = p.dot(n * p) / 2 - b.dot(p)
    stationary = sp.solve(q.diff(free), free)[0]
    step = p.subs(free, stationary)
    minimum = q.subs(free, stationary)
    assert is_zero(q - minimum - (free - stationary)**2 / 2)
    u = n.inv() * b
    a = r * n.inv() * r.T
    t = r * (x + u)
    ell = a.inv() * (z - t)
    assert is_zero(n * step - b - r.T * ell)
    assert is_zero(r * (x + step) - z)
    assert is_zero(minimum + b.dot(u) / 2 - (z - t).dot(ell) / 2)
    # A dual lower bound from subtracting y.z and minimising in the whole space.
    reduced = minimum - y.dot(z)
    lo = sp.solve([reduced.diff(s) for s in z], list(z), dict=True)[0]
    assert is_zero(reduced - reduced.subs(lo) - (ell - y).dot(a * (ell - y)) / 2)
    gap = minimum - reduced.subs(lo)
    assert is_zero(gap - y.dot(z) - (ell - y).dot(a * (ell - y)) / 2)
    assert is_zero(gap.subs(dict(zip(y, ell))) - z.dot(ell))
    h, k = vec("h"), vec("k")
    assert is_zero(sp.trace(h * h.T * k * k.T) - h.dot(k)**2)
    assert is_zero(sp.Matrix([minimum]).jacobian(list(z)) - ell.T)


def test_profile_projection():
    """rf-profile-projection. Trace norm, eigenvalue projection, nonexpansion and the spectral contraction."""
    def form(p):
        a, b, c, d, e, f = sp.symbols(p + "0:6")
        return sp.Matrix([[a, f, e], [f, b, d], [e, d, c]]), sp.Matrix([a, b, c, *[sp.sqrt(2) * j for j in (d, e, f)]])

    h, v = form("h")
    k, w = form("k")
    assert is_zero(sp.trace(h * k) - v.dot(w))
    d = sp.diag(*vec("d"))
    off = 2 * sum(h[i, j]**2 for i in range(3) for j in range(i))
    assert is_zero(sp.trace((h - d)**2) - sum((h[i, i] - d[i, i])**2 for i in range(3)) - off)
    s, t = sp.symbols("s t", nonnegative=True)
    # A negative eigenvalue -s incurs this nonnegative excess at t compared to zero.
    assert is_zero((t + s)**2 - s**2 - t * (2 * s + t))
    # Add the two variational inequalities for the projected points p and q.
    p, q = vec("p"), vec("q")
    i, j = vec("i"), vec("j")
    assert is_zero((i - p).dot(q - p) + (j - q).dot(p - q)
                   - (p - q).dot((p - q) - (i - j)))
    a, b, lam = sp.symbols("a b lam", positive=True)
    factor = 1 - 2 * lam / (a + b)
    assert is_zero(((b - a) / (a + b))**2 - factor**2 - 4 * (lam - a) * (b - lam) / (a + b)**2)


def test_profile_cone_code():
    """rf-profile-cone, rf-profile-projection. Exact coupled solution with one zero principal variance."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    x = sp.Matrix([4, *sp.eye(3), 2, 2, 1, 0, 0, 0])
    target = sp.Matrix([3, *sp.diag(sp.Rational(5, 4), 1, 1), 1, 1, 1, 0, 0, 1])
    # The Schur complement is the trace metric. The inverse pairs a strain change with a spread change.
    f = sp.eye(16)
    f[1, 10] = sp.Rational(1, 2)
    n = f.T * sp.diag(*([1] * 13 + [2] * 3)) * f
    # Candidate optimum S = (1,1,0)(1,1,0)^T + e3 e3^T. Normal Y = (1,-1,0)(1,-1,0)^T.
    # Their trace product vanishes. The off-diagonal gradient counts each symmetric entry twice.
    y = sp.Matrix([0] * 10 + [1, 1, 0, 0, 0, -2])
    p = target - x
    b = n * p - y
    assert y.dot(target) == 0
    d = np.sqrt(np.diag(np.array(n, float)))
    lam, u = np.linalg.eigh(np.array(n, float) / np.outer(d, d))
    with float64():
        got, info = _profile._cone(np.array(x.T, float), d, lam, u, np.array(b, float).ravel(), 1e-3)
    # Two solves with the scaled normal, a 6D Schur solve of condition 1 and two 3D projections.
    # Bound six matrix products/orthogonal transforms of length <= 16 by 16 ulps each.
    cond = lam[-1] / lam[0]
    np.testing.assert_allclose(got, np.array(target.T, float), **tol(4 * cond, 6 * 16))
    amount = b.dot(p)
    expected = [float(2 * amount - p.dot(n * p)), float(amount), 0.]
    np.testing.assert_allclose(np.asarray(info)[:3], expected, **tol(float(amount) * cond, 8 * 16))


def test_profile_accelerate():
    """rf-profile-accelerate. Subtract the quadratic expansions and sum the two lower bounds coordinatewise."""
    w, u, z, v, r, grad, opt = sp.symbols("w u z v r g x")
    a, alpha = sp.symbols("a alpha", positive=True)
    b = a / alpha**2
    p = u - r / b
    quadratic = grad * (w - p) + (a * (w - u)**2 - b * (p - u)**2) / 2
    lower = r * (w - u) + r**2 / (2 * b) + a * (w - u)**2 / 2
    assert is_zero(quadratic - lower - (grad - r) * (w - p))
    plus = (1 - alpha) * v + alpha * (u - r / a)
    excess = (a / 2) * ((plus - opt)**2 - (1 - alpha) * (v - opt)**2)
    excess -= (1 - alpha) * lower.subs(w, z) + alpha * lower.subs(w, opt)
    slack = (a / 2) * (1 - alpha) * ((z - u)**2 + alpha * (v - u)**2)
    assert is_zero((excess + slack).subs(u, (z + alpha * v) / (1 + alpha)))


def test_profile_accelerate_code():
    """rf-profile-accelerate. The diagonal case has a coordinatewise projection in the trace metric."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    # G = diag(4, 1, ...), alpha = 1/2. The search point is (2,1,0) on the diagonal.
    z = np.array([3., 1., 1., 0., 0., 0.])
    v = np.array([0., 1., -2., 0., 0., 0.])
    target = np.array([-1., 5., 4., 0., 0., 0.])
    g = np.diag([4., 1., 1., 1., 1., 1.])
    # Before projection (-1,2,1). The feasible minimiser of squared distance has diagonal (0,2,1).
    with float64():
        p, new = _profile._accelerate(z, v, target, g, 1., 4.)
    np.testing.assert_array_equal(p, np.array([0, 2, 1, 0, 0, 0]))
    # r = (8,-4,-4). All inputs and operations here are exactly representable.
    np.testing.assert_array_equal(new, np.array([-3, 3, 1, 0, 0, 0]))


def test_profile_blocks():
    """rf-profile-blocks. Form the Jacobian once, then split between cells including across a frame."""
    a, b, c, d = (vec(name) for name in "abcd")
    j = sp.Matrix.hstack(a + b, c, d).T
    w = sp.diag(*vec("w"))
    s = vec("s")
    eye = sp.eye(3)
    blocks = (eye[[1, 0], :], eye[[2], :])
    assert sum((p.T * p for p in blocks), sp.zeros(3)) == eye
    stack = sp.Matrix.vstack(*blocks)
    assert is_zero(j.T * w * j - sum(((p * j).T * p * w * p.T * (p * j) for p in blocks), sp.zeros(3)))
    assert is_zero(j.T * s - (stack * j).T * (stack * s))
    r = sp.diag(1, 0, 1)
    frame = sum(((p * j).T * (p * r * p.T) * p * s for p in blocks), sp.zeros(3, 1))
    assert is_zero(frame - (a + b) * s[0] - d * s[2])
    assert is_zero((a + b) * (a + b).T - a * a.T - b * b.T - a * b.T - b * a.T)
    padded = j.col_join(sp.zeros(2, j.cols))
    assert is_zero(padded.T * sp.diag(w, 0, 0) * padded - j.T * w * j)
    assert is_zero(padded.T * s.col_join(sp.zeros(2, 1)) - j.T * s)


def test_profile_columns():
    """rf-profile-columns. Build a full Jacobian from lights with known structural dependences."""
    v = sp.Matrix(sp.symbols("v:4", positive=True))
    light = sp.Matrix([v[0] + v[0]**2 + v[2], v[2]**2, v[1]*v[2], v[3] + v[1]])
    j = light.applyfunc(sp.log).jacobian(v)
    w = sp.diag(*sp.symbols("w:4"))
    b = sp.Matrix(sp.symbols("s:4"))
    a, g = sp.zeros(4), sp.zeros(4, 1)
    for indices, active in (([0, 1], [2, 0]), ([2, 3], [3, 1, 2])):
        select = sp.eye(4)[active, :].col_join(sp.zeros(1, 4))
        local = light[indices, :].applyfunc(sp.log).jacobian(v[active, :]).row_join(sp.zeros(2, 1))
        assert is_zero(j[indices, :] - local*select)
        a += select.T*(local.T*w[indices, indices]*local)*select
        g += select.T*(local.T*b[indices, :])
    assert is_zero(a - j.T*w*j)
    assert is_zero(g - j.T*b)


def test_profile_visibility():
    """rf-profile-visibility. Expand observed group events over independent incident threshold outcomes."""
    p = sp.symbols("p0:6", positive=True)
    z = sp.Symbol("z", positive=True)
    for m in (1, 2, 3):
        windows = (set(range(m)), set(range(3, 3 + m)))
        pgf = 0
        for _, kept in _settings():
            visible = _recorded(kept, m)
            assert all((w <= visible) == (w <= kept) for w in windows)
            probability = sp.prod(t if i in kept else 1 - t for i, t in enumerate(p))
            pgf += probability * z**sum(w <= visible for w in windows)
        product = sp.prod(1 + (z - 1) * sp.prod(p[i] for i in w) for w in windows)
        assert is_zero(pgf - product)

    # 1 + x <= exp(x). The gap is convex with stationary minimum zero at 0.
    x = sp.Symbol("x", real=True)
    gap = sp.exp(x) - 1 - x
    assert gap.subs(x, 0) == gap.diff(x).subs(x, 0) == 0
    assert gap.diff(x, 2).is_positive
    # Increasing Poisson survival follows also from test_profile_score's telescoping identity.
    s, nu, t = sp.symbols("s nu t", positive=True)
    exponent = t * s + nu * (sp.exp(-t) - 1)
    optimum = sp.log(nu / s)
    assert exponent.diff(t, 2).is_positive and is_zero(exponent.diff(t).subs(t, optimum))
    assert is_zero(exponent.diff(t).subs(t, 0) - (s - nu))
    assert is_zero(sp.limit(exponent.subs(s, 0), t, sp.oo) + nu)
    value = exponent.subs(t, optimum)
    assert is_zero(value - (s - nu + s * optimum))
    assert is_zero(value.diff(s) - optimum)
    assert is_zero(value.diff(nu) - (s - nu) / nu)


def test_profile_group_count():
    """rf-profile-group-count. Integrate the count on each of the two observable events."""
    v, w, r = sp.symbols("v w r", positive=True)
    n = sp.Symbol("n", integer=True, nonnegative=True)
    pmf = sp.exp(-v)*v**n/sp.factorial(n)
    assert is_zero(r**n*pmf-sp.exp((r-1)*v)*pmf.subs(v, r*v))
    # Poisson superposition by the product of the generating functions.
    pgf = sp.exp(v*(r-1))
    assert is_zero(pgf*pgf.subs(v, w)-pgf.subs(v, v+w))
    # Complementary events, built one member at a time. f is failure along the current prefix.
    f, p = sp.symbols("f p")
    assert is_zero(f+(1-f)*p-(1-(1-f)*(1-p)))
    # Enumerate the actual gates for three arbitrary independent counts, writing the
    # tilted probability of passing each gate as a separate integral.
    survive, tilt = vec("s"), vec("u")
    exact = 0
    for flags in range(8):
        if flags == 7:
            exact += sp.prod(tilt)
        else:
            exact += sp.prod(survive[i] if flags & (1 << i) else 1-survive[i] for i in range(3))
    assert is_zero(exact-1+sp.prod(survive)-sp.prod(tilt))
    # A nonnegative increment either keeps failure at zero, gives new success,
    # or increases the already observed sum. Write the increment of the statistic
    # as h. The same ratio with h=t-T proves the Markov comparison on the event.
    z, h, t = sp.symbols("z h t", nonnegative=True)
    rho = 1/(1+z)
    assert sp.simplify(sp.log(rho).expand(log=True)+sp.log(1+z)) == 0
    assert (h*sp.log(1+z)).is_nonnegative
    assert is_zero(rho**(t-h)/rho**t-sp.exp(h*sp.log(1+z)))
    assert sp.simplify(sp.diff(-t*sp.log(rho), t)).is_nonnegative
    # The origin uses exactly one subtraction after the common rounding / search.
    centre, width, offset = sp.symbols("centre width offset", integer=True)
    big = centre-width+(width+offset)
    small = centre-1+(1+offset)
    assert big == small == centre+offset
    half = sp.Symbol("half", integer=True, positive=True)
    for i in (-1, 0, 1):
        assert (half+i).is_nonnegative and (2*half-(half+i)).is_nonnegative


def test_profile_group_count_code():
    """rf-profile-group-count. Integrate every missing pattern separately and tilt the full group."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    values = sp.Matrix([[0, 0, 0], [1, 0, 3], [1, 2, 4], [4, 8, 15], [1000, 1200, 1100], [1, 15, 1200]])
    mu = np.asarray(values, float)
    for cut in (0, 4):
        def low(x, c=cut):
            return sp.exp(-x)*sum(x**j/sp.factorial(j) for j in range(c+1))

        for ratio in (sp.Rational(1, 4), sp.Rational(7, 8), sp.S.One):
            logs = []
            for cells in values.tolist():
                failures = [low(x) for x in cells]
                dropped = sum(sp.prod(1-a if mask & (1 << i) else a for i, a in enumerate(failures))
                              for mask in range(7))
                visible = sp.prod(sp.exp(-x)*(sp.exp(ratio*x)-sum((ratio*x)**j/sp.factorial(j)
                                  for j in range(cut+1))) for x in cells)
                logs.append(float(sp.log(dropped+visible).evalf(40)))
            with float64():
                got = np.asarray(_profile._group_transform(mu, cut, float(ratio)))
            if ratio==1:
                np.testing.assert_array_equal(got, 0.)
            else:
                np.testing.assert_array_equal(got[:2], 0.)
                # Up to cut+1 log-additions per member, two tails, one three-term reduction and
                # a final log-add. The bright tail is conditioned by the exponents themselves.
                for i in range(2, len(logs)):
                    np.testing.assert_allclose(got[i], logs[i], **tol(1+mu[i].sum(), 2*(cut+1)*3+16))


def test_profile_visibility_code():
    """rf-profile-visibility. Direct finite sums, including a zero-light padding group."""
    from anri.refine import _profile

    a = sp.Matrix([[1, 3, 2], [4, 2, 1], [3, 1, 1], [0, 0, 0]])
    v = sp.Rational(5, 2)
    for c in (0, 1, 4):
        def above(x, cut=c):
            return 1 - sp.exp(-x) * sum(x**j / sp.factorial(j) for j in range(cut + 1))

        nu = sum(sp.prod(above(v * t) for t in a.row(i)) for i in range(a.rows))
        observed = np.array([0, 1, 3])
        logs = [-nu, (1 - nu + sp.log(nu)) if nu.evalf(30) > 1 else 0, 0]
        expected = np.array(sp.Matrix([[nu] * 3, logs]).evalf(30), float)
        # Each survival has one log sum of <=5 terms, expm1, three factors and four sets.
        # The exponent derivative w.r.t. nu has magnitude at most one on the lower tail.
        groups = np.broadcast_to(np.array(a, float), (3, 4, 3))
        agree(expected, _profile._visibility, groups, np.full(3, float(v)), observed, c, **tol(3 * 4 * 10, 5 * 4 + 8))


def test_profile_fixed():
    """rf-profile-fixed. Derive conditional convexity and the rank test from the recording event."""
    # The beta coefficients by integration by parts. The j=0 coefficient is one.
    j, d = sp.symbols("j d", integer=True, positive=True)
    t, u = sp.symbols("t u", positive=True)
    # Differentiate at u = 1 - t using du/dt = -1 before expanding any symbolic powers.
    f = t**j * u**d
    assert is_zero((f.diff(t) - f.diff(u)) / f - j / t + d / u)
    coef = sp.factorial(d) / sp.factorial(d + j)
    # Subtract the integral of the next power to account for the extra (1-t).
    assert sp.simplify(coef * (j + d) - coef.subs(j, j-1)) == 0
    assert coef.subs(j, 0) == 1
    mu, y = sp.symbols("mu y", positive=True)
    T = sp.Function("T")(mu)
    f = -(y-d) * sp.log(mu) + sp.log(T)
    assert is_zero(f.diff(mu, 2) - (y-d)/mu**2 - T.diff(mu, 2)/T + (T.diff(mu)/T)**2)
    # Differentiate the original Poisson expressions directly, including zero and positive cuts.
    for c in (0, 1, 2, 4):
        q = sp.exp(-mu) * sum(mu**k / sp.factorial(k) for k in range(c+1))
        pmf = sp.exp(-mu) * mu**c / sp.factorial(c)
        b = mu * pmf/q
        cost = -sp.log(q)
        assert is_zero(cost.diff(mu, 2) - b*(c-mu+b)/mu**2)
        assert cost.diff(mu).subs(mu, 0) == int(c == 0)
        assert cost.diff(mu, 2).subs(mu, 0) == int(c == 1)
        if c:
            assert sp.limit(b.diff(mu) / mu, mu, 0) == 2 * int(c == 1)
    # A row's gradient and curvature in all intensities. A sum of positive rows has their common kernel.
    v, a, r = vec("v"), vec("a"), vec("r")
    loss = sp.Function("loss")(mu)
    s = -mu * loss.diff(mu)
    w = -mu * s.diff(mu)
    row = loss.subs(mu, a.dot(v))
    assert is_zero(sp.Matrix([row]).jacobian(list(v)).T + a * (s / mu).subs(mu, a.dot(v)))
    assert is_zero(r.dot(sp.hessian(row, v) * r) - ((w+s)/mu**2).subs(mu, a.dot(v))*a.dot(r)**2)
    design = sp.Matrix([[1, 2], [2, 4], [1, 0]])
    for diag in (sp.diag(1, 2, 3), sp.diag(1, 2, 0)):
        assert (design.T * diag * design).nullspace() == (diag * design).nullspace()


def test_profile_volume():
    """rf-profile-volume. Subtract the nonnegative step objective at a feasible point and a trial."""
    v, p, b = vec("v"), vec("p"), vec("b")
    h = sp.Matrix([[2, 1, 0], [1, 3, 1], [0, 1, 2]])

    def q(t):
        return t.dot(h * t)/2 - (h * v + b).dot(t)

    delta = 2*(q(v) - q(v+p))
    assert is_zero(delta - 2*b.dot(p) + p.dot(h*p))
    y = h*p-b
    assert is_zero(delta - p.dot(h*p) - 2*y.dot(v) + 2*y.dot(v+p))
    assert is_zero(y.subs(dict.fromkeys(p, 0)) + b)


def test_profile_fixed_code():
    """rf-profile-fixed. Independent gradients and log-light normal from the finite probability sums."""
    from anri.refine import _profile

    design = sp.Matrix([[2, 1], [1, 3], [1, 2], [0, 0], [0, 1]])
    vol = sp.Matrix([2, 0])
    counts = np.array([4, 3, 0, 0, 0])
    cond = np.array([False, True, False, False, False])
    x = sp.Symbol("x", positive=True)
    for c in (0, 1, 2):
        below = sp.exp(-x) * sum(x**j / sp.factorial(j) for j in range(c + 1))
        cost, grad, h, observed = sp.Integer(0), sp.zeros(2, 1), sp.zeros(2), sp.zeros(2)
        for i,y in enumerate(counts):
            a = design[i, :].T
            u = a.dot(vol)
            f = x - int(y)*(1 + sp.log(x / int(y))) if y else -sp.log(below)
            if cond[i]:
                f += sp.log(1 - below)
            cost += f.subs(x,u)
            grad += a * f.diff(x).subs(x,u)
            if u:
                h += a*a.T * ((x*f.diff(x)).diff(x)/x).subs(x,u)
            elif c:
                h += a*a.T * sp.limit((x*f.diff(x)).diff(x)/x, x, 0)
            if f.diff(x, 2).subs(x,u).evalf(30) > 0:
                observed += a*a.T
        expected = np.array([cost, *grad, *h, *observed], dtype=object)
        expected = np.array([float(v.evalf(30)) for v in expected])
        def flattened(a, v, y, flag, cut):
            values = _profile._fixed(a, v, y, flag, cut)
            return np.concatenate([np.ravel(t) for t in values])
        # log probabilities up to mu=4, at most 48 series terms, two derivatives, five rows and two design factors.
        agree(expected, flattened, np.array(design, float), np.array(vol, float).ravel(), counts, cond, c,
              **tol(4 * 3**2 * len(counts), 2 * 48 + 16))


def test_profile_region():
    """rf-profile-region. Score changes by one beyond its jump. Add Poisson counts via generating functions."""
    c = sp.symbols("c", integer=True, nonnegative=True)
    mu, delta, z, p, q = sp.symbols("mu delta z p q", positive=True)
    d = c + 1
    # Lower truncated first moment from n p_n = mu p_(n-1), with p=p_c, q=P(N<=c).
    low = mu * (q - p) / q
    assert is_zero((d - mu) - (-mu * p / q) - (d - low))
    # For A=0 the jump is d minus the mean on the upper tail. Bound the mean excess by mu.
    p_next = mu * p / d
    excess = mu + mu * p / (1 - q) - d
    assert is_zero(mu - excess - d * ((1 - q) - p_next) / (1 - q))
    # The independent increment has the claimed mean and takes the smaller law to the larger one.
    def pgf(x):
        return sp.exp(-x) * sp.exp(x * z)

    assert is_zero(pgf(mu) * pgf(delta) - pgf(mu + delta))
    assert is_zero(pgf(delta).diff(z).subs(z, 1) - delta)


def test_profile_region_code():
    """rf-profile-region. Dyadic half widths and coordinates for exact open and closed faces."""
    from anri.refine import _profile

    values = tuple(map(np.array, ([1, 0, 0], [1, 1, 5], [6., 0., 4.], [True, False, True])))
    extra = np.array([0, 0, 0, 1]), np.array([1, 5, 6, 6])
    table = _profile._panel(values, extra, 12)
    result = {(i, j): (y, a) for i, j, y, a in zip(*table)}
    assert len(table[0]) == len(result) == 5
    assert result == {(1, 1): (6, True), (0, 1): (0, False), (0, 5): (4, False),
                      (0, 6): (0, False), (1, 6): (0, False)}
    table = _profile._panel(None, (np.repeat(0, 2), np.repeat(1, 2)), 12)
    assert list(zip(*table)) == [(0, 1, 0, False)]
    point = np.array([[0, 0, 1], [1, 0, 1], [-1, -2, 1.5], [2, 0, 0], [0, 0, 2]])
    other = np.array([[2, 0, 1]])
    width = np.array([1., 2., .5])
    for target, outside in ((point[:1], other), (point[:1], other[:0]), (point[:0], other)):
        expected = [any(np.all(abs(x - y) <= width) for y in target) and
                    all(np.any(abs(x - y) > width) for y in outside) for x in point]
        np.testing.assert_array_equal(_profile._region(point, target, outside, width), expected)


def test_profile_work():
    """rf-profile-work. Complete the tangent square, then eliminate the nonnegative slacks."""
    n = sp.diag(*vec("n"))
    b, g = vec("b"), vec("g")
    p = n.inv() * b + g
    q = p.dot(n * p) / 2 - b.dot(p)
    assert is_zero(-2*q - b.dot(n.inv()*b) + g.dot(n*g))
    assert is_zero(2*b.dot(p) - p.dot(n*p) + 2*q)
    gap, slack, eps2 = sp.symbols("gap slack eps2", nonnegative=True)
    # U = max(D,0) + 2 gap. For U>0, either substitution makes max(D,0) strictly positive.
    upper = 18 * gap + slack
    assert is_zero(upper - 2*gap - sp.Rational(8, 9)*upper - slack/9)
    upper = eps2 + slack
    assert is_zero(upper - 2*gap - 7*eps2/8 - slack - 2*(eps2/16 - gap))


def test_profile_truth():
    """rf-profile-truth. Noncommutative products. For each orthogonal factor the transpose is its inverse."""
    left, h, d, b, u = sp.symbols("L H D B U", commutative=False)
    ref = b**-1 * u**-1
    f = left * d * h**-1
    inv = h * d**-1 * left**-1
    assert f * inv == inv * f == 1
    r, rt = left * h**-1, h * left**-1
    e0 = h * (d**-1 - 1) * h**-1
    true = ref * inv
    assert sp.expand(true - ref * (1 + e0) * rt) == 0
    k = b * true
    kt = left * d**-1 * h**-1 * u
    # Positive diagonal d gives a positive square root by orthogonal conjugation.
    root = left * d**-1 * left**-1
    assert root * root == kt * k
    assert sp.expand(root - 1 - r * e0 * rt) == 0
    assert k == u**-1 * rt * root


def test_profile_relative_map():
    """rf-profile-relative-map. Follow one Miller column through the two direct lattices."""
    h, c, u, v, p, q = sp.symbols("h C U V P Q", commutative=False)
    b = sp.Symbol("b", positive=True)
    # P,Q are left stretches. C,U,V are rotations so that inverse means transpose.
    estimated = u**-1*p/b
    true = v**-1*q/b
    gt = true**-1*c*h
    transport = estimated**-1*c**-1*true
    assert sp.expand(transport*gt - estimated**-1*h) == 0
    assert sp.expand(transport - p**-1*u*(v*c)**-1*q) == 0
    # The real map acts on the columns of the transposed UBI.
    dual = (p*u/b)*(q*v*c/b)**-1
    transposed = q*v*c*u**-1*p**-1
    assert sp.expand(dual*transposed-1) == 0
    y = transposed-1
    assert sp.expand(dual-(1-y+y**2*dual)) == 0


def test_profile_frequency():
    """rf-profile-frequency. Expand both parts of a complex coefficient, then sum the phases."""
    x, y = sp.symbols("x y", real=True)
    t = sp.sqrt(x*x+y*y)
    j = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    k = sp.Matrix([x, y, 0])/t
    up = sp.eye(3)[:, 2]
    ray = up.cross(k)
    a = sp.Matrix(3, 3, sp.symbols("a:9", real=True))
    b = sp.Matrix(3, 3, sp.symbols("b:9", real=True))
    z = a+sp.I*b

    def power(v):
        # v is real at every nonzero frequency. Only the coefficient is complex.
        return (z.conjugate()*v).dot(z*v)

    assert is_zero(sum(power(q) for q in (k, ray, up)) - sum(v*v for v in [*a, *b]))
    assert is_zero(power(j*k) - power(ray))
    assert is_zero(power(j*ray) - power(k))
    assert is_zero(power(j*up) - power(up))
    loc = sp.Matrix([*sp.symbols("i l", integer=True), 0])
    assert is_zero((j*loc).dot(j*k)-loc.dot(k))
    # For every spatial pair the two-axis inner product factors into two geometric sums.
    n = sp.Symbol("n", positive=True, integer=True)
    m = sp.Symbol("m", integer=True, nonnegative=True)
    r = sp.Symbol("r")
    series = sp.summation(r**m, (m, 0, n-1))
    assert series.subs(r, 1) == n
    unequal = series.args[-1][0]
    assert is_zero((1-r)*unequal-(1-r**n))
    assert is_zero(unequal.subs(r**n, 1))
    # Two equal axes produce the identity term for any input amplitude.
    power0 = sp.Symbol("P", nonnegative=True)
    assert is_zero(power0*series.subs(r, 1)**2/n**2-power0)


def test_profile_contrast():
    """rf-profile-contrast. Stacking the pairs in a direct sum gives these three dot products."""
    u, v, ci, cj, c, e, f = sp.symbols("U V Ci Cj C E F", commutative=False)
    measured = e*u*ci * ci**-1*c*cj * cj**-1*v**-1*f**-1
    assert measured == e*(u*c*v**-1)*f**-1
    ss = sp.Symbol("ss", positive=True)
    yy, sy, a = sp.symbols("yy sy a", real=True)
    b = sy / ss
    loss = yy - 2*a*sy + a**2*ss
    assert is_zero(loss - loss.subs(a, b) - (a - b)**2 * ss)
    assert is_zero(b.subs(sy, ss) - 1)
    assert is_zero(b.subs(sy, 0))


def test_profile_contrast_score():
    """rf-profile-contrast-score. Differentiate Rodrigues' rotation at an arbitrary nonzero axis angle."""
    t = sp.Symbol("theta", positive=True)
    s = sp.Symbol("s", real=True)
    n = sp.Matrix([0, 0, 1])
    v, d, a, b = map(vec, ("v", "d", "a", "b"))
    p = t*n + s*v
    length = sp.sqrt(p.dot(p))
    k = skew(p/length)
    r = sp.eye(3) + sp.sin(length)*k + (1 - sp.cos(length))*k*k
    R = r.subs(s, 0)
    push = r.diff(s).subs(s, 0)*R.T
    z = t/2
    g = n*n.dot(d) + z*sp.cot(z)*(d - n*n.dot(d)) + z*n.cross(d)
    uj = sp.Matrix([push[2, 1], push[0, 2], push[1, 0]])
    assert is_zero(push - skew(uj))
    assert is_zero(uj - n*n.dot(v) - (sp.sin(t)*(v - n*n.dot(v)) + (1 - sp.cos(t))*n.cross(v))/t)
    assert is_zero((g.dot(uj) - d.dot(v)).rewrite(sp.sin))
    assert g.applyfunc(lambda x: sp.limit(x, t, 0)) == d
    endpoints = ((sp.eye(3) + s*skew(a))*R*(sp.eye(3) + s*skew(b)).T).diff(s).subs(s, 0)
    assert is_zero(endpoints*R.T - skew(a - R*b))
    assert is_zero(g.dot(a - R*b) - g.dot(a) + (R.T*g).dot(b))
    # Two populations. The cross term remains even if many pairs use the same site.
    x, y = vec("x"), vec("y")
    assert is_zero((x + y).dot(x + y) - x.dot(x) - y.dot(y) - 2*x.dot(y))
    assert is_zero(x.dot(x)*y.dot(y) - x.dot(y)**2 - x.cross(y).dot(x.cross(y)))
    assert is_zero(a.dot(x)**2 - (a.T*x*x.T*a)[0])


def test_profile_strain_contrast():
    """rf-profile-strain-contrast. Start with an orthogonal eigensystem and positive stretch eigenvalues."""
    r, u, b, q, d = sp.symbols("R U B Q D", commutative=False)
    ref = b**-1 * u**-1
    stretch = q*d*q**-1
    e0 = r**-1*(stretch - 1)*r
    k = b*ref*(1+e0)*r**-1
    kt = r*(1+e0)*u
    assert sp.expand(k - (r*u)**-1*stretch) == 0
    assert sp.expand(kt*k - q*(d**2)*q**-1) == 0
    # In a symmetric sum, each diagonal occurs n-1 times and each ordered cross term once with sign -1.
    n = sp.Symbol("n", integer=True, positive=True)
    diag, cross = sp.symbols("diag cross")
    assert is_zero((n-1)*diag - cross - (n*diag - (diag + cross)))
    a, b1, c, f = sp.symbols("a b c f")
    assert is_zero((a-b1)*(c-f) - (a*c + b1*f - a*f - b1*c))


def test_profile_strain_score():
    """rf-profile-strain-score. A pair with either endpoint, for one component at a time."""
    x, y, a, b, step = sp.symbols("x y a b step")
    # Start with the pair residual as a function of its slope. Orthogonal
    # coordinate projections sum these scalar squares over the selected entries.
    residual = ((a - b) - step*(x - y))**2
    normal = sp.diff(residual, step) / 2
    cross = -normal.subs(step, 0)
    assert is_zero(sp.diff(cross, a) - (x - y))
    assert is_zero(sp.diff(cross, b) - (y - x))
    assert is_zero(sp.diff(normal, step) - cross.subs({a: x, b: y}))
    n = sp.Symbol("n", positive=True, integer=True)
    total = sp.Symbol("total")
    coeff = (n-1)*x - (total-x)
    assert is_zero(coeff - (n*x - total))
    assert is_zero(sp.diff(coeff, x)*total + n*coeff.subs(x, 0))
    shift, direction = sp.symbols("shift direction")
    changed = cross.subs({a: a + shift, b: b + shift})
    assert is_zero(changed - cross)
    # Independent frame coefficients of unit variance. Different sites use
    # the same coefficient for a given frame, giving the mixed term below.
    u, v, r, s = sp.symbols("u v r s")
    da, db = sp.symbols("da db")
    delta = cross.subs({a: a + direction*da, b: b + direction*db}) - cross
    partial = sp.diff(delta, direction)
    assert is_zero(delta - direction*partial)
    p, q = sp.symbols("p q")
    response = p*(u*da + r*db) + q*(v*da + s*db)
    moments = sum(response.subs({da: i, db: j})**2 for i in (-1, 1) for j in (-1, 1)) / 4
    assert is_zero(moments - (p*u + q*v)**2 - (p*r + q*s)**2)
    assert is_zero(moments - p**2*(u**2 + r**2) - q**2*(v**2 + s**2) - 2*p*q*(u*v + r*s))


def test_profile_pitch():
    """rf-profile-pitch. Derive a weighted sum from the slope residual, for one selected coordinate."""
    x = sp.Matrix(sp.symbols("x:4"))
    y = sp.Matrix(sp.symbols("y:4"))
    z = sp.Matrix(sp.symbols("z:4"))
    a, t = sp.symbols("a t")
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    keep = sp.symbols("k:6")
    # Independent indeterminates isolate the coefficient of an arbitrary edge.
    # An orthogonal coordinate projection just adds the selected residuals.
    loss = sum(k*((y[i]-y[j]) - a*(x[i]-x[j]))**2 for k, (i, j) in zip(keep, edges))
    normal = sp.diff(loss, a)/2
    num = -normal.subs(a, 0)
    den = sp.diff(normal, a)
    c = sp.Matrix([sp.diff(num, v) for v in y])
    for k, (i, j) in zip(keep, edges):
        unit = sp.eye(4)[:, i] - sp.eye(4)[:, j]
        assert c.diff(k) == unit*(x[i]-x[j])
    assert is_zero(sum(c))
    assert is_zero(num - y.dot(c))
    assert is_zero(den - x.dot(c))
    moved = num.subs(dict(zip(y, y+t*z)))
    assert is_zero(moved - num - t*z.dot(c))
    scale = sp.Symbol("scale", positive=True)
    truth = scale*sp.Matrix([0, 1, 1, 2])
    estimate = scale*sp.Matrix([0, 0, 2, 2])
    test = loss.subs(dict(zip(x, truth))).subs(dict(zip(y, estimate)))
    for adjacent, expected in ((False, 1), (True, 0)):
        values = {k: int(not adjacent or j == i+1) for k, (i, j) in zip(keep, edges)}
        obj = test.subs(values)
        assert sp.diff(obj, a, 2).is_positive
        assert is_zero(sp.diff(obj, a).subs(a, expected))


def test_profile_wall_transfer():
    """rf-profile-wall-transfer. Integrate a transverse Fourier mode over the square."""
    k, a, nx, ny = sp.symbols("k a nx ny", positive=True)
    x, y = sp.symbols("x y", real=True)
    mode = sp.cos(k*(nx*x+ny*y))
    half = a/2
    exact = sp.integrate(mode, (x, -half, half), (y, -half, half))/a**2

    def sinc(z):
        return sp.sin(z)/z

    assert is_zero(sp.expand_trig(exact)-sinc(k*nx*half)*sinc(k*ny*half))
    assert sp.limit(sinc(k*nx*half), nx, 0) == 1
    # lim-transfer with b=a. Check the printed rounding at the specified periods.
    for steps, first, diagonal in ((6, 8650, 8652), (3, 5568, 5589), (2, 2615, 2673)):
        u = sp.pi/steps
        beam = sp.exp(-u**2/(4*sp.log(2)))
        assert sp.floor((10**4*beam*sinc(u)).evalf(40)+sp.S.Half) == first
        assert sp.floor((10**4*beam*sinc(u/sp.sqrt(2))**2).evalf(40)+sp.S.Half) == diagonal
    m, j = sp.symbols("m j", integer=True)
    step = sp.symbols("step", positive=True)
    f = sp.symbols("f", real=True)
    phase = (f+m/step)*(x+j*step)-f*(x+j*step)
    assert sp.simplify(sp.exp(2*sp.pi*sp.I*(phase-m*x/step).expand())) == 1


def test_profile_wall_modes():
    """rf-profile-wall-modes. The sign of the curvature at the centre separates the two regimes."""
    y, d = sp.symbols("y d", real=True)
    f = sp.exp(-(y-d)**2/2)+sp.exp(-(y+d)**2/2)
    assert is_zero(f-f.subs(y, -y))
    score = d*sp.tanh(d*y)-y
    assert is_zero(sp.simplify((f.diff(y)-score.rewrite(sp.exp)*f).expand()))
    assert score.subs(y, 0) == 0 and score.diff(y).subs(y, 0) == d**2-1
    assert is_zero(sp.trigsimp(score.diff(y, 2)+2*d**3*sp.tanh(d*y)/sp.cosh(d*y)**2))


def test_profile_wall_jump():
    """rf-profile-wall-jump. Concatenate representative rotations and bound their angles."""
    a, b = sp.symbols("a b", nonnegative=True)
    dot = sp.symbols("dot", real=True)
    # Scalar part of q2*q1. Subtract the value for coincident axes.
    scalar = sp.cos(a/2)*sp.cos(b/2)-dot*sp.sin(a/2)*sp.sin(b/2)
    assert is_zero(sp.expand_trig(scalar-sp.cos((a+b)/2))-(1-dot)*sp.sin(a/2)*sp.sin(b/2))
    # Compose two relative rotations with the same middle representative.
    u, v, w, c, d = (sp.MatrixSymbol(s, 3, 3) for s in ("U", "V", "W", "C", "D"))
    step1 = v*c*u.I
    step2 = w*d*v.I
    assert (step2*step1).doit() == (w*(d*c)*u.I).doit()
    assert ((w*d*c)*(v*c).I).doit() == step2
    # Triangle slack at the two endpoint changes, in either direction.
    x, y, z, t = sp.symbols("x y z t", real=True)
    for sign in (-1, 1):
        gap = a+b-sign*(z-x)
        assert is_zero(gap-(a-sign*(y-x))-(b-sign*(z-y)))
        assert is_zero(sign*(z-t)-(sign*(x-t)-a-b)-(a+b+sign*(z-x)))


def test_profile_wall_rank():
    """rf-profile-wall-rank. A discrete threshold sweep with ties."""
    p, q, below, above, n, m = sp.symbols("p q below above n m", positive=True)
    # Descending thresholds. Each tied group consists of p positives and q negatives.
    # A horizontal distance q/m with vertical endpoints above/n and (above+p)/n.
    segment = (above/n+(above+p)/n)*q/(2*m)
    assert is_zero(n*m*segment-q*above-p*q/2)
    # Add this group at the high end of an arbitrary prefix. The new positive
    # scores increase every lower trapezoid's height by p in count units.
    old = sp.symbols("old")
    new = old+p*below+n*m*segment.subs(above, 0)
    assert is_zero(new-old-p*(below+q/2))


def test_profile_aperture():
    """rf-profile-aperture. Start at the Ewald sphere with an arbitrary axial coordinate."""
    k, r, h, width = sp.symbols("k r h width", positive=True)
    x, z = sp.symbols("x z", real=True)
    gx, = sp.solve(2*k*x + r**2, x)
    yy = r**2 - gx**2 - z**2
    t = r/(2*k)
    sine2 = yy/(yy+z**2)
    assert sp.cancel(sine2 - (1-z**2/(r**2*(1-t**2)))) == 0
    rot, div, wave = sp.symbols("rot div wave", positive=True)
    # Independent contributions of the two rotation axes, two beam tilts and bandwidth in ps-omega.
    cot2 = z**2/yy
    v = rot**2*(1+cot2) + div**2*(1+cot2) + wave**2*gx**2/yy
    assert sp.cancel(v*sine2 - rot**2 - div**2 - wave**2*t**2/(1-t**2)) == 0
    # Round up by a nonnegative amount and allow the worst half-frame centring.
    extra = sp.Symbol("extra", nonnegative=True)
    m = sp.Rational(7, 2)*width/h + sp.Rational(1, 2) + extra
    edge = (m + sp.Rational(1, 2))*h - h/2
    assert sp.expand(edge - sp.Rational(7, 2)*width).is_nonnegative


def _packed_maps(g0, m):
    """Expand the differential from its definition with full symmetric variables, then pick the unique entries."""
    g = m*g0
    n = g/g.norm()
    v = n + sp.Matrix([0, 0, -1 if n[2] < 0 else 1])
    t = (sp.eye(3) - 2*v*v.T/v.dot(v))[:, :2]
    dm = sp.Matrix(3, 3, sp.symbols("m0:9"))
    x, y, z, p, q, r, w = sp.symbols("x y z p q r w")
    s = sp.Matrix([[x, r, q], [r, y, p], [q, p, z]])
    small = t.T*s*t
    c = sp.Matrix([w, *dm*g0, small[0, 0], small[1, 1], small[0, 1]]).jacobian([w, *dm, x, y, z, p, q, r])
    u = vec("u")
    big = t*sp.Matrix([[x, z], [z, y]])*t.T
    entries = [big[0, 0], big[1, 1], big[2, 2], big[1, 2], big[0, 2], big[0, 1]]
    lift = sp.Matrix([w, *(u*g0.T/g0.dot(g0)), *entries]).jacobian([w, *u, x, y, z])
    return c, lift


def test_profile_directions():
    """rf-profile-directions. Establish the projection identities independently of the chosen tangent basis."""
    v, n, g, g0 = map(vec, ("v", "n", "g", "h"))
    p = sp.eye(3) - 2*v*v.T/v.dot(v)
    assert is_zero(p.T*p - sp.eye(3))
    for sign in (-1, 1):
        a = n + sign*sp.eye(3)[:, 2]
        assert is_zero(2*a.dot(n) - a.dot(a) - (n.dot(n)-1))
    # Hence p n = n - a. The first two columns form an orthonormal basis of the perpendicular plane.
    t = sp.eye(3) - g*g.T/g.dot(g)
    assert is_zero(skew(g)*t - skew(g))
    assert is_zero((v*g0.T/g0.dot(g0))*g0 - v)
    # The rotating-centroid derivative is the only way S enters. The lifted perturbation is t S t.
    a = sp.Matrix(3, 3, sp.symbols("a:9"))
    assert is_zero(skew(g)*a*skew(g).T - skew(g)*t*a*t*skew(g).T)
    c, lift = _packed_maps(sp.Matrix([2, -2, 1]), sp.eye(3))
    assert c*lift == sp.eye(7) and rank(c) == 7


def test_profile_directions_code():
    """rf-profile-directions. Every coefficient including the two shear conventions."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    m = sp.Matrix([[1, 0, 1], [1, 1, 0], [0, 0, 1]])
    x = np.array([4, *m, 1, 2, 3, 0, 0, 0], float)
    for g0 in (sp.Matrix([0, 0, 1]), sp.Matrix([1, 2, -3]), sp.Matrix([3, 0, 0]), sp.Matrix([1, -2, 2])):
        c, lift = _packed_maps(g0, m)
        for size, n in ((10, 4), (16, 7)):
            with float64():
                a, b = _profile._directions(x[:size], np.array(g0, float).ravel())
            # Exact integer matrix-vector products. Both normalisations are separated from zero
            # (norm >= 1, v.v >= 2). Fewer than 48 operations through the last shear with terms <= 4.
            np.testing.assert_allclose(a, evaluate(c[:n, :size], {}), **tol(4., 48))
            np.testing.assert_allclose(b, evaluate(lift[:size, :n].T, {}), **tol(4., 48))


def test_profile_row():
    """rf-profile-row. Derive a row sum from the original per-frame equations, including an empty score."""
    n = sp.Matrix([[3, 1, 0], [1, 3, 1], [0, 1, 2]])
    p = sp.Matrix(2, 3, sp.symbols("p0:6"))
    scores = [vec(name) for name in "abc"]
    dx = [n.inv() * b for b in scores]
    direct = sum((p * x * x.T * p.T for x in dx), sp.zeros(2))
    rows = (sp.Matrix.hstack(scores[2], scores[1]), sp.Matrix.hstack(scores[0], sp.zeros(3, 1)))
    # Orthogonal eigenvectors and positive scales. Test the inverse by multiplication.
    a, b = sp.symbols("a b", nonzero=True)
    u = sp.Matrix([[3, -4], [4, 3]]) / 5
    scale = sp.diag(a, b)
    lam = sp.diag(*sp.symbols("l0:2", positive=True))
    factors = scale.inv() * u * lam.inv() * u.T * scale.inv()
    assert is_zero(scale * u * lam * u.T * scale * factors - sp.eye(2))
    blocks = [p * n.inv() * r for r in rows]
    assert is_zero(direct - sum((x * x.T for x in blocks), sp.zeros(2)))


def test_profile_row_code():
    """rf-profile-row. Solve rational equations before reading the spin and symmetric stretch at identity."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    for size in (10, 16):
        n = 2 * size
        x = np.zeros((2, size))
        x[:, [0, 1, 5, 9]] = 1.
        u = sp.eye(n)
        for i in range(size):
            j = i + size
            u[i, i] = u[j, j] = sp.Rational(3, 5)
            u[i, j] = -sp.Rational(4, 5)
            u[j, i] = -u[i, j]
        d = sp.diag(*([1, 2] * size))
        lam = sp.diag(*([1] * size + [2] * size))
        b = sp.Matrix(n, 3, lambda i, j: 0 if j == 1 else (3*i + 5*j) % 7 - 3)
        delta = (d * u * lam * u.T * d).inv() * b
        factors = np.asarray(d.diagonal(), float).ravel(), np.asarray(lam.diagonal(), float).ravel(), np.array(u, float)
        with float64():
            cov, raw = _profile._uncertainty(x, factors, np.array(b.T, float))
        for k in range(2):
            z = delta[k * size:(k + 1) * size, :]
            # At identity dM = skew(dtheta) - dE. Spread does not enter the central lattice directly.
            turn = sp.Matrix.vstack(z[8, :] - z[6, :], z[3, :] - z[7, :], z[4, :] - z[2, :]) / 2
            strain = -sp.Matrix.vstack(2*z[1, :], 2*z[5, :], 2*z[9, :], z[8, :] + z[6, :],
                                       z[3, :] + z[7, :], z[4, :] + z[2, :]) / 2
            y = sp.Matrix.vstack(turn, strain)
            # Each row of the inverse has norm at most one, mixing only two sites. Two nonzero
            # frames give products bounded by 2*(sqrt(2)*3)^2. Two matrix products, the identity
            # polar factors, the six symmetric sums and the final product take < 4*n+64 operations.
            for actual, expected in ((cov[k], y*y.T), (raw[k], z*z.T)):
                np.testing.assert_allclose(actual, evaluate(expected, {}), **tol(36., 4*n+64))


def test_profile_coincident():
    """rf-profile-coincident. Differentiate the two independently weighted profiles before making them equal."""
    a, b, v, w, dv, dw = sp.symbols("a b v w dv dw")
    step, t = sp.symbols("step t")
    f = sp.Function("f")
    signal = (v + step*dv)*f(t + step*a) + (w + step*dw)*f(t + step*b)
    derivative = signal.diff(step).subs(step, 0)
    assert is_zero(derivative - f(t)*(dv+dw) - f(t).diff(t)*(v*a+w*b))
    assert is_zero(derivative.subs({a: w, b: -v, dw: -dv}))
    assert is_zero(signal.subs({a: 0, b: 0, dw: -dv}) - (v+w)*f(t))
    # With a full-rank design, use the left inverse on the single-profile response.
    n = 15
    a1, a2 = (sp.diag(1, *([m]*n)) for m in (3, 5))
    mixed = sp.Matrix.hstack(a1, a2)
    assert rank(mixed.T*mixed) == 16
    exchange = sp.Matrix.vstack(sp.diag(1, *([5]*n)), -sp.diag(1, *([3]*n)))
    assert rank(exchange) == 16 and is_zero(mixed * exchange)
    separated = sp.diag(a1, a2)
    assert rank(separated.T*separated) == 32


def test_profile_disk():
    """rf-profile-disk. Unit quaternions, exclusive envelopes, sensitivity and a product feasible set."""
    from itertools import product

    theta = sp.Symbol("theta", real=True)
    # Right multiplication by the relative unit rotation gives a scalar projection
    # cos(theta/2) and an orthogonal part of length sin(theta/2).
    distance = (1-sp.cos(theta/2))**2 + sp.sin(theta/2)**2
    assert sp.trigsimp(sp.expand_trig(distance-4*sp.sin(theta/4)**2), method="fu") == 0
    indicators = list(product((0, 1), repeat=3))
    mask = sp.Matrix([[u[i] * sp.prod(1-u[j] for j in range(3) if j != i) for i in range(3)]
                      for u in indicators])
    assert mask.T * mask == sp.eye(3)
    # Every active observation sees two parameters of one component, with two
    # different projections. Derive the joint system by differentiating the loss.
    x = sp.Matrix(sp.symbols("x0:6"))
    y = sp.Matrix(sp.symbols("y0:16"))
    residual = y - sp.kronecker_product(mask, sp.Matrix([[1, 2], [1, -2]])) * x
    loss = residual.dot(residual)/2
    normal = sp.hessian(loss, x)
    block = sp.diag(2, 8)
    assert normal == sp.diag(block, block, block)
    r = sp.symbols("r0:3")
    corr = [sp.Matrix([[1, a], [a, 1]]) for a in r]
    t = sp.Symbol("t")
    assert is_zero(sp.diag(*corr).charpoly(t).as_expr() - sp.prod(a.charpoly(t).as_expr() for a in corr))
    gain = loss.subs(dict.fromkeys(x, 0)) - loss
    partials = [gain.subs({v: 0 for k, v in enumerate(x) if k//2 != i}) for i in range(3)]
    assert is_zero(gain-sum(partials))
    # Subtracting separate optimum values leaves the sum of the same three slacks.
    opt = sp.symbols("a0:3")
    assert is_zero(sum(opt)-gain-sum(u-q for u, q in zip(opt, partials)))


def test_profile_overlap():
    """rf-profile-overlap. Count mask membership and differentiate one loss of summed light."""
    from itertools import combinations, product

    for sites in product((0, 1), repeat=4):
        exclusive = [v * sp.prod(1-u for k, u in enumerate(sites) if k != j) for j, v in enumerate(sites)]
        assert sum(exclusive) == int(sum(sites) == 1)
    x = sp.Matrix(sp.symbols("x:3"))
    v = sp.Matrix(sp.symbols("v:3"))
    levels = [sp.Function(f"f{i}")(z) for i, z in enumerate(x)]
    y = sp.Symbol("y")
    for count in (1, 2, 3):
        total = sum(levels[:count])
        s = sp.Symbol("s")
        phi = sp.exp(s)-y*s
        gradient = sp.Matrix([phi.subs(s, sp.log(total)).diff(z) for z in x])
        jac = sp.Matrix([u.diff(z)/total if i < count else 0 for i, (z, u) in enumerate(zip(x, levels))])
        assert is_zero(gradient - phi.diff(s).subs(s, sp.log(total))*jac)
        work = [jac[i]*v[i] for i in range(count)]
        normal = jac*jac.T
        assert is_zero(v.dot(normal*v) - sum(work)**2)
        major = count*sp.diag(*normal.diagonal())
        assert is_zero(v.dot((major-normal)*v) - sum((i-j)**2 for i, j in combinations(work, 2)))
    # For arbitrary count m, the diagonal in the difference has m-1 copies of each
    # square and the symmetric ordered off-diagonal contributes -2 for each pair.
    m, a, b = sp.symbols("m a b")
    assert is_zero(m*(a*a+b*b) - (a+b)**2 - (m-1)*(a*a+b*b) + 2*a*b)


def test_profile_address():
    """rf-profile-address. Scatter intensities by sensor address, then differentiate the total log light."""
    x = sp.Matrix(sp.symbols("x:3", positive=True))
    y = sp.Matrix(sp.symbols("y:3", positive=True))
    keys = [[1, 0], [2], [2, 0, 1], [1]]
    pick = [sp.eye(3)[idx, :] for idx in keys]
    raw = [sp.Matrix([x[0]**2, 2*x[0]]), sp.Matrix([x[0]]), sp.Matrix([x[1], 3*x[1], x[1]]), sp.Matrix([x[2]])]
    a = [0, 0, 1, 2]
    count = sp.diag(2, 3, 2)
    assert sum((e.T*e for e in pick), sp.zeros(3)) == count
    mu = sum((e.T*w for e, w in zip(pick, raw)), sp.zeros(3, 1))
    ll = sp.Matrix([y[i]*sp.log(q)-q for i, q in enumerate(mu)])
    parts = sum(sp.ones(len(idx), 1).dot(e*count.inv()*ll) for idx, e in zip(keys, pick))
    assert is_zero(parts - sum(ll))
    for j, e, w in zip(a, pick, raw):
        assert is_zero(e*mu.applyfunc(sp.log).diff(x[j]) - sp.diag(*(e*mu)).inv()*w.diff(x[j]))


def test_profile_address_code():
    """rf-profile-address. The curvature and score at each visit use the total incident light."""
    import jax.numpy as jnp

    from anri.maths.utils import float64
    from anri.refine import _profile

    # Add 1 and 2 at address one and 2 at address zero. Padding cannot add the fifth (unused) light.
    with float64():
        idx = jnp.array([1, 0, -1])
        total = _profile._add_light(jnp.array([1., 1.]), jnp.array([1., 2., 2., 0., 8.]),
                                    jnp.array([0, 0, 1, 0]), idx)
        np.testing.assert_array_equal(total, [3, 4])
        value, mu, score, w = _profile._shared_terms(
            total, jnp.array([2, 3]), idx, jnp.array([8., 2., 0.]), jnp.zeros(3, bool), 1
        )
    np.testing.assert_array_equal(mu, [4, 3, 0])
    np.testing.assert_array_equal(score, [4, -1, 0])
    np.testing.assert_array_equal(w, [4, 3, 0])
    # Twice the ordinary Poisson likelihood ratio to each observed maximum.
    loss = 2*((8*sp.log(2)-4)/3 + (1 + 2*sp.log(sp.Rational(2, 3)))/2)
    # A division, logarithm, product, two subtractions, division and sum.
    scale = 2*((8*sp.log(2)+4)/3 + (1 + 2*sp.log(sp.Rational(3, 2)))/2)
    np.testing.assert_allclose(value, float(loss.evalf(30)), **tol(float(scale), 9))


def test_profile_complete():
    """rf-profile-complete. Test both region rules on each fixed coordinate."""
    k = sp.Symbol("k", positive=True, integer=True)
    for n in (k, 2*k):
        assert sp.floor((2*n-1)/2)+1 == n
    for a in range(8):
        for b in range(8):
            i = [(a >> j) & 1 for j in range(3)]
            p = [(b >> j) & 1 for j in range(3)]
            z = sp.prod(1-u for u in i)
            counts = [u+z*v for u, v in zip(i, p)]
            assert set(counts) <= {0, 1}
            assert counts == (i if any(i) else p)
            assert sum(counts) == sum(i)+z*sum(p)
            assert int(not any(counts)) == z*sp.prod(1-v for v in p)


def test_profile_support_audit():
    """rf-profile-support-audit. Enumerate every route from the raw source integral to one receiver."""
    light = sp.Symbol("y", positive=True)
    for group in (False, True):
        for tile in (False, True):
            for window in (False, True):
                full = light if window else 0
                finite = light if group and tile and window else 0
                wide = light if group and tile else 0
                h = (1-int(group))*int(window)*light
                j = int(group)*(1-int(tile))*int(window)*light
                b = int(group)*int(tile)*(1-int(window))*light
                assert h*j == 0 and h.is_nonnegative and j.is_nonnegative and b.is_nonnegative
                assert full-finite == h+j and wide-full == b-h-j
                assert (h+j == 0) == ((not window) or (group and tile))
    # A missing in-window source and a second source of equal light outside its native window.
    y = (light, light)
    full = sum(y[i] for i in (0,))
    wide = sum(y[i] for i in (1,))
    finite = sum(y[i] for i in {0} & {1})
    assert full == wide and full-finite == light
    # Positive expected light l_j = c_j F_j at each source, changed to c_j F'_j.
    # Split the difference with either ratio endpoint term by term, with no division by a zero total.
    c, f, lo, a, b = sp.symbols("c f lo a b", positive=True)
    changed = f*(lo+a)
    hi = lo+a+b
    assert sp.factor(c*changed-lo*c*f) == c*f*a
    assert sp.factor(hi*c*f-c*changed) == c*f*b


def test_profile_tile_cover():
    """rf-profile-tile-cover. Eliminate the integer witness from the two sets of inequalities."""
    x, y = sp.symbols("x y", integer=True)
    a, b = sp.symbols("a b", integer=True, nonnegative=True)
    # The larger lower endpoint works if each lower endpoint is below both upper endpoints.
    assert (x+a)-(x-a) == 2*a and (y+b)-(y-b) == 2*b
    assert (y+b)-(x-a) == a+b-(x-y)
    assert (x+a)-(y-b) == a+b+(x-y)
    # Scale the difference into integers. Check the greatest included and first excluded distance.
    r, w, d = sp.symbols("r w d", integer=True, positive=True)
    half = sp.Rational(1, 2)
    assert (w*r+half)-w*r == half
    assert sp.expand(w*(r+1)-(w*r+half)) == w-half
    assert (w-half).is_positive
    assert (d+1)-(d+half) == half  # zero radius
    # Euclidean division recovers tile and source even when the tile receives multiple frame hits.
    n, tile = sp.symbols("n t", integer=True, positive=True)
    assert sp.Mod(tile*n+x, n) == sp.Mod(x, n)
    assert sp.floor(sp.expand((tile*n+x)/n)) == tile+sp.floor(x/n)
    old, hit, again = sp.symbols("o h g")
    member = sp.Or(old, hit, again)
    assert sp.simplify_logic(sp.Implies(hit, member)) == sp.true
    assert sp.simplify_logic(sp.Implies(old, member)) == sp.true
    assert sp.simplify_logic(sp.Or(member, hit)) == member


def test_profile_tile_cover_code():
    """rf-profile-tile-cover. Direct integer address sets including boundaries, singleton axes and repeats."""
    from itertools import product

    from anri.refine import _profile

    origins = np.array([[0, 0, 0], [0, 0, 3], [3, 0, 0], [3, 3, 0], [6, 3, 3]])
    q = np.array([[0, -1, 4], [1, 2, 0], [2, 3, 3], [3, 3, 1], [4, 4, 1], [6, 2, 2], [6, 2, 2]])
    sources = np.array([[0, 0, 1], [1, 1, 0], [2, 0, 1], [1, 1, 1], [1, 1, 1], [0, 1, 0], [0, 1, 0]])
    for tile, half in (((3, 3, 3), (1, 2)), ((1, 1, 3), (0, 1)), ((1, 1, 1), (0, 0))):
        windows = [set(product([f], range(i-half[0], i+half[0]+1), range(j-half[1], j+half[1]+1)))
                   for f, i, j in q]
        cells = [{tuple(origin+d) for d in product(*map(range, tile))} for origin in origins]
        expected = [(i, j) for i, t in enumerate(cells) for j, p in enumerate(windows) if t & p]
        left, right = _profile._window_hits(q, origins, tile, half)
        assert sorted(zip(left, right)) == expected
        incoming = np.column_stack((sources[right], origins[left]))
        extra = np.array([[0, 0, 1, 0, 0, 0], [1, 0, 0, 3, 3, 3], [2, 0, 0, 6, 6, 6]])
        old = np.array([[0, 0, 0, 1], [3, 0, 1, 0]])
        slots, entries = _profile._include_tiles(old[:, 0], old[:, 1:], (3, 2, 2), origins,
                                                  np.vstack((incoming, extra, incoming)))
        want = {tuple(v) for v in old} | {(i, *sources[j]) for i, j in expected}
        assert list(map(tuple, np.column_stack((slots, entries)))) == sorted(want)


def test_profile_shared_rank():
    """rf-profile-shared-rank. Scale by the joint diagonal, then restrict and complete the square."""
    blocks = sp.diag(2, 3, 5)
    z = vec("z")
    gain = z*z.T
    normal = blocks+gain
    scale = sp.diag(*[1/sp.sqrt(t) for t in normal.diagonal()])
    v = vec("v")
    corr = scale*normal*scale
    assert is_zero(corr.diagonal() - sp.eye(3).diagonal())
    assert is_zero(v.dot((corr-scale*blocks*scale)*v) - z.dot(scale*v)**2)
    for idx in ([0], [1, 2]):
        select = sp.eye(3)[idx, :]
        local = sp.diag(*[scale[i, i] for i in idx])
        assert is_zero(select*corr*select.T - local*normal[idx, idx]*local)
    h, k, f, x, y = sp.symbols("h k f x y")
    a = sp.Matrix([[h, f], [f, k]])
    b = sp.Matrix(sp.symbols("b0:2"))
    p = sp.Matrix([x, y])
    g = 2*b.dot(p)-p.dot(a*p)
    optimum = sp.Matrix([sp.solve([g.diff(x), g.diff(y)], (x, y), dict=True)[0][q] for q in p])
    assert is_zero(a*optimum-b)
    assert is_zero(g+(p-optimum).dot(a*(p-optimum))-b.dot(a.inv()*b))


def test_profile_endpoint():
    """rf-profile-endpoint. Expand the two norm comparisons in entries."""
    a, b, d, x, y, l, u = sp.symbols("a b d x y l u", real=True)
    c = sp.Matrix([[a, b], [b, d]])
    q = sp.Matrix(2, 2, sp.symbols("q:4", real=True))
    v = sp.Matrix([x, y])
    m = sp.diag(l, u)
    r = c*q-q*m
    e = q.T*q-sp.eye(2)
    assert is_zero(e.norm()**2-(q*q.T-sp.eye(2)).norm()**2)
    assert is_zero((q*v).dot(q*v)-v.dot(v)-(e*v*v.T).trace())
    # The trace error bound is Cauchy on the entries. The squared
    # gap is a sum of squares over unordered pairs.
    z = v*v.T
    gap = e.norm()**2*z.norm()**2-(e*z).trace()**2
    assert is_zero(z.norm()**2-v.dot(v)**2)
    assert is_zero(gap-sum((e[i]*z[j]-e[j]*z[i])**2 for i in range(4) for j in range(i)))
    assert is_zero(r.T*v - (q.T*(c*v-l*v)+(l*sp.eye(2)-m)*q.T*v))
    for j in range(2):
        assert is_zero(r[:, j]-(c-m[j, j]*sp.eye(2))*q[:, j])
    # In diagonal coordinates each squared distance is at least
    # the minimum squared distance f. The excess is nonnegative.
    f = sp.Symbol("f", nonnegative=True)
    w = (m-a*sp.eye(2))*v
    assert is_zero(w.dot(w)-f*v.dot(v)-((l-a)**2-f)*x**2-((u-a)**2-f)*y**2)


def test_profile_shift_check():
    """rf-profile-shift-check and rf-profile-shift-rounding. Bound quadratic forms from stored entries."""
    v = vec("v")
    L = sp.Matrix(3, 3, sp.symbols("l:9"))
    c = sp.symbols("a:6")
    C = sp.Matrix([[c[0], c[3], c[4]], [c[3], c[1], c[5]], [c[4], c[5], c[2]]])
    s, r, m = sp.symbols("s r M", nonnegative=True)
    R = L*L.T+s*sp.eye(3)-C
    assert is_zero(v.dot(C*v) - (L.T*v).dot(L.T*v) - s*v.dot(v)+v.dot(R*v))
    for j in range(3):
        assert is_zero(L.row(j).dot(L.row(j))-C[j, j]+s-R[j, j])
    # Cauchy on the n magnitudes follows by summing (a_i-a_j)^2/2 over all pairs.
    x, y = sp.symbols("x y", nonnegative=True)
    assert is_zero((x-y)**2/2 - (x*x+y*y)/2+x*y)
    # The same inequality on the absolute entries of each row bounds their dot product.
    assert is_zero((m-s+r)+(s+m)-(2*m+r))
    # Induct on the rounding depth. Both differences are nonnegative if (k+1)u<1.
    k, u = sp.symbols("k u", positive=True)
    assert is_zero((1-k*u)*(1-u)-(1-(k+1)*u)-k*u**2)
    assert is_zero((1/(1-(k+1)*u)-(1+u)/(1-k*u))*(1-k*u)*(1-(k+1)*u)-(k+1)*u**2)
    g, a, tiny = sp.symbols("g a eta", positive=True)
    end, = sp.solve(r-a-g*(2*m+r)-tiny, r)
    assert is_zero(end-(a+2*g*m+tiny)/(1-g))
    # From |P-P_hat| <= n*M*gamma*q+eta and q_hat <= (1+h)q+eta.
    p, q, d, h, n, z, w = sp.symbols("p q d h n z w", positive=True)
    # d and p stand for q_hat and max(P_hat,0). z,w are the slacks.
    # After multiplying through by d*q all terms are nonnegative for q>=1.
    upper = p*(1+h+tiny)/d+n*m*g+tiny
    numerator = p+n*m*g*q+tiny-z
    assert is_zero((d*q*upper-d*numerator).subs(d, (1+h)*q+tiny-w) -
                   (p*(w+tiny*(q-1))+(z+tiny*(q-1))*((1+h)*q+tiny-w)))
    assert 2**40*2**80*sp.Rational(1, 2**1022) < sp.Rational(1, 2**800)
    assert (2**17+2)*sp.Rational(1, 2**53) < sp.Rational(1, 2)


def test_profile_precondition():
    """rf-profile-precondition. Build three shared observations and maximise the lower quadratic."""
    x = sp.Matrix(sp.symbols("x:3"))
    a, b, c = sp.symbols("a b c")
    jac = sp.Matrix([[a, 0, 0], [a, b, 0], [a, b, c]])
    w = sp.diag(*vec("w"))
    h = jac.T*w*jac
    principal = sp.diag(*h.diagonal())
    bound = sp.diag(*(jac.T*w*sp.diag(1, 2, 3)*jac).diagonal())
    assert is_zero(x.dot((3*principal-bound)*x) - 2*w[0, 0]*(a*x[0])**2
                   - w[1, 1]*((a*x[0])**2 + (b*x[1])**2))
    t, r = sp.symbols("t r", positive=True)
    rhs = principal*x
    gain = 2*t*rhs.dot(x)-t*t*x.dot(h*x)
    assert is_zero(gain - t*(2-r*t)*rhs.dot(x) - t*t*x.dot((r*principal-h)*x))
    obj = t*(2-r*t)*rhs.dot(x)
    optimum, = sp.solve(obj.diff(t), t)
    assert is_zero(obj.subs(t, optimum) - rhs.dot(x)/r)


def test_profile_precondition_code():
    """rf-profile-precondition. Compare with physical-coordinate elimination and exact scaled eigenpairs."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    pure = sp.Matrix([[12, 1], [1, 3]])
    shared = sp.Matrix([[4, 1], [1, 1]])
    joint = pure+shared
    b = sp.Matrix([8, -1])
    d = sp.diag(*map(sp.sqrt, joint.diagonal()))
    l = min((d.inv()*pure*d.inv()).eigenvals())
    lo, hi = sorted((d.inv()*joint*d.inv()).eigenvals())
    expected = sp.Matrix([l, lo, hi, b.dot(joint.inv()*b), b.dot(pure.inv()*b)])
    with float64():
        (scale, lam, axes), got = _profile._principal(evaluate(pure, {}), evaluate(shared, {}), evaluate(b, {}).ravel())
    np.testing.assert_array_equal(scale, evaluate(d.diagonal(), {}).ravel())
    # Both scaled 2 by 2 matrices have equal diagonals and dyadic eigenvalues.
    # A plane rotation normalises two equal terms. Include two products, the
    # normalisation and two dot products with a division by an eigenvalue.
    size = float((d.inv()*b).dot(d.inv()*b)/l)
    np.testing.assert_allclose(got, evaluate(expected, {}).ravel(), **tol(size, 24))
    frame = np.array(axes)
    np.testing.assert_allclose((frame*np.array(lam))@frame.T, evaluate(d.inv()*joint*d.inv(), {}), **tol(float(hi), 16))


def test_profile_conditional():
    """rf-profile-conditional. Differentiate the restricted loss and compare to the joint normal system."""
    x = sp.Matrix(sp.symbols("x0:4"))
    z = sp.Matrix(sp.symbols("z0:2"))
    r = sp.Matrix([x[0]*x[3]+x[2], x[0]*x[2]+x[1]**2, x[1]*x[2]-x[0]])
    e = sp.eye(4)[:, [0, 2]]
    offset = sp.Matrix([0, sp.Symbol("s"), 0, sp.Symbol("t")])
    at = dict(zip(x, e*z+offset))
    fixed = r.subs(at)
    w = sp.diag(*sp.symbols("w0:3"))
    j = r.jacobian(x)
    phi = (w*r).dot(w*r)/2
    joint = sp.Matrix([phi.diff(v) for v in x])
    gradient = sp.Matrix([phi.subs(at).diff(v) for v in z])
    assert is_zero(fixed.jacobian(z) - j.subs(at)*e)
    assert is_zero(gradient - e.T*joint.subs(at))
    full = j.T*w.T*w*j
    gram = fixed.jacobian(z).T*w.T*w*fixed.jacobian(z)
    assert is_zero(gram - e.T*full.subs(at)*e)
    v = sp.Matrix(sp.symbols("v0:2"))
    terms = w*j.subs(at)*e*v
    assert is_zero(v.dot(gram*v) - terms.dot(terms))


def test_profile_marks():
    """rf-profile-marks. Start from the individual vector mismatches and stack each Jacobian."""
    q, r, h = vec("q"), vec("r"), vec("h")
    m = sp.Matrix(3, 3, sp.symbols("m:9"))
    w = sp.Symbol("w", positive=True)
    s = sp.sqrt(w)*(m*q-r)
    j = s.jacobian(list(m))
    assert is_zero(j.T*j - sp.diag(*([w*q*q.T]*3)))
    assert is_zero((j.T*s).reshape(3, 3) - w*(m*q*q.T-r*q.T))
    # For any row displacement the quadratic is the sum of nonnegative squared projections.
    assert is_zero(h.dot(w*q*q.T*h) - w*h.dot(q)**2)
    # The mixed term for any reference is the normal-equation residual paired with that displacement.
    d = sp.Matrix(3, 3, sp.symbols("d:9"))
    b = sp.sqrt(w)*d*q
    cross = (d.T*(w*(m*q-r)*q.T)).trace()
    assert is_zero((s+b).dot(s+b) - s.dot(s) - w*((d.T*d)*(q*q.T)).trace() - 2*cross)
    # Two populations. Three independent directions in the first, two in the second.
    axes = sp.Matrix([[1, 0, 0], [1, 1, 0], [1, 1, 1]])
    design = [j.subs({w: 1, **dict(zip(q, a))}) for a in axes.tolist()]
    joint = sp.diag(sp.Matrix.vstack(*design), sp.Matrix.vstack(*design[:2]))
    assert rank(joint) == 15
    for i in (11, 14, 17):
        assert joint[:, i] == sp.zeros(15, 1)


def test_profile_marks_code():
    """rf-profile-marks. Sum two elementary cell contributions before comparing to grouped readings."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    values, expected = [], []
    for q in (sp.Matrix([1, 1, 0]), sp.Matrix([0, -2, 0]), sp.Matrix([1, 0, 0])):
        a, b = sp.Matrix([3, -2, 1]), sp.Matrix([0, 1, -3])
        v = (q.col_join(a)*q.T + 3*q.col_join(b)*q.T)/q.dot(q)
        expected.append(evaluate(v, {}))
        values.append([list(q), 4, list(a+3*b)])
    with float64():
        got = _profile._mark_terms(*(np.asarray(x, dtype=float) for x in zip(*values)))
        np.testing.assert_array_equal(got, expected)  # small dyadic rationals, exact throughout


def test_profile_tangent():
    """rf-profile-tangent. Start from the squared wave-vector length rather than assuming a root."""
    w, t = sp.symbols("omega t", real=True)
    k, q, a = vec("k"), vec("q"), vec("a")

    def residual(v):
        out = k + sp.Matrix([[sp.cos(w), -sp.sin(w), 0], [sp.sin(w), sp.cos(w), 0], [0, 0, 1]])*v
        return sp.trigsimp((out.dot(out)-k.dot(k))/2)

    f = residual(q)
    c = k[2]*q[2] + q.dot(q)/2
    # The means at angles zero and pi isolate the constant term -delta.
    change = residual(q+a) - f
    assert is_zero((change.subs(w, 0)+change.subs(w, sp.pi))/2 - q.dot(a) - a.dot(a)/2 - k[2]*a[2])
    r2 = k[:2, :].dot(k[:2, :])*q[:2, :].dot(q[:2, :])
    assert is_zero(sp.trigsimp((f-c)**2 + f.diff(w)**2 - r2))
    # With k=(1,0,0), q=(1,0,1+t) touches at omega=pi. D changes sign for either departure.
    g = residual(sp.Matrix([1, 0, 1+t])).subs(dict(zip(k, [1, 0, 0])))
    assert is_zero(g - sp.cos(w) - 1 - t - t**2/2)
    assert is_zero(1-(1+t+t**2/2)**2 + t*(2+t)*(4+2*t+t**2)/4)
    # Triangle bound for Delta R follows from Cauchy in the perpendicular plane.
    h, b = q[:2, :], a[:2, :]
    assert is_zero(h.dot(h)*b.dot(b)-h.dot(b)**2-(h[0]*b[1]-h[1]*b[0])**2)
    assert is_zero(q.dot(q)*a.dot(a)-q.dot(a)**2-q.cross(a).dot(q.cross(a)))


def test_profile_labels():
    """rf-profile-labels. Act on direct and reciprocal vectors in a cubic frame."""
    from itertools import permutations, product

    beta = sp.Symbol("beta", positive=True)
    b = beta * sp.eye(3)
    h = vec("h")
    reciprocal = sp.Matrix(3, 3, sp.symbols("m:9"))  # the left factor, including strain
    ops = []
    for order in permutations(range(3)):
        for signs in product([-1, 1], repeat=3):
            c = sp.diag(*signs) * sp.eye(3)[list(order), :]
            if c.det() == 1:
                assert c.T*c == sp.eye(3)
                assert c == sp.eye(3) or c.trace() <= 1
                assert is_zero(reciprocal*c*b*h - reciprocal*b*(c*h))
                ops.append(c)
    assert len(ops) == 24
    # In the flag difference write the nonzero terms as additions and losses.
    plus, minus = sp.symbols("a b", nonnegative=True)
    assert sp.simplify((plus + minus)**2 - (plus - minus)**2 - 4*plus*minus) == 0

    # Compare the same physical shell with no relabelling. The two orientations
    # are closer than pi/4, so the closest relative symmetry is the identity.
    u = sp.Matrix([[4, 0, 3], [0, 5, 0], [-3, 0, 4]])/5
    v = sp.Matrix([[3, 0, 4], [0, 5, 0], [-4, 0, 3]])/5
    indices = [s*sp.eye(3)[:, i] for i in range(3) for s in (-1, 1)]
    for m in (u, v):
        assert m.T*m == sp.eye(3) and m.det() == 1
    assert ((u.T*v).trace() - 1)/2 == sp.Rational(24, 25)
    for c in ops:
        assert all(c*hkl in indices for hkl in indices)

    def exists(q):
        # The incident length is 5/7. Match the squared harmonic amplitude to
        # the squared constant from the elastic scattering condition.
        r2 = sp.Rational(25, 49) * (q[0]**2 + q[1]**2)
        return bool(r2 >= (q.dot(q)/2)**2)

    assert [exists(u*i) for i in indices] == [True, True, True, True, False, False]
    assert [exists(v*i) for i in indices] == [False, False, True, True, True, True]


def test_profile_root_response():
    """rf-profile-root-response. Expand the Ewald residual directly in the angle and displacement."""
    x, y, h, k, l, f, u, v, t = sp.symbols("x y h k l f u v t", real=True)
    tau = sp.Symbol("tau", positive=True)
    g = sp.Matrix([x, y, h])
    a = sp.Matrix(sp.symbols("a:3", real=True))
    p = sp.diag(1, 1, 0)
    # Write cos omega and sin omega as independent symbols after
    # cancelling the rotation-invariant norm. Read out the coefficients.
    rot = sp.Matrix([u*x-v*y, v*x+u*y, h])
    assert is_zero(rot.dot(rot)-g.dot(g)-(u**2+v**2-1)*(x*x+y*y))
    eq = g.dot(g)/2 + rot.dot(sp.Matrix([k, l, f]))
    amp2 = eq.diff(u)**2+eq.diff(v)**2
    z = g.dot(g)+2*f*h
    d2 = k**2+l**2
    L = d2*tau**2
    assert is_zero(amp2-d2*g.dot(p*g))
    m = (tau**2*amp2-eq.subs({u: 0, v: 0})**2)/L
    assert is_zero(m-g.dot(p*g)+z**2/(4*L))
    w = g+sp.Matrix([0, 0, f])
    grad = sp.Matrix([m.diff(i) for i in g])
    assert is_zero(grad-2*p*g+z*w/L)
    shifted = m.subs(dict(zip(g, g+a)))
    rest = a.dot(p*a)-(2*z*a.dot(a)+(2*w.dot(a)+a.dot(a))**2)/(4*L)
    assert is_zero(shifted-m-grad.dot(a)-rest)
    # Check Cauchy in the physical coordinates and the linear response
    # in two frame coordinates. Both extend by the sum of pairwise squares.
    assert is_zero(w.dot(w)*a.dot(a)-w.dot(a)**2-w.cross(a).dot(w.cross(a)))
    mat = sp.Matrix(3, 2, sp.symbols("Y:6", real=True))
    c = sp.Matrix(sp.symbols("c:2", real=True))
    cov = mat*mat.T
    assert is_zero(c.dot(c)*cov.trace()-(mat*c).dot(mat*c)
                   -sum((mat[i, 0]*c[1]-mat[i, 1]*c[0])**2 for i in range(3)))
    d = sp.Matrix(sp.symbols("d:3"))
    b = mat.T*d
    assert is_zero(d.dot(cov*d)-b.dot(b))
    assert is_zero((c.dot(c)*b.dot(b)-c.dot(b)**2)-(c[0]*b[1]-c[1]*b[0])**2)
    assert is_zero((t*b).dot(t*b)-t**2*d.dot(cov*d))
    # Row-order contraction of one frame outer product. Sum by linearity.
    m0 = sp.Matrix(3, 3, sp.symbols("V:9"))
    lift = sp.kronecker_product(sp.eye(3), g.T)
    column = m0.reshape(9, 1)
    assert is_zero(lift*(column*column.T)*lift.T-(m0*g)*(m0*g).T)


def test_profile_root_response_code():
    """rf-profile-root-response. Differentiate the offset and both harmonic coefficients per frame."""
    from anri.refine import _profile

    m = sp.Matrix([[9, 0, 1], [1, 8, 0], [0, -1, 8]])/8
    q = sp.Matrix([1, 2, -3])/4
    top = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    f = sp.Matrix(9, 2, sp.symbols("v:18"))
    f = f.subs(dict(zip(f, range(-8, 10))))/256
    frames = [f[:, i].reshape(3, 3) for i in range(f.cols)]
    t = sp.Rational(3, 2)
    u = sp.Symbol("u")
    for kz, ratio in ((0, 1), (sp.Rational(1, 4), sp.Rational(7, 8))):
        k = sp.Matrix([1, -2, kz])
        kk = k.dot(k)-kz**2

        def margin(v, k=k, kz=kz, ratio=ratio, kk=kk):
            x, y, h = top*v*q
            offset = (x*x+y*y+h*h)/2+kz*h
            c, s = k[0]*x+k[1]*y, k[1]*x-k[0]*y
            return (c**2+s**2-(offset/ratio)**2)/kk

        slope = [margin(m+u*d).diff(u).subs(u, 0) for d in frames]
        b = t*sp.sqrt(sum((top*d*q).dot(top*d*q) for d in frames))
        x, y, h = top*m*q
        r = sp.sqrt(x*x+y*y+(h+kz)**2)
        err = b*b+(2*abs(r*r-kz*kz)*b*b+(2*r*b+b*b)**2)/(4*kk*ratio**2)
        amp = kk*sp.Max(0, sp.sqrt(x*x+y*y)-b)**2
        expected = sp.Matrix([margin(m), sp.sqrt(sum(v*v for v in slope)), err, amp])
        args = evaluate(m, {}), evaluate(q, {}).ravel(), evaluate(f*f.T, {}), evaluate(top, {})
        # Dyadic inputs, products and frame outer sums here fit exactly.
        # The scale bounds the two nonnegative terms in the margin, the
        # reverse triangle bound before subtraction and the polynomial.
        scale = max(float(r**4/(4*kk*ratio**2)), float(kk*(sp.sqrt(x*x+y*y)+b)**2), float(err))
        # Two 3-term products, up to 3 dot products and the expanded square
        # take at most 2*6 + 3*6 + 12 operations along any one path.
        agree(evaluate(expected, {}).ravel(), _profile._root_response, *args,
              evaluate(k, {}).ravel(), float(ratio), float(t), **tol(scale, 2*6+3*6+12))


def test_profile_branch():
    """rf-profile-branch. Start from the outgoing wave, in axes along the transverse g and the nearer pole."""
    r, k, t = sp.symbols("r k t", positive=True)
    a, d, b, w, f = sp.symbols("a d b w f", real=True)
    g = r*sp.Matrix([sp.sin(a), 0, sp.cos(a)])
    incoming = k*sp.Matrix([sp.cos(w), sp.sin(w), 0])
    residual = ((incoming+g).dot(incoming+g)-k**2)/2
    assert is_zero(residual-r**2/2-k*r*sp.sin(a)*sp.cos(w))
    # Nearest of two circles at polar angle b from either pole. The two
    # right-hand penalties are nonnegative for a,b in the first quadrant.
    for sign in (-1, 1):
        p = sp.Matrix([sp.sin(b)*sp.cos(f), sp.sin(b)*sp.sin(f), sign*sp.cos(b)])
        penalty = (1-sp.cos(f))*sp.sin(a)*sp.sin(b)+(1-sign)*sp.cos(a)*sp.cos(b)
        assert is_zero(sp.trigsimp(sp.cos(a-b)-g.dot(p)/r-penalty))
    # A turn by d about w x u, the second axis in the chosen right-handed frame.
    y = sp.Matrix([0, 1, 0])
    turn = sp.eye(3)*sp.cos(d)+skew(y)*sp.sin(d)+y*y.T*(1-sp.cos(d))
    assert is_zero(turn.T*turn-sp.eye(3)) and is_zero(turn.det()-1)
    assert is_zero(sp.trigsimp(turn*g-r*sp.Matrix([sp.sin(a+d), 0, sp.cos(a+d)])))
    target = sp.asin(r/(2*k*t))
    harmonic = residual.subs(a, target)
    assert is_zero(harmonic-r**2/2*(1+sp.cos(w)/t))
    assert is_zero(harmonic.subs({w: sp.pi, t: 1}))
    m = sp.Matrix(3, 3, sp.symbols("m:9"))
    assert is_zero((turn*m).T*(turn*m)-m.T*m)


def test_profile_branch_code():
    """rf-profile-branch. Build the image of the meridian basis directly for exact 3-4-5 triangles."""
    from anri.refine import _profile

    top = sp.Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    m = sp.Matrix([[2, 0, 1], [-1, 1, 0], [0, 0, 1]])/2
    u = sp.Matrix([3, 4, 0])/5
    for sign in (1, -1):
        z = sp.Matrix([0, 0, sign])

        def axes(s, z=z):
            c = sp.sqrt(1-s*s)
            a, b = s*u+c*z, c*u-s*z
            return sp.Matrix.hstack(a, b, a.cross(b))

        start = axes(sp.Rational(5, 13))
        # Unit wave vector, unit reciprocal length. The amplitude at the
        # requested radius s is s, so the ratio equals 1/(2s).
        for s in (sp.Rational(3, 5), sp.Rational(5, 13), sp.Rational(7, 25)):
            expected = top.T*axes(s)*start.T*top*m
            # Norm, polar angles, axis normalisation and Rodrigues rotation
            # with two 3 by 3 products. The transverse norm is 5/13 and the
            # smallest cosine is 4/5. Scale by both inverse conditioning factors.
            args = [evaluate(a, {}) for a in (m, start[:, 0], top, 1, 1/(2*s))]
            args[1] = args[1].ravel()
            agree(evaluate(expected, {}), _profile._branch_trial, *args, **tol((13/5)*(5/4), 64))


def test_profile_branch_metric():
    """rf-profile-branch-metric. Obtain the line polynomial from the incident and diffracted vectors."""
    a, u, v, f = sp.symbols("a u v f", real=True)
    t, k = sp.symbols("t k", positive=True)
    g, b = vec("g"), vec("b")
    p = sp.diag(1, 1, 0)
    # Choose the transverse x axis along the incident projection. u and v stand for cos and sin.
    x, y, z = g + a*b
    incoming = sp.Matrix([k, 0, f])
    outgoing = incoming + sp.Matrix([u*x-v*y, v*x+u*y, z])
    residual = (outgoing.dot(outgoing)-incoming.dot(incoming)-(u*u+v*v-1)*(x*x+y*y))/2
    constant = residual.subs({u: 0, v: 0})
    m = (t*t*(residual.diff(u)**2+residual.diff(v)**2)-constant**2)/(t*k)**2
    c = 1/(4*(k*t)**2)
    w = g + sp.Matrix([0, 0, f])
    d = g.dot(g) + 2*f*g[2]
    h = 2*p*g-4*c*d*w
    poly = sp.Poly(m, a)
    assert is_zero(poly.nth(0)-g.dot(p*g)+c*d**2)
    assert is_zero(poly.nth(1)-h.dot(b))
    assert is_zero(poly.nth(2)-b.dot(p*b)+c*(2*d*b.dot(b)+4*w.dot(b)**2))
    assert is_zero(poly.nth(3)+4*c*w.dot(b)*b.dot(b))
    assert is_zero(poly.nth(4)+c*b.dot(b)**2)

    # Transport an arbitrary gradient through the linear map. Row order is significant.
    r = sp.Matrix(3, 3, sp.symbols("r0:9"))
    q, grad = vec("q"), vec("d")
    change = sp.Matrix(sp.symbols("m0:9"))
    assert is_zero(grad.dot(r*change.reshape(3, 3)*q)-(r.T*grad*q.T).reshape(9, 1).dot(change))

    # Whiten by a square root of the positive block. The Lagrange multiplier
    # follows from minimising on a hyperplane in these coordinates.
    j = vec("j")
    m0, lam = sp.symbols("m0 lam")
    y0 = vec("y")
    loss = y0.dot(y0)/2+lam*(m0+j.dot(y0))
    sol = sp.solve([loss.diff(s) for s in (*y0, lam)], (*y0, lam), dict=True)[0]
    best = y0.subs(sol)
    assert is_zero(best+m0*j/j.dot(j))
    free = j.cross(vec("e"))
    assert is_zero(j.dot(free))
    assert is_zero((best+free).dot(best+free)-best.dot(best)-free.dot(free))

    # Nonnegative absolute coefficients give monotone majorants on the bracket.
    magnitudes = sp.symbols("c2:5", nonnegative=True)
    rem = sum(x*a**i for i, x in enumerate(magnitudes, 2))
    assert all(v >= 0 for v in sp.Poly(rem.diff(a, 2), a).all_coeffs())
    bound = sum(i*x for i, x in zip((4, 12, 32), magnitudes))
    assert is_zero(rem.diff(a).subs(a, 2)-bound)
    assert (bound-rem.subs(a, 2)).expand().is_nonnegative
    n = sp.Symbol("n", integer=True, nonnegative=True)
    assert is_zero(2*sp.Rational(1, 2)**n/2-2**(-n))


def _metric_trial(target, vertical):
    # A non-diagonal block with eigenvalues 1 and 2. Solve the bordered
    # stationarity system instead of computing a normalised inverse gradient.
    v = sp.Matrix([1, 0, 0, 0, -1, 0, -1, 1, 0])
    block = sp.eye(9)+v*v.T/v.dot(v)
    q = sp.Matrix([0, 3, -4])
    top = sp.Matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    incident = sp.Matrix([(25-8*vertical)/6, 0, vertical])
    m = sp.Matrix(3, 3, sp.symbols("m0:9"))
    g = top*m*q
    rhs = g.dot(g)/2+incident[2]*g[2]
    amp = (g[0]**2+g[1]**2)*incident[0]**2
    condition = target**2*amp-rhs**2
    centre = dict(zip(m, sp.eye(3)))
    row = sp.Matrix([condition]).jacobian(list(m)).subs(centre)
    system = block.row_join(row.T).col_join(row.row_join(sp.zeros(1)))
    step = system.inv()*sp.Matrix([0]*9+[-condition.subs(centre)])
    a = sp.Symbol("a")
    trial = sp.eye(3)+a*step[:9, :].reshape(3, 3)
    poly = sp.Poly(condition.subs(dict(zip(m, trial))), a)
    roots = poly.intervals(eps=sp.Rational(1, 10**35), inf=0, sup=2)
    assert len(roots) == 1 and roots[0][1] == 1
    (left, right), _ = roots[0]
    solution = (left+right)/2
    ratio = sum(abs(i*poly.nth(i)*2**(i-1)/poly.nth(0)) for i in (2, 3, 4))
    assert ratio < 1 and abs(solution-1) <= ratio
    reference = trial.subs(a, solution).reshape(9, 1).col_join(sp.Matrix([ratio, solution]))
    return reference, (sp.eye(3), q, top, incident, target, block)


def test_profile_branch_metric_code():
    """rf-profile-branch-metric. Compare with isolated roots of the actual wave-vector equation."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    for tau, height in ((sp.Rational(127, 128), sp.S.Zero), (sp.Rational(129, 128), sp.Rational(1, 8))):
        expected, parameters = _metric_trial(tau, height)
        m, q, top, k, ratio, block = (evaluate(arg, {}) for arg in parameters)
        with float64():
            values = _profile._branch_metric(m, q.ravel(), top, k.ravel(), ratio, block)
            result, bound, alpha = (np.asarray(value) for value in values)
            assert all(value.dtype == np.float64 for value in (result, bound, alpha))
        ref = evaluate(expected, {}).ravel()
        assert bound < 1
        # The problem is close to a tangency. The margin subtracts two
        # terms near 9, but the normalised remainder is O(margin).
        # Scale the cancellation by the actual displacement in each output.
        g = top @ m @ q.ravel()
        a = g[:2] @ g[:2]
        b = (g @ g + 2*k[2, 0]*g[2])**2 / (4*ratio**2*(k[:2, 0] @ k[:2, 0]))
        change = np.max(abs(ref[:9]-m.ravel()))
        scale = max(1., (a+b)/abs(a-b)*max(change, ref[9]))
        # Two matrix products, a 9 by 9 solve (condition two), short
        # reductions for the line and one rounding at the isolated root.
        # The inverse slope of the normalised polynomial is at most 1/(1-D).
        np.testing.assert_allclose(np.r_[result.ravel(), bound, alpha], ref,
                                   **tol(scale*2/(1-ref[9]), 96))


def test_profile_replace():
    """rf-profile-replace. Two populations overlap at just the second of three addresses."""
    a, b, c, d, u, v, w, z = sp.symbols("a b c d u v w z", positive=True)
    loss = [sp.Function(f"f{i}") for i in range(3)]

    def total(l, r):
        values = [x+y for x, y in zip(l, r)]
        return sum(f(x) for f, x in zip(loss, values))

    left, right = [a, b, 0], [0, c, d]
    x, y = [u, v, 0], [0, w, z]
    change = total(x, right)-total(left, right)
    assert is_zero(change-loss[0](u)+loss[0](a)-loss[1](c+v)+loss[1](c+b))
    cross = total(x, y)-total(x, right)-total(left, y)+total(left, right)
    assert is_zero(cross-loss[1](v+w)+loss[1](v+c)+loss[1](b+w)-loss[1](b+c))
    # For one Poisson count f(mu) = mu - log(mu), changing both unit
    # sources to two gives a nonzero interaction log(9/8).
    def f(mu):
        return mu-sp.log(mu)

    assert is_zero(f(4)-2*f(3)+f(2)-sp.log(sp.Rational(9, 8)))
    # An alternative table, with a fixed outside contribution and a
    # zero column, has the same cost as resumming the original sources.
    fixed = a+c
    rows = [u, 0, v, b+d, z]
    for i, old in enumerate(rows):
        others = fixed+sum(rows[:i])+sum(rows[i+1:])
        assert is_zero(others+old-fixed-sum(rows))
        changed = list(rows)
        changed[i] = w
        assert is_zero(others+w-fixed-sum(changed))


def test_profile_pieces():
    """rf-profile-pieces. Follow every ordered substitution on one arbitrary address."""
    from itertools import permutations

    z, a, b, c, d, e, f = sp.symbols("z a b c d e f", nonnegative=True)
    fit = [a, b, c]
    truth = [d, e, f]
    loss = sp.Function("F")
    total = [0]*3
    visits = {}
    for order in permutations(range(3)):
        current = fit.copy()
        changed = 0
        for i in order:
            visits[i, changed] = visits.get((i, changed), 0)+1
            previous = loss(z+sum(current))
            current[i] = truth[i]
            total[i] += previous-loss(z+sum(current))
            changed |= 1 << i
            assert z+sum(current) == z+sum(truth[j] if changed & (1 << j) else fit[j] for j in range(3))
    for i in range(3):
        for subset in range(8):
            k = bin(subset).count("1")
            if subset & (1 << i):
                assert (i, subset) not in visits
            else:
                assert visits[i, subset] == sp.factorial(k)*sp.factorial(2-k)
        assert is_zero(total[i].subs(truth[i], fit[i]))
    other = sp.Symbol("w", nonnegative=True)
    difference = loss(z+sum(fit))-loss(other+sum(truth))
    assert is_zero(difference-sum(total)/6-loss(z+sum(truth))+loss(other+sum(truth)))


def test_profile_chord():
    """rf-profile-chord. Start at the projections of the two wave vectors, with arbitrary displacement."""
    g, b = vec("g"), vec("b")
    t, f, u = sp.symbols("t f u", nonnegative=True)
    kx, ky, kz = sp.symbols("kx ky kz", real=True)
    q = g+t*b
    alpha = q[0]*kx+q[1]*ky
    beta = q[0]*ky-q[1]*kx
    delta = -q.dot(q)/2-kz*q[2]
    amp = kx**2+ky**2
    exact = (alpha**2+beta**2-delta**2)/amp
    proj = sp.diag(1, 1, 0)
    w = g+sp.Matrix([0, 0, kz])
    z = g.dot(g)+2*kz*g[2]
    s, v = b.dot(b), w.dot(b)
    c = [g.dot(proj*g)-z**2/(4*amp), (2*proj*g-z*w/amp).dot(b),
         b.dot(proj*b)-(2*z*s+4*v**2)/(4*amp), -v*s/amp, -s**2/(4*amp)]
    assert sp.expand(amp*(exact-sum(a*t**j for j, a in enumerate(c)))).cancel() == 0
    assert q.subs(t, f)-g-f*b == sp.zeros(3, 1)
    # Represent every t in [0,1) by u/(1+u), with u>=0. The endpoint t=1 is exact.
    for j in range(1, 5):
        assert sp.expand((1+u)**j-u**j).is_positive
        if j>1:
            assert sp.diff(t**j, t) == j*t**(j-1)
            assert sp.expand(j*((1+u)**(j-1)-u**(j-1))).is_positive
    # With g=b=(1,0,0), k=(1,0,0), the margin can start increasing yet reach zero at the end.
    assert sp.expand((1+t)**2-(1+t)**4/4+(t-1)*(t+1)**2*(t+3)/4) == 0


def test_profile_margin_score():
    """rf-profile-margin-score and rf-profile-clip-descent. Start with the quadratic in orthonormal coordinates."""
    # Set y=N^(1/2) p, c=N^(-1/2)b and rotate into singular axes of A N^(-1/2).
    # In each nonzero singular direction the constraint becomes h*y=w.
    # All unmeasured directions are free and have the same scalar quadratic.
    h, k, v = sp.symbols("h k v", positive=True)
    y, u, c, t, w, m = sp.symbols("y u c t w m", real=True)
    loss = (y**2 + u**2)/2 - c*y - t*u
    free = sp.solve([loss.diff(q) for q in (y, u)], (y, u), dict=True)[0]
    fixed = sp.solve([h*y-w, loss.diff(u)], (y, u), dict=True)[0]
    S = h**2
    z = h*free[y]
    assert is_zero(fixed[y] - (free[y]+h*(w-z)/S))
    assert is_zero(fixed[u] - free[u])
    assert is_zero(loss.subs(fixed)-loss.subs(free)-(w-z)**2/(2*S))
    norm = y**2+u**2
    tangent = norm.subs(fixed).subs(w, 0)
    assert is_zero(tangent-norm.subs(free)+z**2/S)
    assert is_zero(norm.subs(fixed)-tangent-w**2/S)
    assert is_zero(norm.subs(fixed).subs({t: 0, w: -m})-m**2/S)
    # Coupled directions measured by two different, non-orthogonal linear forms.
    rows = sp.Matrix([[1, 0], [1, 1]])
    gram = rows*rows.T
    force = rows*sp.Matrix([1, 0])
    assert (force.T*gram.inv()*force)[0] == 1
    assert sum(force[i]**2/gram[i, i] for i in range(2)) == sp.Rational(3, 2)
    assert (sp.Matrix([[1], [1]])*sp.Matrix([[1, 1]])).rank() == 1
    # At a single smooth interface orient y along the margin and u along
    # the common projected score, of length k. On either half disk replace
    # the normal coordinate by its absolute value l and orient c accordingly.
    l = sp.symbols("l", nonnegative=True)
    for sign in (-1, 1):
        gain = (c*y+k*u).subs(y, sign*l)
        assert is_zero(gain.subs(l, 0)-k*u)
        assert is_zero(gain.subs(c, -sign*v) - (k*u-v*l))
        uphill = gain.subs(c, sign*v)
        assert is_zero((k*k+v*v)*(u*u+l*l)-uphill**2-(k*l-v*u)**2)
        attaining = {l: v/sp.sqrt(k*k+v*v), u: k/sp.sqrt(k*k+v*v)}
        assert is_zero((l*l+u*u).subs(attaining)-1)
        assert is_zero(uphill.subs(attaining)**2-k**2-v**2)
        # From w=h*y, beta=c/h. The normal term in the upper bound is S*beta^2.
        assert is_zero(S*(c/h)**2-c**2)


def test_profile_clip_line():
    """rf-profile-clip-line. Differentiate along the measured chord on each smooth piece."""
    h, length, e = sp.symbols("h L e", positive=True)
    t = sp.symbols("t", real=True)
    scale = sp.symbols("s", nonzero=True)
    original, root = vec("x"), vec("u")
    # The parameter is chosen so that the original state is at t=(tau-rho)/e.
    v = (original-root)*e/scale
    x = root+t*v
    assert is_zero(x.subs(t, scale/e)-original)
    for sign in (-1, 1):
        field = sp.Function("P"+str(sign).replace("-", "m"))(*root)
        b = -sp.Matrix([field.diff(r) for r in root])
        objective = 2*field.subs(dict(zip(root, x)), simultaneous=True)
        assert is_zero(objective.diff(t).subs(t, 0)+2*b.dot(v))
        # Distance from zero is positive on either side. Integrate the pointwise
        # Lipschitz bound, and exhibit a quadratic attaining it with either sign.
        bound = sp.integrate(length*t, (t, h, 2*h))/h
        assert is_zero(bound-3*h*length/2)
        intercept, slope = sp.symbols("f d", real=True)
        for sense in (1, -1):
            p = intercept+slope*t+sense*length*t**2/2
            secant = (p.subs(t, sign*2*h)-p.subs(t, sign*h))/(sign*h)
            assert is_zero(secant-p.diff(t).subs(t, 0)-sense*sign*bound)


def test_profile_margin_step():
    """rf-profile-margin-step. Differentiate the Bragg condition and project a descent proposal."""
    g, v, k = vec("g"), vec("v"), vec("k")
    t, r = sp.symbols("t r", real=True, nonzero=True)
    y = g+t*v
    alpha = y[0]*k[0]+y[1]*k[1]
    beta = y[0]*k[1]-y[1]*k[0]
    offset = y.dot(y)/2+k[2]*y[2]
    amp = k[0]**2+k[1]**2
    # r times the oscillating amplitude balances the constant term at the threshold.
    margin = (alpha**2+beta**2-(offset/r)**2)/amp
    proj = sp.diag(1, 1, 0)
    grad = 2*proj*g-(g.dot(g)+2*k[2]*g[2])*(g+sp.Matrix([0, 0, k[2]]))/(amp*r**2)
    assert is_zero(margin.diff(t).subs(t, 0)-grad.dot(v))
    # On a test vector z, the projectors act through just two scalar products.
    p, b = vec("p"), vec("b")
    d = p.dot(b)
    P = sp.eye(3)-p*b.T/d
    assert is_zero(P.T*b)
    assert is_zero(p*(p.dot(b)/d)-p)
    assert is_zero((P.T-sp.eye(3))*p.cross(v))  # every vector perpendicular to p
    # Work in the span of a and an arbitrary second vector, in G-whitened coordinates.
    # Choose the first axis along G^(1/2) a. The second may have coefficient zero.
    h, nu, m = sp.symbols("h nu m", nonzero=True, real=True)
    w, z, s = sp.symbols("w z s", real=True)
    a = sp.Matrix([h, 0])
    before = sp.Matrix([-nu*m/h, w])
    after = sp.Matrix([s, z])
    assert is_zero(m+a.dot(before)-(1-nu)*m)
    normal, = sp.solve(m+a.dot(after)-m/2, s)
    trial = after.subs(s, normal)
    dist = (trial-before).dot(trial-before)
    assert is_zero(dist-dist.subs(z, w)-(z-w)**2)
    opt = trial.subs(z, w)
    gamma = 1/(2*nu)
    update = sp.eye(2)-(1-gamma)*a*a.T/a.dot(a)
    assert is_zero(opt-update*before)
    assert is_zero(opt.dot(a)+m/2)
    inv = sp.eye(2)+(1/gamma-1)*a*a.T/a.dot(a)
    assert is_zero(update*inv-sp.eye(2))
    assert is_zero(before.dot(opt)-gamma*before.dot(before)-(1-gamma)*w**2)
    u = sp.symbols("u", nonnegative=True)
    assert gamma.subs(nu, 1+u).is_positive
    assert sp.cancel((1-gamma).subs(nu, 1+u)).is_positive


def test_profile_clip_trial():
    """rf-profile-clip-trial. Only the numerical arcsine clip is crossed."""
    omega, u, r, t = sp.symbols("omega u r t", real=True)
    scattered = sp.Matrix([1 + u*sp.cos(omega), u*sp.sin(omega), 0])
    offset = sp.trigsimp(scattered.dot(scattered)-1)/2
    constant = offset.subs(omega, sp.pi/2)
    amplitude = sp.expand(offset).coeff(sp.cos(omega))
    assert is_zero(amplitude-u) and is_zero(constant-u**2/2)
    e = sp.Rational(1, 10**6)
    v, p = 2-3*e, 2*e
    rho = sp.cancel((constant/amplitude).subs(u, v+t*p))
    assert 0<rho.subs(t, 0)<1-e<rho.subs(t, 1)<1 and rho.diff(t)>0
    assert v**2>sp.Rational(1, 10**7)  # increasing through the chord
    margin = amplitude**2-(constant/r)**2
    assert is_zero(margin-u**2+u**4/(4*r**2))
    rate = (-p*margin.diff(u)/margin).subs(u, v)
    assert 0<rate.subs(r, 1)<1<rate.subs(r, 1-e)


def test_profile_margin_step_code():
    """rf-profile-margin-step and rf-profile-clip-trial. Solve the two primal systems exactly."""
    for limit_clip in (False, True):
        _margin_comparison(limit_clip)


def _margin_comparison(limit_clip):
    from anri.maths.utils import float64
    from anri.refine import _profile

    # Each input h=(2,0,0) and UBI=2I. The top and base turn by a quarter turn.
    # In the turntable plane the outgoing length condition is -v sin(omega)=-v^2/2.
    v, angle, r = sp.symbols("v angle r", positive=True)
    beam = sp.Matrix([1, 0, 0])
    scattered = beam+sp.Matrix([-v*sp.sin(angle), v*sp.cos(angle), 0])
    offset = sp.trigsimp(scattered.dot(scattered)-1)/2
    assert is_zero(offset-v**2/2+v*sp.sin(angle))
    cond = offset.expand().coeff(sp.sin(angle))**2-(offset.subs(angle, 0)/r)**2
    rat = sp.Rational
    values = [rat(7, 4), rat(9, 4)]
    p = sp.Matrix([rat(1, 4), rat(1, 2), rat(1, 2), -1])
    rhs = sp.Matrix([rat(1, 2), rat(1, 4), rat(1, 2), rat(-7, 8)])
    weight = sp.diag(1, 2, 1, 2)
    d = p.dot(rhs)
    # Construct the inverse metric in primal coordinates by the BFGS Hessian formula.
    h = weight.inv()
    c = h*p
    h = h-c*c.T/(p.dot(c))+rhs*rhs.T/d
    assert h*p == rhs
    choices = []
    ratios = (sp.S.One, rat(999999, 1000000)) if limit_clip else (sp.S.One,)
    for i, value in enumerate(values):
        for ratio in ratios:
            subs = {v: value, r: ratio}
            row = sp.eye(4)[:, 2*i+1]*cond.diff(v).subs(subs)
            choices.append((cond.subs(subs), row))
    trial = p
    sequence = []
    while True:
        rates = [-a.dot(trial)/m for m, a in choices]
        j = rates.index(max(rates))
        if rates[j]<1:
            break
        sequence.append(j)
        assert len(sequence)<=4
        m, a = choices[j]
        # Independent equality-constrained solve, including the density columns.
        kkt = h.row_join(a).col_join(a.T.row_join(sp.zeros(1, 1)))
        target = (kkt.inv()*rhs.col_join(sp.Matrix([-m/2])))[:4, :]
        # The unique rank-one *Hessian* change along this row that makes target stationary.
        multiple = ((rhs-h*target).dot(a))/(a.dot(target)*a.dot(a))
        h += multiple*a*a.T
        assert h*target == rhs and multiple>0
        trial = target
    # Entering validity at site 1, then the clip or the validity threshold at site 0.
    assert sequence == ([2, 1] if limit_clip else [1, 0])
    x = np.zeros((2, 10))
    x[:, 0] = 4
    x[:, 1:] = np.eye(3).ravel()
    x[:, 1] = values
    turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    geom = {"k_in_lab": np.array([0., 2., 0.]), "wavelength": 1., "frame": {"R_A": turn, "R_L": turn}}
    ubi, hkls = np.tile(2*np.eye(3), (2, 1, 1)), np.array([[2., 0., 0.]])

    def full(y):
        out = np.zeros_like(x)
        out[:, :2] = np.asarray(y, float).reshape(2, 2)
        return out

    eigen = np.ones_like(x)
    eigen[:, 1] = .5
    factors = np.ones(x.size), eigen.ravel(), np.eye(x.size)
    with float64():
        actual, slope, count = _profile._margin_step(
            x, full(p), full(rhs).ravel(), factors, ubi, hkls, geom, limit=4, limit_clip=limit_clip
        )
    assert count == len(sequence)
    # A margin subtracts two terms. Each projection contains two scalar products on the four live
    # entries and two rank-one corrections. Propagate the cancellation and metric conditioning.
    cond_m = max(float(value**2/abs(m)) for value in values for m, _ in choices)
    cond_w = float(h.norm(sp.oo)*h.inv().norm(sp.oo))
    scale = cond_m*cond_w*float(p.norm()*max(1, rhs.norm()))
    np.testing.assert_allclose(actual, full(trial), **tol(scale, 16+len(sequence)*24))
    np.testing.assert_allclose(slope, float(rhs.dot(trial)), **tol(scale, 20+len(sequence)*24))


def test_profile_crossing_step():
    """rf-profile-crossing-step. Differentiate a general measured loss before imposing the slope test."""
    x, y, a, r, s, t, u = sp.symbols("x y a r s t u", real=True)
    f = sp.Function("loss")
    b = -sp.Matrix([f(x, y).diff(w) for w in (x, y)])
    p = sp.Matrix([r, s])
    q = sp.diag(t, u)*p
    for step in (p, q):
        loss = 2*f(x+a*step[0], y+a*step[1])
        rate = -loss.diff(a).subs(a, 0)
        assert is_zero(rate-2*b.dot(step))
        gap = b.dot(step)-b.dot(p)/2
        assert is_zero(rate-b.dot(p)-2*gap)  # gap >= 0 by selection
    slope = sp.Matrix([2, -1])
    assert slope.dot(sp.ones(2, 1)) == 1
    assert slope.dot(sp.Matrix([sp.Rational(1, 4), 1])) == -sp.Rational(1, 2)


def test_profile_crossing_step_code():
    """rf-profile-crossing-step. Use the incident and outgoing wave lengths to locate the changes."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    # q = (v,0,0), k = (1,0,0). The unaffected second hkl is (0,1,0).
    v, w = sp.symbols("v w", positive=True)
    out = sp.Matrix([1+v*sp.cos(w), v*sp.sin(w), 0])
    residual = sp.trigsimp(out.dot(out)-1)
    assert is_zero(residual-v*(2*sp.cos(w)+v))  # valid exactly for 0 < v <= 2
    x = np.zeros((4, 10))
    x[:, 0] = 4
    x[:, 1:10] = np.eye(3).ravel()
    x[:, 1] = [1, 1, 1, 2.25]
    p = np.zeros_like(x)
    p[:, 0] = 1
    p[:, 1] = [.25, 1.5, 3, -1.5]
    t = np.array([1., .5, .25, .125])
    assert np.all((x[:, 1]+t*p[:, 1] <= 2) == (x[:, 1] <= 2))
    assert np.all((x[1:, 1]+2*t[1:]*p[1:, 1] <= 2) != (x[1:, 1] <= 2))
    geom = {"k_in_lab": np.array([1., 0., 0.]), "wavelength": 1.,
            "frame": {"R_A": np.eye(3), "R_L": np.eye(3)}}
    ubi, h = np.tile(np.eye(3), (4, 1, 1)), np.eye(3)[:2]
    with float64():
        for weights, expected in (([4, 1, 1, 1], p*t[:, None]), ([-1, 0, 0, 2], p)):
            b = np.zeros_like(x)
            b[:, 0] = weights
            step, slope, count = _profile._crossing_step(x, p, b.ravel(), ubi, h, geom)
            np.testing.assert_array_equal(step, expected)
            assert slope == np.sum(b*expected)
            assert count == 3


def test_profile_pole():
    """rf-profile-pole. Distance on a ring, radial mismatch and the triangle bound for a displaced vector."""
    r, s, t = sp.symbols("r s t", positive=True)
    d = sp.Matrix([s*sp.cos(t)-r, s*sp.sin(t)])
    assert is_zero(sp.trigsimp(d.dot(d)-(s-r)**2-4*s*r*sp.sin(t/2)**2, method="fu"))
    q, v, p = vec("q"), vec("v"), vec("p")
    u, w = q-v, v-p
    assert is_zero((q-p).dot(q-p)-u.dot(u)-w.dot(w)-2*u.dot(w))
    assert is_zero(u.dot(u)*w.dot(w)-u.dot(w)**2-u.cross(w).dot(u.cross(w)))


def test_profile_pole_code():
    """rf-profile-pole. Exhaust the finite list at an angle with an exact chord length squared."""
    from scipy.spatial import KDTree

    from anri.refine import _profile

    a = [[1, 0, 0], [0, 1, 0], [1, 0, -2], [1, 0, 3]]
    b = [[1, 0, 0], [0, 1, 0], [2, 0, -3], [0, -1, 0]]
    shape = (2, 2, 2)
    pairs = {(0, 0, 0, 1), (0, 1, 1, 1), (1, 0, 0, 0), (3, 0, 0, 1)}
    old = np.array(sorted(pairs))
    angle = np.array([0., 90., 180., -30.])
    for l in (0, 2, 3):
        for u, v in enumerate(a):
            p = sp.Matrix(b[l])
            delta = p-sp.Matrix(v)
            if delta.dot(delta) < p.dot(p):  # 2 sin(60 degrees / 2) = 1. No tie here.
                pairs.update((l, u//2, u%2, k) for k in (0, 1))
    slots, sources = _profile._pole_union(old[:, 0], old[:, 1:], shape, KDTree(a), np.array(b), angle, 60.)
    np.testing.assert_array_equal(np.column_stack([slots, sources]), sorted(pairs))


def test_profile_pole_beam():
    """rf-profile-pole-beam. Differentiate the point path in the rotating frame and bound a projected chord."""
    t = sp.Symbol("t", real=True)
    p, e = vec("p"), vec("e")
    r = sp.Matrix([[sp.cos(t), -sp.sin(t), 0], [sp.sin(t), sp.cos(t), 0], [0, 0, 1]])
    velocity = (r*p).diff(t)
    speed2 = p[0]**2 + p[1]**2
    assert is_zero(velocity.dot(velocity) - speed2)
    assert is_zero(e.dot(e)*speed2 - velocity.dot(e)**2 - velocity.cross(e).dot(velocity.cross(e)))
    a, s, q, d = sp.symbols("a sigma q d", positive=True)
    # The extremum of the squared radius of a square is at its corners.
    assert is_zero((a/2)**2 + (a/2)**2 - a**2/2)
    x, y = sp.symbols("x y", real=True)
    phi = sp.exp(-x**2/(2*s**2))/(sp.sqrt(2*sp.pi)*s)
    assert is_zero(phi.diff(x) + x*phi/s**2)
    edge = s*sp.sqrt(-2*sp.log(q))
    cap = phi.subs(x, edge)
    assert is_zero(cap - q*phi.subs(x, 0))
    assert is_zero(sp.integrate(cap/d, (t, -d/2, d/2), (x, -a/2, a/2), (y, -a/2, a/2)) - a**2*cap)


def test_profile_pole_beam_code():
    """rf-profile-pole-beam. A shifted rotation centre, two tile widths and one unilluminated old branch."""
    from scipy.spatial import KDTree

    from anri.maths.utils import float64
    from anri.refine import _profile

    frame = {"R_L": np.eye(3), "R_A": np.eye(3), "t_A": np.array([1., 0., 0.]),
             "t_L": np.array([0., -1., 0.]), "d": np.array([0., 1., 0.])}
    geom = {"frame": frame, "k_in_lab": np.array([1., 0., 0.]), "width_beam": 2., "voxel_size": 1., "sig_beam": .5}
    pos = np.array([[0., 4., 0.], [6., 0., 2.], [1., -9., 1.], [5., 5., 0.]])
    edges = np.array([[-15., 15.], [15., 165.]])
    # At the two midpoints the signed distances are y + 1 and x + 2. The Gaussian term is exactly 3.
    expected = []
    for z, width in enumerate((sp.pi/12, 5*sp.pi/12)):
        flags = []
        for x, y, _ in pos.astype(int).tolist():
            distance = abs((y+1, x+2)[z])
            flags.append(bool(distance <= (5 + sp.sqrt((x+1)**2+y*y)*width).evalf(30)))
        expected.append(flags)
    with float64():
        keep = _profile._pole_beam(pos, edges, 2., geom, np.exp(-18.))
    np.testing.assert_array_equal(keep, expected)
    # Exercise a supported and unsupported addition. Preserving an old unsupported pair tests the union.
    ids = np.array([[1., 0., 0.]]*len(pos))
    slot, source = _profile._pole_union(np.array([0]), np.array([[2, 0, 1]]), (len(pos), 1, 2),
                                       KDTree(ids), ids[:2], np.zeros(2), 3., (np.asarray(keep), np.arange(2)))
    target = {(i, j, 0, k) for i in range(2) for j in range(len(pos)) for k in (0, 1) if expected[i][j]}
    assert (0, 2, 0, 1) not in target
    np.testing.assert_array_equal(np.column_stack([slot, source]), sorted(target | {(0, 2, 0, 1)}))


def test_profile_full_frame():
    """rf-profile-full-frame. Start from the log intensity for each detector address, including repeated sources."""
    x, y = sp.symbols("x y", positive=True)
    u, v, w = sp.symbols("u v w", positive=True)
    # First cell has two terms at x. The last two cells are exclusive.
    source = [(x*u, x*v, y*w), (x*w, y*v), (x,), (y,)]
    q = sp.symbols("q0:4", positive=True)
    logs = sp.Matrix([sp.log(sum(a)) for a in source])
    J = logs.jacobian([x, y])
    normal = J.T*sp.diag(*q)*J
    a = sp.Matrix([sp.sqrt(q[0])*(u+v)/(x*u+x*v+y*w), sp.sqrt(q[1])*w/(x*w+y*v)])
    b = sp.Matrix([sp.sqrt(q[0])*w/(x*u+x*v+y*w), sp.sqrt(q[1])*v/(x*w+y*v)])
    p = sp.Matrix([[0, 1], [1, 0]])
    assert p.T*p == sp.eye(2)
    assert is_zero(normal[0, 1] - (p*a).dot(p*b))
    # A Schur complement is the restricted minimum, positive for a nonzero remaining vector.
    t, h, k, f, u1, u2 = sp.symbols("t h k f u1 u2", positive=True)
    quad = h*t**2 + 2*k*t*f + u2*f**2
    assert is_zero(quad - h*(t+k*f/h)**2 - f**2*(u2-k**2/h))
    scale = sp.diag(u1, u2)
    lower = sp.Matrix([[h, 0], [k, t]])
    H = scale*lower*lower.T*scale
    rhs = sp.Matrix([v, w])
    z = lower.inv()*scale.inv()*rhs
    result = scale.inv()*lower.inv().T*z
    assert is_zero(H*result - rhs)
    assert is_zero(rhs.dot(result) - z.dot(z))


def test_profile_full_frame_code():
    """rf-profile-full-frame. Test the sparse factor first, then compare the scaled solve with an exact inverse."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    jac = np.array([[1., 2.], [3., -2.], [8., 4.], [4., 1.], [0., 0.], [5., 5.]])
    cell = np.array([0, 0, 1, 0, 2], np.int32)
    pop = np.array([0, 0, 1, 1, 1], np.int32)
    with float64():
        rows = _profile._weighted(jac, cell, np.array([2., 4., 0.]), np.array([16., 1., 0.]))
        out = _profile._columns(rows, cell, pop, 2, 3)
        scalar = _profile._columns(jac[:, 0], cell, pop, 2, 3)
    np.testing.assert_array_equal(out, [[[8, 0], [8, 2]], [[0, 0], [2, 1]], [[0, 0], [0, 0]]])
    np.testing.assert_array_equal(scalar, [[4, 4], [0, 8], [0, 0]])
    h = sp.Matrix([[4, 2, 0], [2, 4, 0], [0, 0, 16]])
    frames = sp.Matrix([[1, 3, 5], [-2, 1, 0], [0, 0, 0]])
    with float64():
        d, lower = _profile._factor(np.tril(np.array(h, float)))
        solution = _profile._response((d, lower), np.asarray(frames, float))
    np.testing.assert_array_equal(d, [2, 2, 4])
    # Scaling by powers of two is exact. Only sqrt(3/4) rounds in the Cholesky factor.
    np.testing.assert_allclose(lower, evaluate(sp.diag(sp.Rational(1, 2), sp.Rational(1, 2),
                                                       sp.Rational(1, 4))*h.cholesky(), {}), **tol(1., 2))
    # Each solve in the 2 by 2 block uses at most three operations in a row.
    # Absolute inverse row sums below 2 per factor, including the sqrt and both substitutions.
    bound = 2*2*np.max(np.abs(np.asarray(frames, float)))/4
    np.testing.assert_allclose(solution, evaluate(h.inv()*frames.T, {}), **tol(bound, 2*(3+1)*2))


def test_profile_panels():
    """rf-profile-panels. Separate block rows of the two systems implied by the factored normal."""
    p = sp.symbols("l:4", positive=True)
    s = sp.symbols("s:6")
    lower = sp.Matrix([[p[0], 0, 0, 0], [s[0], p[1], 0, 0], [s[1], s[2], p[2], 0], [*s[3:], p[3]]])
    scale = sp.diag(*sp.symbols("d:4", positive=True))
    b = sp.Matrix.hstack(sp.Matrix(sp.symbols("b:4")), sp.zeros(4, 1))
    rows = (slice(0, 1), slice(1, 3), slice(3, 4))
    z = sp.Matrix(4, 2, sp.symbols("x:8"))
    y = lower.T*z
    residual = lower*y - scale.inv()*b
    h = scale*lower*lower.T*scale
    assert is_zero(scale*residual - (h*scale.inv()*z - b))
    # In each row read the coefficients of the unknown block and move all known ones to the right.
    u = sp.Matrix(4, 2, sp.symbols("u:8"))
    for a, rhs, order in ((lower, scale.inv()*b, rows), (lower.T, u, rows[::-1])):
        for i, current in enumerate(order):
            block = a[current, current]
            assert block.det().is_positive
            rest = sum((a[current, j]*z[j, :] for j in order[:i]), sp.zeros(block.rows, z.cols))
            assert (a*z - rhs)[current, :] == block*z[current, :] - (rhs[current, :] - rest)
    assert lower.det().is_positive and scale.det().is_positive
    assert h*sp.zeros(4, 1) == b[:, 1]


def test_profile_panels_code():
    """rf-profile-panels. Compare the factor streamed in three panels with exact physical coordinates."""
    from anri.maths.utils import float64
    from anri.refine import _profile

    lower = sp.eye(6)
    lower[3, :] = sp.Matrix([[1, -1, 1, 1, 0, 0]])/2
    lower[4, :] = sp.Matrix([[1, 0, 1, -1, 1, 0]])/2
    lower[5, :] = sp.Matrix([[0, 1, 0, 1, -1, 1]])/2
    scale = sp.diag(1, 2, 4, 8, 2, 4)
    h = scale*lower*lower.T*scale
    assert h.cholesky() == scale*lower
    frames = sp.Matrix([[7, 3, 8, -4, 4, 1], [1, 0, -2, 1, 4, 5], [0]*6])
    data = np.asarray(lower, float)
    rows = [slice(i, i+2) for i in range(0, 6, 2)]
    pieces = tuple(tuple(data[i, j].copy() for j in rows[:k+1]) for k, i in enumerate(rows))
    with float64():
        result = _profile._panel_response((np.diag(np.asarray(scale, float)), pieces), np.asarray(frames, float))
    # Every substitution adds small dyadic rationals and divides only by powers of two.
    np.testing.assert_array_equal(result, np.asarray(h.inv()*frames.T, float))


def test_profile_footprint():
    """rf-profile-footprint. Expand lost light and take expectations in the count variable."""
    from itertools import product

    t = sp.Symbol("t")
    light = [sp.Function(f"f{i}")(t) for i in range(3)]
    uncut = sum(light)
    for keep in product((0, 1), repeat=3):
        clipped = sum((v for v, k in zip(light, keep) if k), sp.S.Zero)
        lost = sum(v for v, k in zip(light, keep) if not k)
        assert is_zero(uncut - clipped - lost)
        assert is_zero(clipped.diff(t) - sum(k * v.diff(t) for v, k in zip(light, keep)))

    lam, extra, mu = sp.symbols("l h m", positive=True)
    j, n = sp.symbols("j n", positive=True, integer=True)

    def pmf(k, x):
        return sp.exp(-x) * x**k / sp.factorial(k)

    # This proves the shifted first moment for every integer above the cut.
    assert sp.simplify(j * pmf(j, lam) - lam * pmf(j - 1, lam)) == 0
    q, p, a, b = sp.symbols("q p a b", positive=True)
    u = 1 - q
    first = lam * (1 - (q - p))
    assert is_zero(first - mu * u + q * (-b) - ((lam - mu) * u + lam * p - q * b))
    assert is_zero(first - a * u - u * (lam + lam * p / u - a))
    assert is_zero((first - mu * u - q * b).subs({mu: lam, b: lam * p / q}))
    # The convolution summand is the binomial mass conditional on the sum.
    term = pmf(n, lam + extra) * sp.binomial(n, j) * (lam / (lam + extra))**j * (extra / (lam + extra))**(n - j)
    assert sp.simplify(pmf(j, lam) * pmf(n - j, extra) - term) == 0
    shortfall = sp.Symbol("shortfall", nonnegative=True)
    # c - shortfall is the conditional below-cut mean, hence b = mu - c + shortfall.
    c = sp.Symbol("c", integer=True, nonnegative=True)
    jump = (c + 1 - mu) - (-(mu - c + shortfall))
    assert sp.simplify(jump - (1 + shortfall)) == 0 and jump.is_positive


def test_profile_anchor():
    """rf-profile-anchor. Partition the two sets, including the intersection and the missing terms."""
    add, drop, both = sp.symbols("new old both", nonnegative=True)
    mu, nu, changed = both+add, both+drop, add+drop
    assert is_zero(changed-(mu-nu)-2*drop)
    assert is_zero(changed-(nu-mu)-2*add)
    mass, rest = sp.symbols("mass rest", positive=True)
    # The below-cut probability is the mass at the cut plus all counts below.
    slope = mass/(mass+rest)
    assert slope.is_positive and is_zero(1-slope-rest/(mass+rest))
    # Integrate the upper and lower bounds on the score. A nonincreasing
    # score lies between its left and right limits, even if they differ in sign.
    left, span, t, s, gap = sp.symbols("left span t s gap", real=True)
    lower = sp.integrate(s-gap, (t, left, left+span))
    upper = sp.integrate(s, (t, left, left+span))
    assert is_zero(upper-s*span) and is_zero(upper-lower-span*gap)
    # At zero the two means coincide with different slopes. Both stay positive.
    a, b = 1+t+t*t, 1-t+t*t
    assert a.subs(t, 0) == b.subs(t, 0) == 1
    assert (a-b).diff(t).subs(t, 0) == 2


def test_profile_window():
    """rf-profile-window. Translate a centred interval and its physical detector-frame means."""
    centre, a, top, k, b, j = sp.symbols("c a A k b j", integer=True)
    physical = centre-a+k
    start = centre-top
    assert is_zero(physical-start-(top-a+k))
    assert is_zero(((physical-start)-top)**2-a**2-k*(k-2*a))  # nonpositive precisely on [0,2a]
    # The interval mean depends on the physical endpoints, common to both windows.
    lo, hi, p = sp.Function("lo"), sp.Function("hi"), sp.Function("density")
    w = sp.Symbol("w")

    def mean(idx):
        bounds = (w, lo(idx), hi(idx))
        return sp.Integral(w*p(w), bounds)/sp.Integral(p(w), bounds)

    assert mean(physical) == mean(start+(top-a+k))
    # Partition the number L of edges strictly below the wrapped centre
    # at the two ends of the slice. Subtract the origin and use L=c+1.
    t, size, local, off = sp.symbols("t T local off", nonnegative=True, integer=True)
    # The slice contributes [L-t]_+ - [L-t-T-1]_+ edges.
    # Split into L<=t, t<L<t+T+1 and L>=t+T+1.
    left, right = centre+1-t, centre-t-size
    count = (sp.Integer(0), left, left-right)
    assert [sp.expand(v-1) for v in count] == [-1, centre-t, size]
    # local = c'+1 in [0,T+1], off in [0,T-1]. The extreme
    # corners in this affine offset give 0 and 2T.
    dest = off-(local-1)+size
    assert dest.subs({off: 0, local: size+1}) == 0
    assert dest.subs({off: size-1, local: 0}) == 2*size
    frame = t+(local-1)-size+dest
    assert mean(frame) == mean(t+off)
    # Detector coordinate j in 0..2b about the rounded conditional mean.
    pix = sp.Function("pixel")(mean(physical))
    detector = pix-b+j
    assert is_zero((detector-pix)**2-b**2-j*(j-2*b))


def test_profile_window_code():
    """rf-profile-window. List every centred cell directly with absolute frame indices."""
    from itertools import product

    import jax
    import jax.numpy as jnp

    from anri.maths.utils import float64
    from anri.refine import _profile

    tile = (3, 3, 3)
    classes = np.array([9, 19, 39])
    offset = np.array(list(product(*map(range, tile))))
    starts = np.array(list(product(range(0, 27, 3), (3, 6), (0, 3, 6))))
    coords = starts[:, None, :] + offset

    def centres(n):
        return 5+n%3, 4+n%4

    with float64():
        for c, sigma, use in ((-1, 1, True), (27, 2, True), (9, 8, True), (12, 1, False)):
            # Use rational arithmetic for the 3.5-sigma class assignment including the tie at sigma=1.
            need = 2*sp.ceiling(sp.Rational(7, 2)*sigma+sp.Rational(1, 2))+1
            half = next((w for w in classes if w >= need), classes[-1])//2
            kept = set()
            if use:
                for n in range(c-half, c+half+1):
                    s, f = centres(n)
                    kept.update(product([n], range(s-1, s+2), range(f-2, f+3)))
            origins = (c, *map(jnp.asarray, centres(starts[:, :1]+np.arange(tile[0]))))
            apply = jax.vmap(_profile._window_mask, in_axes=(0, None, (None, 0, 0), None, None, None, None))
            mask = apply(jnp.asarray(starts), tile, origins, jnp.asarray(classes), sigma, (1, 2), use)
            np.testing.assert_array_equal(mask, [[tuple(q) in kept for q in row] for row in coords])


def test_profile_complement():
    """rf-profile-complement. Take the log ratio before marginalising the tail."""
    lam, mu = sp.symbols("l m", positive=True)
    j = sp.Symbol("j", integer=True, positive=True)
    q, r, p = sp.symbols("q r p", positive=True)
    u, v = sp.symbols("u v", positive=True)

    def pmf(x):
        return sp.exp(-x) * x**j / sp.factorial(j)

    # Above the cut these are the two observed probabilities for outcome j.
    full = sp.expand_log(sp.log(pmf(lam) / pmf(mu)))
    truncated = sp.expand_log(sp.log((pmf(lam) / u) / (pmf(mu) / v)))
    # test_profile_footprint derives the first tail moment by shifting the factorial.
    h = lam * (u + p)

    def tail(expr):
        poly = sp.Poly(expr, j)
        assert poly.degree() == 1
        return u * poly.nth(0) + h * poly.nth(1)

    base = u * (mu - lam) + h * sp.log(lam / mu)
    censored = q * sp.log(q / r) + tail(full)
    assert sp.simplify(sp.expand_log(censored - (base + q * sp.log(q / r)))) == 0
    assert sp.simplify(sp.expand_log(tail(truncated) - (base + u * sp.log(v / u)))) == 0
    for result in (censored, tail(truncated)):
        assert sp.simplify(result.subs({mu: lam, r: q, v: u})) == 0

    # For normalised probabilities the added linear terms sum to zero.
    a, b = sp.symbols("a b", positive=True)
    gap = a * sp.log(a / b) - a + b
    assert sp.simplify(gap.diff(b) - (b - a) / b) == 0
    assert gap.subs(b, a) == 0 and gap.diff(b, 2).is_positive


def test_profile_predict():
    """rf-profile-predict. Sum paired log ratios over complete frame outcomes."""
    # A finite joint table of two dependent addresses with two possible recorded
    # outcomes each. Unused terms take probability factor one. The algebra is
    # termwise, so no independence or finite number of pixels is required.
    weight = sp.symbols("w:4", positive=True)
    total = sum(weight)
    risk = sp.zeros(2, 1)
    first, second = 0, 0
    for i, w in enumerate(weight):
        changes = []
        for j in range(2):
            real, a, b = sp.symbols(f"q{i}{j} a{i}{j} b{i}{j}", positive=True)
            if i == 0 and j == 0:
                real = a = b = sp.S.One
            risk += w/total*sp.Matrix([sp.log(real/a), sp.log(real/b)])
            changes.append(2*sp.log(b/a))
        first += w/total*sum(changes)
        second += w/total*sum(changes)**2
    assert is_zero(sp.expand_log(first-2*(risk[0]-risk[1])))
    # Both terms can be driven by the very same event. They then have a
    # nonzero cross moment even conditional on the two predictions.
    x = sp.symbols("x", real=True, nonzero=True)
    together = second.subs({v: sp.exp(x) if str(v).startswith("b1") else 1
                            for v in second.free_symbols if v not in weight})
    assert is_zero(sp.expand_log(together)-16*weight[1]*x**2/total)
    n = sp.symbols("n", integer=True, positive=True)
    mean, square = sp.symbols("mean square", real=True)
    # The n diagonal and n(n-1) ordered off-diagonal terms of the squared sum.
    average_square = (n*square+n*(n-1)*mean**2)/n**2
    centred = n*square-n*average_square
    assert is_zero(centred/(n*(n-1))-(average_square-mean**2))


def test_profile_batch_tail():
    """rf-profile-batch-tail. Differentiate the geometric tail bound relative to the partial sum."""
    x, d, a, b = sp.symbols("x d a b", positive=True)
    k, j = sp.symbols("k j", integer=True, nonnegative=True)
    r = x/(d+k+1)
    t = a*x**k
    u = b*x**j
    # For every term of the partial sum, so also for the sum by linearity.
    assert is_zero(k*u-x*sp.diff(u, x) - (k-j)*u)
    total = sp.Function("T")(x)
    remainder = t*r/(1-r)
    derivative = sp.diff(remainder/total, x)
    c = d+k+1
    assert is_zero(derivative - t/total*(c/(c-x)**2 + (k*total-x*total.diff(x))/((c-x)*total)))
    # On a positive gap from the pole and j<=k the first term is positive and the other nonnegative.
    gap, norm, coeff = sp.symbols("g n f", positive=True)
    assert (c/gap**2).is_positive
    offset = sp.Symbol("offset", integer=True, nonnegative=True)
    assert ((k-j)*u).subs(k, j+offset).is_nonnegative
    assert (offset*coeff/(gap*norm)).is_nonnegative


def test_profile_paired():
    """rf-profile-paired. Shift the two equations with the same frame perturbations."""
    a, b = sp.symbols("a b", positive=True)
    t = sp.Matrix(sp.symbols("t0:3"))
    # Fit one sees frames 2 and 0, fit two sees 0 and 1, in their own compressed orders.
    h = sp.diag(a, b)
    compressed = sp.Matrix([[2, -3], [4, 5]])
    shifts = sp.Matrix([compressed[0, :].dot([t[2], t[0]]), compressed[1, :].dot([t[0], t[1]])])
    x = sp.Matrix(sp.symbols("x0:2"))
    gradient = sp.Matrix([(x.dot(h * x) / 2 - x.dot(shifts)).diff(y) for y in x])
    u = sp.Matrix([1, 2])
    v = sp.Matrix([3, -1])
    sol = sp.solve(list(gradient), list(x), dict=True)[0]
    change = (v * sol[x[1]] - u * sol[x[0]]).jacobian(t)
    z1 = u * sp.Matrix([[-3, 0, 2]]) / a
    z2 = v * sp.Matrix([[4, 5, 0]]) / b
    assert is_zero(change - (z2 - z1))
    independent = z1 * z1.T + z2 * z2.T
    assert is_zero(independent - change * change.T - (z1 * z2.T + z2 * z1.T))
    assert is_zero(independent - change * change.T + 12 * (u * v.T + v * u.T) / (a * b))
    # One row and one padded row undo their averages independently.
    p, q = change[:, :1], change[:, 1:].row_join(sp.zeros(2, 1))
    assert is_zero(p * p.T + 3 * (q * q.T / 3) - change * change.T)
    # rf-profile-paired-slope. Differentiate two scalar readouts of the fitted
    # responses, then eliminate the shared weights. A nonlinear readout may
    # have a different gradient even when the same pairs are used.
    c, d = (sp.Matrix(sp.symbols(key)) for key in ("c0:2", "d0:2"))
    r1, r2 = c + u * sol[x[0]], d + v * sol[x[1]]
    delta = (r2.dot(r2) - r1.dot(r1)) / 2
    exact = sp.Matrix([delta]).jacobian(t).subs(dict.fromkeys(t, 0))
    p1, p2 = c.T * z1, d.T * z2
    assert is_zero(exact - (p2 - p1))
    assert sp.expand(exact.dot(exact) - p2.dot(p2) - p1.dot(p1) + 2 * p1.dot(p2)) == 0
    for sign, factor in ((1, 0), (-1, 4)):
        other = sign * p1
        dv = other.dot(other) + p1.dot(p1) - 2 * other.dot(p1)
        assert sp.expand(dv - factor * p1.dot(p1)) == 0


def test_profile_observed():
    """rf-profile-observed. Differentiate a log-light likelihood in all populations together."""
    a, b, t = sp.symbols("a b t", real=True)
    f, g, h, ell = [sp.Function(name) for name in ("f", "g", "h", "ell")]
    mu = f(a) + g(b) + h(a)
    s = ell(t).diff(t).subs(t, sp.log(mu))
    w = -ell(t).diff(t, 2).subs(t, sp.log(mu))
    j = sp.Matrix([sp.log(mu)]).jacobian([a, b])
    k = sp.hessian(-ell(sp.log(mu)), (a, b))
    blocks = sp.diag(f(a).diff(a, 2) + h(a).diff(a, 2), g(b).diff(b, 2))
    assert is_zero(k - (w + s) * j.T * j + s / mu * blocks)
    # The lift preserves the response exactly for every increment, before taking either derivative.
    x = sp.Matrix(sp.symbols("x0:3"))
    z = sp.Matrix(sp.symbols("z0:2"))
    reduce = sp.Matrix([[1, 0, 0], [0, a, b]])
    lift = reduce.T * sp.diag(1, 1 / (a**2 + b**2))
    y = sp.Function("Y")
    local = y(*(reduce * (x + lift * z)))
    direct = y(*(reduce * x))
    assert is_zero(reduce * lift - sp.eye(2))
    projected = sp.hessian(local, list(z)).subs(dict.fromkeys(z, 0))
    assert is_zero(sp.hessian(direct, list(x)) - reduce.T * projected * reduce)
    # The invisible change of S for the first derivative can couple to a change of g.
    q = sp.Matrix([1, t, 0])
    cov = sp.Matrix([[0, a, 0], [a, 0, 0], [0, 0, 0]])
    v = (skew(q) * cov * skew(q).T)[2, 2]
    assert v.subs(t, 0) == 0 and v.diff(a, t) == -2


def test_profile_ellipsoid():
    """rf-profile-ellipsoid. Start with cell variations, including a shared address."""
    t = sp.Matrix(sp.symbols("t0:3"))
    # Two local columns and one other site. Independent cells plus a shared cell.
    light = sp.Matrix([t[0], t[1], t[2], t[0] - 2*t[1] + t[2]])
    N = sp.hessian(light.dot(light) / 2, t)
    P = sp.Matrix([t[0] + t[1], t[0] - t[1]]).jacobian(t)
    D = sp.diag(*(sp.sqrt(x) for x in N.diagonal()))
    L = (D.inv() * N * D.inv()).cholesky()
    U = P * N.inv() * P.T
    sub = P[:, :2] * D.inv()[:2, :2]
    assert is_zero(U - sub * (L * L.T).inv()[:2, :2] * sub.T)
    held = P[:, :2] * N[:2, :2].inv() * P[:, :2].T
    assert (U - held).rank() == 1
    a = sp.Matrix(sp.symbols("a0:2", real=True))
    c = L.inv() * D.inv() * P.T * a
    assert sp.expand(c.dot(c) - a.dot(U*a)) == 0
    # The unnormalised maximiser is proportional to the coefficient in the unit ball.
    d = D.inv() * L.T.inv() * c
    assert sp.expand(d.dot(N*d) - c.dot(c)) == 0
    assert sp.expand(a.dot(P*d) - c.dot(c)) == 0
    # Solve the two coupled frame perturbations from their gradient equations.
    b = sp.Matrix(3, 2, sp.symbols("b0:6"))
    w = sp.Matrix(sp.symbols("w0:2"))
    loss = light.dot(light)/2 - t.dot(b*w)
    opt = sp.solve([loss.diff(x) for x in t], list(t), dict=True)[0]
    z = (P * t.subs(opt)).jacobian(w)
    delta = P * N.inv() * (b*b.T - N) * N.inv() * P.T
    assert is_zero(z*z.T - U - delta)


def test_profile_influence():
    """rf-profile-influence. Two frames share parameters, one detector address has two sources."""
    x, y, t, u = sp.symbols("x y t u", real=True)
    var = sp.Matrix([x, y])

    # Differentiate measured count terms from their Poisson probabilities.
    def neglog(rate, count):
        return -sp.log(sp.exp(-rate)*rate**count/sp.factorial(count))

    rate = 1+x**2 + 2+y**2
    mixed = neglog(rate, 4)
    other = neglog(2+x, 3) + neglog(3+y, 2)
    point = {x: 1, y: 1}
    phi = mixed+other
    hessian = sp.hessian(phi, var).subs(point)
    assert hessian[0, 0].is_positive and hessian.det().is_positive
    z = sp.Symbol("z", positive=True)
    s = -z*neglog(z, 4).diff(z)
    w = -z*s.diff(z)
    assert is_zero(w+s-z**2*neglog(z, 4).diff(z, 2))
    assert is_zero(w+s-4)
    j = sp.Matrix([sp.log(rate)]).jacobian(var)
    correction = (s/z).subs(z, rate)*sp.hessian(rate, var)
    assert is_zero(sp.hessian(mixed, var) - j.T*j*4 + correction)

    # Force stationarity at this specified point, whose measured score need not vanish.
    def grad(f):
        return sp.Matrix([f]).jacobian(var).T

    adjusted = (1+t)*mixed+(1+u)*other-(var-var.subs(point)).dot(grad(phi).subs(point))
    anchor = {t: 0, u: 0, **point}
    assert is_zero(grad(adjusted).subs(anchor))
    a, b = sp.symbols("a b")
    change = grad(adjusted).subs({x: 1+a*t, y: 1+b*t, u: 0}).diff(t).subs(t, 0)
    solution = sp.solve(list(change), (a, b), dict=True)[0]
    scores = -sp.Matrix([mixed, other]).jacobian(var).T.subs(point)
    response = hessian.inv()*scores
    assert is_zero(response[:, 0]-sp.Matrix([solution[a], solution[b]]))
    # Four equally likely, independent signs have identity covariance.
    read = sp.Matrix([[1, 2], [1, -1]])
    samples = [read*response*sp.Matrix([i, j]) for i in (-1, 1) for j in (-1, 1)]
    assert is_zero(sum(samples, sp.zeros(2, 1)))
    cov = sum((v*v.T for v in samples), sp.zeros(2))/4
    assert is_zero(cov-read*response*response.T*read.T)
    n, k, v = sp.symbols("n k v", positive=True)
    assert is_zero((v/(k*n))**2 - (v/n)**2/k**2)
    # Congruence by the positive working diagonal, which differs from that of the Hessian.
    d1, d2, e1, e2 = sp.symbols("d1 d2 e1 e2", positive=True)
    d = sp.diag(d1, d2)
    scaled = d.inv()*hessian*d.inv()
    probe = sp.Matrix([e1, e2])
    assert is_zero((d*probe).dot(scaled*d*probe)-probe.dot(hessian*probe))
    assert is_zero(scaled.trace()-hessian[0, 0]/d1**2-hessian[1, 1]/d2**2)


def test_profile_observed_step():
    """rf-profile-observed-step. A common congruence, a positive inverse and a model decrease."""
    # A basis change does not change the linear or quadratic forms.
    a = sp.Matrix([[1, 2], [1, -3]])
    u, v = sp.symbols("u v", positive=True)
    k = a.inv().T * sp.diag(u, v) * a.inv()
    n = a.inv().T * a.inv()
    assert a.T * n * a == sp.eye(2)
    assert a.T * k * a == sp.diag(u, v)
    assert k * a * sp.diag(1 / u, 1 / v) * a.T == sp.eye(2)
    # Each coordinate contributes independently. h denotes distance either side of one.
    h, x = sp.symbols("h x", positive=True)
    for curvature, denominator in ((u, u), (1 + h, 1 + h), (1 - h, 1 + h)):
        slope = x * x / denominator
        decrease = slope - curvature * (x / denominator)**2 / 2
        assert slope.is_positive
        assert sp.factor(decrease - slope / 2).is_nonnegative
    assert sp.solve_univariate_inequality(1 - u / 2 >= sp.Rational(1, 4), u) == (u <= sp.Rational(3, 2))


def test_profile_partial_curvature():
    """rf-profile-partial-curvature. Differentiate both models, including a common source."""
    a, b, u, v, t = sp.symbols("a b u v t", real=True)
    p = sp.Matrix([u, v])
    near, far = sp.Function("near"), sp.Function("far")
    y = sp.Function("y")
    z = sp.Function("z")
    first = sp.log(y(a + u) + z(b + v))
    second = sp.log(y(a + u)**2 + z(b + v))
    zero = {u: 0, v: 0}

    def linear(expr):
        return expr.subs(zero) + sum(h * expr.diff(h).subs(zero) for h in p)

    def form(expr):
        return sp.hessian(expr, list(p)).subs(zero)

    full = near(first) + far(second)
    mixed = near(first) + far(linear(second))
    working = near(linear(first)) + far(linear(second))
    assert is_zero(sp.Matrix([full - mixed]).jacobian(p).subs(zero))
    assert is_zero(form(mixed) - form(working) - form(near(first)) + form(near(linear(first))))
    s = -far(t).diff(t).subs(t, second.subs(zero))
    assert is_zero(form(full) - form(mixed) + s * form(second))
    # In the Hessian eigenbasis, each directional square is nonnegative.
    c, d, r = sp.symbols("c d r", nonnegative=True)
    for sign in (-1, 1):
        diagonal = sp.diag(sign * (r - c), sign * (r - d))
        gap = (p.T * (r * sp.eye(2) - sign * diagonal) * p)[0]
        assert sp.expand(gap) == c * u**2 + d * v**2
        assert sp.expand(gap).is_nonnegative


def test_profile_observed_code(monkeypatch):
    """rf-profile-observed. Contract the Hessian of a synthetic renderer against a frozen score."""
    import jax.numpy as jnp

    from anri.fwd import render
    from anri.maths.utils import float64, inv3
    from anri.refine import _profile

    def light(entry, h, branch, entries, hkls, f2, geom, row, tile, shape, org):
        # A linear measurement squared, plus the variance in the third direction of a rotated vector.
        x, y, z = (inv3(entries["ubi"]) @ hkls[h, :, None])[:, :, 0].T
        signal = (x + org[2][:, 0] * y + z)**2 + 1
        if "sig_rot" in entries:
            c = entries["sig_rot"]
            signal += x**2 * c[:, 1, 1] + y**2 * c[:, 0, 0] - 2 * x * y * c[:, 0, 1]
        return None, None, (entries["density"] * signal)[:, None]

    monkeypatch.setattr(render, "render_peaks", light)
    indices = np.zeros((3, 2, 2, 6), np.int32)
    indices[:, :, :, 0] = np.array([[0, 1], [1, 0], [1, 1]])[:, :, None]
    indices[:, :, :, 1] = np.array([[1, 0], [1, 0], [0, 1]])[:, :, None]
    indices[:, :, :, 5] = [1, 3]
    destination = np.array([0, 1, 2, -1, 3, 4, 5, 6, 2, 2, 3, 3], np.int32).reshape(3, 2, 2, 1)
    terms = [-1, 2, -3, 4, 0, 2, 1]
    reciprocal = [[1, 0, 0], [1, 1, 0]]
    with float64():
        data = (jnp.stack([jnp.eye(3)] * 2), jnp.zeros((2, 3)), jnp.array(reciprocal, float), jnp.ones(2))
        inputs = (jnp.array(indices), jnp.array(destination), jnp.int32(2))
        for width in (10, 16):
            var = sp.symbols(f"x0:{width}")
            mat = sp.Matrix(3, 3, var[1:10])
            start = [[i, *list(sp.eye(3)), *([1, 1, 1, 0, 0, 0] if width == 16 else [])] for i in [2, 3]]
            expected = []
            for pop in range(2):
                weighted = sp.S.Zero
                for ii, kk, tt in np.ndindex(2, 2, 2):
                    entry, h, _, _, _, col = map(int, indices[ii, kk, tt])
                    key = destination[ii, kk, tt, 0]
                    if entry != pop or key < 0:
                        continue
                    a, b, c = mat * sp.Matrix(reciprocal[h])
                    contrast = (a + col*b + c)**2 + 1
                    if width == 16:
                        contrast += a**2 * var[11] + b**2 * var[10] - 2*a*b*var[15]
                    weighted += terms[key] * var[0] * contrast
                expected.append(evaluate(sp.hessian(weighted, var), dict(zip(var, start[pop]))))
            actual = _profile._source_curvature(
                jnp.zeros((2, width, width)), jnp.array(np.asarray(start, float)), inputs, {}, data, {},
                (10, 10), (1, 1, 1), jnp.array(terms, float),
            )
            # Integer polynomials at identity, lifted only by 1 or 1/2.
            np.testing.assert_array_equal(actual, expected)

        # Three copies in one cell. Two belong to the same population. Poisson N=6,
        # predicted 2*(2+3+2)=14 at identity. Differentiate the cost, including the sign.
        x = np.asarray([t[:10] for t in start], float)
        ids = np.zeros((1, 3, 1, 6), np.int32)
        ids[0, :, 0, 0] = [0, 1, 0]
        part = {
            "inputs": (ids, np.arange(3, dtype=np.int32).reshape(1, 3, 1, 1), np.int32(1)),
            "receivers": np.zeros(3, np.int32), "counts": np.array([6.]), "conditional": np.array([False]),
            "pop": np.array([0, 1, 0], np.int32), "row": 0, "matches": np.array([[[0, 1, 2]]], np.int32),
            "cells": 1, "active": np.empty((1, 0), np.int32),
        }
        plan = {"data": data, "blocks": [part], "rows": [{}], "geom": {}, "slots": 3,
                "cut": 1, "tile": (1, 1, 1), "shape": (1, 1)}
        cost, score, normal, k = _profile._evaluate(plan, x, observed=True)
        par = sp.symbols("t0:20")
        mu = 2*par[0]*(1 + (par[1]+par[7])**2) + par[10]*(1 + (par[11]+par[17])**2)
        point = dict(zip(par, x.ravel().astype(int)))
        direct_k = sp.hessian(mu - 6*sp.log(mu), par)
        # All terms before divisions are small integers. Scale by both contributions in absolute value.
        j = sp.Matrix([mu]).jacobian(par)
        size = sp.hessian(mu, par).applyfunc(abs) + 6*j.T*j/mu**2
        scale = np.linalg.norm(evaluate(size, point))
        np.testing.assert_allclose(k, evaluate(direct_k, point), **tol(scale, 12))
        ordinary = _profile._evaluate(plan, x)
        for new, old in zip((cost, score, normal), ordinary):
            np.testing.assert_array_equal(new, old)

        # Re-evaluate the diagonal blocks as separate visits to the common address.
        # The second source still changes both coefficients through the total mean.
        shared = (jnp.array([evaluate(mu, point).item()]), jnp.array([2]))
        for i, count in enumerate((2, 1)):
            subs = (np.zeros((1, count, 1, 6), np.int32),
                    np.arange(count, dtype=np.int32).reshape(1, count, 1, 1), np.int32(1))
            group = dict(part, inputs=subs, receivers=np.zeros(count, np.int32), keys=np.zeros(1, np.int32),
                         pop=np.zeros(count, np.int32), matches=np.arange(count, dtype=np.int32).reshape(1, 1, count))
            _, _, _, local = _profile._evaluate(dict(plan, blocks=[group]), x[i:i+1], shared, observed=True)
            take = slice(10*i, 10*(i+1))
            np.testing.assert_allclose(local, evaluate(direct_k[take, take], point), **tol(scale, 12))


def test_profile_observed_step_code():
    """rf-profile-observed-step. Verify the inverse through its action, independent of eigenvector signs."""
    import jax.numpy as jnp

    from anri.maths.utils import float64
    from anri.refine import _iterate, _profile

    # A and W are exact rationals. A is not orthogonal and the two inverse scalings do not commute.
    u = sp.Matrix([[3, -4], [4, 3]]) / 5
    scale = sp.diag(2, 3)
    axes = scale.inv() * u * sp.diag(1, sp.Rational(1, 2))
    w = sp.Matrix([[4, -3], [3, 4]]) / 5
    rhs = sp.Matrix([1, -3])
    with float64():
        base = (jnp.array([2., 3.]), jnp.array([1., 4.]), jnp.asarray(evaluate(u, {})))
        empty = jnp.zeros((1, 2))
        for r, value in [(2, 2), (-2, 4)]:
            k = axes.inv().T * w * sp.diag(r, 5) * w.T * axes.inv()
            p = axes * w * sp.diag(sp.Rational(1, value), sp.Rational(1, 5)) * w.T * axes.T
            factors, ratios = _profile._curvature_inverse(base, jnp.asarray(evaluate(k, {})))
            # Two dot products, a 2 x 2 symmetric eigensolve and two further products.
            # Bound their propagated scale by norms of the unscaled factors and the inverse spectral gap.
            scale_k = float(axes.norm()**2 * k.norm())
            np.testing.assert_allclose(ratios, [r, 5], **tol(scale_k, 32))
            scale_p = float(axes.norm()**2 * rhs.norm()) * scale_k * (1 / value + 2 / (5 - r)) / value
            agree(evaluate(p * rhs, {}).ravel(), _iterate._secant, *factors,
                  jnp.asarray(evaluate(rhs, {}).ravel()), empty, empty, **tol(scale_p, 48))
