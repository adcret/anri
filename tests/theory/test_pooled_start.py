"""Normal equations for the pooled orientation estimator."""

import sympy as sp


def test_normal():
    # One arbitrary cell. Differentiation commutes with the finite sum.
    a = sp.Matrix(3, 3, sp.symbols("a:9"))
    d = sp.Matrix(3, 3, sp.symbols("d:9"))
    y = sp.Matrix(sp.symbols("y:3"))
    b = sp.Matrix(sp.symbols("b:3"))
    w, t = sp.symbols("w t")
    r = y - (a + t * d) * b
    loss = w * r.dot(r)
    grad = a.applyfunc(lambda x: loss.diff(x).subs(t, 0))
    assert (grad - 2 * w * (a * b * b.T - y * b.T)).expand().is_zero_matrix
    assert (loss.diff(t, 2) - 2 * w * (d * b).dot(d * b)).expand() == 0


def test_profile():
    # Completing the square for a scale over the stack or one nuisance
    # amplitude in a single window. The coefficients add over coordinates.
    p, y, v = sp.symbols("p y v")
    loss = (v * p - y) ** 2
    assert sp.expand(loss.diff(v) - 2 * (v * p**2 - p * y)) == 0
    assert loss.diff(v, 2) == 2 * p**2
    b = sp.Symbol("b", real=True)
    example = loss.subs({p: 1, y: 1}) + loss.subs({p: b, y: 0})
    assert sp.simplify(example.diff(v).subs(v, 1 / (1 + b**2))) == 0
