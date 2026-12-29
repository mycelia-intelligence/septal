"""The diffrax adjoint table from the docs, measured.

``septal.jax.sqp.derivatives``, the README and ``docs/algorithm.rst`` say which
derivative modes work through a ``diffrax.diffeqsolve``, depending on its
adjoint:

    =============================  ========  ========  =======  =======  ============
    adjoint                        ∇f rev    ∇f fwd    J fwd    J rev    exact ∇²L
    =============================  ========  ========  =======  =======  ============
    RecursiveCheckpointAdjoint     yes       no        no       yes      none
    ForwardMode                    no        yes       yes      no       fwd-over-fwd
    DirectAdjoint                  yes       yes       yes      yes      any
    =============================  ========  ========  =======  =======  ============

These tests check every cell on an ODE with a closed-form solution, then solve
one problem per pairing the docs recommend.  If a diffrax release changes a
cell, the table in those three places has to change with this file.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from septal.jax.sqp.derivatives import (
    GRADIENT_MODES,
    HESSIAN_MODES,
    JACOBIAN_MODES,
    gradient_fn,
    hessian_fn,
    jacobian_fn,
)
from septal.jax.sqp.schema import ParametricNLPProblem, SQPConfig
from septal.jax.sqp.solver import make_solver, sqp_solve_single

dfx = pytest.importorskip("diffrax")

# ---------------------------------------------------------------------------
# dy/dt = -x0 * y,  y(0) = x1   =>   y(1) = x1 * exp(-x0)
# ---------------------------------------------------------------------------

ADJOINTS = {
    "RecursiveCheckpointAdjoint": dfx.RecursiveCheckpointAdjoint,
    "ForwardMode": dfx.ForwardMode,
    "DirectAdjoint": dfx.DirectAdjoint,
}

# The table: the modes the docs say work through each adjoint.
SUPPORTED = {
    "RecursiveCheckpointAdjoint": {
        "gradient": {"reverse"},
        "jacobian": {"reverse"},
        "hessian": set(),
    },
    "ForwardMode": {
        "gradient": {"forward"},
        "jacobian": {"forward"},
        "hessian": {"forward-over-forward"},
    },
    "DirectAdjoint": {
        "gradient": set(GRADIENT_MODES),
        "jacobian": set(JACOBIAN_MODES),
        "hessian": set(HESSIAN_MODES),
    },
}


def _decay(t, y, rate):
    return -rate * y


def _y1_ode(adjoint_name):
    """y(1) as a function of x = (rate, y0), through a diffrax solve."""
    adjoint = ADJOINTS[adjoint_name]()

    def y1(x):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(_decay),
            dfx.Tsit5(),
            t0=0.0,
            t1=1.0,
            dt0=0.05,
            y0=x[1],
            args=x[0],
            saveat=dfx.SaveAt(t1=True),
            adjoint=adjoint,
            max_steps=64,
        )
        return sol.ys[0]

    return y1


def _y1_exact(x):
    return x[1] * jnp.exp(-x[0])


def _functions(y1):
    """f(x, p) = (y(1) - p0)² + 0.1‖x‖²,  g(x, p) = [y(1)]."""

    def f(x, p):
        return (y1(x) - p[0]) ** 2 + 0.1 * jnp.sum(x**2)

    def g(x, p):
        return jnp.stack([y1(x)])

    return f, g


X = jnp.array([0.7, 1.3])
P = jnp.array([0.4])
LAM = jnp.array([0.6])
F_EXACT, G_EXACT = _functions(_y1_exact)

CELLS = (
    [(a, "gradient", m) for a in ADJOINTS for m in GRADIENT_MODES]
    + [(a, "jacobian", m) for a in ADJOINTS for m in JACOBIAN_MODES]
    + [(a, "hessian", m) for a in ADJOINTS for m in HESSIAN_MODES]
)


def _derivative(kind, f, g, mode):
    if kind == "gradient":
        return gradient_fn(f, mode)(X, P)
    if kind == "jacobian":
        return jacobian_fn(g, mode)(X, P)
    return hessian_fn(f, g, 1, mode)(X, LAM, P)


class TestTheTable:
    @pytest.mark.parametrize("adjoint, kind, mode", CELLS)
    def test_cell(self, adjoint, kind, mode):
        f, g = _functions(_y1_ode(adjoint))
        if mode in SUPPORTED[adjoint][kind]:
            # Fixed-step Tsit5 with dt = 0.05: the ODE error is far below 1e-6.
            np.testing.assert_allclose(
                _derivative(kind, f, g, mode),
                _derivative(kind, F_EXACT, G_EXACT, mode),
                atol=1e-6,
            )
        else:
            with pytest.raises((TypeError, ValueError), match="septal:"):
                _derivative(kind, f, g, mode)


# ---------------------------------------------------------------------------
# One solve per pairing the docs recommend
#
#   min (x0 - 1)² + (x1 - 2)²   s.t.   y(1; x) = p0,   0.1 <= x <= 3
# ---------------------------------------------------------------------------


def ode_problem(y1, **derivatives):
    def obj(x, p):
        return (x[0] - 1.0) ** 2 + (x[1] - 2.0) ** 2

    def con(x, p):
        return jnp.stack([y1(x) - p[0]])

    return ParametricNLPProblem(
        objective=obj,
        bounds=[jnp.full(2, 0.1), jnp.full(2, 3.0)],
        n_decision=2,
        n_params=1,
        constraints=con,
        constraint_lhs=jnp.zeros(1),
        constraint_rhs=jnp.zeros(1),
        **derivatives,
    )


CFG_EXACT = SQPConfig(max_iter=60, tol_stationarity=1e-7, tol_feasibility=1e-7)
CFG_BFGS = SQPConfig(
    max_iter=120,
    tol_stationarity=1e-7,
    tol_feasibility=1e-7,
    use_exact_hessian=False,
)
X0 = jnp.array([0.5, 1.5])
P_SOLVE = jnp.array([0.5])

REVERSE_ONLY = {"objective_gradient": "reverse", "constraint_jacobian": "reverse"}
FORWARD_ONLY = {
    "objective_gradient": "forward",
    "constraint_jacobian": "forward",
    "lagrangian_hessian": "forward-over-forward",
}


@pytest.fixture(scope="module")
def x_star():
    """The same problem with y(1) in closed form, default modes."""
    state = sqp_solve_single(ode_problem(_y1_exact), X0, P_SOLVE, CFG_EXACT)
    assert bool(state.converged)
    return state.x


class TestRecommendedPairings:
    def test_default_adjoint_with_reverse_modes_and_bfgs(self, x_star):
        prob = ode_problem(_y1_ode("RecursiveCheckpointAdjoint"), **REVERSE_ONLY)
        state = sqp_solve_single(prob, X0, P_SOLVE, CFG_BFGS)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, x_star, atol=1e-5)

    def test_forward_mode_adjoint_with_forward_modes_and_exact_hessian(self, x_star):
        prob = ode_problem(_y1_ode("ForwardMode"), **FORWARD_ONLY)
        state = sqp_solve_single(prob, X0, P_SOLVE, CFG_EXACT)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, x_star, atol=1e-5)

    def test_direct_adjoint_with_the_default_modes(self, x_star):
        prob = ode_problem(_y1_ode("DirectAdjoint"))
        state = sqp_solve_single(prob, X0, P_SOLVE, CFG_EXACT)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, x_star, atol=1e-5)

    def test_default_adjoint_under_vmap(self):
        prob = ode_problem(_y1_ode("RecursiveCheckpointAdjoint"), **REVERSE_ONLY)
        ps = jnp.array([[0.4], [0.5], [0.6]])
        states = jax.vmap(make_solver(prob, CFG_BFGS))(jnp.tile(X0, (3, 1)), ps)
        assert bool(jnp.all(states.converged))
        # Feasible for each lane's own parameter.
        y1 = jax.vmap(_y1_exact)(states.x)
        np.testing.assert_allclose(y1, ps[:, 0], atol=1e-6)


class TestWhatGoesWrongOtherwise:
    def test_default_modes_fail_through_the_default_adjoint(self):
        # The default constraint Jacobian is forward mode.
        prob = ode_problem(_y1_ode("RecursiveCheckpointAdjoint"))
        with pytest.raises(
            (TypeError, ValueError), match="constraint_jacobian='forward'"
        ):
            sqp_solve_single(prob, X0, P_SOLVE, CFG_BFGS)

    def test_reverse_modes_still_need_bfgs_through_the_default_adjoint(self):
        # use_exact_hessian defaults to True, and no Hessian mode works
        # through RecursiveCheckpointAdjoint.  The error says so.
        prob = ode_problem(_y1_ode("RecursiveCheckpointAdjoint"), **REVERSE_ONLY)
        with pytest.raises((TypeError, ValueError), match="use_exact_hessian=False"):
            sqp_solve_single(prob, X0, P_SOLVE, CFG_EXACT)
