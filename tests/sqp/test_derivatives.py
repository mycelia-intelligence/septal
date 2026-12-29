"""Tests for septal.jax.sqp.derivatives and the problem's derivative fields.

The point of making the derivatives configurable is that some functions only
support one autodiff mode.  So besides checking that every mode computes the
same numbers, these tests solve problems that the default modes *cannot*
differentiate, and check that the default really does fail on them — otherwise
a "forward-only" test would pass just as well if the mode were ignored.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from septal.jax.sqp.convergence import kkt_residuals
from septal.jax.sqp.derivatives import (
    GRADIENT_MODES,
    HESSIAN_MODES,
    JACOBIAN_MODES,
    gradient_fn,
    hessian_fn,
    jacobian_fn,
    value_and_gradient_fn,
)
from septal.jax.sqp.hessian import lagrangian_grad, lagrangian_hessian
from septal.jax.sqp.schema import ParametricNLPProblem, SQPConfig
from septal.jax.sqp.solver import make_solver, sqp_solve_single

# ---------------------------------------------------------------------------
# An analytic problem: every derivative is known in closed form
# ---------------------------------------------------------------------------


def f(x, p):
    return 0.25 * jnp.sum(x**4) + p[0] * x[0] * x[1]


def g(x, p):
    return jnp.stack([x[0] ** 2 + x[1] ** 2 - p[1], x[0] * x[1] * x[2]])


def grad_f(x, p):
    return x**3 + p[0] * jnp.stack([x[1], x[0], 0.0])


def jac_g(x, p):
    return jnp.stack(
        [
            jnp.stack([2 * x[0], 2 * x[1], 0.0]),
            jnp.stack([x[1] * x[2], x[0] * x[2], x[0] * x[1]]),
        ]
    )


def hess_lagrangian(x, lam, p):
    hf = jnp.diag(3 * x**2) + p[0] * jnp.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    hg0 = jnp.diag(jnp.array([2.0, 2.0, 0.0]))
    hg1 = jnp.array([[0.0, x[2], x[1]], [x[2], 0.0, x[0]], [x[1], x[0], 0.0]])
    return hf + lam[0] * hg0 + lam[1] * hg1


X = jnp.array([0.7, -1.3, 0.4])
P = jnp.array([0.5, 1.0])
LAM = jnp.array([0.8, -0.6])


class TestProviders:
    @pytest.mark.parametrize("mode", GRADIENT_MODES)
    def test_gradient_modes_match_the_closed_form(self, mode):
        np.testing.assert_allclose(gradient_fn(f, mode)(X, P), grad_f(X, P), rtol=1e-12)

    @pytest.mark.parametrize("mode", GRADIENT_MODES)
    def test_value_and_gradient_returns_both(self, mode):
        val, grad = value_and_gradient_fn(f, mode)(X, P)
        np.testing.assert_allclose(val, f(X, P), rtol=1e-12)
        np.testing.assert_allclose(grad, grad_f(X, P), rtol=1e-12)

    @pytest.mark.parametrize("mode", GRADIENT_MODES)
    def test_value_and_gradient_evaluates_the_objective_once(self, mode):
        # The value comes out of the same pass as the gradient.  For an
        # objective that integrates an ODE a second evaluation is a second
        # solve.
        calls = []

        def counted(x, p):
            calls.append(1)
            return f(x, p)

        val, grad = value_and_gradient_fn(counted, mode)(X, P)
        assert len(calls) == 1
        np.testing.assert_allclose(val, f(X, P), rtol=1e-12)
        np.testing.assert_allclose(grad, grad_f(X, P), rtol=1e-12)

    @pytest.mark.parametrize("mode", JACOBIAN_MODES)
    def test_jacobian_modes_match_the_closed_form(self, mode):
        np.testing.assert_allclose(jacobian_fn(g, mode)(X, P), jac_g(X, P), rtol=1e-12)

    @pytest.mark.parametrize("mode", HESSIAN_MODES)
    def test_hessian_modes_match_the_closed_form(self, mode):
        H = hessian_fn(f, g, 2, mode)(X, LAM, P)
        np.testing.assert_allclose(H, hess_lagrangian(X, LAM, P), rtol=1e-12)

    def test_hessian_without_constraints_is_the_objective_hessian(self):
        H = hessian_fn(f, None, 0, "forward-over-forward")(X, jnp.zeros(0), P)
        np.testing.assert_allclose(H, hess_lagrangian(X, jnp.zeros(2), P), rtol=1e-12)

    def test_a_callable_is_returned_as_given(self):
        assert gradient_fn(f, grad_f) is grad_f
        assert jacobian_fn(g, jac_g) is jac_g
        assert hessian_fn(f, g, 2, hess_lagrangian) is hess_lagrangian

    def test_default_hessian_mode_is_jax_hessian(self):
        # The default must stay exactly what the solver has always computed.
        def lagrangian(x):
            return f(x, P) + LAM @ g(x, P)

        np.testing.assert_array_equal(
            hessian_fn(f, g, 2)(X, LAM, P), jax.hessian(lagrangian)(X)
        )

    @pytest.mark.parametrize(
        "fn, args",
        [
            (gradient_fn, (f, "backward")),
            (jacobian_fn, (g, "fwd")),
            (hessian_fn, (f, g, 2, "reverse-forward")),
        ],
    )
    def test_unknown_mode_is_rejected_by_name(self, fn, args):
        with pytest.raises(ValueError, match="must be one of"):
            fn(*args)


class TestHelpersTakeTheModes:
    def test_lagrangian_grad_is_mode_independent(self):
        ref = lagrangian_grad(X, LAM, P, f, g, 2)
        for gm, jm in itertools.product(GRADIENT_MODES, JACOBIAN_MODES):
            out = lagrangian_grad(X, LAM, P, f, g, 2, gradient=gm, jacobian=jm)
            np.testing.assert_allclose(out, ref, rtol=1e-12)
        np.testing.assert_allclose(ref, grad_f(X, P) + jac_g(X, P).T @ LAM, rtol=1e-12)

    def test_lagrangian_hessian_is_mode_independent(self):
        ref = lagrangian_hessian(X, LAM, P, f, g, 2)
        for mode in HESSIAN_MODES:
            out = lagrangian_hessian(X, LAM, P, f, g, 2, hessian=mode)
            np.testing.assert_allclose(out, ref, rtol=1e-12)

    def test_kkt_residuals_is_mode_independent(self):
        lhs, rhs = jnp.full(2, -jnp.inf), jnp.zeros(2)
        ref = kkt_residuals(X, LAM, P, f, g, lhs, rhs, 2)
        out = kkt_residuals(
            X, LAM, P, f, g, lhs, rhs, 2, gradient="forward", jacobian="reverse"
        )
        np.testing.assert_allclose(out[0], ref[0], rtol=1e-12)
        np.testing.assert_allclose(out[1], ref[1], rtol=1e-12)


# ---------------------------------------------------------------------------
# The problem carries the choice
# ---------------------------------------------------------------------------


def circle_problem(**derivatives):
    """min (x0-2)² + (x1-1)²  s.t.  x0² + x1² <= p.  Solution on the circle."""

    def obj(x, p):
        return (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2

    def con(x, p):
        return (x[0] ** 2 + x[1] ** 2 - p[0]).reshape(1)

    return ParametricNLPProblem(
        objective=obj,
        bounds=[jnp.full(2, -5.0), jnp.full(2, 5.0)],
        n_decision=2,
        n_params=1,
        constraints=con,
        constraint_lhs=jnp.array([-jnp.inf]),
        constraint_rhs=jnp.array([0.0]),
        **derivatives,
    )


def circle_solution(p):
    # Projection of (2, 1) onto the circle of radius sqrt(p).
    return jnp.sqrt(p) * jnp.array([2.0, 1.0]) / jnp.sqrt(5.0)


CFG_EXACT = SQPConfig(max_iter=60, tol_stationarity=1e-7, tol_feasibility=1e-7)
CFG_BFGS = SQPConfig(
    max_iter=120,
    tol_stationarity=1e-7,
    tol_feasibility=1e-7,
    use_exact_hessian=False,
)
X0 = jnp.array([0.5, 0.5])


class TestProblemFields:
    def test_defaults_are_the_historical_modes(self):
        prob = circle_problem()
        assert prob.objective_gradient == "reverse"
        assert prob.constraint_jacobian == "forward"
        assert prob.lagrangian_hessian == "forward-over-reverse"

    @pytest.mark.parametrize(
        "field, value",
        [
            ("objective_gradient", "backward"),
            ("constraint_jacobian", "jacrev"),
            ("lagrangian_hessian", "exact"),
        ],
    )
    def test_unknown_mode_raises_at_construction(self, field, value):
        with pytest.raises(ValueError, match=field):
            circle_problem(**{field: value})

    def test_non_string_non_callable_raises(self):
        with pytest.raises(TypeError, match="constraint_jacobian"):
            circle_problem(constraint_jacobian=3)


class TestSolveUnderEveryMode:
    @pytest.mark.parametrize(
        "gm, jm, hm",
        list(itertools.product(GRADIENT_MODES, JACOBIAN_MODES, HESSIAN_MODES)),
    )
    def test_exact_hessian_reaches_the_same_point(self, gm, jm, hm):
        prob = circle_problem(
            objective_gradient=gm, constraint_jacobian=jm, lagrangian_hessian=hm
        )
        p = jnp.array([1.0])
        state = sqp_solve_single(prob, X0, p, CFG_EXACT)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, circle_solution(1.0), atol=1e-6)

    @pytest.mark.parametrize(
        "gm, jm", list(itertools.product(GRADIENT_MODES, JACOBIAN_MODES))
    )
    def test_bfgs_reaches_the_same_point(self, gm, jm):
        prob = circle_problem(objective_gradient=gm, constraint_jacobian=jm)
        state = sqp_solve_single(prob, X0, jnp.array([1.0]), CFG_BFGS)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, circle_solution(1.0), atol=1e-5)

    def test_non_default_modes_under_vmap(self):
        prob = circle_problem(
            objective_gradient="forward",
            constraint_jacobian="reverse",
            lagrangian_hessian="forward-over-forward",
        )
        solve = make_solver(prob, CFG_EXACT)
        ps = jnp.array([[0.5], [1.0], [2.0]])
        states = jax.vmap(solve)(jnp.tile(X0, (3, 1)), ps)
        assert bool(jnp.all(states.converged))
        expected = jax.vmap(circle_solution)(ps[:, 0])
        np.testing.assert_allclose(states.x, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Callables are used, and nothing is differentiated behind them
# ---------------------------------------------------------------------------


def _undifferentiable(fn):
    """*fn*, but any attempt to differentiate it raises."""
    wrapped = jax.custom_jvp(fn)

    @wrapped.defjvp
    def _jvp(primals, tangents):
        raise AssertionError(
            "the solver differentiated a function whose derivative was supplied"
        )

    return wrapped


class TestCallables:
    def _problem(self, **extra):
        obj = _undifferentiable(lambda x, p: (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2)
        con = _undifferentiable(lambda x, p: (x[0] ** 2 + x[1] ** 2 - p[0]).reshape(1))
        return ParametricNLPProblem(
            objective=obj,
            bounds=[jnp.full(2, -5.0), jnp.full(2, 5.0)],
            n_decision=2,
            n_params=1,
            constraints=con,
            constraint_lhs=jnp.array([-jnp.inf]),
            constraint_rhs=jnp.array([0.0]),
            objective_gradient=lambda x, p: 2.0 * (x - jnp.array([2.0, 1.0])),
            constraint_jacobian=lambda x, p: (2.0 * x).reshape(1, 2),
            **extra,
        )

    def test_the_wrapper_really_blocks_autodiff(self):
        # Otherwise the two tests below would prove nothing.
        prob = self._problem()
        with pytest.raises(AssertionError, match="differentiated"):
            jax.grad(prob.objective)(X0, jnp.array([1.0]))
        with pytest.raises(AssertionError, match="differentiated"):
            jax.jacfwd(prob.constraints)(X0, jnp.array([1.0]))

    def test_bfgs_solve_needs_no_autodiff(self):
        state = sqp_solve_single(self._problem(), X0, jnp.array([1.0]), CFG_BFGS)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, circle_solution(1.0), atol=1e-5)

    def test_exact_hessian_solve_needs_no_autodiff(self):
        prob = self._problem(
            lagrangian_hessian=lambda x, lam, p: 2.0 * (1.0 + lam[0]) * jnp.eye(2)
        )
        state = sqp_solve_single(prob, X0, jnp.array([1.0]), CFG_EXACT)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, circle_solution(1.0), atol=1e-6)

    def test_a_wrong_jacobian_changes_the_answer(self):
        # The supplied Jacobian is what the solver steps along: a constraint
        # whose Jacobian claims no dependence on x1 cannot be satisfied by
        # moving x1, so the solve no longer lands on the true solution.
        prob = circle_problem(
            constraint_jacobian=lambda x, p: jnp.stack([2.0 * x[0], 0.0]).reshape(1, 2)
        )
        state = sqp_solve_single(prob, X0, jnp.array([1.0]), CFG_EXACT)
        assert not np.allclose(state.x, circle_solution(1.0), atol=1e-3)


class TestCallableOutputShapes:
    """A callable's output is brought to the solver's shape wherever it is used.

    A gradient returned as a column would otherwise broadcast against the
    ``(n,)`` term ``Jᵀλ`` into an ``(n, n)`` array instead of raising.
    """

    def test_lagrangian_grad_takes_a_column_gradient_and_a_flat_jacobian(self):
        ref = lagrangian_grad(X, LAM, P, f, g, 2)
        out = lagrangian_grad(
            X,
            LAM,
            P,
            f,
            g,
            2,
            gradient=lambda x, p: grad_f(x, p).reshape(3, 1),
            jacobian=lambda x, p: jac_g(x, p).reshape(-1),
        )
        assert out.shape == (3,)
        np.testing.assert_allclose(out, ref, rtol=1e-12)

    def test_kkt_residuals_takes_a_column_gradient(self):
        # With these multipliers the broadcast (3, 3) "gradient" has a larger
        # max-norm than the true one, so the stationarity residual is wrong.
        lam = -LAM
        lhs, rhs = jnp.full(2, -jnp.inf), jnp.zeros(2)
        ref = kkt_residuals(X, lam, P, f, g, lhs, rhs, 2)
        out = kkt_residuals(
            X,
            lam,
            P,
            f,
            g,
            lhs,
            rhs,
            2,
            gradient=lambda x, p: grad_f(x, p).reshape(3, 1),
        )
        np.testing.assert_allclose(out[0], ref[0], rtol=1e-12)
        np.testing.assert_allclose(out[1], ref[1], rtol=1e-12)

    def test_lagrangian_hessian_takes_a_flat_hessian(self):
        out = lagrangian_hessian(
            X,
            LAM,
            P,
            f,
            g,
            2,
            hessian=lambda x, lam, p: hess_lagrangian(x, lam, p).reshape(-1),
        )
        assert out.shape == (3, 3)
        np.testing.assert_allclose(out, hess_lagrangian(X, LAM, P), rtol=1e-12)

    @pytest.mark.parametrize("cfg", [CFG_EXACT, CFG_BFGS], ids=["exact", "bfgs"])
    def test_a_solve_is_unaffected_by_the_shapes(self, cfg):
        prob = circle_problem(
            objective_gradient=lambda x, p: (2.0 * (x - jnp.array([2.0, 1.0]))).reshape(
                1, 2
            ),
            constraint_jacobian=lambda x, p: 2.0 * x,  # (2,), not (1, 2)
        )
        state = sqp_solve_single(prob, X0, jnp.array([1.0]), cfg)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, circle_solution(1.0), atol=1e-5)

    def test_a_wrong_number_of_elements_raises(self):
        with pytest.raises(TypeError, match="reshape"):
            lagrangian_grad(X, LAM, P, f, g, 2, gradient=lambda x, p: jnp.ones((3, 3)))


# ---------------------------------------------------------------------------
# Functions that only one autodiff mode can differentiate
# ---------------------------------------------------------------------------


def _cube_by_loop(x):
    """x**3 through a while_loop: forward-differentiable, not reverse."""

    def body(state):
        i, acc = state
        return i + 1, acc * x

    _, out = jax.lax.while_loop(lambda s: s[0] < 3, body, (0, jnp.ones_like(x)))
    return out


def forward_only_problem(**derivatives):
    """min Σ (x³ - p)²  s.t.  x0³ + x1³ >= 1.5,  with x³ computed in a loop."""

    def obj(x, p):
        return jnp.sum((_cube_by_loop(x) - p) ** 2)

    def con(x, p):
        return jnp.sum(_cube_by_loop(x)).reshape(1)

    return ParametricNLPProblem(
        objective=obj,
        bounds=[jnp.full(2, 0.1), jnp.full(2, 3.0)],
        n_decision=2,
        n_params=2,
        constraints=con,
        constraint_lhs=jnp.array([1.5]),
        constraint_rhs=jnp.array([jnp.inf]),
        **derivatives,
    )


@jax.custom_vjp
def _square(x):
    """x**2 with a hand-written VJP: reverse-differentiable, not forward."""
    return x**2


_square.defvjp(lambda x: (x**2, x), lambda x, ct: (2.0 * x * ct,))


def reverse_only_problem(**derivatives):
    """The circle problem, with every square routed through a custom_vjp."""

    def obj(x, p):
        return jnp.sum(_square(x - jnp.array([2.0, 1.0])))

    def con(x, p):
        return (jnp.sum(_square(x)) - p[0]).reshape(1)

    return ParametricNLPProblem(
        objective=obj,
        bounds=[jnp.full(2, -5.0), jnp.full(2, 5.0)],
        n_decision=2,
        n_params=1,
        constraints=con,
        constraint_lhs=jnp.array([-jnp.inf]),
        constraint_rhs=jnp.array([0.0]),
        **derivatives,
    )


class TestForwardOnlyFunctions:
    P = jnp.array([0.5, 0.5])
    X0 = jnp.array([1.5, 0.7])
    # Unconstrained optimum x³ = p gives x0³ + x1³ = 1 < 1.5, so the constraint
    # is active and by symmetry x0³ = x1³ = 0.75.
    X_STAR = jnp.full(2, 0.75 ** (1.0 / 3.0))

    def test_default_modes_cannot_differentiate_it(self):
        with pytest.raises(ValueError, match="Reverse-mode differentiation"):
            sqp_solve_single(forward_only_problem(), self.X0, self.P, CFG_EXACT)

    def test_all_forward_with_exact_hessian_solves_it(self):
        prob = forward_only_problem(
            objective_gradient="forward",
            constraint_jacobian="forward",
            lagrangian_hessian="forward-over-forward",
        )
        state = sqp_solve_single(prob, self.X0, self.P, CFG_EXACT)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, self.X_STAR, atol=1e-6)

    def test_all_forward_with_bfgs_solves_it(self):
        prob = forward_only_problem(
            objective_gradient="forward", constraint_jacobian="forward"
        )
        state = sqp_solve_single(prob, self.X0, self.P, CFG_BFGS)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, self.X_STAR, atol=1e-5)

    def test_all_forward_under_vmap(self):
        prob = forward_only_problem(
            objective_gradient="forward",
            constraint_jacobian="forward",
            lagrangian_hessian="forward-over-forward",
        )
        solve = make_solver(prob, CFG_EXACT)
        x0s = jnp.array([[1.5, 0.7], [0.6, 1.2]])
        states = jax.vmap(solve)(x0s, jnp.tile(self.P, (2, 1)))
        assert bool(jnp.all(states.converged))
        np.testing.assert_allclose(states.x, jnp.tile(self.X_STAR, (2, 1)), atol=1e-6)


class TestReverseOnlyFunctions:
    P = jnp.array([1.0])

    def test_default_modes_cannot_differentiate_it(self):
        # The default constraint Jacobian is forward mode.
        with pytest.raises(TypeError, match="forward-mode"):
            sqp_solve_single(reverse_only_problem(), X0, self.P, CFG_BFGS)

    def test_all_reverse_with_bfgs_solves_it(self):
        prob = reverse_only_problem(constraint_jacobian="reverse")
        state = sqp_solve_single(prob, X0, self.P, CFG_BFGS)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, circle_solution(1.0), atol=1e-5)

    def test_all_reverse_with_exact_hessian_solves_it(self):
        prob = reverse_only_problem(
            constraint_jacobian="reverse", lagrangian_hessian="reverse-over-reverse"
        )
        state = sqp_solve_single(prob, X0, self.P, CFG_EXACT)
        assert bool(state.converged)
        np.testing.assert_allclose(state.x, circle_solution(1.0), atol=1e-6)

    def test_all_reverse_under_vmap(self):
        prob = reverse_only_problem(constraint_jacobian="reverse")
        solve = make_solver(prob, CFG_BFGS)
        ps = jnp.array([[0.5], [1.0], [2.0]])
        states = jax.vmap(solve)(jnp.tile(X0, (3, 1)), ps)
        assert bool(jnp.all(states.converged))
        expected = jax.vmap(circle_solution)(ps[:, 0])
        np.testing.assert_allclose(states.x, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# A failing autodiff mode says which field and mode failed
# ---------------------------------------------------------------------------


class TestModeFailureHints:
    """JAX's own error is kept, with the field and mode appended to it."""

    P_FWD = jnp.array([0.5, 0.5])
    X0_FWD = jnp.array([1.5, 0.7])

    def test_gradient_failure_names_the_field_and_mode(self):
        prob = forward_only_problem()
        with pytest.raises(ValueError, match="Reverse-mode differentiation") as exc:
            sqp_solve_single(prob, self.X0_FWD, self.P_FWD, CFG_EXACT)
        assert "objective_gradient='reverse'" in str(exc.value)

    def test_jacobian_failure_names_the_field_and_mode(self):
        prob = reverse_only_problem()
        with pytest.raises(TypeError, match="forward-mode") as exc:
            sqp_solve_single(prob, X0, jnp.array([1.0]), CFG_BFGS)
        assert "constraint_jacobian='forward'" in str(exc.value)

    def test_hessian_failure_points_at_the_mode_and_at_bfgs(self):
        # Gradient and Jacobian are set correctly for a forward-only function,
        # but use_exact_hessian defaults to True and the default Hessian mode,
        # forward-over-reverse, has a reverse pass inside it.
        prob = forward_only_problem(
            objective_gradient="forward", constraint_jacobian="forward"
        )
        with pytest.raises(ValueError, match="Reverse-mode differentiation") as exc:
            sqp_solve_single(prob, self.X0_FWD, self.P_FWD, CFG_EXACT)
        message = str(exc.value)
        assert "lagrangian_hessian='forward-over-reverse'" in message
        assert "use_exact_hessian=False" in message

    def test_only_the_hessian_hint_mentions_bfgs(self):
        with pytest.raises(ValueError) as exc:
            gradient_fn(forward_only_problem().objective, "reverse")(
                self.X0_FWD, self.P_FWD
            )
        assert "use_exact_hessian" not in str(exc.value)

    def test_the_hint_is_appended_once(self):
        prob = forward_only_problem()
        with pytest.raises(ValueError) as exc:
            value_and_gradient_fn(prob.objective, "reverse")(self.X0_FWD, self.P_FWD)
        assert str(exc.value).count("septal:") == 1

    def test_an_error_from_the_function_itself_keeps_its_type(self):
        def broken(x, p):
            raise KeyError("missing")

        with pytest.raises(KeyError):
            gradient_fn(broken, "reverse")(X, P)
