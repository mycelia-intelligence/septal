"""
Derivative providers for the SQP solver.

The solver needs three derivatives of the user's functions::

    ∇f(x, p)                 objective gradient          shape (n,)
    J_g(x, p)                constraint Jacobian         shape (n_g, n)
    ∇²_xx L(x, λ, p)         Lagrangian Hessian          shape (n, n)
                             (``SQPConfig.use_exact_hessian=True`` only)

Each can be produced by automatic differentiation in a chosen mode, or supplied
as a callable.  The choice is made per problem, on
:class:`~septal.jax.sqp.schema.ParametricNLPProblem`.

Why the mode is configurable
----------------------------
Not every function supports every autodiff mode.  A function containing a
``jax.lax.while_loop`` cannot be reverse-differentiated; one defined through
``jax.custom_vjp`` cannot be forward-differentiated.  Differential-equation
solves are the common case: the adjoint method chosen for the solve decides
which modes exist at all.  For ``diffrax.diffeqsolve`` (diffrax 0.7):

    =============================  ========  ========  =======  =======  ============
    adjoint                        ∇f rev    ∇f fwd    J fwd    J rev    exact ∇²L
    =============================  ========  ========  =======  =======  ============
    RecursiveCheckpointAdjoint     yes       no        no       yes      none
    ForwardMode                    no        yes       yes      no       fwd-over-fwd
    DirectAdjoint                  yes       yes       yes      yes      any
    =============================  ========  ========  =======  =======  ============

The defaults (reverse gradient, forward Jacobian, forward-over-reverse Hessian)
are the cheapest combination for an ordinary JAX function and are what the
solver has always used.  A callable is used verbatim and is never
differentiated by the solver.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

GRADIENT_MODES: tuple[str, ...] = ("reverse", "forward")
JACOBIAN_MODES: tuple[str, ...] = ("forward", "reverse")
HESSIAN_MODES: tuple[str, ...] = (
    "forward-over-reverse",
    "forward-over-forward",
    "reverse-over-reverse",
    "reverse-over-forward",
)

DEFAULT_GRADIENT = "reverse"
DEFAULT_JACOBIAN = "forward"
DEFAULT_HESSIAN = "forward-over-reverse"

# "outer-over-inner": the inner transform produces the gradient, the outer one
# differentiates it.
_HESSIAN_COMPOSITIONS: dict[str, tuple[Callable, Callable]] = {
    "forward-over-reverse": (jax.jacfwd, jax.jacrev),
    "forward-over-forward": (jax.jacfwd, jax.jacfwd),
    "reverse-over-reverse": (jax.jacrev, jax.jacrev),
    "reverse-over-forward": (jax.jacrev, jax.jacfwd),
}


def validate_mode(name: str, value: Any, modes: tuple[str, ...]) -> None:
    """Raise unless *value* is one of *modes* or a callable.

    Parameters
    ----------
    name:
        Field name, used in the error message.
    value:
        The mode string or callable supplied by the user.
    modes:
        The mode strings accepted for this derivative.
    """
    if callable(value):
        return
    if isinstance(value, str):
        if value in modes:
            return
        raise ValueError(
            f"{name} must be one of {', '.join(repr(m) for m in modes)} "
            f"or a callable, got {value!r}"
        )
    raise TypeError(
        f"{name} must be a mode string ({', '.join(repr(m) for m in modes)}) "
        f"or a callable, got {type(value).__name__}"
    )


def gradient_fn(
    objective: Callable,
    mode: str | Callable = DEFAULT_GRADIENT,
) -> Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Return ``grad(x, p) -> (n,)`` for *objective*.

    Parameters
    ----------
    objective:
        ``f(x, p) -> scalar``.
    mode:
        ``"reverse"`` (``jax.grad``), ``"forward"`` (``jax.jacfwd``, one JVP per
        decision variable), or a callable ``(x, p) -> (n,)`` used as given.
    """
    if callable(mode):
        return mode
    validate_mode("objective_gradient", mode, GRADIENT_MODES)
    if mode == "forward":
        return jax.jacfwd(objective)  # type: ignore[no-any-return]
    return jax.grad(objective)  # type: ignore[no-any-return]


def value_and_gradient_fn(
    objective: Callable,
    mode: str | Callable = DEFAULT_GRADIENT,
) -> Callable[[jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]]:
    """Return ``value_and_grad(x, p) -> (f, ∇f)`` for *objective*.

    In reverse mode this is ``jax.value_and_grad`` (one forward and one backward
    pass).  In forward mode, and with a user-supplied gradient, the value is a
    separate evaluation of *objective*.
    """
    if mode == "reverse":
        return jax.value_and_grad(objective)  # type: ignore[no-any-return]
    grad = gradient_fn(objective, mode)

    def _value_and_grad(
        x: jnp.ndarray, p: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        return objective(x, p), grad(x, p)

    return _value_and_grad


def jacobian_fn(
    constraints: Callable,
    mode: str | Callable = DEFAULT_JACOBIAN,
) -> Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Return ``jac(x, p) -> (n_g, n)`` for *constraints*.

    Parameters
    ----------
    constraints:
        ``g(x, p) -> (n_g,)``.
    mode:
        ``"forward"`` (``jax.jacfwd``, one JVP per decision variable),
        ``"reverse"`` (``jax.jacrev``, one VJP per constraint), or a callable
        ``(x, p) -> (n_g, n)`` used as given.
    """
    if callable(mode):
        return mode
    validate_mode("constraint_jacobian", mode, JACOBIAN_MODES)
    if mode == "reverse":
        return jax.jacrev(constraints)  # type: ignore[no-any-return]
    return jax.jacfwd(constraints)  # type: ignore[no-any-return]


def hessian_fn(
    objective: Callable,
    constraints: Callable | None,
    n_g: int,
    mode: str | Callable = DEFAULT_HESSIAN,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Return ``hess(x, lam, p) -> (n, n)``, the Lagrangian Hessian ∇²_xx L.

    ``L(x, λ, p) = f(x, p) + λᵀ g(x, p)``.

    Parameters
    ----------
    objective:
        ``f(x, p) -> scalar``.
    constraints:
        ``g(x, p) -> (n_g,)`` or ``None``.
    n_g:
        Number of general constraints.
    mode:
        One of :data:`HESSIAN_MODES`, written outer-over-inner:
        ``"forward-over-reverse"`` is ``jacfwd(jacrev(L))`` (what
        ``jax.hessian`` does), and so on.  Or a callable
        ``(x, lam, p) -> (n, n)`` used as given.

    Notes
    -----
    An autodiff mode differentiates *objective* and *constraints* directly; it
    does not go through a user-supplied gradient or Jacobian callable.
    """
    if callable(mode):
        return mode
    validate_mode("lagrangian_hessian", mode, HESSIAN_MODES)
    outer, inner = _HESSIAN_COMPOSITIONS[mode]

    def _hessian(x: jnp.ndarray, lam: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
        def lagrangian(x_: jnp.ndarray) -> jnp.ndarray:
            f = objective(x_, p)
            if n_g > 0 and constraints is not None:
                g = constraints(x_, p)
                return f + lam @ g  # type: ignore[no-any-return]
            return f  # type: ignore[no-any-return]

        return outer(inner(lagrangian))(x)  # type: ignore[no-any-return]

    return _hessian
