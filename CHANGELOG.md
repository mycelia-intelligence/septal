# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.4.0] - 2026-12-29

### Added
- Configurable derivatives on `ParametricNLPProblem`: `objective_gradient`
  (`"reverse"` | `"forward"` | callable), `constraint_jacobian` (`"forward"` |
  `"reverse"` | callable) and `lagrangian_hessian` (`"forward-over-reverse"` |
  `"forward-over-forward"` | `"reverse-over-reverse"` | `"reverse-over-forward"` |
  callable). The defaults are the modes the solver has always used, so existing
  problems are unaffected. A callable is used as given and never differentiated.
  This makes the solver usable on functions that support only one autodiff mode,
  notably objectives and constraints that integrate an ODE: with diffrax's default
  adjoint use reverse-mode gradient and Jacobian with BFGS; with `ForwardMode` use
  forward modes and a forward-over-forward exact Hessian.
- `septal.jax.sqp.derivatives` with `gradient_fn`, `value_and_gradient_fn`,
  `jacobian_fn` and `hessian_fn`; `lagrangian_grad`, `lagrangian_hessian`,
  `regularised_lagrangian_hessian` and `kkt_residuals` accept the same choices as
  keyword arguments.
- `ParametricSQPFactory.from_nlp_problem` takes `objective_gradient`,
  `constraint_jacobian` and `lagrangian_hessian` and passes them to the problem.
- When a function does not support the chosen autodiff mode, JAX's error is re-raised
  (same type and message) with a paragraph appended that names the problem field and
  mode that produced it and the remedies. For the Hessian that includes
  `SQPConfig(use_exact_hessian=False)`, which defaults to `True`.
- `tests/sqp/test_diffrax_adjoints.py` checks the documented pairing of derivative
  modes with diffrax adjoints, cell by cell, and solves one problem per recommended
  pairing. `diffrax` is added to the `dev` extra for it; it is not a runtime
  dependency.

### Changed
- Gradient, Jacobian and Hessian outputs are reshaped to `(n,)`, `(n_g, n)` and
  `(n, n)` wherever they are used, so a callable may return a row, a column or a
  flat array. Previously a column gradient broadcast silently in `lagrangian_grad`
  and `kkt_residuals`.
- `objective_gradient="forward"` evaluates the objective once per iteration rather
  than twice: the value comes from the primal pass of the JVPs.

### Fixed
- BFGS (`use_exact_hessian=False`): the secant pair mixed multipliers,
  `y = ∇L(x_new, λ_new) − ∇L(x, λ_old)`, so every change in the multipliers was
  read as curvature. On constrained problems this inflated the Hessian
  approximation until the steps vanished short of a KKT point. `y` now uses
  `λ_new` at both points. Exact-Hessian solves are unaffected.
- Docs: the `use_exact_hessian` default is `True`, not `False` as the README and the
  schema reference said.

## 0.3.1 - 2026-11-26

Not tagged and not published to PyPI. Its changes first ship in 0.4.0.

### Added
- Citation metadata (#7): `CITATION.cff` (GitHub's "Cite this repository"), and a
  "Citing" section with a BibTeX entry in the README and the docs.

## [0.3.0] - 2026-11-19

### Fixed
- Vmapped SQP solves no longer copy constants closed over by the objective or
  constraints into every batch lane (#4). The second-order-correction and restoration
  branches used `lax.cond`, whose batching rule broadcasts every operand, closed-over
  constants included, when the predicate is batched; a captured N×N matrix became
  `(B, N, N)`. They now go through `septal.jax.sqp._cond.batch_aware_cond`, which
  batches only per-lane values under `jax.vmap` and is a plain `lax.cond` otherwise.
  Results are unchanged.

## [0.2.0] - 2026-10-20

First release on PyPI.

### Added
- Wächter–Biegler filter line search (`SQPConfig.step_acceptance="filter"`, now the
  default) with second-order correction and an iterative feasibility restoration phase
  that detects local infeasibility (`septal.jax.sqp.filter`).
- Complementarity residual in the KKT convergence test
  (`SQPConfig.tol_complementarity`, `SQPResult.kkt_complementarity`).
- Solver counters `n_soc`, `n_restoration` and `n_local_infeasible` in `SQPState`.
- `septal.__version__`, `py.typed` marker, MIT `LICENSE` file.

### Changed
- Every SQP iterate is projected onto the variable box.
- Stagnation and restoration-stall resets also zero the multipliers.
- Packaging moved to a single PEP 621 `[project]` table; the duplicate Poetry
  metadata and lock file were removed. Minimum `jax`/`jaxlib` is now 0.4.30.
- CI is GitHub Actions only (Jenkinsfile removed): lint/format/type-check job, test
  matrix on Python 3.10–3.13 plus macOS, and a build job that runs `twine check`.
- `ROADMAP.md` removed.

### Fixed
- Stationarity and feasibility alone accepted non-KKT points with a non-zero
  multiplier on an inactive constraint (HS013, HS016).
- A garbage QP solve could leave multipliers of order 1e25 that poisoned the exact
  Hessian after a reset (HS023 trapped start).

## [0.1.1] - 2026-05

### Added
- Jenkins and GitHub Actions CI.

## [0.1.0] - 2026-04

### Added
- JAX SQP solver (`septal.jax.sqp`): ADMM QP subproblem with Ruiz equilibration and
  active-set polishing, damped BFGS or exact Lagrangian Hessian with inertia
  correction, L1 merit non-monotone line search, `vmap`/`pmap` batched solves.
- CasADi/IPOPT backend (`septal.casadax`) with JAX forward/reverse AD callbacks.

[0.4.0]: https://github.com/mycelia-intelligence/septal/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mycelia-intelligence/septal/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mycelia-intelligence/septal/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/mycelia-intelligence/septal/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/mycelia-intelligence/septal/releases/tag/v0.1.0
