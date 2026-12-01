# After the 0.2.0 release

These are remaining optimization and workflow opportunities; preserve float64 precision, numerical tolerances, and reported convergence/accuracy limits.

- [x] **Reuse unchanged Jacobians during damping retries.** Implemented in `tle_tailor.fitting.solver.fit_tle`, keeping normal-equation/Jacobian evaluations constant across damped retries.
- [x] **Batch observations with fixed-size compilation chunks.** Implemented in `tle_tailor.fitting.solver` (`_JAX_CHUNK_SIZE = 64` inside `jax.vmap` with hoisted `sgp4init`) so observation count changes do not recompile.
- [x] **Support persistent JAX compilation caching.** Enabled in `tle_tailor.fitting.solver` (`TLE_TAILOR_JAX_CACHE_DIR`, `TLE_TAILOR_JAX_CACHE=0`, and `warmup_jax()`).
- [ ] **Explore batched multi-satellite fitting and host-device reductions.** Evaluate independent arcs together once batching accuracy criteria and memory limits are established; do not assume GPU acceleration improves small single-satellite fits.
