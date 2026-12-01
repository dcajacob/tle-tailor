# Numerical propagation examples

The bundled gmatpy runtime is installed normally; no wheel-copy or manual GMAT build is needed. Start with [deployment elements](../../../../docs/deployment.md) or the script-backed [OPM companions](../maintained/gmat_integration).

Modern OPM FD/JAX scripts propagate a declared ITRS state through gmatpy, then fit an SGP4 model. Source propagation and the fitting derivative method are distinct. Explicit SGP4/TLE input is a round-trip validation case. The advanced external `gmat` backend remains available with its separately configured API/interpreter.

Other notebooks in this folder retain historical studies and their stated local prerequisites. See [examples](../../../../docs/workflows.md), [gmatpy](../../../../docs/gmatpy.md) and [external GMAT](../../../../docs/local_gmat.md).
