# Licensing & Notices

- **Project license:** MIT ([LICENSE](../LICENSE))
- **Third-party & upstream attribution:** Recorded in [NOTICE](../NOTICE), including Brandon Rhodes's `python-sgp4` MIT attribution ([`licenses/python-sgp4-MIT.txt`](../licenses/python-sgp4-MIT.txt)). `gmatpy` and optional dependencies remain separate upstream packages with their own licenses.

## Built distribution boundary

Built wheels and source distributions follow the explicit payload rules in `distribution-policy.json` (verified by `scripts/audit_distribution.py`). Historical research datasets, mission ephemeris/OPM files, catalog dumps, binary SPICE kernels, and private workflow overlays remain outside published PyPI distributions; frozen public baseline files (`b9c5de8`) stay intact solely for automated no-regression testing.
