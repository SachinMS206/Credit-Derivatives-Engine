"""Credit derivatives engine.

Modules:

* ``dates``, ``curves``, ``cds``: ISDA Standard Model single-name CDS (pricing, bootstrap, risk)
* ``index``: CDS indices, basis, skew adjustment, Pedersen index options
* ``cds_option``: single-name CDS options (knockout Black on the forward spread)
* ``tranche``: synthetic CDO tranches, Gaussian / Student-t copulas, base correlation
* ``structural``: Merton and CreditGrades equity-implied credit, bridged to ISDA curves
* ``cva``: counterparty risk on a CDS with wrong-way risk (Gaussian copula)
* ``aad``: adjoint (JAX) PV gradients and bucketed CS01 through the bootstrap (needs ``jax``)
* ``sim``, ``market``, ``live``: trading simulations, synthetic market, live data layer
"""
__version__ = "0.2.0"
