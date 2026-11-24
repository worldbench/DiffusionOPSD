"""Base hyperparameters with DiffusionOPSD* (v2) enabled by default.

Paper-to-code symbol mapping (kept backward-compatible with existing CLI flags):
  - ``opsd.v2=True``        -> DiffusionOPSD* (Section 3.3, Eq. 14): K=1 neutral
                               endpoint weight (w=0.5), query-prefix rollout stopped
                               at sigma*, M_tgt=1 single-step target, exact
                               single-branch target-fitting loss.
  - ``opsd.v2=False``       -> Canonical DiffusionOPSD (Eq. 11): full K=24/12 rollout,
                               within-group advantage weighting, M_tgt=2 dual targets.
  - ``opsd.opa``            -> Enable on-policy reward-gradient target fitting (OPSD).
  - ``opsd.opa_rho``        -> Trust-region radius rho (default 0.10).
  - ``opsd.opa_n_ascent``   -> Reward-gradient ascent/descent steps M_tgt
                               (1 under v2=True, 2 under v2=False).
  - ``opsd.opa_eta``        -> Trust-region step-size multiplier eta (1.0).
  - ``opsd.opa_query_sigma``-> Low-noise query level sigma* (0.278 SD3.5-M / 0.273 Z-Image).
  - ``opsd.opa_dual_neg``   -> Dual branch (1, default) vs. positive-only (0) ablation.
  - ``opsd.opa_dir_mode``   -> Target direction: ``grad`` (method) | ``rand`` | ``residual`` | ``noop``.
  - ``opsd.opa_state_mode`` -> Query state provenance: ``rollout`` (on-policy) | ``forward``.
  - ``opsd.opa_target_mode``-> Target replacement: ``replace`` (method) | ``aux``.
  - ``old`` LoRA adapter    -> EMA self-teacher theta_old in the trainers.
"""

from __future__ import annotations

from copy import deepcopy


_COMMON_OPSD_DEFAULT = {
    "train_state": "rollout",
    "refine": 0,
    "aux_mode": 0,
    "opa": 1,
    "opa_margin": 0.005,
    "opa_n_ascent": 2,
    "v2": True,  # Trainers resolve the complete accelerated recipe at startup.
    "opa_eta": 1.0,
    "opa_mb": 6,
    "opa_dual_neg": 1,
    "opa_cert": 0,
    "opa_dir_mode": "grad",
    # Mechanism ablations described in the paper appendix. Set v2=False when
    # reproducing the original recipe or endpoint-dependent ablations.
    "opa_state_mode": "rollout",   # rollout(method, on-policy z_q) | forward (offline forward-noised z_q)
    "opa_target_mode": "replace",  # replace(method, refined target IS the endpoint) | aux (NFT-endpoint + λ·reward-grad)
    "opa_aux_lambda": 1.0,         # auxiliary-loss weight; consumed only when opa_target_mode="aux"
    # Inactive compatibility fields read by the shared trainer; ``opa=1`` uses
    # the paper values above and does not execute the legacy RI branch.
    "rho": 0.03,
    "n_ascent": 2,
    "eta": 1.0,
    "margin": 0.005,
    "ri_mb": 6,
}


SD35M_OPSD_DEFAULT = {
    **_COMMON_OPSD_DEFAULT,
    "opa_rho": 0.10,
    "opa_query_sigma": 0.278,
}


ZIMAGE_TURBO_OPSD_DEFAULT = {
    **_COMMON_OPSD_DEFAULT,
    "opa_rho": 0.10,
    "opa_query_sigma": 0.273,
}


def opsd_default_params(backbone: str = "sd35m", **overrides):
    """Return a mutable copy of the canonical OPSD defaults."""

    key = backbone.lower().replace("-", "").replace("_", "")
    if key in {"sd35m", "sd3", "sd35medium", "sd3.5m", "sd3.5medium"}:
        params = deepcopy(SD35M_OPSD_DEFAULT)
    elif key in {"zimage", "zimg", "zimageturbo"}:
        params = deepcopy(ZIMAGE_TURBO_OPSD_DEFAULT)
    else:
        raise ValueError(f"Unknown OPSD default backbone: {backbone}")
    params.update(overrides)
    return params


def sd35m_opsd_default_params(**overrides):
    return opsd_default_params("sd35m", **overrides)


def zimage_turbo_opsd_default_params(**overrides):
    return opsd_default_params("zimage_turbo", **overrides)
