"""DiffusionOPSD* (v2) accelerated recipe helpers, shared with the public release.

Paper-to-code mapping (Section 3.3):
  - ``opsd.v2=True`` resolves ``DiffusionOPSD*``: K=1 (``num_image_per_prompt=1``),
    neutral endpoint weighting (``train.adv_mode="neutral"``, w=0.5), query-prefix
    rollout truncated at ``opa_query_sigma`` (sigma*), one reward-gradient step
    (``opa_n_ascent=1``, M_tgt=1), and exact single-branch Eq. (14) loss.
  - Set ``--config.opsd.v2=false`` to run canonical ``DiffusionOPSD`` (Eq. 11,
    K=24/12, M_tgt=2, full-trajectory rollout).
"""

from ml_collections import ConfigDict


TRAJECTORIES_PER_UPDATE = {"sd3": 1152, "zimage": 576}


def apply_opsd_v2(config: ConfigDict, *, backbone: str, policy_world_size: int) -> ConfigDict:
    """Resolve the single v2 switch before constructing loaders or logging config.

    The world size counts policy workers only, excluding reward-server ranks.
    In normal training (``config.debug`` is False), preserve the configured
    microbatch and adjust accumulation to the paper's trajectory budget
    (1,152 on SD3.5-M, 576 on Z-Image-Turbo). When ``config.debug`` is True
    (e.g. ``SMOKE_TEST=1``), preserve the caller's smoke batch/accumulation
    counts so smoke tests still exercise the default DiffusionOPSD* (v2) path.
    Calling this again produces the same configuration.
    """
    if not bool(getattr(getattr(config, "opsd", None), "v2", False)):
        return config
    if backbone not in TRAJECTORIES_PER_UPDATE:
        raise ValueError(f"Unsupported OPSD v2 backbone: {backbone}")
    if not bool(config.opsd.opa):
        raise ValueError("OPSD v2 requires an OPSD/OPA configuration.")
    microbatch = int(config.sample.train_batch_size)
    world_size = int(policy_world_size)
    if world_size <= 0 or microbatch <= 0:
        raise ValueError("OPSD v2 requires positive policy world size and microbatch.")
    if bool(getattr(config, "debug", False)):
        batches = int(config.sample.num_batches_per_epoch)
        grad_accum = int(config.train.gradient_accumulation_steps)
    else:
        total = TRAJECTORIES_PER_UPDATE[backbone]
        if total % (world_size * microbatch):
            raise ValueError(f"OPSD v2 budget {total} must divide policy world size × microbatch.")
        batches = total // (world_size * microbatch)
        grad_accum = batches
    config.sample.num_image_per_prompt = 1
    config.sample.num_batches_per_epoch = batches
    config.train.batch_size = microbatch
    config.train.gradient_accumulation_steps = grad_accum
    config.train.num_inner_epochs = 1
    config.train.adv_mode = "neutral"
    config.per_prompt_stat_tracking = False
    config.opsd.opa_n_ascent = 1
    config.decay_type = 1
    config.train.ema = True
    config.efficiency = ConfigDict({
        "query_prefix": True, "cache_old_query": False, "ddp_no_sync": False,
        "cache_sd3_text": False, "cache_clip_text": False,
    })
    validate_query_prefix(config, backbone=backbone)
    return config


def validate_query_prefix(config: ConfigDict, *, backbone: str) -> bool:
    """Reject recipes that still require the endpoint discarded by prefix rollout."""
    if not bool(getattr(getattr(config, "efficiency", None), "query_prefix", False)):
        return False
    checks = {
        "OPA": bool(config.opsd.opa),
        "neutral K=1": (config.sample.num_image_per_prompt == 1
                        and config.train.adv_mode == "neutral"),
        "rollout query": (config.opsd.train_state == "rollout"
                          and config.opsd.opa_state_mode == "rollout"),
        "replacement targets": config.opsd.opa_target_mode == "replace",
        "one reward-gradient step": (config.opsd.opa_n_ascent == 1
                                     and config.opsd.opa_dir_mode == "grad"),
        "no endpoint certification or refinement": (not config.opsd.opa_cert
                                                    and not config.opsd.refine),
    }
    if backbone == "sd3":
        checks["deterministic DPM2"] = config.sample.solver == "dpm2" and config.sample.deterministic
    elif backbone == "zimage":
        checks["native Euler without CFG"] = config.sample.guidance_scale == 0.0
    else:
        raise ValueError(f"Unsupported query-prefix backbone: {backbone}")
    failed = [name for name, valid in checks.items() if not valid]
    if failed:
        raise ValueError("Query-prefix rollout requires: " + ", ".join(failed))
    return True


def is_single_branch_exact(config: ConfigDict, *, backbone: str) -> bool:
    """Return True when symmetric single-step targets collapse Eq. (11) to Eq. (14).

    Under neutral K=1 weighting (w=0.5), M_tgt=1 gradient step (y+ - y0 = -(y- - y0)),
    replacement targets, no suffix certification, and active dual branches, the
    positive and negative branches satisfy y_neg - y- = -(y_pos - y+), so their
    adaptive normalizers, losses, and gradients are algebraically identical.
    Skipping the negative target and branch reduces target storage and branch
    arithmetic without changing the objective or gradients.
    """
    if backbone not in TRAJECTORIES_PER_UPDATE:
        raise ValueError(f"Unsupported OPSD backbone: {backbone}")
    opsd = getattr(config, "opsd", None)
    if opsd is None or not bool(int(opsd.get("opa", 0))):
        return False
    return (
        int(opsd.get("opa_n_ascent", 2)) == 1
        and str(opsd.get("opa_dir_mode", "grad")) == "grad"
        and str(getattr(config.train, "adv_mode", "all")) == "neutral"
        and int(config.sample.num_image_per_prompt) == 1
        and bool(int(opsd.get("opa_dual_neg", 1)))
        and not bool(int(opsd.get("opa_cert", 0)))
        and str(opsd.get("opa_target_mode", "replace")) == "replace"
    )


def single_branch_opsd_loss(y_pos, y_plus, adv_clip_max: float):
    """Exact single-branch DiffusionOPSD* target-fitting loss (paper Eq. 14).

    Returns ``(opa_policy, pos_loss)`` where ``pos_loss`` has shape ``(B,)``
    and ``opa_policy = pos_loss.mean() * adv_clip_max``.
    """
    import torch

    rd = tuple(range(1, y_pos.ndim))
    with torch.no_grad():
        wf_p = torch.abs(y_pos.double() - y_plus.double()).mean(dim=rd, keepdim=True).clip(min=1e-5)
    pos_loss = ((y_pos - y_plus) ** 2 / wf_p).mean(dim=rd)
    opa_policy = pos_loss.mean() * float(adv_clip_max)
    return opa_policy, pos_loss
