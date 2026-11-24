"""Sample-matched DRaFT-K configurations for SD3.5-Medium.

The canonical paper comparison uses DRaFT-1 on Open3 (PickScore/26 + CLIPScore
+ HPSv2.1): the current policy generates a full 10-step deterministic
DPM-Solver++ 2M trajectory, the prefix is detached, and the final ``K``
denoising steps, VAE decode, and weighted differentiable reward are
backpropagated end to end. ``draft.truncation_steps`` defaults to ``1`` (DRaFT-1,
Clark et al., ICLR 2024) and remains configurable up to ``sample.num_steps``
for full DRaFT.

Presets:
  - ``sd35_open3`` (aliases: ``sd35m_open3``, ``sd3_draft_multi_open3``, ``sd35_draft``):
    paper Open3 300-update baseline.
  - ``sd35_mixed`` (alias: ``sd35m_mixed``): arbitrary weighted public-reward sum
    from ``PUBLIC_MIXED_REWARDS`` (parsed by ``config/mixed.py``).
  - ``sd35_<reward>`` (alias: ``sd35m_<reward>``): any single public reward
    (100 updates by default).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import ml_collections


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_REWARDS = (
    "hpsv2",
    "clipscore",
    "pickscore",
    "aesthetic",
    "imagereward",
    "hpsv3",
    "deqa",
)
HEAVY_GRAD_REWARDS = {"hpsv3", "deqa", "imagereward"}


def _load_local(name: str):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(f"_diffusionopsd_draft_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load configuration module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


API = _load_local("api.py")
MIXED = _load_local("mixed.py")


def _pick_micro_batch(trajectories_per_update: int, n_gpus: int, max_mb: int) -> int:
    for mb in range(max_mb, 0, -1):
        if trajectories_per_update % (n_gpus * mb) == 0:
            return mb
    raise ValueError(
        f"DRaFT sample budget ({trajectories_per_update}) must divide policy world size ({n_gpus}) * micro_batch_size"
    )


def _build(reward_fn: dict[str, float], *, slug: str, num_updates: int, n_gpus: int):
    if n_gpus < 1:
        raise ValueError("PUBLIC_POLICY_WORLD_SIZE must be positive")
    if not reward_fn:
        raise ValueError("DRaFT requires at least one reward")
    unknown = sorted(set(reward_fn) - set(PUBLIC_REWARDS))
    if unknown:
        raise ValueError(f"Unsupported DRaFT public reward(s): {', '.join(unknown)}")

    first_reward = next(iter(reward_fn))
    config = API.sd3_reward_config(first_reward, dataset="pickscore", n_gpus=n_gpus)
    config.dataset = str(ROOT / "data" / "pickapic")
    # PickScore is divided by 26 in the differentiable scorer, so unit weights
    # on {pickscore, clipscore, hpsv2} reproduce the paper's exact Open3 objective.
    config.reward_fn = ml_collections.ConfigDict({k: float(v) for k, v in reward_fn.items()})
    config.sample.num_steps = 10
    config.sample.eval_num_steps = 40
    config.sample.guidance_scale = 1.0
    config.sample.deterministic = True
    config.sample.solver = "dpm2"
    config.sample.num_image_per_prompt = 24
    config.mixed_precision = "fp16"

    trajectories_per_update = 48 * 24
    max_mb = 1 if (set(reward_fn) & HEAVY_GRAD_REWARDS) else 6
    micro_batch_size = _pick_micro_batch(trajectories_per_update, n_gpus, max_mb)
    accum = trajectories_per_update // (n_gpus * micro_batch_size)

    config.draft = ml_collections.ConfigDict({
        "implementation_revision": "sd35m_draftk_public_v1",
        "truncation_steps": 1,
        "distinct_prompt_groups": 48,
        "trajectories_per_prompt": 24,
        "trajectories_per_update": trajectories_per_update,
        "micro_batch_size": micro_batch_size,
        "expected_policy_world_size": n_gpus,
        "gradient_accumulation_steps": accum,
        # DRaFT large-scale defaults (Clark et al., ICLR 2024), with the same
        # LoRA rank/alpha and gradient clipping used by the comparison rows.
        "learning_rate": 2e-4,
        # Clark et al.'s long preference-reward runs use
        # min(10 * optimizer_step^-0.5, 1). It equals 1.0 through update 100.
        "learning_rate_schedule": "min_10_inverse_sqrt",
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "seed": 20260904,
        "train_prompt_seed": 2026090400,
        "train_shuffle_seed": 2026090500,
        "train_noise_seed": 202609060000,
        "checkpoint_every": 10,
        "fail_on_nonfinite_or_zero_grad": True,
    })

    config.num_epochs = int(num_updates)
    config.sample.train_batch_size = micro_batch_size
    config.sample.num_batches_per_epoch = accum
    config.train.batch_size = micro_batch_size
    config.train.gradient_accumulation_steps = accum
    config.train.learning_rate = config.draft.learning_rate
    config.train.adam_weight_decay = config.draft.weight_decay
    config.train.max_grad_norm = config.draft.max_grad_norm
    config.train.beta = 0.0
    config.train.ema = True
    config.save_freq = config.draft.checkpoint_every
    config.eval_freq = 0
    config.run_name = f"draft_sd35_{slug}"
    config.save_dir = str(ROOT / "outputs" / "draft" / f"sd35_{slug}")
    config.logdir = str(ROOT / "outputs" / "wandb")
    return config


def sd35m_open3(n_gpus: int | None = None):
    if n_gpus is None:
        n_gpus = int(
            os.environ.get(
                "PUBLIC_POLICY_WORLD_SIZE",
                os.environ.get("PUBLIC_N_GPUS", "8"),
            )
        )
    return _build(
        {"pickscore": 1.0, "clipscore": 1.0, "hpsv2": 1.0},
        slug="open3",
        num_updates=300,
        n_gpus=n_gpus,
    )


def sd35m_mixed(n_gpus: int | None = None):
    if n_gpus is None:
        n_gpus = int(
            os.environ.get(
                "PUBLIC_POLICY_WORLD_SIZE",
                os.environ.get("PUBLIC_N_GPUS", "8"),
            )
        )
    rewards = MIXED.parse_reward_spec()
    return _build(
        rewards,
        slug="mixed_" + "_".join(rewards),
        num_updates=300,
        n_gpus=n_gpus,
    )


def get_config(name: str):
    n_gpus = int(
        os.environ.get(
            "PUBLIC_POLICY_WORLD_SIZE",
            os.environ.get("PUBLIC_N_GPUS", "8"),
        )
    )
    open3_aliases = {
        "sd35_open3",
        "sd35m_open3",
        "sd35_multi_open3",
        "sd35m_multi_open3",
        "sd3_draft_multi_open3",
        "sd35_draft",
    }
    if name in open3_aliases:
        return sd35m_open3(n_gpus=n_gpus)
    if name in {"sd35_mixed", "sd35m_mixed", "sd3_mixed"}:
        return sd35m_mixed(n_gpus=n_gpus)

    for prefix in ("sd35m_", "sd35_", "sd3_"):
        if name.startswith(prefix):
            reward = name[len(prefix):]
            if reward in PUBLIC_REWARDS:
                return _build(
                    {reward: 1.0},
                    slug=reward,
                    num_updates=100,
                    n_gpus=n_gpus,
                )
    raise ValueError(
        f"Unknown DRaFT config: {name!r} (expected sd35_open3, sd35_mixed, or sd35_<reward>)"
    )
