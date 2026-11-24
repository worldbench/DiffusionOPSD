"""Differentiable HPSv3 reward scorer (MizzenAI/HPSv3 = Qwen2-VL-7B + ranknet head).

HPSv3 is the VLM successor of HPSv2.1: it rewards prompt alignment and quality, with scalar = mu
(the first of the [mu, sigma] ranknet logits). The `hpsv3` package ships its OWN differentiable image
processor (`_preprocess_differentiable`: smart_resize + F.interpolate + patchify, all torch ops), so the
reward is differentiable w.r.t. the input image and can drive OPA's reward-gradient ascent.

Design:
- Load `HPSv3RewardInferencer(differentiable=True)` (Qwen2-VL-7B + ranknet, output_dim=2, use_special_tokens).
- Image resolution is FIXED by the model (max_pixels=min_pixels=256*28*28 -> 448x448 -> grid [1,32,32], 256
  image tokens) regardless of content. Build the batch from the actual RGB8/PIL images using official
  `prepare_batch`, retaining its exact forward pixel values, and attach the public differentiable
  `preprocess_tensor(img01, do_rescale=False)` gradient via a zero-valued straight-through term.
- Keep `rm_head` in `eval()` mode so the ranknet head's Dropout(0.05) stays deterministic while the
  frozen 7B backbone uses `train()` to enable gradient checkpointing.
- reward = model(**batch)["logits"][:, 0]  (mu).
"""

import os
from typing import Sequence

import torch
from PIL import Image

DEFAULT_CHECKPOINT = os.environ.get("HPSV3_CHECKPOINT") or None
DEFAULT_CONFIG = os.environ.get("HPSV3_CONFIG") or None
DEFAULT_REVISION = os.environ.get(
    "HPSV3_REVISION", "4f81e3e09edd82fe3c5f636444c721b592a735ca"
)
_FIXED_HW = 448  # 256*28*28 pixels, square -> smart_resize gives 448x448


class HPSv3Scorer(torch.nn.Module):
    def __init__(self, checkpoint_path: str | None = DEFAULT_CHECKPOINT, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, config_path: str | None = DEFAULT_CONFIG):
        super().__init__()
        from hpsv3 import HPSv3RewardInferencer
        self.device = device
        self.dtype = dtype
        if checkpoint_path is None:
            from huggingface_hub import hf_hub_download

            checkpoint_path = hf_hub_download(
                "MizzenAI/HPSv3",
                "HPSv3.safetensors",
                revision=DEFAULT_REVISION,
            )
        self.inf = HPSv3RewardInferencer(config_path=config_path, checkpoint_path=checkpoint_path,
                                         device=device, differentiable=True)
        self.inf.model.requires_grad_(False)
        # --- MEMORY: gradient-checkpoint the 7B backbone. The OPA reward-ascent needs grad w.r.t. the
        # input IMAGE through the frozen 7B, so without checkpointing the full 7B forward activations are
        # retained for the backward -> CUDA OOM next to SD3 (opa_mb=1 alone is insufficient for 7B).
        # The backbone needs train() to activate HF's checkpointing gate. The native ranknet reward head
        # has Dropout(0.05), so keep that head in eval mode to retain the official deterministic reward. ---
        try:
            self.inf.model.config.use_cache = False
            self.inf.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.inf.model.train()  # activate ckpt gate; params frozen + backbone dropout=0
        except Exception:
            self.inf.model.eval()
        self.inf.model.rm_head.eval()
        self.ip = self.inf.processor.image_processor

    def _diff_pixel_values(self, images01: torch.Tensor):
        """Per-image differentiable preprocess -> (pixel_values, image_grid_thw). images01: [B,3,H,W] in [0,1].
        The tensor processor conflates batch with the temporal axis, so call it PER image and concat."""
        # The model FIXES the input grid at 256*28*28 px -> 448x448 (14-px patch, 2x2 merge -> 16x16 = 256
        # image tokens, matching the tokenization in prepare_batch). Feeding the raw rollout resolution
        # (e.g. 512) makes the differentiable smart_resize compute a mismatched grid (504) that the
        # patchify view can't reshape -> RuntimeError. Resize to the fixed 448 here (differentiable bicubic).
        if images01.shape[-1] != _FIXED_HW or images01.shape[-2] != _FIXED_HW:
            images01 = torch.nn.functional.interpolate(
                images01, size=(_FIXED_HW, _FIXED_HW), mode="bicubic", align_corners=False, antialias=True
            ).clamp(0, 1)
        fps, grids = [], []
        for i in range(images01.shape[0]):
            processed = self.ip.preprocess_tensor(images01[i:i + 1], do_rescale=False)
            fps.append(processed["pixel_values"])
            grids.append(processed["image_grid_thw"])
        pixel_values = torch.cat(fps, dim=0).to(self.dtype)
        image_grid_thw = torch.stack(grids, dim=0).to(images01.device)
        return pixel_values, image_grid_thw

    def _scores(self, images01: torch.Tensor, prompts: Sequence[str]) -> torch.Tensor:
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = list(prompts)
        if images01.dim() == 3:
            images01 = images01.unsqueeze(0)
        images01 = images01.to(self.device)
        B = images01.shape[0]
        if images01.ndim != 4 or images01.shape[1] != 3 or B == 0 or len(prompts) != B:
            raise ValueError("HPSv3 expects one prompt per RGB image")
        if not torch.isfinite(images01).all():
            raise ValueError("Nonfinite HPSv3 evaluation pixels")
        pixels = (images01.detach().float().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
        pil_images = [Image.fromarray(item.permute(1, 2, 0).numpy()) for item in pixels]
        batch = self.inf.prepare_batch(pil_images, prompts)
        pv, grid = self._diff_pixel_values(images01)
        official_pixels = batch["pixel_values"].to(device=self.device, dtype=self.dtype)
        official_grid = batch["image_grid_thw"].to(self.device)
        if official_pixels.shape != pv.shape or not torch.equal(official_grid, grid.to(self.device)):
            raise ValueError("Official and differentiable HPSv3 image grids differ")
        # Exact official forward values; the tensor processor supplies the backward surrogate.
        batch["pixel_values"] = official_pixels + (pv - pv.detach())
        rewards = self.inf.model(return_dict=True, **batch)["logits"]  # [B, 2] = (mu, sigma)
        return rewards[:, 0].float()

    # Chunk the 7B reward FORWARD (no-grad scoring path used by the NFT baseline + eval). Scoring a full
    # K-repeat rollout batch (e.g. 24 imgs) through the 7B VLM at once OOMs next to SD3; process CHUNK at a
    # time. (The OPA ascent uses opa_mb=1 + grad-checkpointing for the differentiable path separately.)
    HPSV3_FWD_CHUNK = int(os.environ.get("HPSV3_FWD_CHUNK", "4"))

    @torch.no_grad()
    def official_scores(self, images: torch.Tensor, prompts: Sequence[str]) -> torch.Tensor:
        """Official scalar API on the same RGB8 pixels written by the paper evaluator."""
        if images.ndim == 3:
            images = images.unsqueeze(0)
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[0] == 0 or len(prompts) != images.shape[0]:
            raise ValueError("HPSv3 expects one prompt per RGB image")
        if not torch.isfinite(images).all():
            raise ValueError("Nonfinite HPSv3 evaluation pixels")
        pixels = (images.detach().float().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
        pil_images = [Image.fromarray(item.permute(1, 2, 0).numpy()) for item in pixels]
        outputs = []
        for start in range(0, len(prompts), self.HPSV3_FWD_CHUNK):
            logits = self.inf.reward(
                prompts=prompts[start:start + self.HPSV3_FWD_CHUNK],
                image_paths=pil_images[start:start + self.HPSV3_FWD_CHUNK],
            )
            outputs.append(logits[:, 0].float())
        return torch.cat(outputs)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, prompts: Sequence[str]) -> torch.Tensor:
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = list(prompts)
        if images.dim() == 3:
            images = images.unsqueeze(0)
        outs = []
        for i in range(0, images.shape[0], self.HPSV3_FWD_CHUNK):
            outs.append(self._scores(images[i:i + self.HPSV3_FWD_CHUNK], prompts[i:i + self.HPSV3_FWD_CHUNK]).float())
        return torch.cat(outs, dim=0)


# --- process-level singleton -------------------------------------------------------------
# The 7B Qwen2-VL reward weighs ~14 GB. Training instantiates it THREE times per rank
# (reward_fn + eval_reward_fn in multi_score, plus the OPA-ascent ri_scorer) -> ~42 GB ->
# OOM next to SD3. All three want the SAME frozen model, so hand out one shared instance per
# (device, checkpoint). Safe: params frozen, scoring functional (no per-call state).
_HPSV3_CACHE: dict = {}


def get_hpsv3_scorer(device: str = "cuda", **kwargs) -> "HPSv3Scorer":
    key = (
        str(device),
        kwargs.get("checkpoint_path", DEFAULT_CHECKPOINT),
        kwargs.get("config_path", DEFAULT_CONFIG),
    )
    s = _HPSV3_CACHE.get(key)
    if s is None:
        s = HPSv3Scorer(device=device, **kwargs)
        _HPSV3_CACHE[key] = s
    return s
