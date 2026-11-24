*Note: This is an external implementation of the algorithm in the following paper:*


<div align="center">

# ✨ DiffusionOPSD: On-Policy Self-Distillation in Diffusion Models ✨

**Reward-guided diffusion post-training through explicit, continually refreshed self-teachers**

<p align="center">
  Wei Zhou<sup>1,2</sup>, Xiongwei Zhu<sup>1</sup>, Lingdong Kong<sup>2</sup>, Bo Chen<sup>1</sup>, Lei Zhang<sup>3</sup>, Yongyuan Liang<sup>4</sup>, Xiaoxia Hou<sup>1</sup>, Tian Ye<sup>5</sup>,<br>
  Xian Sun<sup>6</sup>, Yingshuo Wang<sup>7</sup>, Linfeng Li<sup>2</sup>, Shengqiong Wu<sup>8</sup>, Leigang Qu<sup>2</sup>, Feng Li<sup>9</sup>,<br> Wei Liu<sup>1,†</sup>, Julian McAuley<sup>3</sup>, Tat-Seng Chua<sup>2</sup>
</p>
<p align="center">
  <a href="https://seed.bytedance.com/"><img src="https://www.google.com/s2/favicons?domain=seed.bytedance.com&sz=64" width="16" height="16" alt="ByteDance Seed icon"> <sup>1</sup> ByteDance Seed</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://www.nus.edu.sg/"><img src="https://www.google.com/s2/favicons?domain=nus.edu.sg&sz=64" width="16" height="16" alt="NUS icon"> <sup>2</sup> NUS</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://ucsd.edu/"><img src="https://www.google.com/s2/favicons?domain=ucsd.edu&sz=64" width="16" height="16" alt="UC San Diego icon"> <sup>3</sup> UC San Diego</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://umd.edu/"><img src="https://www.google.com/s2/favicons?domain=umd.edu&sz=64" width="16" height="16" alt="UMD icon"> <sup>4</sup> UMD</a><br>
  <a href="https://www.hkust-gz.edu.cn/"><img src="https://www.google.com/s2/favicons?domain=hkust-gz.edu.cn&sz=64" width="16" height="16" alt="HKUST Guangzhou icon"> <sup>5</sup> HKUST (Guangzhou)</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://www.duke.edu/"><img src="https://www.google.com/s2/favicons?domain=duke.edu&sz=64" width="16" height="16" alt="Duke icon"> <sup>6</sup> Duke</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://www.berkeley.edu/"><img src="https://www.google.com/s2/favicons?domain=berkeley.edu&sz=64" width="16" height="16" alt="UC Berkeley icon"> <sup>7</sup> UC Berkeley</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://www.ox.ac.uk/"><img src="https://www.google.com/s2/favicons?domain=ox.ac.uk&sz=64" width="16" height="16" alt="Oxford icon"> <sup>8</sup> Oxford</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://hkust.edu.hk/"><img src="https://www.google.com/s2/favicons?domain=hkust.edu.hk&sz=64" width="16" height="16" alt="HKUST icon"> <sup>9</sup> HKUST</a>
</p>
<p align="center"><sub><sup>†</sup> Corresponding Author</sub></p>
<p align="center">
  <a href="https://arxiv.org/abs/2608.24646">
    <img src="https://img.shields.io/badge/arXiv-2608.24646-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Paper">
  </a>
  <a href="https://diffusionopsd.github.io/">
    <img src="https://img.shields.io/badge/Project-Page-3B82F6?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project Page">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-16A34A?style=for-the-badge&logo=apache&logoColor=white" alt="Apache 2.0 License">
  </a>
  <a href="https://diffusionopsd.github.io/blog/v2/">
    <img src="https://img.shields.io/badge/V2-Blog-B0448C?style=for-the-badge&logo=rss&logoColor=white" alt="V2 Blog">
  </a>
</p>

<br>

<a href="https://diffusionopsd.github.io/blog/v2/"><img src="assets/opsd_v2.png" width="100%" alt="DiffusionOPSD v2 training overview"></a>

</div>

🔥 DiffusionOPSD converts image-level reward guidance into explicit self-teachers for clean-output predictions at sampled on-policy queries. Our accelerated single-branch variant **DiffusionOPSD\*** (v2) keeps that principle while making training leaner: **one reward-ascent step for self-teacher synthesis ($M_{\mathrm{tgt}}=1$), broader prompt coverage ($K=1$), and query-prefix rollouts that stop at $\sigma_q$.** In controlled experiments, this preserves held-out CLIPScore within **0.4%** while reducing training GPU time by **30.5%**. A separate measurement of one complete update with the old and new recipes reduces update time by **39.7%**.

<div align="center">

<img src="assets/qualitative_gallery.png" width="100%" alt="DiffusionOPSD qualitative gallery">

</div>

---

## 📌 Abstract

Reinforcement learning aligns diffusion and flow models with human preferences and task objectives, yet endpoint rewards do not specify how an intermediate denoising prediction should change. **DiffusionOPSD** closes this gap with an on-policy self-distillation framework that converts image-level reward guidance into explicit self-teachers for clean-output predictions at sampled on-policy queries. At each outer iteration, a frozen exponential moving average (EMA) self-teacher rolls out trajectories to supply low-noise query states and clean-output anchors; normalized local reward gradients then synthesize bounded positive and negative self-teachers around each anchor. The student policy distills these detached self-teachers under a finite update budget before an online EMA update refreshes the self-teacher, admitting an exact single-branch variant **DiffusionOPSD\***.

Separating self-teacher synthesis from student backpropagation removes the decoder and reward model from student backward passes and makes **synthesis gain** and **realized gain** separately measurable. Across SD3.5-M and step-distilled Z-Image-Turbo, DiffusionOPSD and DiffusionOPSD\* achieve the best held-out score across all **20** target-reward settings, winning **19 of 20** individually with gains up to **44.0%** over the strongest baseline and up to **2.57×** the base-anchored gain of ReFL. Joint multi-reward training transfers zero-shot with up to **90%** blinded human win rates, while DiffusionOPSD and DiffusionOPSD\* use up to **63%** and **74%** fewer GPU-hours per 100 updates than DiffusionNFT and reach baseline terminal quality up to **13.1×** faster.

---

## 🌟 Highlights

- **On-policy EMA self-teacher queries.** Supervision is anchored on low-noise states visited by a frozen EMA self-teacher rather than offline or forward-noised substitutes.
- **Bounded self-teacher synthesis.** Normalized local reward ascent and descent synthesize positive and negative clean-output self-teachers inside a controlled relative radius ($\|y_\pm - y_0\|_2 \le \rho \|y_0\|_2$).
- **Detached student distillation & exact single-branch variant.** Stop-gradient removes the decoder and reward model from student backward passes, keeps synthesis and realized gains separately measurable, and yields the exact single-branch variant **DiffusionOPSD\*** when $M_{\mathrm{tgt}}=1$.
- **Continually refreshed supervision.** An online EMA update refreshes the self-teacher after each outer iteration, preventing late-stage reward regression across single- and multi-reward runs.
- **Two distinct backbones.** The release supports SD3.5-M at 512² and the native step-distilled Z-Image-Turbo regime at 1024² without access to its original distillation teacher.
- **Single- and mixed-reward generalization.** Public presets cover all seven open-weight evaluators and arbitrary positive weighted sums; the paper's joint PickScore/26 + CLIPScore + HPSv2.1 student transfers zero-shot to unseen evaluators, compositional GenEval (+117.9%), and blinded human preference (up to 90% win rate).

<img src="assets/training_curves.png" width="100%" alt="Paradigm comparison, compute efficiency, and benchmark ranking across 20 settings">

---

## 🧠 Method

At on-policy query $s=(\mathbf{c},z_q,\sigma_q)$, the frozen EMA self-teacher defines a stationary clean-output anchor

$$
y_0 = z_q - \sigma_q v_{\mathrm{old}}(s).
$$

DiffusionOPSD applies $M_{\mathrm{tgt}}$ stabilized normalized reward-gradient steps of size $h_{\mathrm{step}}=\rho\|y_0\|_2/M_{\mathrm{tgt}}$ inside the clean-output trust ball $\|y_\pm^{(m)}-y_0\|_2\le\rho\|y_0\|_2$,

$$
y_+^{(m+1)} = y_+^{(m)} + h_{\mathrm{step}}\frac{\nabla_y \widetilde R(y_+^{(m)},\mathbf{c})}{\|\nabla_y \widetilde R(y_+^{(m)},\mathbf{c})\|_2+\epsilon_g},
\qquad
y_-^{(m+1)} = y_-^{(m)} - h_{\mathrm{step}}\frac{\nabla_y \widetilde R(y_-^{(m)},\mathbf{c})}{\|\nabla_y \widetilde R(y_-^{(m)},\mathbf{c})\|_2+\epsilon_g},
$$

applies stop-gradient to form detached self-teachers $\bar y_+=\operatorname{sg}(y_+^{(M_{\mathrm{tgt}})})$ and $\bar y_-=\operatorname{sg}(y_-^{(M_{\mathrm{tgt}})})$, and distills them through positive and negative student branches $y_\theta^+=\beta y_\theta+(1-\beta)y_0$ and $y_\theta^-=(1+\beta)y_0-\beta y_\theta$:

$$
\mathcal L_{\mathrm{OPSD}}
= \omega\frac{\operatorname{mean}[(y_\theta^+-\bar y_+)^2]}{\gamma_+}
+ (1-\omega)\frac{\operatorname{mean}[(y_\theta^- -\bar y_-)^2]}{\gamma_-}.
$$

When $M_{\mathrm{tgt}}=1$, positive and negative displacements become exact opposites ($d_+=-d_-=d$) and $\omega$ cancels, simplifying the objective to the exact single-branch loss $\mathcal L_{\mathrm{OPSD}^\ast}=\operatorname{mean}[(\beta(y_\theta-y_0)-d)^2]/\gamma$. Pairing this exact reduction with $K=1$ trajectory per prompt and query-prefix truncation at $\sigma_q$ defines **DiffusionOPSD\***. The implementation uses detached mean-absolute residual normalizers $\gamma_\pm=\max\{\operatorname{sg}(\operatorname{mean}|y_\theta^\pm-\bar y_\pm|),\epsilon_\gamma\}$ and optimizes $c_{\mathrm{adv}}\mathcal L_{\mathrm{OPSD}}$ with $c_{\mathrm{adv}}=5$.

<p align="center">
  <a href="https://diffusionopsd.github.io/"><img src="assets/method_overview.gif" width="100%" alt="Animated DiffusionOPSD framework overview"></a>
</p>

Minimal pseudocode:

```python
trajectory = rollout(self_teacher, prompt)
query = select_low_noise_state(trajectory)
anchor = self_teacher.clean_output(query).detach()
weight = group_normalized_endpoint_weight(trajectory.reward)

pos_teacher = bounded_reward_ascent(anchor, reward).detach()
neg_teacher = bounded_reward_descent(anchor, reward).detach()

prediction = student_policy.clean_output(query.detach())
loss = detached_distillation_loss(prediction, anchor, pos_teacher, neg_teacher, weight)
loss.backward()
optimizer.step()
update_self_teacher_ema()
```

---

## 📊 Main Results

Dedicated 100-update specialists are evaluated on their matched held-out DrawBench objective across ten evaluators. Higher is better; **bold** and <u>underline</u> mark the best and second-best results per column.

### SD3.5-M

| Method | Pick | CLIP | HPSv2.1 | Aes | ImgR | HPSv3 | DeQA | AltCLIP | Point | Pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FlowGRPO | 21.65 | 0.263 | 0.248 | 5.26 | 0.42 | −0.82 | 3.79 | 0.342 | 0.095 | 0.198 |
| ReFL | <u>23.92</u> | 0.308 | <u>0.358</u> | **12.09** | 1.28 | 6.18 | <u>4.85</u> | 0.408 | 0.193 | 0.290 |
| DiffusionNFT | 23.43 | 0.298 | 0.336 | 9.11 | 1.46 | 13.51 | 4.76 | 0.412 | 0.199 | 0.323 |
| **DiffusionOPSD** | **24.94** | **0.340** | **0.390** | <u>12.08</u> | **1.76** | **15.14** | **4.94** | <u>0.450</u> | <u>0.214</u> | **0.465** |
| **DiffusionOPSD\*** | **24.94** | <u>0.327</u> | **0.390** | **12.09** | <u>1.73</u> | <u>14.79</u> | 4.81 | **0.458** | **0.216** | <u>0.463</u> |

### Z-Image-Turbo

| Method | Pick | CLIP | HPSv2.1 | Aes | ImgR | HPSv3 | DeQA | AltCLIP | Point | Pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FlowGRPO | 22.96 | 0.275 | 0.305 | 5.46 | 1.01 | 11.58 | 4.51 | 0.394 | 0.217 | 0.420 |
| ReFL | 24.54 | 0.313 | 0.380 | 9.79 | 1.37 | 11.32 | 4.60 | 0.441 | 0.227 | 0.481 |
| DiffusionNFT | 22.28 | 0.280 | 0.277 | 6.07 | 0.58 | 11.01 | 3.37 | 0.363 | 0.166 | 0.357 |
| **DiffusionOPSD** | <u>25.15</u> | **0.320** | **0.390** | <u>10.74</u> | **1.79** | **15.59** | **4.78** | <u>0.451</u> | <u>0.243</u> | **0.551** |
| **DiffusionOPSD\*** | **25.28** | <u>0.314</u> | <u>0.386</u> | **10.80** | <u>1.76</u> | <u>15.51</u> | <u>4.77</u> | **0.459** | **0.249** | <u>0.549</u> |

### Training efficiency

Matched-budget online training profiles (SD3.5-M CLIPScore at 512² and Z-Image-Turbo HPSv2.1 at 1024²); one-time initialization and offline evaluation are excluded.

| Backbone | Method | Time (s/step) | Diff. bwd | Images / s | GPU-h / 100 | Relative to NFT | Final score |
|---|---|---:|---:|---:|---:|---:|---:|
| SD3.5-M | DiffusionNFT | 212.4 ± 0.4 | 144 | 5.42 | 47.2 | 1.00× | 0.298 |
| SD3.5-M | ReFL | 214.8 | 144 | 5.36 | 47.7 | 1.01× | 0.308 |
| SD3.5-M | FlowGRPO | 191.1 | 160 | 6.03 | 42.5 | 0.90× | 0.263 |
| SD3.5-M | **DiffusionOPSD** | 126.9 ± 0.2 | **16** | 9.08 | 28.2 | 0.60× | **0.340** |
| SD3.5-M | **DiffusionOPSD\*** | **80.4 ± 0.2** | 24 | **14.33** | **17.9** | **0.38×** | 0.327 |
| Z-Image-Turbo | DiffusionNFT | 1826.2 ± 0.7 | 96 | 0.32 | 405.8 | 1.00× | 0.277 |
| Z-Image-Turbo | ReFL | **459.5** | 72 | **1.25** | **102.1** | 0.25× | 0.380 |
| Z-Image-Turbo | FlowGRPO | 1475.2 ± 2.1 | 108 | 0.39 | 327.8 | 0.81× | 0.305 |
| Z-Image-Turbo | **DiffusionOPSD** | 674.0 ± 0.6 | 12 | 0.85 | 149.8 | 0.37× | **0.390** |
| Z-Image-Turbo | **DiffusionOPSD\*** | 480.2 ± 1.0 | **8** | 1.20 | 106.7 | **0.26×** | 0.386 |

<p align="center">
  <img src="assets/robustness.png" width="100%" alt="Normalized training dynamics, terminal retention, and multi-reward composite">
</p>

<table>
  <tr>
    <td width="50%" valign="top"><img src="assets/native_training_rewards.png" width="100%" alt="Native training reward progression across two backbones"></td>
    <td width="50%" valign="top"><img src="assets/heldout_quality_compute.png" width="100%" alt="Held-out alignment quality versus cumulative GPU-hours"></td>
  </tr>
  <tr>
    <td align="center"><b>Native training reward progression across ten objectives and two backbones.</b></td>
    <td align="center"><b>Held-out alignment quality versus cumulative training compute.</b></td>
  </tr>
</table>

---

## 🔬 Mechanism Analysis & Ablation Studies

Separating self-teacher synthesis from student distillation enables controlled audits across multi-reward transfer, mechanism attribution, efficiency, hyperparameter stability, and human preference:

- **Multi-reward & step-distilled generalization.** Joint training retains up to **112.9%** of specialist gains, boosts unguided GenEval accuracy by **117.9%**, and achieves **+97%** mean normalized gain on Z-Image-Turbo across all ten objectives. Two-sided on-policy self-teachers outperform forward-noised (+3.9%), positive-only (+6.6%), and residual controls.
- **Mechanism attribution & rollout concordance.** Across four matched-budget stages, gradient normalization, stationary EMA anchoring, and adaptive residual scaling outperform coupled ReFL by up to **36.5%** (**22.5 SE**) while cutting gradient dispersion (CV) by up to **50.5%** and peak policy VRAM by **15.4%**. All synthesized and realized shifts stay within $\rho=0.10$, with **93.9%** positive full-trajectory rollout gains and **51.7%** lower off-query drift than DiffusionNFT.
- **Robustness, CFG-free training & blinded human preference.** Held-out CLIPScore stays within one standard error across broad interior ranges of $\sigma_q$, $\rho$, and $\beta$, CFG-free training avoids the up to **15.7%** unguided degradation of guided training, and blinded human evaluators prefer DiffusionOPSD across all baselines (up to **90%** win rate over DiffusionNFT; **78%** prompt fidelity, **77%** quality, **81%** realism vs. DRaFT/ReFL).

<p align="center">
  <img src="assets/multireward_ablations.png" width="100%" alt="Multi-reward alignment, step-distilled adaptation, GenEval, and self-teacher ablations">
</p>

<p align="center">
  <img src="assets/ablation_efficiency.png" width="100%" alt="Self-teacher efficiency, four-stage mechanism attribution, shift bounds, and suffix-rollout concordance">
</p>

<p align="center">
  <img src="assets/ablation_controls.png" width="100%" alt="Hyperparameter sensitivity, CFG-free controls, blinded human preference, and DrawBench categories">
</p>

---

## ⚙️ Installation

A recent Linux environment with CUDA GPUs is required for training. Python 3.10–3.11 is recommended.

```bash
git clone https://github.com/worldbench/DiffusionOPSD.git
cd DiffusionOPSD

conda create -n diffusionopsd python=3.11 -y
conda activate diffusionopsd

# Install the CUDA-matched PyTorch build first, then the standard reward stack.
pip install -e ".[rewards]"
# ImageReward's package metadata pins an obsolete timm; its inference code is
# compatible with the validated stack, so install the package without deps.
pip install --no-deps 'image-reward==1.5'

# Download the HPSv2.1 and Aesthetic checkpoint files used by the public presets.
export REWARD_CKPT_PATH="$PWD/reward_ckpts"
bash scripts/download_reward_weights.sh

# Materialize the exact 25,415-prompt Pick-a-Pic paper manifest.
# The training launchers also do this automatically.
python scripts/prepare_pickapic_prompts.py
```

Z-Image requires a Diffusers build containing `ZImagePipeline`. If it is absent from the installed release, install Diffusers from its official source checkout:

```bash
git clone https://github.com/huggingface/diffusers.git
pip install -e "./diffusers[torch]"
```

Optional environment variables:

```bash
export HF_HOME=/path/to/huggingface-cache
export WANDB_MODE=offline                    # default in train_public.sh
export REWARD_CKPT_PATH=/path/to/reward_ckpts
```

SD3.5-M is gated on Hugging Face; accept its model license and authenticate before the first download.

### Reward-model setup

DiffusionOPSD exposes all seven public evaluators used in the paper. Their model weights are resolved from the upstream projects and are not redistributed here.

#### Standard rewards

HPSv2.1, CLIPScore, PickScore, Aesthetic, and ImageReward share the standard environment:

```bash
pip install -e ".[rewards]"
# Keep the validated timm>=1.0 stack. ImageReward's runtime is compatible;
# only its old package metadata still pins timm==0.6.13.
pip install --no-deps 'image-reward==1.5'
export REWARD_CKPT_PATH="$PWD/reward_ckpts"
bash scripts/download_reward_weights.sh
```

CLIPScore, PickScore, and ImageReward download their remaining Hugging Face weights on first use. Because ImageReward declares its obsolete `timm==0.6.13` pin in package metadata, `pip check` reports that one intentional mismatch; `scripts/smoke_reward_gradient.py` validates the differentiable runtime path used by this release.

#### Heavy rewards: HPSv3 and DeQA

[HPSv3](https://github.com/MizzenAI/HPSv3) and [DeQA](https://github.com/zhiyuanyou/DeQA-Score) use 7B/8B evaluator stacks. Use a separate heavy-reward environment. Do not install HPSv3 with dependency resolution: its package metadata pins an older Transformers release, while the joint SD3.5/Z-Image path uses the validated Transformers 4.51 stack.

```bash
# In a fresh Python 3.10/3.11 environment, install a CUDA-matched PyTorch
# build first, then install the project without the standard reward extra.
pip install -e .
pip install --no-deps 'hpsv3==1.0.0'
pip install 'qwen-vl-utils>=0.0.8' omegaconf safetensors \
  einops 'timm>=1.0' fire 'trl==0.15.2' matplotlib tensorboard requests \
  packaging pyyaml sentencepiece icecream

python scripts/check_reward_setup.py --backbone sd35 --reward hpsv3
python scripts/check_reward_setup.py --backbone sd35 --reward deqa
python scripts/smoke_reward_gradient.py --reward hpsv3
python scripts/smoke_reward_gradient.py --reward deqa
```

The no-dependency HPSv3 install intentionally bypasses its training-oriented `transformers==4.45.2` and Deepspeed metadata. This release uses neither Deepspeed nor the HPSv3 training entry point; it validates reward inference and image gradients against Transformers 4.51.

Optional FlashAttention optimization, matched to the installed CUDA/PyTorch build:

```bash
pip install 'flash-attn==2.7.4.post1' --no-build-isolation
```

Weight resolution:

- HPSv3 downloads the pinned `MizzenAI/HPSv3` reward checkpoint and the Qwen2-VL-7B base model. Set `HPSV3_CHECKPOINT=/path/to/HPSv3.safetensors` for an offline checkpoint, `HPSV3_CONFIG=/path/to/HPSv3_7B.yaml` for an offline base-model path, or `HPSV3_REVISION` to test a different upstream revision.
- DeQA downloads a pinned revision of [`zhiyuanyou/DeQA-Score-Mix3`](https://huggingface.co/zhiyuanyou/DeQA-Score-Mix3). Set `DEQA_MODEL_PATH=/path/to/DeQA-Score-Mix3` for an offline copy, or `DEQA_MODEL_REVISION` to test another revision.

#### Heavy-reward launch topology

All seven SD3.5-M rewards use eight colocated policy ranks. The DeQA differentiable target micro-batch is one; other presets retain their paper settings:

```bash
bash scripts/train_public.sh sd35 hpsv3
bash scripts/train_public.sh sd35 deqa
```

For Z-Image-Turbo, HPSv3 and DeQA use six policy ranks plus one differentiable reward-server rank (`NPROC=7`). The server returns both scalar rewards and image gradients:

```bash
bash scripts/train_public.sh zimage hpsv3
bash scripts/train_public.sh zimage deqa
```

The Z-Image DiffusionNFT and FlowGRPO launchers use the same six-policy-plus-one-server layout for HPSv3 and DeQA, but only request scalar rewards:

```bash
bash scripts/train_baseline.sh nft zimage hpsv3
bash scripts/train_baseline.sh flowgrpo zimage deqa
```

Custom DiffusionOPSD launchers must set the same topology:

```bash
export ZIMAGE_HEAVY_DIFF_BRIDGE=1
export PUBLIC_POLICY_WORLD_SIZE=6
export PUBLIC_LAUNCH_WORLD_SIZE=7
python -m torch.distributed.run --standalone --nproc_per_node=7 \
  scripts/train_opsd_zimage.py --config config/public.py:zimage_hpsv3
```

Run `scripts/check_reward_setup.py` before a long job. It checks interfaces, required local assets, Transformers compatibility, and policy/server topology without loading multi-gigabyte weights. Run `scripts/smoke_reward_gradient.py` once per reward to load the actual checkpoint and require a finite, nonzero image-space gradient.

---

## Public Runnable Matrix

The public presets use downloadable base models and reward models.

| Backbone | Public model | Preset | Public rewards | Default regime |
|---|---|---|---|---|
| SD3.5-M | `stabilityai/stable-diffusion-3.5-medium` | `config/public.py:sd35_<reward>` | HPSv2.1, CLIPScore, PickScore, Aesthetic, ImageReward, HPSv3, DeQA | 512², 10-step CFG-free rollout; 8 policy ranks |
| SD3.5-M | same | `config/public.py:sd35_open3` | PickScore/26 + CLIPScore + HPSv2.1 | joint Open3 objective |
| SD3.5-M | same | `config/mixed.py:sd35_<opsd\|nft>` | any positive weighted sum of two or more public rewards | configurable mixed-reward objective |
| Z-Image-Turbo | `Tongyi-MAI/Z-Image-Turbo` | `config/public.py:zimage_<reward>` | same seven evaluators | 1024², native few-step rollout; HPSv3/DeQA use 6 policy + 1 reward-server rank |

Paper-matched baseline presets:

| Method | Backbone | Preset | Public rewards | Budget |
|---|---|---|---|---|
| DiffusionNFT | SD3.5-M | `config/nft.py:sd3_<reward>` | all seven | 100 optimizer updates |
| FlowGRPO | SD3.5-M | `config/flowgrpo.py:sd35_<reward>` | all seven (`train.beta=0.04` official KL default) | 50 rollout rounds = 100 optimizer updates |
| DiffusionNFT | Z-Image-Turbo | `config/zimage.py:zimg_nft_<reward>` | all seven | 100 optimizer updates |
| FlowGRPO | Z-Image-Turbo | `config/zimage.py:zimg_flowgrpo_<reward>` | all seven (`train.beta=0.04` official KL default) | 50 rollout rounds = 100 optimizer updates |
| ReFL | both | `config/refl.py:<backbone>_<reward>` | all seven (`sd35` also supports `open3`) | 100 optimizer updates (300 for `open3`) |
| DRaFT-1 | SD3.5-M | `config/draft.py:sd35_<open3\|mixed\|reward>` | Open3, custom `MIXED_REWARDS`, or any single reward | 300 optimizer updates (100 single-reward) |

### Short end-to-end check

This is a real model/reward/gradient run and downloads the selected weights on first use. For DiffusionOPSD, `SMOKE_TEST=1` exercises one rollout batch and one optimizer update on the default `DiffusionOPSD*` (`v2=true`) single-branch prefix-rollout path; append `--config.opsd.v2=false` to smoke-test canonical `DiffusionOPSD`. For baselines, DiffusionNFT and DRaFT-1 run one update, while FlowGRPO uses two batches to exercise both PPO optimizer windows.

```bash
SMOKE_TEST=1 NPROC=8 UPDATES=1 bash scripts/train_public.sh sd35 hpsv2
SMOKE_TEST=1 NPROC=8 UPDATES=1 bash scripts/train_public.sh zimage hpsv2

# Canonical DiffusionOPSD (dual-branch Eq. 11, K=24/12, M_tgt=2) smoke check:
SMOKE_TEST=1 NPROC=8 UPDATES=1 bash scripts/train_public.sh sd35 hpsv2 --config.opsd.v2=false

# Heavy reward path: NPROC=7 is selected automatically for Z-Image.
SMOKE_TEST=1 UPDATES=1 bash scripts/train_public.sh zimage hpsv3
SMOKE_TEST=1 UPDATES=1 bash scripts/train_public.sh zimage deqa

# Baselines. FlowGRPO performs two optimizer updates in one smoke rollout.
SMOKE_TEST=1 UPDATES=1 bash scripts/train_baseline.sh nft zimage hpsv2
SMOKE_TEST=1 UPDATES=2 bash scripts/train_baseline.sh flowgrpo sd35 clipscore
SMOKE_TEST=1 UPDATES=2 bash scripts/train_baseline.sh flowgrpo zimage hpsv2
SMOKE_TEST=1 UPDATES=1 bash scripts/train_draft.sh open3
```

Before loading a diffusion backbone, verify each evaluator's exact target-construction path with one image:

```bash
python scripts/smoke_reward_gradient.py --reward hpsv2
# Repeat for: clipscore, pickscore, aesthetic, imagereward, hpsv3, deqa
```

### Full reward-specific training

The training scripts enable **`DiffusionOPSD*`** (`opsd.v2=true`: K=1 neutral weighting, prefix rollout truncated at `σ*`, `M_tgt=1`, and the exact single-branch Eq. (14) objective) by default. Pass `--config.opsd.v2=false` to run canonical **`DiffusionOPSD`** (`K=24/12`, `M_tgt=2`, full rollout, dual-branch Eq. (11)):

```bash
# Default: DiffusionOPSD* (v2=true)
NPROC=8 UPDATES=100 OUTPUT_DIR=outputs/sd35_hpsv2 \
  bash scripts/train_public.sh sd35 hpsv2

NPROC=8 UPDATES=100 OUTPUT_DIR=outputs/zimage_hpsv2 \
  bash scripts/train_public.sh zimage hpsv2

# Canonical DiffusionOPSD (v2=false)
NPROC=8 UPDATES=100 OUTPUT_DIR=outputs/sd35_hpsv2_canonical \
  bash scripts/train_public.sh sd35 hpsv2 --config.opsd.v2=false
```

### Baseline training

```bash
# Reward-specific SD3.5-M DiffusionNFT and FlowGRPO runs (all seven public rewards).
# FlowGRPO defaults to the upstream KL weight (--config.train.beta=0.04); pass
# --config.train.beta=0.0 for the KL-free PPO ablation.
for reward in hpsv2 clipscore pickscore aesthetic imagereward hpsv3 deqa; do
  UPDATES=100 bash scripts/train_baseline.sh nft sd35 "$reward"
  UPDATES=100 bash scripts/train_baseline.sh flowgrpo sd35 "$reward"
done

# Reward-specific Z-Image DiffusionNFT and FlowGRPO runs.
for reward in hpsv2 clipscore pickscore aesthetic imagereward hpsv3 deqa; do
  UPDATES=100 bash scripts/train_baseline.sh nft zimage "$reward"
  UPDATES=100 bash scripts/train_baseline.sh flowgrpo zimage "$reward"
done
```

Public trainers save every 10 optimizer updates and at the final update by default. FlowGRPO uses the optimizer-step counter rather than rollout-round count, and smoke runs disable checkpoint writing automatically. Set `--config.save_freq=1` only when every intermediate curve point is required.

### Mixed-reward training

The mixed-reward launcher accepts any number of distinct public rewards and an optional positive weight for each one. Both DiffusionOPSD and DiffusionNFT use exactly the same weighted endpoint objective; DiffusionOPSD also uses the same weighted sum for its differentiable target-construction gradient.

The script defaults to the paper's three-reward objective. PickScore is normalized by `/26` inside its scorer, so unit weights implement `PickScore/26 + CLIPScore + HPSv2.1`:

```bash
NPROC=8 UPDATES=300 OUTPUT_DIR=outputs/mixed_opsd \
  bash scripts/train_mixed_reward.sh opsd

NPROC=8 UPDATES=300 OUTPUT_DIR=outputs/mixed_nft \
  bash scripts/train_mixed_reward.sh nft
```

To select any other combination, pass `MIXED_REWARDS` as `reward[=weight],...`:

```bash
MIXED_REWARDS='clipscore=1,hpsv2=0.5,aesthetic=0.1,imagereward=0.25' \
NPROC=8 UPDATES=300 OUTPUT_DIR=outputs/mixed_custom \
  bash scripts/train_mixed_reward.sh opsd
```

Supported names are `hpsv2`, `clipscore`, `pickscore`, `aesthetic`, `imagereward`, `hpsv3`, and `deqa`. Terms without `=weight` default to `1`. Weights act on each evaluator's native output scale; there is no automatic cross-reward normalization beyond the scorer's paper-matched PickScore `/26`. Duplicate rewards, non-positive weights, unknown names, and fewer than two rewards fail before `torchrun`. Combinations containing HPSv3 or DeQA retain their heavier environment and memory requirements. The fixed `bash scripts/train_public.sh sd35 open3` command remains a backward-compatible alias for the paper objective.

### Use your own prompt split

Expected format: one prompt per line in `train.txt` and `test.txt`.

```text
/path/to/prompts/
├── train.txt
└── test.txt
```

```bash
NPROC=8 UPDATES=100 bash scripts/train_public.sh sd35 clipscore \
  --config.dataset=/path/to/prompts
```

The default is already the paper split: a pinned text-only Hugging Face dataset plus the bundled reconstruction recipe creates the exact 25,415-prompt manifest and verifies SHA-256 `39d94f…aa7100c`.

---

## 🤗 Released Checkpoints

Released rank-32 LoRA checkpoints are hosted at [`WeiChow/DiffusionOPSD`](https://huggingface.co/WeiChow/DiffusionOPSD):

- **DiffusionOPSD\* (v2, `new.zip`)**: eight `checkpoint-100` EMA adapters covering **SD3.5-M** and **Z-Image-Turbo** × **HPSv3, HPSv2.1, CLIPScore, and PickScore** (`opsd_v2_2x4_20261012/{sd35-m,z-image-turbo}-{hpsv3,hpsv2,clipscore,pickscore}`).
- **Canonical DiffusionOPSD (top-level folders)**: nine adapters across both backbones:

| Checkpoint | Backbone | Training objective |
|---|---|---|
| `sd35-m-hpsv2`, `sd35-m-pickscore`, `sd35-m-clipscore`, `sd35-m-hpsv3` | SD3.5-M | HPSv2.1, PickScore, CLIPScore, HPSv3 |
| `z-image-turbo-hpsv2`, `z-image-turbo-pickscore`, `z-image-turbo-clipscore`, `z-image-turbo-hpsv3` | Z-Image-Turbo | HPSv2.1, PickScore, CLIPScore, HPSv3 |
| `z-image-turbo-pointwise` | Z-Image-Turbo | Pointwise reward |

Download the repository (or only `new.zip` for DiffusionOPSD\*) into the relative path used below:

```bash
hf download WeiChow/DiffusionOPSD --local-dir checkpoints/diffusionopsd

# Optional: extract the DiffusionOPSD* (v2) adapters
unzip checkpoints/diffusionopsd/new.zip -d checkpoints/diffusionopsd-star
```

Generate the complete paper held-out set and run the matched HPSv3 benchmark for SD3.5-M. The generation batch size is part of the fixed seed schedule, so keep it at `16` when reproducing the reported protocol:

```bash
python scripts/cross_eval.py \
  --ckpt checkpoints/diffusionopsd/sd35-m-hpsv3 \
  --config_file config/public.py --config sd35_hpsv3 \
  --prompts data/drawbench/test.txt \
  --prompt_set_name drawbench --protocol_name table1_drawbench_flow40 \
  --sampler flow --num_steps 40 --guidance_scale 1.0 \
  --seed 42 --batch_size 16 --score_batch_size 1 \
  --mixed_precision fp16 --rewards hpsv3 \
  --images_dir outputs/sd35-m-hpsv3/images \
  --out outputs/sd35-m-hpsv3/result.json
```

Use the complete native 9-step, 1024² Z-Image held-out protocol for either Z-Image adapter. Keep generation batches at `8` to preserve the reported per-batch seeds:

```bash
python scripts/native_eval.py \
  --pipeline zimage --model Tongyi-MAI/Z-Image-Turbo \
  --lora checkpoints/diffusionopsd/z-image-turbo-hpsv3 \
  --prompts data/drawbench/test.txt \
  --prompt_set_name drawbench --protocol_name native_zimage_drawbench \
  --resolution 1024 --num_steps 9 --guidance_scale 0.0 \
  --seed 42 --dtype bf16 --batch_size 8 --score_batch_size 8 \
  --rewards hpsv3 \
  --images_dir outputs/z-image-turbo-hpsv3/images \
  --out outputs/z-image-turbo-hpsv3/result.json
```

For a short but seed-exact generation probe, append `--n_prompts 16` to the SD3.5-M command or `--n_prompts 8` to the Z-Image command; changing `--batch_size` changes the canonical seed grouping.

Replace the LoRA path with `z-image-turbo-pointwise` to test its image-generation path. The corresponding paper evaluator is not included in this repository.

---

## 🚀 Direct Launch

The helper above is equivalent to:

```bash
export PUBLIC_POLICY_WORLD_SIZE=8
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/train_opsd_ri_sd3.py \
  --config config/public.py:sd35_hpsv2 \
  --config.num_epochs=100 \
  --config.save_dir=outputs/sd35_hpsv2
```

Resume from a saved checkpoint:

```bash
NPROC=8 UPDATES=100 bash scripts/train_public.sh sd35 hpsv2 \
  --config.resume_from=outputs/sd35_hpsv2/checkpoints/checkpoint-50
```

---

## 📏 Evaluation

The SD3.5 evaluator regenerates a fixed prompt set once, then scores the same images with the selected reward models:

```bash
python scripts/cross_eval.py \
  --ckpt outputs/sd35_hpsv2/checkpoints/checkpoint-100/lora \
  --config sd35_hpsv2 \
  --config_file config/public.py \
  --prompts data/drawbench/test.txt \
  --prompt_set_name drawbench \
  --protocol_name drawbench_flow40_cfgfree \
  --num_steps 40 \
  --guidance_scale 1.0 \
  --rewards hpsv2,clipscore,pickscore,aesthetic \
  --pickscore_scale raw \
  --out outputs/sd35_hpsv2/drawbench.json
```

Use `scripts/native_eval.py` for native Z-Image generation and evaluation.

#### GenEval offline evaluation

GenEval uses MMDetection 2.x (Mask2Former + OpenCLIP), so image generation and verification run in separate environments using the bundled 2,212-prompt manifest (`data/geneval/test_metadata.jsonl`, 553 unique prompts × 4 seeds):

```bash
# 1. Generate images in the main environment (--rewards none skips online scorers):
python scripts/cross_eval.py \
  --ckpt outputs/sd35_open3/checkpoints/checkpoint-300/lora \
  --config sd35_open3 --config_file config/public.py \
  --prompts data/geneval/test_metadata.jsonl \
  --prompt_set_name geneval --protocol_name geneval_flow40 \
  --num_steps 40 --guidance_scale 1.0 --rewards none \
  --images_dir outputs/sd35_open3/geneval_images \
  --out outputs/sd35_open3/geneval_images/gen.json

# 2. Score offline in an isolated MMDetection 2.x environment (requires
#    mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth
#    under REWARD_CKPT_PATH):
REWARD_CKPT_PATH=/path/to/reward_ckpts \
  python scripts/score_geneval_offline.py outputs/sd35_open3/geneval_images
```

`score_geneval_offline.py` writes `geneval_score.json` containing per-subtask accuracies (`per_task`, `per_task_strict`), the official 6-subtask unweighted macro-average (`geneval_overall`, `geneval_overall_strict`), and the sample-level micro-average (`geneval_overall_micro`, `geneval_overall_strict_micro`).

---

## 🧩 Supported Backbones

| Backbone | Trainer | Sampler | Student update |
|---|---|---|---|
| SD3.5-M | `scripts/train_opsd_ri_sd3.py` | deterministic DPM2 rollout; flow-40 evaluation | PEFT LoRA |
| Z-Image-Turbo | `scripts/train_opsd_zimage.py` | native FlowMatchEuler few-step rollout | PEFT LoRA |

Canonical DiffusionOPSD defaults live in `config/opsd_defaults.py`:

| Setting | SD3.5-M | Z-Image-Turbo |
|---|---:|---:|
| query noise `σ*` | 0.278 | 0.273 |
| self-teacher radius `ρ` | 0.10 | 0.10 |
| self-teacher steps `M_tgt` | 2 (1 for OPSD\*) | 2 (1 for OPSD\*) |
| branch coefficient `β` | 1.0 (0.1 for Open3) | 1.0 |
| positive / negative self-teachers | both (single-branch for OPSD\*) | both (single-branch for OPSD\*) |
| certification | off | off |
| policy-reference MSE | off | off |

---

## 📁 Repository Layout

```text
.
├── assets/                  # README figures and qualitative gallery
├── config/
│   ├── public.py            # public runnable presets
│   ├── mixed.py             # arbitrary weighted mixed-reward presets
│   ├── flowgrpo.py          # SD3.5-M FlowGRPO presets (all seven public rewards)
│   ├── refl.py              # public ReFL presets (single-reward + SD3.5-M Open3)
│   ├── draft.py             # DRaFT-1 presets (Open3, mixed, single-reward)
│   ├── opsd_defaults.py     # canonical method defaults + paper-to-code mapping
│   ├── nft.py               # SD3.5 base configuration
│   └── zimage.py            # Z-Image base configuration
├── data/
│   ├── pickapic_recipe.json # exact paper-split reconstruction recipe
│   ├── drawbench/           # fixed 1,000-prompt held-out manifest
│   └── geneval/             # 2,212-entry GenEval test metadata (553 prompts x 4)
├── src/
│   ├── assets/              # COCO object names for GenEval
│   ├── diffusers_patch/     # samplers, log-prob utilities, Z-Image rollout
│   ├── gen_eval.py          # Mask2Former + OpenCLIP GenEval verifier
│   ├── opsd_v2.py           # DiffusionOPSD* (v2) budget & single-branch Eq. (14)
│   ├── rewards.py           # reward registry
│   ├── metrics.py           # shared WandB → metrics.jsonl instrumentation
│   ├── experiment_io.py     # checkpoint/resume/provenance helpers
│   └── *_scorer.py          # differentiable reward adapters
├── scripts/
│   ├── train_public.sh      # public DiffusionOPSD / DiffusionOPSD* launcher
│   ├── train_mixed_reward.sh # mixed DiffusionOPSD / DiffusionNFT launcher
│   ├── train_baseline.sh    # DiffusionNFT / FlowGRPO launcher
│   ├── train_refl.sh        # public ReFL launcher (incl. SD3.5-M Open3)
│   ├── train_draft.sh       # DRaFT-1 launcher (Open3, mixed, single-reward)
│   ├── prepare_pickapic_prompts.py
│   ├── download_reward_weights.sh
│   ├── train_opsd_ri_sd3.py
│   ├── train_opsd_zimage.py
│   ├── train_draft_sd35m.py
│   ├── cross_eval.py
│   ├── native_eval.py
│   └── score_geneval_offline.py
├── opd/                     # DanceOPD, DiffusionOPD, FlowOPD
├── LICENSE
└── pyproject.toml
```

## 🧪 Baselines

The launcher above covers DiffusionNFT and FlowGRPO. ReFL, DRaFT-1, and the teacher-distillation baselines use their dedicated launchers:

```bash
# ReFL: 48 prompt groups × K trajectories/update (K=24 SD3.5, K=12 Z-Image).
bash scripts/train_refl.sh sd35 hpsv2
bash scripts/train_refl.sh sd35 open3      # 300-update multi-reward Open3 baseline
bash scripts/train_refl.sh zimage hpsv2

# DRaFT-1 (Clark et al., ICLR 2024): truncated backprop through final step + VAE + reward.
bash scripts/train_draft.sh open3          # 300-update Open3 baseline (default)
MIXED_REWARDS='clipscore=1,hpsv2=0.5' bash scripts/train_draft.sh mixed

# OPD: train the three 100-update specialists, then run a short full-flow pilot.
for reward in pickscore clipscore hpsv2; do
  bash scripts/train_public.sh sd35 "$reward"
done
METHODS="danceopd diffusionopd flowopd" bash opd/benchmark_opd.sh
METHOD=danceopd bash opd/launch_opd.sh
```

See [`opd/README.md`](opd/README.md) for DanceOPD, DiffusionOPD, and FlowOPD. Their second stage uses the same three frozen specialists, 300 updates, and the paper's calibrated 2,688/528/544 samples per update.

---

## 📝 Citation

```bibtex
@article{zhou2026policy,
  title={On-Policy Self-Distillation in Diffusion Models},
  author={Zhou, Wei and Zhu, Xiongwei and Kong, Lingdong and Chen, Bo and Zhang, Lei and Liang, Yongyuan and Hou, Xiaoxia and Tian, Ye and Sun, Xian and Wang, Yingshuo and others},
  journal={arXiv preprint arXiv:2608.24646},
  year={2026}
}
```

---

## 🙏 Acknowledgements

This release builds on Hugging Face [Diffusers](https://github.com/huggingface/diffusers) and [PEFT](https://github.com/huggingface/peft), [Flow-GRPO](https://github.com/yifan123/flow_grpo), [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT), [ReFL/ImageReward](https://github.com/zai-org/ImageReward), [DRaFT](https://github.com/google-research/draft), [GenEval](https://github.com/djghosh13/geneval), and [DanceOPD](https://github.com/worldbench/DanceOPD). We thank the maintainers of the base models, public reward models, and evaluation suites used in this project.

## 📄 License

Released under the [Apache License 2.0](LICENSE).
