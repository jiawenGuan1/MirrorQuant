<div align="center">

<h1>MirrorQuant: Learnable Householder Rotations for Low-Bit LLM Quantization</h1>

<p>
  <a href="https://arxiv.org/abs/2612.32221"><img src="https://img.shields.io/badge/arXiv-2612.32221-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2612.32221"><img src="https://img.shields.io/badge/Paper-PDF-4b5563.svg?logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/ICLR-2027-6d28d9.svg" alt="ICLR 2027">
  <a href="https://github.com/jiawenGuan1/MirrorQuant/stargazers"><img src="https://img.shields.io/github/stars/jiawenGuan1/MirrorQuant?style=flat&logo=github&color=f59e0b" alt="GitHub stars"></a>
</p>

<p>
  <strong>🚀 This repository contains the official code for <strong>MirrorQuant</strong>.</strong><br>
  <strong>⭐ If you like our work, please support us with a star</strong>
</p>

<!-- <p>
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#environment">Environment</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a>
</p> -->

</div>

## 🔥 News
- [2026.12]   🔥 **MirrorQuant** has been accepted to ICLR 2027, and the complete paper will be released soon!

## Overview

MirrorQuant learns **orthogonal rotations** that reduce the impact of activation outliers during **low-bit LLM quantization**.

- **Householder rotations.** At fixed depth, a chain of reflections needs **linear storage and computation** in the rotation width. Including the fast Hadamard transform, the full online rotation has **near-linear** cost.
- **Projection-guided loss.** MirrorQuant trains rotations to minimize **activation reconstruction error** and **output error at the next linear projection**.

<p align="center">
  <img src="figures/figure1_tradeoffs.png" width="90%" alt="Rotation learning error, throughput and GPU memory on three Llama models, with theoretical costs of dense and Householder rotations.">
</p>

---

## Method

### Efficient Learnable Rotations via Householder Chains

MirrorQuant folds the residual and attention rotations ($R_1$, $R_2$) into the weights. The gated MLP applies $R_4$ after the elementwise product, making it **the only learned rotation that runs online**.

<p align="center">
  <img src="figures/figure2_deployment.png" width="90%" alt="The residual and attention rotations fold into weights. The gated MLP applies its rotation between the elementwise product and down projection.">
</p>

MirrorQuant applies a fast Hadamard transform (FHT) with fixed orthogonal matrix $H$, followed by $K_4$ Householder reflections. Each reflection along a learned unit direction $u_i$ requires **one dot product and one vector update**.

```math
x_0 = xH, \qquad
x_i = x_{i-1} - 2(x_{i-1}u_i)u_i^\top, \qquad
xR_4 = x_{K_4}
```

For MLP width $d_f$, the chain learns $K_4 d_f$ parameters and costs $O(K_4 d_f)$ per token. At fixed depth, the full rotation including the FHT uses **$O(d_f)$ learned parameters** and **$O(d_f\log d_f)$ work per token**. A dense rotation requires $O(d_f^2)$ for both.

### Projection-Guided Learning

Two quantization errors of the same size can affect the MLP output very differently. MirrorQuant gives more weight to **errors the down projection amplifies**.

<p align="center">
  <img src="figures/figure3_learning.png" width="90%" alt="Stage I learns residual and attention rotations from full-precision references. Stage II regenerates gated-MLP activations and learns the online rotation.">
</p>

**Stage I** learns $R_1$ and $R_2$ from full-precision activations. **Stage II** freezes both rotations, enables upstream activation quantization, and regenerates the gated MLP activations.

For each layer $\ell$, MirrorQuant selects the rotation from the Householder family $\mathcal{H}_{K_4}(H)$ that minimizes a two-term loss on these activations.

```math
R_{4,\ell}^{\star} =
\arg\min_{R \in \mathcal{H}_{K_4}(H)}
\mathbb{E}_{X \sim \mathcal{D}_{\mathrm{ff},\ell}}
\left[
\lVert E_R(X)G_\ell \rVert_F^2
+ \lambda_{\mathrm{act}} \lVert E_R(X) \rVert_F^2
\right]
```

- **Projection guidance** weights the activation quantization error $E_R(X)$ along the directions most amplified by the down projection. The factor $G_\ell$ is used only during calibration.
- **Activation reconstruction** penalizes the full error, including directions that $G_\ell$ omits. Its weight is $\lambda_{\mathrm{act}}$.

---

## Results

> 🏆 **23/23 wins over DartQuant** · MirrorQuant achieves higher mean zero-shot accuracy across nine tasks in every matched Llama and Qwen2.5 setting. The largest gain is **1.81 percentage points (pp)** on Qwen2.5-3B at `W4A4KV16`.

### ⚡ MirrorQuant cuts end-to-end prefill latency by 14.9–26.5%

MirrorQuant fuses the Hadamard transform and Householder reflections with **per-token 4-bit activation quantization**. Compared with a learned dense $R_4$, the rotation and quantization step runs **6.3–12.3× faster** during prefill, while mean zero-shot accuracy stays **within 0.11 pp** across all three models.

**Learned dense $R_4$ → MirrorQuant** &nbsp; · &nbsp; `W4A4KV4` `RTX A6000` `2,048 tokens`

| Model | Accuracy (%) | End-to-end prefill (ms) | Latency change | $R_4$ + A4 speedup |
|:---|---:|---:|---:|---:|
| Llama-2-7B | 58.62 → 58.58 | 712.72 → **606.76** | **−14.9%** | **6.3×** |
| Llama-2-13B | 62.68 → 62.79 | 1237.08 → **1008.17** | **−18.5%** | **10.4×** |
| Llama-3-8B | 62.53 → 62.60 | 739.81 → **543.66** | **−26.5%** | **12.3×** |

Across all three models, MirrorQuant gains **0.26–0.55 pp** over fixed FHT and **0.13–0.31 pp** over fused Kronecker, while its end-to-end prefill and decode latencies differ from Kronecker’s by **less than 1%**.

### 🎯 Short-sequence calibration transfers to long-sequence reasoning

Calibrated on short WikiText-2 sequences, MirrorQuant outperforms FlatQuant on **all four benchmarks** spanning math, science, and coding. The largest gain is on **GPQA-Diamond (+3.03 pp)**.

**DeepSeek-R1-Distill-Qwen-7B** &nbsp; · &nbsp; `W4A4KV16` `Ascend 910C` `32,768-token limit`

| Method | MATH-500 | AIME-120 | GPQA-Diamond | LiveCodeBench |
|:---|---:|---:|---:|---:|
| FlatQuant | 92.00 | 37.50 | 43.43 | 28.73 |
| **MirrorQuant** | **92.80** | **38.33** | **46.46** | **29.48** |
| Gain (pp) | +0.80 | +0.83 | **+3.03** | +0.75 |

<sub>Scores are percentages. LiveCodeBench reports pass@1.</sub>

---

## Environment

Create a Python 3.10 environment and install PyTorch with a matching CUDA toolkit.

```bash
conda create -n mirrorquant python=3.10 -y
conda activate mirrorquant
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install fast-hadamard-transform==1.1.0 --no-build-isolation
```

The runner defaults to offline mode. Cache the selected Llama checkpoint and tokenizer, WikiText-2, PTB, C4 and the nine lm-eval datasets in your Hugging Face cache before running.

## Training

Choose one command to build the calibration caches and train R1, R2 and R4. The final argument selects the GPU.

```bash
bash scripts/run.sh train llama2_7b 0
bash scripts/run.sh train llama2_13b 0
bash scripts/run.sh train llama3_8b 0
```

## Evaluation

Evaluate perplexity and nine zero-shot tasks with fused R4. The four flags set the bit widths of weights, activations, keys and values.

```bash
bash scripts/run.sh eval llama2_7b  0 --w_bits 4 --a_bits 4 --k_bits 4 --v_bits 4
bash scripts/run.sh eval llama2_13b 0 --w_bits 4 --a_bits 4 --k_bits 4 --v_bits 4
bash scripts/run.sh eval llama3_8b  0 --w_bits 4 --a_bits 4 --k_bits 4 --v_bits 4
```

Reuse the same rotations for **W4A4KV16** or **W4A8KV16** without retraining:

```bash
bash scripts/run.sh eval llama3_8b 0 --w_bits 4 --a_bits 4 --k_bits 16 --v_bits 16
bash scripts/run.sh eval llama3_8b 0 --w_bits 4 --a_bits 8 --k_bits 16 --v_bits 16
```

Results are saved in `logs/<model>/`.

## Acknowledgements

This code is developed on top of [DartQuant](https://github.com/CAS-CLab/DartQuant).

## Citation

If you find this repository helpful, please consider citing our work:

```bibtex
@inproceedings{guan2026mirrorquant,
  title={MirrorQuant: Learnable Householder Rotations for Low-Bit LLM Quantization},
  author={Jiawen Guan and Weikang Meng and Zheng Zhang},
  booktitle={Proc. of the International Conference on Learning Representations ({ICLR})},
  year={2026}
}
```
