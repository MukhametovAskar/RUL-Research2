# STAR-Proxy RUL — Spatio-Temporal Attention & Spherical Proxy Metric Learning for Turbofan RUL Prediction

Official research implementation of **STAR-Proxy RUL** on the NASA C-MAPSS benchmark datasets (`FD001`, `FD002`, `FD003`, `FD004`), including a complete 2-Stage 5-Seed Ablation Study (`Seeds: 42, 43, 44, 45, 50`).

---

## Key Contributions & Architecture

1. **Backbone (`STAREncoder` in `src/backbone.py`)**:
   - Dimension-wise temporal patch embedding (`PatchEmbedDimWise`) with learnable positional encoding.
   - Hierarchical spatio-temporal attention blocks (`STARAttentionBlock`: Intra-Sensor Temporal MHA + Inter-Sensor Spatial MHA).
   - Multi-scale temporal patch merging (`PatchMerging`) and positional attention pooling (`PatchAttnPool`).
2. **Spherical Proxy-Head & Decoupled Residual Refinement (`ProxySREncoder` in `src/models.py`)**:
   - $L_2$-normalized hyperspherical embedding space with $K=16$ orthogonal learnable proxy attractors spanning the extended RUL grid $[-10, 135]$ ($\text{step} \approx 9.67$ cycles) at sharp temperature $\tau = 0.02$.
   - Coarse-to-fine decomposition: coarse spherical proxy expectation $\hat{y}_{\text{proxy}} = \sum_{k=1}^K w_k r_k$ followed by a bounded local residual correction $\Delta\hat{y} \in [-\Delta, +\Delta]$ via `proxy_rul.detach() + delta_rul`, preventing regression gradients from distorting hyperspherical proxy geometry.
3. **Hybrid Proxy Objective (`HybridProxyLoss` in `src/losses.py`)**:
   - **Regime-Adaptive Proxy-Centric $1/K$ Loss Aggregation**: Normalizes sample losses within each active proxy attractor (`proxy_mass > 0.35`) using Laplace-style additive smoothing ($1 / (M_k + \gamma_c)$ with $\gamma_c = 3.0$ on multi-regime `FD002`/`FD004` and $\gamma_c = 0.0$ on single-regime `FD001`/`FD003`) and averages equally across active proxies ($1/K$), preventing the healthy constant RUL plateau ($\text{RUL}=125$) from dominating critical transition/degradation regimes while bounding outlier gradient spikes.
   - **Label Distribution Learning (LDL)**: Soft Gaussian target distributions ($\sigma = 0.5 \cdot \text{step}$) supervised via KL-divergence ($\lambda_{\text{KL}} = 1.0$).
   - **Cosine Gram Order Regularizer**: Enforces smooth geodesic ordering of proxies along a semicircular arc ($\cos(\pi \cdot |r_i - r_j| / (r_{\max} - r_{\min}))$, $\lambda_{\text{order}} = 0.5$).
4. **Leak-Free Stratified Validation & Regime-Specific Normalization (`src/data.py`)**:
   - Operating regimes on multi-condition datasets (`FD002`, `FD004`) are clustered via `KMeans(n_clusters=6)` and normalized per cluster.
   - In validation mode (`use_validation=true`), engine units are split into stratified `train_units` (85%) and `val_units` (15%) across lifespan quantiles **strictly before** fitting `KMeans` and computing cluster `min`/`max` statistics.

---

## Repository Structure

```text
RUL-Research2/
├── configs/                        # Hydra YAML configuration hierarchy & ablation presets
│   ├── config.yaml                 # Root Hydra config
│   ├── base_config.py              # Dataset & seed defaults, deterministic seeding (set_seed)
│   ├── ablation_grid.py            # Canonical definition of Ablation Experiments 00..08
│   ├── data/                       # Dataset-specific configs (fd001.yaml .. fd004.yaml)
│   ├── model/                      # Model architecture configs (proxy.yaml, linear.yaml)
│   ├── trainer/                    # Optimizer, scheduler, loss & validation configs (default.yaml)
│   └── experiment/                 # Experiment overrides (00_full_model.yaml .. 08_mlp_head_standard_mse.yaml)
├── src/                            # Core library modules
│   ├── data.py                     # Leak-free stratified split, KMeans regime normalization, windowing
│   ├── backbone.py                 # PatchEmbedDimWise, STARAttentionBlock, PatchMerging, STAREncoder
│   ├── models.py                   # ProxySREncoder, PatchAttnPool, decoupled AdamW param groups
│   ├── losses.py                   # HybridProxyLoss (LDL KL, Damped 1/K, Cosine Gram Order)
│   ├── trainer.py                  # 2-Stage training/evaluation loop, EMA, checkpointing, ledgers
│   ├── visualization.py            # Zonal RMSE [0-20, 20-50, 50-100, 100-150] and diagnostic plots
│   └── train.py                    # Hydra + CLI unified entrypoint
├── scripts/                        # Helper scripts
│   ├── train.py                    # CLI wrapper for Hydra experiment execution
│   └── download_data.py            # Automatic NASA C-MAPSS dataset downloader
├── notebooks/                      # Exploratory & analysis notebooks
├── data/                           # Local directory for raw C-MAPSS text files (ignored by Git)
├── run_ablation.py                 # Automated multi-seed ablation runner with --resume support
├── aggregate_results.py            # Generates Markdown, CSV, and LaTeX (booktabs) reports
├── ABLATION_PROTOCOL.md            # Complete 2-stage protocol, math formulation & 9-model 5-seed benchmark
└── requirements.txt                # Pinned Python package dependencies
```

---

## Benchmark & Ablation Study Results (5 Seeds: `42, 43, 44, 45, 50`)

### 2-Stage Consensus Validation Protocol
- **Stage 1 (`85% Train / 15% Val`, 5-split Monte-Carlo CV)**: Five stratified `85/15` splits are trained using seeds `42, 43, 44, 45, 50`. To eliminate single-split variance on small 15% validation subsets without any test leakage, the stopping epoch $E^*$ for each `(experiment, dataset)` pair is selected via the **consensus median** across the 5 validation splits:
  $$E^* = \operatorname{median}_{s \in \{42, 43, 44, 45, 50\}}\!\left(E_{\text{val\_min}}^{(s)}\right)$$
- **Stage 2 (`100% Train -> Test`)**: All 5 seeds are trained on 100% of the training engines, and test metrics (`Test_RMSE`, `Test_S_Score`, and zonal `RMSE`) are evaluated strictly at the consensus epoch $E^*$.

| # | Experiment | FD001 RMSE | FD001 S-Score | FD002 RMSE | FD002 S-Score | FD003 RMSE | FD003 S-Score | FD004 RMSE | FD004 S-Score | Macro RMSE | Macro S-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `00_full_model` (**Full Proposed Model**) | **11.09 ± 0.23** | **165.48 ± 10.08** | **12.82 ± 0.36** | **628.52 ± 23.16** | **11.82 ± 0.38** | **346.13 ± 49.15** | **13.63 ± 0.42** | **818.55 ± 37.27** | **12.34 ± 0.35** | **489.67 ± 29.91** |
| **1** | `01_linear_head_standard_mse` (Linear Head + Standard MSE $1/B$) | 11.95 ± 0.45 | 219.34 ± 16.31 | 13.82 ± 1.14 | 871.74 ± 167.43 | 11.98 ± 0.64 | 325.00 ± 53.92 | 14.55 ± 1.20 | 1042.10 ± 148.89 | 13.08 ± 0.86 | 614.54 ± 96.64 |
| **2** | `02_linear_head_balanced_mse_1k` (Linear Head + Balanced MSE $1/K$) | 11.23 ± 0.59 | 183.69 ± 20.58 | 14.38 ± 1.42 | 953.78 ± 211.62 | 11.11 ± 0.36 | 215.20 ± 22.37 | 15.45 ± 1.05 | 1090.35 ± 212.36 | 13.04 ± 0.86 | 610.75 ± 116.73 |
| **3** | `03_wo_ldl_kl_loss` (w/o LDL / KL-Loss, $\lambda_{\text{KL}}=0$) | 11.13 ± 0.33 | 166.55 ± 9.73 | 13.02 ± 0.65 | 716.96 ± 88.76 | 11.44 ± 0.55 | 261.64 ± 44.86 | 17.77 ± 3.33 | 1500.43 ± 715.53 | 13.34 ± 1.22 | 661.40 ± 214.72 |
| **4** | `04_wo_proxy_1k_aggregation` (w/o Proxy-Centric $1/K$ Aggregation) | 11.46 ± 0.24 | 189.81 ± 11.67 | 12.76 ± 0.25 | 684.82 ± 45.86 | 12.36 ± 0.45 | 487.26 ± 170.28 | 13.64 ± 0.37 | 911.45 ± 62.62 | 12.56 ± 0.33 | 568.33 ± 72.61 |
| **5** | `05_wo_residual_proxy_head` (w/o Decoupled Residual Head) | 11.42 ± 0.28 | 173.02 ± 10.05 | 12.98 ± 0.21 | 664.41 ± 24.52 | 11.69 ± 0.86 | 371.19 ± 235.56 | 13.62 ± 0.34 | 817.10 ± 54.36 | 12.43 ± 0.42 | 506.43 ± 81.12 |
| **6** | `06_wo_cosine_gram_regularizer` (w/o Cosine Gram Regularizer) | 11.24 ± 0.32 | 171.59 ± 13.45 | 13.45 ± 0.25 | 727.13 ± 26.72 | 11.96 ± 0.15 | 383.37 ± 86.34 | 13.97 ± 0.41 | 870.41 ± 64.28 | 12.66 ± 0.28 | 538.12 ± 47.70 |
| **7** | `07_wo_regime_normalization` (w/o Regime Normalization) | 11.09 ± 0.23 | 165.48 ± 10.08 | 22.68 ± 1.83 | 5915.53 ± 2900.23 | 11.82 ± 0.38 | 346.13 ± 49.15 | 27.11 ± 1.35 | 17556.65 ± 11532.99 | 18.18 ± 0.95 | 5995.95 ± 3623.11 |
| **8** | `08_mlp_head_standard_mse` (MLP Head + Standard MSE $1/B$) | 11.35 ± 0.54 | 192.11 ± 17.32 | 13.99 ± 1.15 | 878.34 ± 156.39 | 11.29 ± 0.52 | 282.74 ± 34.36 | 15.55 ± 1.04 | 1170.69 ± 183.75 | 13.04 ± 0.81 | 630.97 ± 97.95 |

Complete experimental protocol, mathematical formulation, and zone-wise breakdowns are documented in [ABLATION_PROTOCOL.md](ABLATION_PROTOCOL.md).

---

## Default Hyperparameters

- **Evaluation Seeds (5 seeds):** `42, 43, 44, 45, 50`
- **Model & Loss (`configs/model/proxy.yaml`, `configs/trainer/default.yaml`):**
  - `max_rul=125`, `num_proxies=16`, `proxy_margin=10.0` (grid $[-10, 135]$), `temp=0.02`, `emb_dim=64`, `patch_size=4`, `n_layers_per_scale=2`
  - `kl_weight=1.0`, `mse_weight=0.05`, `lambda_order=0.5`, `ldl_sigma_ratio=0.5`, `proxy_active_threshold=0.35` (`proxy_mass > 0.35`)
  - `ema_decay=0.99`, `lr=2e-4`, `grad_clip_norm=1.0`
- **Dataset-Specific (`configs/data/fd001.yaml` – `fd004.yaml`):**
  - `FD001` (1 regime): `window_size=32`, `batch_size=32`, `epochs=30`, `t_max=30`, `eta_min=1e-5`, `proxy_mass_smoothing=0.0`, `weight_decay=1e-4`, `d_model=64`, `nhead=1`, `num_scales=2`, `ffn_dim=128`, `dropout=0.1`
  - `FD002` (6 regimes): `window_size=64`, `batch_size=64`, `epochs=16`, `t_max=9`, `eta_min=1e-6`, `proxy_mass_smoothing=3.0`, `weight_decay=1e-2`, `d_model=128`, `nhead=4`, `num_scales=3`, `ffn_dim=256`, `dropout=0.2`
  - `FD003` (1 regime): `window_size=48`, `batch_size=32`, `epochs=30`, `t_max=30`, `eta_min=1e-5`, `proxy_mass_smoothing=0.0`, `weight_decay=1e-4`, `d_model=64`, `nhead=1`, `num_scales=2`, `ffn_dim=128`, `dropout=0.1`
  - `FD004` (6 regimes): `window_size=64`, `batch_size=64`, `epochs=16`, `t_max=9`, `eta_min=1e-6`, `proxy_mass_smoothing=3.0`, `weight_decay=1e-2`, `d_model=128`, `nhead=4`, `num_scales=3`, `ffn_dim=256`, `dropout=0.2`

---

## How to Reproduce

### 1. Environment Setup & Data Preparation

```bash
pip install -r requirements.txt
python scripts/download_data.py
```

### 2. Single Experiment Execution via Hydra CLI

Any experiment (`00`–`08`), dataset (`fd001`–`fd004`), seed, or hyperparameter can be overridden directly from the terminal via `scripts/train.py` or `python -m src.train`:

```bash
# Run the full proposed model on FD001 (seed 42):
python scripts/train.py experiment=00_full_model data=fd001 seed=42

# Run ablation experiment 03 (w/o LDL / KL-Loss) via short or canonical name:
python scripts/train.py experiment=03_wo_ldl_kl data=fd002 seed=42
python -m src.train experiment=03_wo_ldl_kl_loss data=fd002 seed=42

# Run deep MLP baseline (experiment 08) on FD004:
python scripts/train.py experiment=08_mlp_mse_1b data=fd004 seed=42

# Stage 1 (85% Train / 15% Stratified Val) for a specific experiment:
python scripts/train.py experiment=04_wo_proxy_1k data=fd003 seed=42 trainer.use_validation=true

# Stage 2 (100% Train -> Test) evaluated at consensus epoch E*:
python scripts/train.py experiment=04_wo_proxy_1k data=fd003 seed=42 trainer.use_validation=false trainer.target_epoch=17
```

### 3. Full Multi-Seed Ablation Pipeline (`run_ablation.py`)

```bash
# List all 9 ablation experiments:
python run_ablation.py --list

# Stage 1: Run 5-seed stratified validation (85/15) across all experiments and datasets:
python run_ablation.py --exps all --datasets all --seeds 42 43 44 45 50 --use_validation

# Stage 2: Run 5-seed full training (100% train -> test) with automatic resume:
python run_ablation.py --exps all --datasets all --seeds 42 43 44 45 50
```

### 4. Aggregation

```bash
# Aggregate all runs into Markdown, CSV, and LaTeX (booktabs) using consensus median epoch E*:
python aggregate_results.py --out_dir results --mode median_raw
```
