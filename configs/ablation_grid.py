from copy import deepcopy
from typing import Any, Dict, List

from configs.base_config import get_dataset_config

ABLATION_GRID: Dict[str, Dict[str, Any]] = {
    "00_full_model": {
        "block": "A. Proposed Architecture",
        "title": "Full Proposed Model (Ours)",
        "latex_name": r"\textbf{Full Proposed Model (Ours)}",
        "description": (
            "STAREncoder + Spherical Proxy-Head + LDL (KL-Loss) + Cosine Gram Order "
            "+ Decoupled Residual Head + Regime-Conditional 1/K Loss (smoothing=3.0 on multi-regime FD002/FD004, "
            "exact 0.0 on single-regime FD001/FD003) + Regime-Specific Norm (FD002/FD004) "
            "+ LR Plateau Stabilization (T_max=9, eta_min=1e-6 on FD002/FD004; T_max=30, eta_min=1e-5 on FD001/FD003) "
            "+ Standard EMA (0.99)."
        ),
        "overrides": {},
    },
    "01_linear_head_standard_mse": {
        "block": "B. Baselines",
        "title": "Linear Head + Standard MSE (1/B)",
        "latex_name": r"Linear Head + Standard MSE ($1/B$)",
        "description": (
            "Замена Proxy-Head и Residual-Head на прямой линейный регрессор Linear -> RUL "
            "с обучением на стандартном MSE по батчу (1/B)."
        ),
        "overrides": {
            "head_type": "linear",
            "use_residual": False,
            "use_proxy_1k": False,
            "mse_weight": 1.0,
            "kl_weight": 0.0,
            "lambda_order": 0.0,
        },
    },
    "02_linear_head_balanced_mse_1k": {
        "block": "B. Baselines",
        "title": "Linear Head + Balanced MSE (1/K)",
        "latex_name": r"Linear Head + Balanced MSE ($1/K$)",
        "description": (
            "Прямой линейный регрессор Linear -> RUL без прокси, обучаемый со сбалансированным "
            "по корзинам 1/K MSE-лоссом (regime-conditional smoothing: 3.0 на FD002/FD004, 0.0 на FD001/FD003)."
        ),
        "overrides": {
            "head_type": "linear",
            "use_residual": False,
            "use_proxy_1k": True,
            "mse_weight": 1.0,
            "kl_weight": 0.0,
            "lambda_order": 0.0,
        },
    },
    "03_wo_ldl_kl_loss": {
        "block": "C. Component Ablations",
        "title": "w/o LDL / KL-Loss (kl_weight = 0)",
        "latex_name": r"w/o LDL / KL-Loss ($\lambda_{\text{KL}} = 0$)",
        "description": (
            "Оставляем Proxy-Head и Residual-Head, но выключаем KL-Loss (kl_weight = 0), "
            "обучая модель только по MSE и Gram-регуляризатору."
        ),
        "overrides": {
            "kl_weight": 0.0,
        },
    },
    "04_wo_proxy_1k_aggregation": {
        "block": "C. Component Ablations",
        "title": "w/o Proxy-Centric 1/K Aggregation (Standard 1/B)",
        "latex_name": r"w/o Proxy-Centric $1/K$ Aggregation (Standard $1/B$)",
        "description": (
            "Оставляем всю архитектуру прокси, но возвращаем обычное усреднение лосса "
            "по батчу (1/B) вместо усреднения по активным прокси (1/K)."
        ),
        "overrides": {
            "use_proxy_1k": False,
        },
    },
    "05_wo_residual_proxy_head": {
        "block": "C. Component Ablations",
        "title": "w/o Residual Proxy Head (Coarse Proxies Only)",
        "latex_name": r"w/o Residual Proxy Head (Coarse Proxies Only)",
        "description": (
            "Отключаем локальную остаточную поправку delta_rul (pred_rul = proxy_rul)."
        ),
        "overrides": {
            "use_residual": False,
        },
    },
    "06_wo_cosine_gram_regularizer": {
        "block": "C. Component Ablations",
        "title": "w/o Cosine Gram Regularizer (lambda_order = 0)",
        "latex_name": r"w/o Cosine Gram Regularizer ($\lambda_{\text{order}} = 0$)",
        "description": (
            "Отключаем косинусный регуляризатор матрицы Грама (lambda_order = 0)."
        ),
        "overrides": {
            "lambda_order": 0.0,
        },
    },
    "07_wo_regime_normalization": {
        "block": "C. Component Ablations",
        "title": "w/o Regime-Specific Normalization (Global Norm on FD002/FD004)",
        "latex_name": r"w/o Regime-Specific Norm (Global Norm on FD002/FD004)",
        "description": (
            "Заменяем K-Means (6 кластеров) нормализацию по рабочим режимам на глобальную "
            "нормализацию (1 кластер). Запускается на FD002/FD004 (на FD001/FD003 дублирует 00_full_model)."
        ),
        "overrides": {
            "norm_mode": "global",
        },
        "only_datasets": ["FD002", "FD004"],
        "duplicate_from": "00_full_model",
    },
    "08_mlp_head_standard_mse": {
        "block": "B. Baselines",
        "title": "MLP Head + Standard MSE (1/B)",
        "latex_name": r"MLP Head + Standard MSE ($1/B$)",
        "description": (
            "Замена Proxy-Head на глубокую полносвязную сеть (MLP: Linear(d, d//2) -> GELU -> Dropout(0.2) -> Linear(d//2, 1)) "
            "с обучением на стандартном MSE по батчу (1/B)."
        ),
        "overrides": {
            "head_type": "mlp",
            "use_residual": False,
            "use_proxy_1k": False,
            "mse_weight": 1.0,
            "kl_weight": 0.0,
            "lambda_order": 0.0,
        },
    },
}

ALL_PRESETS: Dict[str, Dict[str, Any]] = dict(ABLATION_GRID)

SHORT_EXP_ALIASES: Dict[str, str] = {
    "00": "00_full_model",
    "00_full_model": "00_full_model",
    "01": "01_linear_head_standard_mse",
    "01_linear_mse_1b": "01_linear_head_standard_mse",
    "01_linear_head_standard_mse": "01_linear_head_standard_mse",
    "02": "02_linear_head_balanced_mse_1k",
    "02_linear_balanced_1k": "02_linear_head_balanced_mse_1k",
    "02_linear_head_balanced_mse_1k": "02_linear_head_balanced_mse_1k",
    "03": "03_wo_ldl_kl_loss",
    "03_wo_ldl_kl": "03_wo_ldl_kl_loss",
    "03_wo_ldl_kl_loss": "03_wo_ldl_kl_loss",
    "04": "04_wo_proxy_1k_aggregation",
    "04_wo_proxy_1k": "04_wo_proxy_1k_aggregation",
    "04_wo_proxy_1k_aggregation": "04_wo_proxy_1k_aggregation",
    "05": "05_wo_residual_proxy_head",
    "05_wo_residual_head": "05_wo_residual_proxy_head",
    "05_wo_residual_proxy_head": "05_wo_residual_proxy_head",
    "06": "06_wo_cosine_gram_regularizer",
    "06_wo_gram_order": "06_wo_cosine_gram_regularizer",
    "06_wo_cosine_gram_regularizer": "06_wo_cosine_gram_regularizer",
    "07": "07_wo_regime_normalization",
    "07_wo_regime_normalization": "07_wo_regime_normalization",
    "08": "08_mlp_head_standard_mse",
    "08_mlp_mse_1b": "08_mlp_head_standard_mse",
    "08_mlp_head_standard_mse": "08_mlp_head_standard_mse",
}


def list_ablation_names() -> List[str]:
    return list(ABLATION_GRID.keys())


def resolve_experiment_names(exp_queries: List[str]) -> List[str]:
    if not exp_queries or any(str(q).lower() == "all" for q in exp_queries):
        return list(ABLATION_GRID.keys())

    resolved: List[str] = []
    for query in exp_queries:
        q = str(query).strip()
        if q in SHORT_EXP_ALIASES:
            q = SHORT_EXP_ALIASES[q]
        if q in ALL_PRESETS:
            if q not in resolved:
                resolved.append(q)
            continue

        q_prefix = q[:2] if len(q) >= 2 and q[:2].isdigit() else (f"0{q}" if len(q) == 1 and q.isdigit() else q)
        matches = [
            name
            for name in ALL_PRESETS.keys()
            if name.startswith(q) or name.startswith(f"{q_prefix}_") or name == q_prefix
        ]
        if matches:
            for m in matches:
                if m not in resolved:
                    resolved.append(m)
        else:
            valid = ", ".join(ABLATION_GRID.keys())
            raise ValueError(f"Unknown experiment name or prefix '{q}'. Valid experiments: {valid}")

    return resolved


def get_ablation_config(exp_name: str, dataset_name: str, seed: int = 50) -> Dict[str, Any]:
    if exp_name not in ALL_PRESETS:
        matches = resolve_experiment_names([exp_name])
        exp_name = matches[0]

    preset = ALL_PRESETS[exp_name]
    cfg = get_dataset_config(dataset_name)
    cfg["seed"] = int(seed)
    cfg["exp_name"] = exp_name
    cfg["exp_block"] = preset["block"]
    cfg["exp_title"] = preset["title"]
    cfg["exp_latex_name"] = preset["latex_name"]
    cfg["exp_description"] = preset["description"]

    overrides = deepcopy(preset.get("overrides", {}))
    cfg.update(overrides)
    return cfg
