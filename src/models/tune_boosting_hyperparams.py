# -*- coding: utf-8 -*-
"""
树模型超参数调优脚本（基于 Optuna）

使用 Optuna 框架对 HistGB/XGBoost/LightGBM 进行贝叶斯超参优化，
目标是最大化验证集 AUC。支持多模型并行调优，输出最优配置到 JSON 文件。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.data.dataset import Phase1TemporalDataset
from src.features import BaselineFeatureInputs, build_full_baseline_features
from src.utils.config import load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna 超参调优")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dgraph_phase1.yaml",
        help="数据配置文件路径",
    )
    parser.add_argument(
        "--npz",
        type=str,
        default=None,
        help="可选，显式指定 phase1_gdata.npz 路径（优先级高于配置文件）",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["HistGB", "XGBoost", "LightGBM"],
        required=True,
        help="调优的模型类型",
    )
    parser.add_argument(
        "--extra-node-feats",
        type=str,
        nargs="*",
        default=None,
        help="附加节点特征路径（可选，可传多个 .npy/.npz 文件）",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Optuna 试验次数",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=3,
        help="交叉验证折数",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/hyperopt",
        help="结果输出目录",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2025,
        help="随机种子",
    )
    return parser.parse_args()


def _prepare_features(
    args: argparse.Namespace, cfg
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """加载数据并构建特征"""
    LOGGER.info("加载数据与构建特征...")
    
    npz_path = args.npz or cfg.data.npz_path
    dataset = Phase1TemporalDataset.from_npz(npz_path, build_temporal=False)
    
    raw = dataset.raw
    num_nodes = raw.num_nodes
    edge_index = raw.edge_index.t().cpu().numpy()
    edge_type = raw.edge_type.cpu().numpy()
    edge_timestamp = raw.edge_timestamp.cpu().numpy()
    base_feat = raw.x.cpu().numpy().astype(np.float32)
    
    inputs = BaselineFeatureInputs(
        num_nodes=num_nodes,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_timestamp=edge_timestamp,
    )
    full_feat = build_full_baseline_features(inputs, base_feat)

    extra_paths = args.extra_node_feats or []
    for path_str in extra_paths:
        extra_path = Path(path_str)
        if not extra_path.exists():
            raise FileNotFoundError(f"未找到附加特征文件: {extra_path}")

        LOGGER.info("加载附加特征: %s", extra_path)
        if extra_path.suffix.lower() == ".npy":
            extra = np.load(extra_path)
        elif extra_path.suffix.lower() == ".npz":
            with np.load(extra_path) as data:
                if "arr_0" in data:
                    extra = data["arr_0"]
                elif "features" in data:
                    extra = data["features"]
                elif "embeddings" in data:
                    extra = data["embeddings"]
                else:
                    raise ValueError(f"无法从 {extra_path} 中找到默认的特征数组键")
        else:
            raise ValueError(f"不支持的附加特征文件格式: {extra_path}")

        if extra.shape[0] != num_nodes:
            raise ValueError(
                f"附加特征 {extra_path} 节点数 {extra.shape[0]} 与图节点数 {num_nodes} 不一致"
            )

        full_feat = np.concatenate([full_feat, extra.astype(np.float32)], axis=1)
        LOGGER.info("  -> 拼接后特征维度: %d", full_feat.shape[1])
    
    labels = raw.y.cpu().numpy().astype(np.int64)
    train_idx = raw.train_idx.cpu().numpy()
    
    train_idx_filtered = train_idx[labels[train_idx] != -100]
    X = full_feat[train_idx_filtered]
    y = (labels[train_idx_filtered] == 1).astype(np.int64)
    
    pos_ratio = float(y.mean())
    LOGGER.info(
        "训练样本: %d, 特征维度: %d, 正样本比例: %.4f",
        len(y),
        X.shape[1],
        pos_ratio,
    )
    return X, y, train_idx_filtered, pos_ratio


def _objective_histgb(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int,
    seed: int,
) -> float:
    """HistGradientBoosting 目标函数"""
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "max_iter": trial.suggest_int("max_iter", 100, 500),
        "max_bins": trial.suggest_categorical("max_bins", [127, 255]),
        "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 10.0, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
        "class_weight": "balanced",
        "validation_fraction": None,
        "random_state": seed,
    }
    
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    auc_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        clf = HistGradientBoostingClassifier(**params)
        clf.fit(X[train_idx], y[train_idx])
        val_prob = clf.predict_proba(X[val_idx])[:, 1]
        auc = roc_auc_score(y[val_idx], val_prob)
        auc_scores.append(auc)
    
    mean_auc = np.mean(auc_scores)
    LOGGER.info("Trial %d | HistGB | CV AUC: %.6f (±%.6f)", trial.number, mean_auc, np.std(auc_scores))
    return mean_auc


def _objective_xgboost(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int,
    seed: int,
    *,
    neg_pos_ratio: float,
) -> float:
    """XGBoost 目标函数"""
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        "scale_pos_weight": neg_pos_ratio,
        "use_label_encoder": False,
        "n_jobs": 8,
        "verbosity": 0,
        "random_state": seed,
    }
    
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    auc_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        clf = XGBClassifier(**params)
        clf.fit(X[train_idx], y[train_idx])
        val_prob = clf.predict_proba(X[val_idx])[:, 1]
        auc = roc_auc_score(y[val_idx], val_prob)
        auc_scores.append(auc)
    
    mean_auc = np.mean(auc_scores)
    LOGGER.info("Trial %d | XGBoost | CV AUC: %.6f (±%.6f)", trial.number, mean_auc, np.std(auc_scores))
    return mean_auc


def _objective_lightgbm(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int,
    seed: int,
    *,
    neg_pos_ratio: float,
) -> float:
    """LightGBM 目标函数"""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 127),
        "max_depth": trial.suggest_int("max_depth", -1, 12),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
        "scale_pos_weight": neg_pos_ratio,
        "random_state": seed,
        "n_jobs": 8,
        "class_weight": None,
    }
    
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    auc_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        clf = LGBMClassifier(**params)
        clf.fit(X[train_idx], y[train_idx])
        val_prob = clf.predict_proba(X[val_idx])[:, 1]
        auc = roc_auc_score(y[val_idx], val_prob)
        auc_scores.append(auc)
    
    mean_auc = np.mean(auc_scores)
    LOGGER.info("Trial %d | LightGBM | CV AUC: %.6f (±%.6f)", trial.number, mean_auc, np.std(auc_scores))
    return mean_auc


def main() -> None:
    args = _parse_args()
    setup_logging()
    
    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    X, y, train_idx, pos_ratio = _prepare_features(args, cfg)
    neg_pos_ratio = float((1 - pos_ratio) / (pos_ratio + 1e-6))
    
    LOGGER.info("开始 Optuna 超参调优: %s (n_trials=%d, cv_folds=%d)", 
                args.model_type, args.n_trials, args.cv_folds)
    
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{args.model_type}_tuning",
        sampler=optuna.samplers.TPESampler(seed=args.random_seed),
    )
    
    if args.model_type == "HistGB":
        objective_fn = lambda trial: _objective_histgb(
            trial, X, y, args.cv_folds, args.random_seed
        )
    elif args.model_type == "XGBoost":
        objective_fn = lambda trial: _objective_xgboost(
            trial,
            X,
            y,
            args.cv_folds,
            args.random_seed,
            neg_pos_ratio=neg_pos_ratio,
        )
    else:  # LightGBM
        objective_fn = lambda trial: _objective_lightgbm(
            trial,
            X,
            y,
            args.cv_folds,
            args.random_seed,
            neg_pos_ratio=neg_pos_ratio,
        )
    
    study.optimize(objective_fn, n_trials=args.n_trials, show_progress_bar=True)
    
    LOGGER.info("=" * 60)
    LOGGER.info("调优完成！最佳试验: #%d", study.best_trial.number)
    LOGGER.info("最佳 CV AUC: %.6f", study.best_value)
    LOGGER.info("最佳超参数:")
    for key, value in study.best_params.items():
        LOGGER.info("  %s: %s", key, value)
    
    results = {
        "model_type": args.model_type,
        "best_trial_number": study.best_trial.number,
        "best_cv_auc": study.best_value,
        "best_params": study.best_params,
        "n_trials": args.n_trials,
        "cv_folds": args.cv_folds,
        "extra_features": args.extra_node_feats,
    }
    
    output_path = output_dir / f"{args.model_type}_best_params.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    LOGGER.info("已保存最佳超参数 -> %s", output_path)
    
    viz_path = output_dir / f"{args.model_type}_optimization_history.html"
    try:
        optuna.visualization.plot_optimization_history(study).write_html(str(viz_path))
        LOGGER.info("已保存优化历史图 -> %s", viz_path)
    except Exception as exc:
        LOGGER.warning("无法生成可视化图表: %s", exc)


if __name__ == "__main__":
    main()

