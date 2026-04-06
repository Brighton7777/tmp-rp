from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import struct
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from data_loader import load_competition_data_bundle
from preprocess import prepare_feature_matrices
from submission_generater import write_submission


MODEL_NOTES = {
    "logistic_regression": "线性基线，配合标准化后可快速提供可解释参照。",
    "svm_linear": "线性 SVM 基线，对高维特征有较好判别能力。",
    "random_forest": "袋装树模型，对异常值和尺度变化更稳健。",
    "extra_trees": "更强随机化的树模型，常作为快速高维表格基线。",
    "hist_gradient_boosting": "面向大规模表格数据的梯度提升模型，通常有更强非线性表达能力。",
    "tree_blend": "对多个树模型做基于验证集网格搜索的加权集成，用于提升提交稳定性。",
}

FEATURE_STEP_ROWS = [
    ("缺失值处理", "数值列使用中位数填补，类别列将缺失视为单独取值；极高缺失率字段会在筛列阶段移除。"),
    ("类别特征编码", "训练集与测试集拼接后统一因子化编码，避免提交时类别空间不一致。"),
    ("频次特征", "对关键高基数类别/ID 字段补充频次编码，为线性模型和树模型提供额外稠密信号。"),
    ("分组聚合特征", "对 card、addr、email 等关键分组统计交易金额与缺失模式，并构造组内均值偏差特征。"),
    ("数值特征策略", "为逻辑回归分支做标准化；树模型直接使用对齐后的数值特征。"),
    ("衍生特征", "加入 TransactionDT 派生时间特征、TransactionAmt 的 log1p/小数部分特征、邮件域拆分、组合 UID 与行级缺失统计。"),
    ("验证策略", "默认采用分层 holdout 验证，并保留 artifacts 中的验证集概率输出供后续误差分析。"),
]


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_repo_path(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return repo_root / path


def resolve_optional_repo_path(path_value: str | Path | None, repo_root: Path) -> Path | None:
    if path_value in (None, "", "None", "none"):
        return None
    return resolve_repo_path(str(path_value), repo_root)


def default_output_path(repo_root: Path, env_name: str, fallback: str) -> str:
    raw_value = os.environ.get(env_name, fallback)
    return str(resolve_repo_path(raw_value, repo_root))


def parse_args() -> argparse.Namespace:
    repo_root = get_repo_root()
    parser = argparse.ArgumentParser(description="Train baseline models for IEEE-CIS Fraud Detection")
    parser.add_argument(
        "--data-dir",
        default=default_output_path(repo_root, "DATA_DIR", "data"),
        help="Competition data directory. Defaults to the repository data/ folder.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=default_output_path(repo_root, "ARTIFACT_DIR", "artifacts"),
        help="Directory for metrics, predictions, models, and submissions.",
    )
    parser.add_argument(
        "--report-dir",
        default=default_output_path(repo_root, "REPORT_DIR", "report"),
        help="Directory for report tables and figures.",
    )
    parser.add_argument(
        "--submission-path",
        default=default_output_path(repo_root, "SUBMISSION_OUTPUT", "artifacts/submissions/latest_submission.csv"),
        help="Output path of the Kaggle submission CSV.",
    )
    parser.add_argument(
        "--root-submission-path",
        default=default_output_path(repo_root, "ROOT_SUBMISSION_PATH", "submission.csv"),
        help="Optional repository-root submission copy path. Use '' to disable.",
    )
    parser.add_argument(
        "--models-dir",
        default="",
        help="Directory used to persist the best fitted model bundle. Defaults to artifacts/models.",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional tag for persisted model artifacts and run manifests.",
    )
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--holdout-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--plot-sample-size", type=int, default=2500)
    parser.add_argument("--top-feature-count", type=int, default=15)
    parser.add_argument("--max-missing-rate", type=float, default=0.995)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--cv-max-rows", type=int, default=6000)
    parser.add_argument(
        "--feature-profile",
        default="stable",
        choices=["stable", "extended"],
        help="Feature set profile. 'stable' favors better online generalization, 'extended' adds richer group diversity/activity features.",
    )
    parser.add_argument(
        "--models",
        default="logistic_regression,svm_linear,random_forest,extra_trees,hist_gradient_boosting",
        help="Comma-separated model names",
    )
    return parser.parse_args()


def build_models(random_state: int, n_jobs: int) -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        solver="liblinear",
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "svm_linear": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LinearSVC(
                        C=1.0,
                        class_weight="balanced",
                        random_state=random_state,
                        dual="auto",
                        max_iter=2000,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=18,
            min_samples_leaf=3,
            n_jobs=n_jobs,
            class_weight="balanced_subsample",
            random_state=random_state,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=220,
            max_depth=None,
            min_samples_leaf=2,
            n_jobs=n_jobs,
            class_weight="balanced",
            random_state=random_state,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=8,
            max_iter=200,
            learning_rate=0.05,
            random_state=random_state,
        ),
    }


def maybe_sample(train_df: pd.DataFrame, max_rows: int, random_state: int) -> pd.DataFrame:
    if max_rows <= 0 or len(train_df) <= max_rows:
        return train_df

    if "isFraud" not in train_df.columns:
        return train_df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)

    label_ratio = float(train_df["isFraud"].mean())
    positive_count = int(train_df["isFraud"].sum())
    positive_target = max(1, min(int(round(max_rows * label_ratio)), positive_count))
    negative_target = max_rows - positive_target

    positive_df = train_df[train_df["isFraud"] == 1]
    negative_df = train_df[train_df["isFraud"] == 0]

    sampled = pd.concat(
        [
            positive_df.sample(n=min(positive_target, len(positive_df)), random_state=random_state),
            negative_df.sample(n=min(negative_target, len(negative_df)), random_state=random_state),
        ],
        axis=0,
    )
    if len(sampled) < max_rows:
        remaining = train_df.drop(sampled.index)
        sampled = pd.concat(
            [sampled, remaining.sample(n=max_rows - len(sampled), random_state=random_state)],
            axis=0,
        )

    return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    for raw, escaped in replacements.items():
        text = text.replace(raw, escaped)
    return text


def to_repo_relative(path_value: object, root_dir: Path) -> str:
    if path_value in (None, "", "None"):
        return "待补充"

    try:
        path = Path(str(path_value))
        if path.is_absolute():
            return str(path.relative_to(root_dir))
        return str(path)
    except Exception:
        return str(path_value)


def predict_scores(model, features: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features)[:, 1], dtype=float)

    if hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(features), dtype=float)
        return 1.0 / (1.0 + np.exp(-raw_scores))

    return np.asarray(model.predict(features), dtype=float)


def unwrap_estimator(model):
    if hasattr(model, "named_steps"):
        return next(reversed(model.named_steps.values()))
    return model


def fit_model(model, features: pd.DataFrame, target: pd.Series):
    estimator = unwrap_estimator(model)
    class_weight = getattr(estimator, "class_weight", None)
    fit_signature = inspect.signature(estimator.fit)

    if class_weight is not None or "sample_weight" not in fit_signature.parameters:
        model.fit(features, target)
        return model

    sample_weight = compute_sample_weight(class_weight="balanced", y=target)
    if hasattr(model, "named_steps"):
        last_step_name = next(reversed(model.named_steps.keys()))
        model.fit(features, target, **{f"{last_step_name}__sample_weight": sample_weight})
        return model

    model.fit(features, target, sample_weight=sample_weight)
    return model


def safe_train_valid_split(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    holdout_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    class_counts = train_y.value_counts(dropna=False)
    stratify_target = train_y if len(class_counts) >= 2 and int(class_counts.min()) >= 2 else None

    split_kwargs = {
        "test_size": holdout_size,
        "random_state": random_state,
    }
    if stratify_target is not None:
        split_kwargs["stratify"] = stratify_target

    try:
        return train_test_split(train_x, train_y, **split_kwargs)
    except ValueError as exc:
        print(f"[train] stratified split unavailable, fallback to random split: {exc}")
        return train_test_split(
            train_x,
            train_y,
            test_size=holdout_size,
            random_state=random_state,
            stratify=None,
        )


def choose_decision_threshold(y_true: pd.Series, y_score: np.ndarray) -> dict[str, float]:
    quantile_grid = np.quantile(y_score, np.linspace(0.1, 0.9, 9)) if len(y_score) else np.array([0.5])
    candidate_thresholds = np.unique(np.concatenate([np.linspace(0.05, 0.95, 19), quantile_grid, [0.5]])).astype(float)

    best_result = {
        "decision_threshold": 0.5,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    best_distance_to_default = float("inf")

    y_true_array = np.asarray(y_true, dtype=int)
    for threshold in candidate_thresholds:
        y_pred = (y_score >= threshold).astype(int)
        precision = float(precision_score(y_true_array, y_pred, zero_division=0))
        recall = float(recall_score(y_true_array, y_pred, zero_division=0))
        f1 = float(f1_score(y_true_array, y_pred, zero_division=0))
        threshold_distance = abs(float(threshold) - 0.5)

        if f1 > best_result["f1"] or (np.isclose(f1, best_result["f1"]) and threshold_distance < best_distance_to_default):
            best_result = {
                "decision_threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
            best_distance_to_default = threshold_distance

    return best_result


def safe_roc_auc(y_true: pd.Series, y_score: np.ndarray) -> float:
    y_true_array = np.asarray(y_true, dtype=int)
    if np.unique(y_true_array).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true_array, y_score))


def safe_average_precision(y_true: pd.Series, y_score: np.ndarray) -> float:
    y_true_array = np.asarray(y_true, dtype=int)
    if y_true_array.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true_array, y_score))


def build_metric_row(
    model_name: str,
    y_true: pd.Series,
    y_score: np.ndarray,
    fit_seconds: float,
    train_rows: int,
    valid_rows: int,
    random_state: int,
    n_jobs: int,
    note: str,
) -> dict[str, float | int | str]:
    threshold_metrics = choose_decision_threshold(y_true, y_score)
    return {
        "model": model_name,
        "roc_auc": safe_roc_auc(y_true, y_score),
        "average_precision": safe_average_precision(y_true, y_score),
        "decision_threshold": float(threshold_metrics["decision_threshold"]),
        "precision": float(threshold_metrics["precision"]),
        "recall": float(threshold_metrics["recall"]),
        "f1": float(threshold_metrics["f1"]),
        "fit_seconds": float(fit_seconds),
        "train_rows": int(train_rows),
        "valid_rows": int(valid_rows),
        "random_state": int(random_state),
        "n_jobs": int(n_jobs),
        "note": note,
    }


def sample_training_subset(
    features: pd.DataFrame,
    target: pd.Series,
    max_rows: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series]:
    if max_rows <= 0 or len(features) <= max_rows:
        return features, target

    try:
        sampled_x, _, sampled_y, _ = train_test_split(
            features,
            target,
            train_size=max_rows,
            stratify=target,
            random_state=random_state,
        )
        return sampled_x.reset_index(drop=True), sampled_y.reset_index(drop=True)
    except ValueError as exc:
        print(f"[train] cross-validation sampling fallback to random subset: {exc}")
        sampled_index = features.sample(n=max_rows, random_state=random_state).index
        return (
            features.loc[sampled_index].reset_index(drop=True),
            target.loc[sampled_index].reset_index(drop=True),
        )


def summarize_cross_validation(fold_rows: list[dict[str, float | int | str]], cv_rows: int) -> pd.DataFrame:
    if not fold_rows:
        return pd.DataFrame(
            columns=[
                "model",
                "fold_count",
                "cv_rows",
                "roc_auc_mean",
                "roc_auc_std",
                "average_precision_mean",
                "average_precision_std",
                "f1_mean",
                "f1_std",
                "fit_seconds_mean",
                "fit_seconds_std",
                "note",
            ]
        )

    frame = pd.DataFrame(fold_rows)
    summary_rows: list[dict[str, float | int | str]] = []
    for model_name, group in frame.groupby("model", sort=False):
        summary_rows.append(
            {
                "model": model_name,
                "fold_count": int(group["fold"].nunique()),
                "cv_rows": int(cv_rows),
                "roc_auc_mean": float(group["roc_auc"].mean()),
                "roc_auc_std": float(group["roc_auc"].std(ddof=0)),
                "average_precision_mean": float(group["average_precision"].mean()),
                "average_precision_std": float(group["average_precision"].std(ddof=0)),
                "f1_mean": float(group["f1"].mean()),
                "f1_std": float(group["f1"].std(ddof=0)),
                "fit_seconds_mean": float(group["fit_seconds"].mean()),
                "fit_seconds_std": float(group["fit_seconds"].std(ddof=0)),
                "note": str(group["note"].iloc[0]),
            }
        )

    return pd.DataFrame(summary_rows).sort_values(
        by=["roc_auc_mean", "average_precision_mean", "f1_mean"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)


def run_cross_validation(
    model_names: list[str],
    train_x: pd.DataFrame,
    train_y: pd.Series,
    cv_folds: int,
    cv_max_rows: int,
    random_state: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if cv_folds < 2:
        return summarize_cross_validation([], cv_rows=0), pd.DataFrame(columns=["model", "fold"])

    class_counts = train_y.value_counts(dropna=False)
    if class_counts.empty or int(class_counts.min()) < cv_folds:
        print(
            "[train] skip cross-validation because the minority class count "
            f"({int(class_counts.min()) if not class_counts.empty else 0}) is smaller than cv_folds={cv_folds}"
        )
        return summarize_cross_validation([], cv_rows=0), pd.DataFrame(columns=["model", "fold"])

    cv_x, cv_y = sample_training_subset(train_x, train_y, max_rows=cv_max_rows, random_state=random_state)
    splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    base_model_names = [name for name in model_names if name in build_models(random_state=random_state, n_jobs=n_jobs)]
    fold_rows: list[dict[str, float | int | str]] = []

    for fold_index, (fold_train_idx, fold_valid_idx) in enumerate(splitter.split(cv_x, cv_y), start=1):
        fold_train_x = cv_x.iloc[fold_train_idx]
        fold_valid_x = cv_x.iloc[fold_valid_idx]
        fold_train_y = cv_y.iloc[fold_train_idx]
        fold_valid_y = cv_y.iloc[fold_valid_idx]

        fold_scores: dict[str, np.ndarray] = {}
        fold_fit_seconds: dict[str, float] = {}
        fold_metric_rows: list[dict[str, float | int | str]] = []
        for model_name in base_model_names:
            model = clone(build_models(random_state=random_state, n_jobs=n_jobs)[model_name])
            try:
                start = time.perf_counter()
                fit_model(model, fold_train_x, fold_train_y)
                fit_seconds = time.perf_counter() - start
                valid_scores = predict_scores(model, fold_valid_x)
                fold_scores[model_name] = valid_scores
                fold_fit_seconds[model_name] = float(fit_seconds)
                fold_row = build_metric_row(
                    model_name=model_name,
                    y_true=fold_valid_y,
                    y_score=valid_scores,
                    fit_seconds=fit_seconds,
                    train_rows=len(fold_train_x),
                    valid_rows=len(fold_valid_x),
                    random_state=random_state,
                    n_jobs=n_jobs,
                    note=MODEL_NOTES.get(model_name, "多模型基线的一部分。"),
                )
                fold_row["fold"] = int(fold_index)
                fold_rows.append(fold_row)
                fold_metric_rows.append(fold_row)
            except Exception as exc:
                print(f"[train] skip CV fold={fold_index} model={model_name}: {exc}")

        tree_candidates = [
            name for name in ("random_forest", "extra_trees", "hist_gradient_boosting") if name in fold_scores
        ]
        if len(tree_candidates) >= 2:
            blend_weights = optimize_blend_weights(fold_metric_rows, tree_candidates, fold_scores, fold_valid_y, step=0.1)
            blended_scores = weighted_average_scores(fold_scores, blend_weights)
            blend_row = build_metric_row(
                model_name="tree_blend",
                y_true=fold_valid_y,
                y_score=blended_scores,
                fit_seconds=sum(fold_fit_seconds[name] for name in tree_candidates),
                train_rows=len(fold_train_x),
                valid_rows=len(fold_valid_x),
                random_state=random_state,
                n_jobs=n_jobs,
                note=MODEL_NOTES["tree_blend"],
            )
            blend_row["fold"] = int(fold_index)
            blend_row["blend_weights"] = json.dumps(blend_weights, ensure_ascii=False)
            fold_rows.append(blend_row)

    fold_df = pd.DataFrame(fold_rows)
    summary_df = summarize_cross_validation(fold_rows, cv_rows=len(cv_x))
    return summary_df, fold_df


def build_data_profile(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    data_source_metadata: dict[str, object] | None = None,
) -> tuple[dict[str, object], pd.DataFrame]:
    feature_only = train_df.drop(columns=["isFraud"], errors="ignore")
    numeric_columns = feature_only.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = feature_only.select_dtypes(exclude=[np.number]).columns.tolist()
    missing_rates = feature_only.isna().mean().sort_values(ascending=False)
    top_missing = missing_rates.head(10).reset_index()
    top_missing.columns = ["feature", "missing_rate"]

    profile = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_columns": int(train_df.shape[1]),
        "test_columns": int(test_df.shape[1]),
        "feature_columns": int(feature_only.shape[1]),
        "numeric_columns": int(len(numeric_columns)),
        "categorical_columns": int(len(categorical_columns)),
        "target_positive_rate": float(train_df["isFraud"].mean()) if "isFraud" in train_df.columns else None,
        "top_missing": top_missing.to_dict(orient="records"),
    }
    if data_source_metadata:
        profile["data_layout"] = data_source_metadata.get("layout")
        profile["identity_joined"] = bool(data_source_metadata.get("identity_joined"))
        profile["train_source_count"] = int(len(data_source_metadata.get("train_sources", [])))
        profile["test_source_count"] = int(len(data_source_metadata.get("test_sources", [])))
    return profile, top_missing


def save_data_profile_artifacts(profile: dict[str, object], top_missing_df: pd.DataFrame, metrics_dir: Path) -> None:
    (metrics_dir / "data_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    top_missing_df.to_csv(metrics_dir / "top_missing_features.csv", index=False)


def save_data_source_artifacts(data_source_metadata: dict[str, object], metrics_dir: Path) -> Path:
    output_path = metrics_dir / "data_sources.json"
    output_path.write_text(
        json.dumps(data_source_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def extract_feature_importance(model, feature_names: list[str], top_k: int) -> pd.DataFrame:
    estimator = unwrap_estimator(model)

    if hasattr(estimator, "feature_importances_"):
        importance = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        importance = np.abs(coef[0] if coef.ndim > 1 else coef)
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    importance_df = importance_df.sort_values("importance", ascending=False).head(top_k).reset_index(drop=True)
    return importance_df


def save_feature_importance(importance_df: pd.DataFrame, metrics_dir: Path) -> None:
    importance_df.to_csv(metrics_dir / "top_features.csv", index=False)


def save_preprocess_summary(preprocess_metadata: dict[str, object], metrics_dir: Path) -> None:
    (metrics_dir / "preprocess_summary.json").write_text(
        json.dumps(preprocess_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def save_cross_validation_artifacts(cv_summary_df: pd.DataFrame, cv_fold_df: pd.DataFrame, metrics_dir: Path) -> tuple[Path, Path]:
    summary_path = metrics_dir / "cross_validation_summary.csv"
    fold_path = metrics_dir / "cross_validation_folds.csv"
    cv_summary_df.to_csv(summary_path, index=False)
    cv_fold_df.to_csv(fold_path, index=False)
    return summary_path, fold_path


def compute_blend_weights(metric_rows: list[dict[str, float | int | str]], candidate_names: list[str]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for candidate_name in candidate_names:
        row = next((item for item in metric_rows if item.get("model") == candidate_name), None)
        if row is None:
            continue
        roc_auc = float(row.get("roc_auc", 0.0) or 0.0)
        average_precision = float(row.get("average_precision", 0.0) or 0.0)
        composite = max(roc_auc - 0.5, 0.0) + max(average_precision, 0.0)
        weights[candidate_name] = composite

    total = sum(weights.values())
    if total <= 0:
        equal_weight = 1.0 / max(len(candidate_names), 1)
        return {candidate_name: equal_weight for candidate_name in candidate_names}
    return {candidate_name: weights.get(candidate_name, 0.0) / total for candidate_name in candidate_names}


def build_blend_weight_grid(candidate_names: list[str], step: float = 0.05) -> list[dict[str, float]]:
    if not candidate_names:
        return []
    scaled_step = max(int(round(step * 100)), 1)
    scaled_total = 100
    if len(candidate_names) == 1:
        return [{candidate_names[0]: 1.0}]
    if len(candidate_names) == 2:
        return [
            {
                candidate_names[0]: scaled_value / scaled_total,
                candidate_names[1]: 1.0 - (scaled_value / scaled_total),
            }
            for scaled_value in range(0, scaled_total + 1, scaled_step)
        ]

    weights_grid: list[dict[str, float]] = []
    first_name, second_name, *rest_names = candidate_names
    if len(rest_names) != 1:
        base_weights = compute_blend_weights([], candidate_names)
        return [base_weights] if base_weights else []
    third_name = rest_names[0]
    for first_weight in range(0, scaled_total + 1, scaled_step):
        remaining_after_first = scaled_total - first_weight
        for second_weight in range(0, remaining_after_first + 1, scaled_step):
            third_weight = remaining_after_first - second_weight
            weights_grid.append(
                {
                    first_name: first_weight / scaled_total,
                    second_name: second_weight / scaled_total,
                    third_name: third_weight / scaled_total,
                }
            )
    return weights_grid


def optimize_blend_weights(
    metric_rows: list[dict[str, float | int | str]],
    candidate_names: list[str],
    score_map: dict[str, np.ndarray],
    y_true: pd.Series,
    step: float = 0.05,
) -> dict[str, float]:
    base_weights = compute_blend_weights(metric_rows, candidate_names)
    candidate_grids = build_blend_weight_grid(candidate_names, step=step)
    if base_weights:
        candidate_grids.append(base_weights)

    best_weights = base_weights or {name: 1.0 / len(candidate_names) for name in candidate_names}
    best_metrics = (-float("inf"), -float("inf"), -float("inf"))
    for weights in candidate_grids:
        blended_scores = weighted_average_scores(score_map, weights)
        roc_auc = safe_roc_auc(y_true, blended_scores)
        average_precision = safe_average_precision(y_true, blended_scores)
        threshold_metrics = choose_decision_threshold(y_true, blended_scores)
        key = (
            float(roc_auc if not np.isnan(roc_auc) else -1.0),
            float(average_precision if not np.isnan(average_precision) else -1.0),
            float(threshold_metrics["f1"]),
        )
        if key > best_metrics:
            best_metrics = key
            best_weights = weights
    total = sum(best_weights.values())
    if total <= 0:
        return {name: 1.0 / len(candidate_names) for name in candidate_names}
    return {name: float(value) / total for name, value in best_weights.items()}


def weighted_average_scores(score_map: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    ordered_names = [name for name in weights if name in score_map]
    if not ordered_names:
        return np.array([], dtype=float)
    return np.sum([score_map[name] * float(weights[name]) for name in ordered_names], axis=0)


def parse_blend_weights(raw_value: object) -> dict[str, float]:
    if raw_value in (None, "", "None"):
        return {}
    try:
        loaded = json.loads(str(raw_value))
    except Exception:
        return {}
    if not isinstance(loaded, dict):
        return {}
    parsed: dict[str, float] = {}
    for key, value in loaded.items():
        try:
            parsed[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    total = sum(parsed.values())
    if total <= 0:
        return {}
    return {key: value / total for key, value in parsed.items()}


def maybe_add_tree_blend(
    metrics_rows: list[dict[str, float | int | str]],
    validation_prediction_frame: pd.DataFrame,
    best_valid_scores: dict[str, pd.Series],
    y_valid: pd.Series,
    train_rows: int,
    valid_rows: int,
    random_state: int,
    n_jobs: int,
) -> None:
    candidate_names = [
        model_name
        for model_name in ("random_forest", "extra_trees", "hist_gradient_boosting")
        if f"{model_name}_score" in validation_prediction_frame.columns
    ]
    if len(candidate_names) < 2:
        return

    score_map = {name: validation_prediction_frame[f"{name}_score"].to_numpy() for name in candidate_names}
    blend_weights = optimize_blend_weights(metrics_rows, candidate_names, score_map, y_valid, step=0.05)
    blended_scores = weighted_average_scores(score_map, blend_weights)
    threshold_metrics = choose_decision_threshold(y_valid, blended_scores)
    validation_prediction_frame["tree_blend_score"] = blended_scores
    best_valid_scores["tree_blend"] = pd.Series(blended_scores)
    fit_seconds = 0.0
    for row in metrics_rows:
        if row["model"] in candidate_names:
            fit_seconds += float(row["fit_seconds"])

    metrics_rows.append(
        {
            "model": "tree_blend",
            "roc_auc": float(roc_auc_score(y_valid, blended_scores)),
            "average_precision": float(average_precision_score(y_valid, blended_scores)),
            "decision_threshold": float(threshold_metrics["decision_threshold"]),
            "precision": float(threshold_metrics["precision"]),
            "recall": float(threshold_metrics["recall"]),
            "f1": float(threshold_metrics["f1"]),
            "fit_seconds": float(fit_seconds),
            "train_rows": int(train_rows),
            "valid_rows": int(valid_rows),
            "random_state": int(random_state),
            "n_jobs": int(n_jobs),
            "note": MODEL_NOTES["tree_blend"],
            "blend_members": ", ".join(candidate_names),
            "blend_weights": json.dumps(blend_weights, ensure_ascii=False),
        }
    )


def fit_registered_model(
    model_name: str,
    trained_models: dict[str, object],
    train_x: pd.DataFrame,
    train_y: pd.Series,
    random_state: int,
    n_jobs: int,
    model_row: pd.Series | None = None,
) -> object:
    if model_name == "tree_blend":
        blend_members = {}
        requested_weights = parse_blend_weights(model_row.get("blend_weights") if model_row is not None else None)
        for member_name in ("random_forest", "extra_trees", "hist_gradient_boosting"):
            if member_name not in trained_models:
                continue
            member_model = build_models(random_state=random_state, n_jobs=n_jobs)[member_name]
            fit_model(member_model, train_x, train_y)
            blend_members[member_name] = member_model
        if len(blend_members) < 2:
            raise ValueError("tree_blend 至少需要两个已训练的树模型成员。")
        if requested_weights:
            normalized_weights = {
                member_name: requested_weights.get(member_name, 0.0)
                for member_name in blend_members
            }
            total = sum(normalized_weights.values())
            if total > 0:
                normalized_weights = {member_name: value / total for member_name, value in normalized_weights.items()}
            else:
                normalized_weights = {member_name: 1.0 / len(blend_members) for member_name in blend_members}
        else:
            normalized_weights = {member_name: 1.0 / len(blend_members) for member_name in blend_members}
        return {"models": blend_members, "weights": normalized_weights}

    model = trained_models[model_name]
    fit_model(model, train_x, train_y)
    return model


def predict_registered_model(model_name: str, fitted_model: object, test_x: pd.DataFrame) -> np.ndarray:
    if model_name != "tree_blend":
        return predict_scores(fitted_model, test_x)

    blend_models = fitted_model.get("models", {}) if isinstance(fitted_model, dict) else {}
    blend_weights = fitted_model.get("weights", {}) if isinstance(fitted_model, dict) else {}
    score_map = {member_name: predict_scores(model, test_x) for member_name, model in blend_models.items()}
    if blend_weights:
        return weighted_average_scores(score_map, blend_weights)
    member_scores = list(score_map.values())
    return np.mean(member_scores, axis=0)


def extract_registered_feature_importance(
    model_name: str,
    fitted_model: object,
    feature_names: list[str],
    top_k: int,
) -> pd.DataFrame:
    if model_name != "tree_blend":
        return extract_feature_importance(fitted_model, feature_names, top_k=top_k)

    blend_models = fitted_model.get("models", {}) if isinstance(fitted_model, dict) else {}
    blend_weights = fitted_model.get("weights", {}) if isinstance(fitted_model, dict) else {}
    member_frames = []
    for member_name, member_model in blend_models.items():
        member_importance = extract_feature_importance(member_model, feature_names, top_k=len(feature_names))
        if member_importance.empty:
            continue
        member_importance = member_importance.rename(columns={"importance": member_name})
        member_frames.append(member_importance)

    if not member_frames:
        return pd.DataFrame(columns=["feature", "importance"])

    merged = member_frames[0]
    for frame in member_frames[1:]:
        merged = merged.merge(frame, on="feature", how="outer")
    merged = merged.fillna(0.0)
    score_columns = [column for column in merged.columns if column != "feature"]
    if blend_weights:
        merged["importance"] = sum(merged.get(name, 0.0) * float(blend_weights.get(name, 0.0)) for name in score_columns)
    else:
        merged["importance"] = merged[score_columns].mean(axis=1)
    return merged[["feature", "importance"]].sort_values("importance", ascending=False).head(top_k).reset_index(drop=True)


def append_run_history(metrics_dir: Path, latest_run: dict[str, object]) -> None:
    with (metrics_dir / "run_history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(latest_run, ensure_ascii=False) + "\n")


def sync_root_submission(submission_path: Path, root_submission_path: Path | None) -> Path | None:
    if root_submission_path is None:
        return None
    root_submission_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(submission_path, root_submission_path)
    return root_submission_path


def persist_best_model_bundle(
    *,
    models_dir: Path,
    run_tag: str,
    best_model_name: str,
    best_model: object,
    feature_names: list[str],
    decision_threshold: float,
    generated_at: str,
    blend_members: object = None,
    blend_weights: object = None,
) -> dict[str, str]:
    models_dir.mkdir(parents=True, exist_ok=True)

    safe_model_name = best_model_name.replace(" ", "_")
    versioned_bundle_path = models_dir / f"best_model_{run_tag}_{safe_model_name}.joblib"
    latest_bundle_path = models_dir / "best_model_latest.joblib"
    versioned_metadata_path = models_dir / f"best_model_{run_tag}_{safe_model_name}.json"
    latest_metadata_path = models_dir / "best_model_latest.json"

    bundle = {
        "generated_at": generated_at,
        "model_name": best_model_name,
        "model": best_model,
        "feature_names": feature_names,
        "decision_threshold": float(decision_threshold),
        "blend_members": blend_members,
        "blend_weights": blend_weights,
    }
    joblib.dump(bundle, versioned_bundle_path)
    shutil.copy2(versioned_bundle_path, latest_bundle_path)

    metadata = {
        "generated_at": generated_at,
        "run_tag": run_tag,
        "model_name": best_model_name,
        "feature_count": len(feature_names),
        "decision_threshold": float(decision_threshold),
        "versioned_bundle_path": str(versioned_bundle_path),
        "latest_bundle_path": str(latest_bundle_path),
        "blend_members": blend_members,
        "blend_weights": blend_weights,
    }
    versioned_metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    latest_metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "versioned_bundle_path": str(versioned_bundle_path),
        "latest_bundle_path": str(latest_bundle_path),
        "versioned_metadata_path": str(versioned_metadata_path),
        "latest_metadata_path": str(latest_metadata_path),
    }


def write_latex_placeholder_table(path: Path, column_spec: str, headers: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lb = r"\\"
    lines = [
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"  \toprule",
        f"  {' & '.join(latex_escape(item) for item in headers)} {lb}",
        r"  \midrule",
    ]
    for row in rows:
        lines.append(f"  {' & '.join(latex_escape(item) for item in row)} {lb}")
    lines.extend([r"  \bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_failed_report_tables(report_dir: Path, error_message: str, context: dict[str, object]) -> None:
    tables_dir = report_dir / "tables"
    placeholder = "待补充（本轮训练失败）"
    requested_models = ", ".join(context.get("requested_models") or []) or placeholder
    feature_profile = context.get("feature_profile") or placeholder
    short_error = error_message if len(error_message) <= 120 else f"{error_message[:117]}..."

    write_latex_placeholder_table(
        tables_dir / "data_overview.tex",
        "ll",
        ["项目", "内容"],
        [
            ["运行状态", "失败"],
            ["数据布局", placeholder],
            ["本轮训练样本数", placeholder],
            ["测试集样本数", placeholder],
            ["特征配置", feature_profile],
            ["错误信息", short_error],
        ],
    )
    write_latex_placeholder_table(
        tables_dir / "preprocessing_summary.tex",
        "lc",
        ["字段", "缺失率"],
        [[placeholder, placeholder]],
    )
    write_latex_placeholder_table(
        tables_dir / "feature_engineering_summary.tex",
        "p{3.2cm}p{8.8cm}",
        ["环节", "说明"],
        [
            ["运行状态", "本轮训练失败，尚未生成新的预处理摘要。"],
            ["特征配置", feature_profile],
            ["待补充", "请先修复训练报错，再重新生成真实的特征工程统计。"],
        ],
    )
    write_latex_placeholder_table(
        tables_dir / "model_comparison.tex",
        "lccccc",
        ["模型", "ROC-AUC", "PR-AUC", "F1", "训练时间（秒）", "说明"],
        [[placeholder, placeholder, placeholder, placeholder, placeholder, f"训练失败：{short_error}"]],
    )
    write_latex_placeholder_table(
        tables_dir / "best_hyperparams.tex",
        "ll",
        ["项目", "内容"],
        [
            ["最终模型", placeholder],
            ["调参方法", placeholder],
            ["最优超参数", placeholder],
            ["主要评估指标", placeholder],
            ["错误信息", short_error],
        ],
    )
    write_latex_placeholder_table(
        tables_dir / "training_pipeline_summary.tex",
        "p{3.5cm}p{8.5cm}",
        ["项目", "内容"],
        [
            ["运行状态", "失败"],
            ["请求模型列表", requested_models],
            ["特征配置", feature_profile],
            ["数据目录", context.get("data_dir") or placeholder],
            ["产物目录", context.get("artifacts_dir") or placeholder],
            ["错误信息", short_error],
        ],
    )
    write_latex_placeholder_table(
        tables_dir / "cross_validation_summary.tex",
        "lcccc",
        ["模型", "CV ROC-AUC", "CV PR-AUC", "CV F1", "CV 折数"],
        [[placeholder, placeholder, placeholder, placeholder, placeholder]],
    )
    write_latex_placeholder_table(
        tables_dir / "top_features.tex",
        "lc",
        ["特征", "重要性"],
        [[placeholder, placeholder]],
    )
    write_latex_placeholder_table(
        tables_dir / "latest_experiment_summary.tex",
        "p{3.5cm}p{8.5cm}",
        ["项目", "内容"],
        [
            ["运行状态", "失败"],
            ["最优模型", placeholder],
            ["提交文件", context.get("submission_path") or placeholder],
            ["根目录 submission", context.get("root_submission_path") or placeholder],
            ["错误信息", short_error],
        ],
    )


def write_failed_run_artifacts(metrics_dir: Path, error_message: str, context: dict[str, object]) -> None:
    latest_run = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "status": "failed",
        "error": error_message,
        **context,
    }
    (metrics_dir / "latest_run.json").write_text(json.dumps(latest_run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    append_run_history(metrics_dir, latest_run)

    lines = [
        "# 实验摘要",
        "",
        f"- 运行状态：失败",
        f"- 错误信息：{error_message}",
        f"- 数据目录：{context.get('data_dir') or '待补充'}",
        f"- 产物目录：{context.get('artifacts_dir') or '待补充'}",
        f"- 报告目录：{context.get('report_dir') or '待补充'}",
        "",
        "## 待补充",
        "- 请检查数据目录布局是否符合 Kaggle 原始文件结构，或确认训练参数是否正确。",
    ]
    (metrics_dir / "experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report_dir_value = context.get("report_dir")
    if report_dir_value not in (None, "", "None"):
        render_failed_report_tables(Path(str(report_dir_value)), error_message, context)


def save_model_failure_artifacts(metrics_dir: Path, failures: list[dict[str, str]]) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "failure_count": len(failures),
        "failures": failures,
    }
    (metrics_dir / "model_failures.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# 模型运行异常记录",
        "",
        f"- 记录时间：{payload['generated_at']}",
        f"- 失败模型数量：{payload['failure_count']}",
        "",
        "## 详情",
    ]
    if failures:
        for item in failures:
            lines.append(f"- `{item['stage']}` / `{item['model']}`：{item['error']}")
    else:
        lines.append("- 无")
    (metrics_dir / "model_failures.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_latex_report_tables(
    metrics_df: pd.DataFrame,
    best_row: pd.Series,
    report_dir: Path,
    data_profile: dict[str, object],
    top_missing_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    latest_run: dict[str, object],
    preprocess_metadata: dict[str, object],
    cv_summary_df: pd.DataFrame,
) -> None:
    tables_dir = report_dir / "tables"
    repo_root = report_dir.parent
    tables_dir.mkdir(parents=True, exist_ok=True)
    lb = r"\\"

    comparison_rows = [
        r"\begin{tabular}{lccccc}",
        r"  \toprule",
        f"  模型 & ROC-AUC & PR-AUC & F1 & 训练时间（秒） & 说明 {lb}",
        r"  \midrule",
    ]
    for _, row in metrics_df.iterrows():
        comparison_rows.append(
            "  {model} & {roc_auc:.6f} & {average_precision:.6f} & {f1:.6f} & {fit_seconds:.2f} & {note} {lb}".format(
                model=latex_escape(row["model"]),
                roc_auc=row["roc_auc"],
                average_precision=row["average_precision"],
                f1=row["f1"],
                fit_seconds=row["fit_seconds"],
                note=latex_escape(row["note"]),
                lb=lb,
            )
        )
    comparison_rows.extend([r"  \bottomrule", r"\end{tabular}"])
    (tables_dir / "model_comparison.tex").write_text("\n".join(comparison_rows) + "\n", encoding="utf-8")

    best_model_rows = [
        r"\begin{tabular}{ll}",
        r"  \toprule",
        f"  项目 & 内容 {lb}",
        r"  \midrule",
        f"  最终模型 & {latex_escape(best_row['model'])} {lb}",
        f"  调参方法 & 先做多模型基线对比，再围绕表现最好的模型微调超参数 {lb}",
        f"  最优超参数 & baseline / random\\_state={int(best_row['random_state'])} {lb}",
        f"  验证阈值 & {float(best_row['decision_threshold']):.4f}（按验证集 F1 结果选取） {lb}",
        f"  主要评估指标 & ROC-AUC={best_row['roc_auc']:.6f}, PR-AUC={best_row['average_precision']:.6f}, F1={best_row['f1']:.6f} {lb}",
        f"  训练样本量 & {int(best_row['train_rows'])} {lb}",
        f"  验证样本量 & {int(best_row['valid_rows'])} {lb}",
        r"  \bottomrule",
        r"\end{tabular}",
    ]
    (tables_dir / "best_hyperparams.tex").write_text("\n".join(best_model_rows) + "\n", encoding="utf-8")

    method_rows = [
        r"\begin{tabular}{p{3cm}p{5cm}p{5cm}}",
        r"  \toprule",
        f"  方法 & 适用理由 & 潜在局限 {lb}",
        r"  \midrule",
        f"  Logistic Regression & 提供线性可解释基线，便于观察特征方向。 & 难以刻画复杂非线性与高阶交互。 {lb}",
        f"  Linear SVM & 对高维特征判别边界较清晰，常作为线性强基线。 & 概率输出需额外映射，且对超参数与尺度较敏感。 {lb}",
        f"  Random Forest & 对异常值和特征尺度不敏感，适合快速建立强基线。 & 在高维稀疏特征下训练和推理成本较高。 {lb}",
        f"  Extra Trees & 通过更强随机性降低方差，常用于高维表格任务。 & 结果稳定性受随机种子和样本量影响。 {lb}",
        f"  HistGradient\\\\Boosting & 能较好刻画非线性关系，并兼顾速度与效果。 & 参数设置不当时容易出现欠拟合或过拟合。 {lb}",
    ]
    if "tree_blend" in metrics_df["model"].tolist():
        method_rows.append(f"  Tree Blend & 以极低额外成本集成多个树模型，通常能提升稳定性。 & 解释性弱于单模型，且效果受成员多样性影响。 {lb}")
    method_rows.extend([r"  \bottomrule", r"\end{tabular}"])
    (tables_dir / "method_overview.tex").write_text("\n".join(method_rows) + "\n", encoding="utf-8")

    positive_rate = data_profile.get("target_positive_rate")
    data_overview_rows = [
        r"\begin{tabular}{ll}",
        r"  \toprule",
        f"  项目 & 内容 {lb}",
        r"  \midrule",
        f"  数据布局 & {latex_escape(data_profile.get('data_layout', '待补充'))} {lb}",
        f"  本轮训练样本数 & {int(data_profile['train_rows'])} {lb}",
        f"  测试集样本数 & {int(data_profile['test_rows'])} {lb}",
        f"  本轮训练字段数 & {int(data_profile['train_columns'])} {lb}",
        f"  测试集字段数 & {int(data_profile['test_columns'])} {lb}",
        f"  数值字段数 & {int(data_profile['numeric_columns'])} {lb}",
        f"  类别字段数 & {int(data_profile['categorical_columns'])} {lb}",
        f"  欺诈样本占比 & {positive_rate:.6f} {lb}" if positive_rate is not None else f"  欺诈样本占比 & 待补充 {lb}",
        r"  \bottomrule",
        r"\end{tabular}",
    ]
    (tables_dir / "data_overview.tex").write_text("\n".join(data_overview_rows) + "\n", encoding="utf-8")

    preprocessing_rows = [
        r"\begin{tabular}{p{3.2cm}p{8.8cm}}",
        r"  \toprule",
        f"  环节 & 说明 {lb}",
        r"  \midrule",
    ]
    for step_name, step_desc in FEATURE_STEP_ROWS:
        preprocessing_rows.append(f"  {latex_escape(step_name)} & {latex_escape(step_desc)} {lb}")
    preprocessing_rows.append(
        f"  筛列结果 & 删除 {int(preprocess_metadata.get('dropped_column_count', 0))} 个极高缺失或近常量字段，保留 {int(preprocess_metadata.get('train_feature_count', 0))} 个建模特征。 {lb}"
    )
    preprocessing_rows.append(
        f"  频次编码数量 & 为 {int(preprocess_metadata.get('frequency_feature_count', 0))} 个关键字段补充频次特征。 {lb}"
    )
    preprocessing_rows.append(
        f"  分组聚合数量 & 新增 {int(preprocess_metadata.get('aggregation_feature_count', 0))} 个组内统计、偏差与群体多样性特征。 {lb}"
    )
    preprocessing_rows.extend([r"  \bottomrule", r"\end{tabular}"])
    (tables_dir / "feature_engineering_summary.tex").write_text(
        "\n".join(preprocessing_rows) + "\n",
        encoding="utf-8",
    )

    missing_rows = [
        r"\begin{tabular}{lc}",
        r"  \toprule",
        f"  字段 & 缺失率 {lb}",
        r"  \midrule",
    ]
    for _, row in top_missing_df.head(8).iterrows():
        missing_rows.append(f"  {latex_escape(row['feature'])} & {float(row['missing_rate']):.4f} {lb}")
    missing_rows.extend([r"  \bottomrule", r"\end{tabular}"])
    (tables_dir / "preprocessing_summary.tex").write_text("\n".join(missing_rows) + "\n", encoding="utf-8")

    pipeline_rows = [
        r"\begin{tabular}{p{3.5cm}p{8.5cm}}",
        r"  \toprule",
        f"  项目 & 内容 {lb}",
        r"  \midrule",
        f"  验证方式 & Stratified holdout（比例 {float(latest_run['holdout_size']):.2f}） + 轻量 Stratified K-Fold 交叉验证 {lb}",
        f"  阈值策略 & 按验证集概率搜索 F1 最优阈值，并保留 0.5 作为默认对照 {lb}",
        f"  训练模型列表 & {latex_escape(', '.join(latest_run['models_tried']))} {lb}",
        f"  最终特征数 & {int(preprocess_metadata.get('train_feature_count', 0))} {lb}",
        f"  交叉验证 & folds={int(latest_run.get('cv_folds', 0))}，采样上限={int(latest_run.get('cv_max_rows', 0))}，摘要写入 cross\\_validation\\_summary.csv {lb}",
        f"  特征配置 & {latex_escape(str(preprocess_metadata.get('feature_profile', 'stable')))} {lb}",
        f"  运行耗时 & 总耗时 {float(latest_run.get('total_seconds', 0.0)):.2f} 秒；数据读取 {float(latest_run.get('data_load_seconds', 0.0)):.2f} 秒；预处理 {float(latest_run.get('preprocess_seconds', 0.0)):.2f} 秒 {lb}",
        f"  产物目录 & {latex_escape('artifacts/metrics, artifacts/predictions, artifacts/submissions')} {lb}",
        f"  模型落盘位置 & {latex_escape(to_repo_relative(latest_run.get('best_model_bundle_path'), repo_root)) if latest_run.get('best_model_bundle_path') else '待补充'} {lb}",
        f"  关键预测产物 & {latex_escape('validation_predictions.csv 与 model_validation_predictions.csv')} {lb}",
        f"  图表引用位置 & {latex_escape('report/tables 与 report/figures')} {lb}",
        f"  关键入口脚本 & {latex_escape('src/train.py, src/preprocess.py, src/data_loader.py, automation/scripts/run_experiment.sh')} {lb}",
        r"  \bottomrule",
        r"\end{tabular}",
    ]
    (tables_dir / "training_pipeline_summary.tex").write_text("\n".join(pipeline_rows) + "\n", encoding="utf-8")

    latest_summary_rows = [
        r"\begin{tabular}{p{3.5cm}p{8.5cm}}",
        r"  \toprule",
        f"  项目 & 内容 {lb}",
        r"  \midrule",
        f"  最优模型 & {latex_escape(best_row['model'])} {lb}",
        f"  ROC-AUC & {float(best_row['roc_auc']):.6f} {lb}",
        f"  PR-AUC & {float(best_row['average_precision']):.6f} {lb}",
        f"  F1 & {float(best_row['f1']):.6f} {lb}",
        f"  最优阈值 & {float(best_row['decision_threshold']):.4f} {lb}",
        f"  提交文件 & {latex_escape(to_repo_relative(latest_run['submission_path'], repo_root))} {lb}",
        f"  根目录 submission & {latex_escape(to_repo_relative(latest_run.get('root_submission_path'), repo_root)) if latest_run.get('root_submission_path') else '待补充'} {lb}",
        f"  模型文件 & {latex_escape(to_repo_relative(latest_run.get('best_model_bundle_path'), repo_root)) if latest_run.get('best_model_bundle_path') else '待补充'} {lb}",
        f"  运行耗时（秒） & {float(latest_run.get('total_seconds', 0.0)):.2f} {lb}",
        f"  特征数 & {int(preprocess_metadata.get('train_feature_count', 0))} {lb}",
        f"  删除字段数 & {int(preprocess_metadata.get('dropped_column_count', 0))} {lb}",
        r"  \bottomrule",
        r"\end{tabular}",
    ]
    (tables_dir / "latest_experiment_summary.tex").write_text("\n".join(latest_summary_rows) + "\n", encoding="utf-8")

    if not cv_summary_df.empty:
        cv_rows = [
            r"\begin{tabular}{lcccc}",
            r"  \toprule",
            f"  模型 & CV ROC-AUC（均值$\\pm$标准差） & CV PR-AUC（均值$\\pm$标准差） & CV F1（均值$\\pm$标准差） & CV 折数 {lb}",
            r"  \midrule",
        ]
        for _, row in cv_summary_df.iterrows():
            cv_rows.append(
                f"  {latex_escape(row['model'])} & {float(row['roc_auc_mean']):.6f} $\\pm$ {float(row['roc_auc_std']):.6f} & {float(row['average_precision_mean']):.6f} $\\pm$ {float(row['average_precision_std']):.6f} & {float(row['f1_mean']):.6f} $\\pm$ {float(row['f1_std']):.6f} & {int(row['fold_count'])} {lb}"
            )
        cv_rows.extend([r"  \bottomrule", r"\end{tabular}"])
        (tables_dir / "cross_validation_summary.tex").write_text("\n".join(cv_rows) + "\n", encoding="utf-8")

    if not importance_df.empty:
        importance_rows = [
            r"\begin{tabular}{lc}",
            r"  \toprule",
            f"  特征 & 重要性 {lb}",
            r"  \midrule",
        ]
        for _, row in importance_df.iterrows():
            importance_rows.append(f"  {latex_escape(row['feature'])} & {float(row['importance']):.6f} {lb}")
        importance_rows.extend([r"  \bottomrule", r"\end{tabular}"])
        (tables_dir / "top_features.tex").write_text("\n".join(importance_rows) + "\n", encoding="utf-8")


def write_experiment_summary(
    metrics_df: pd.DataFrame,
    best_row: pd.Series,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    summary_path: Path,
    data_profile: dict[str, object],
    importance_df: pd.DataFrame,
    preprocess_metadata: dict[str, object],
    cv_summary_df: pd.DataFrame,
    latest_run: dict[str, object],
    data_source_metadata: dict[str, object] | None = None,
) -> None:
    lines = [
        "# 实验摘要",
        "",
        f"- 生成时间：{datetime.now(timezone.utc).astimezone().isoformat()}",
        f"- 训练集形状：{train_df.shape}",
        f"- 测试集形状：{test_df.shape}",
        f"- 尝试的方法数：{len(metrics_df)}",
        f"- 方法列表：{', '.join(metrics_df['model'].tolist())}",
        f"- 最优模型：{best_row['model']}",
        f"- 最优 ROC-AUC：{best_row['roc_auc']:.6f}",
        f"- 最优 PR-AUC：{best_row['average_precision']:.6f}",
        f"- 最优 F1：{best_row['f1']:.6f}",
        f"- 最优验证阈值：{best_row['decision_threshold']:.4f}",
        f"- 总运行耗时（秒）：{float(latest_run.get('total_seconds', 0.0)):.2f}",
        f"- 最佳模型文件：{latest_run.get('best_model_bundle_path') or '待补充'}",
        f"- 根目录提交文件：{latest_run.get('root_submission_path') or '待补充'}",
        f"- 欺诈样本占比：{float(data_profile['target_positive_rate']):.6f}",
        "",
        "## 方法说明",
    ]
    if data_source_metadata:
        lines[7:7] = [
            f"- 数据布局：{data_source_metadata.get('layout', '待补充')}",
            f"- 训练输入文件：{', '.join(data_source_metadata.get('train_sources', [])) or '待补充'}",
            f"- 测试输入文件：{', '.join(data_source_metadata.get('test_sources', [])) or '待补充'}",
        ]
    for _, row in metrics_df.iterrows():
        lines.append(f"- `{row['model']}`：{row['note']}")

    lines.extend(["", "## 特征工程", *[f"- `{name}`：{desc}" for name, desc in FEATURE_STEP_ROWS]])
    lines.extend(
        [
            f"- 筛除字段数：{int(preprocess_metadata.get('dropped_column_count', 0))}",
            f"- 最终建模特征数：{int(preprocess_metadata.get('train_feature_count', 0))}",
            f"- 频次编码特征数：{int(preprocess_metadata.get('frequency_feature_count', 0))}",
            f"- 分组聚合特征数：{int(preprocess_metadata.get('aggregation_feature_count', 0))}",
            f"- 群体多样性特征数：{int(preprocess_metadata.get('nunique_feature_count', 0))}",
        ]
    )

    if not importance_df.empty:
        lines.extend(["", "## 最优模型的重要特征"])
        for _, row in importance_df.iterrows():
            lines.append(f"- `{row['feature']}`：{float(row['importance']):.6f}")

    if not cv_summary_df.empty:
        lines.extend(["", "## 交叉验证摘要"])
        for _, row in cv_summary_df.iterrows():
            lines.append(
                f"- `{row['model']}`：ROC-AUC={float(row['roc_auc_mean']):.6f}±{float(row['roc_auc_std']):.6f}，PR-AUC={float(row['average_precision_mean']):.6f}±{float(row['average_precision_std']):.6f}，F1={float(row['f1_mean']):.6f}±{float(row['f1_std']):.6f}（{int(row['fold_count'])} folds）"
            )

    lines.extend(
        [
            "",
            "## 本轮实验中遇到的主要困难",
            "- 数据包含大量类别特征和缺失值，需要统一训练集与测试集的编码空间。",
            "- 欺诈检测任务类别不平衡明显，单纯依赖准确率会误导模型选择。",
            "- 本地资源有限，无法在每轮迭代中都跑非常重的模型和大范围网格搜索。",
            "",
            "## 当前解决方式",
            "- 对类别特征统一做因子化编码，对数值特征使用中位数填补。",
            "- 加入时间、金额和缺失模式相关衍生特征，增强树模型与线性基线的可用性。",
            "- 对验证集额外搜索 F1 最优阈值，并将各模型验证概率保存到 artifacts/predictions/model_validation_predictions.csv。",
            "- 同时记录 ROC-AUC、PR-AUC、Precision、Recall、F1，避免只看单一指标。",
            "- 先用多模型快速筛选，再围绕最好模型做后续调参和线上提交。",
        ]
    )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figure_to_targets(report_dir: Path, artifacts_dir: Path, file_name: str, figure) -> None:
    report_path = report_dir / "figures" / file_name
    artifacts_path = artifacts_dir / "figures" / file_name
    report_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(report_path, dpi=180, bbox_inches="tight")
    figure.savefig(artifacts_path, dpi=180, bbox_inches="tight")


def write_placeholder_png(report_dir: Path, artifacts_dir: Path, file_name: str) -> None:
    canvas = np.full((320, 480, 3), 245, dtype=np.uint8)
    canvas[12:-12, 12:-12] = np.array([255, 255, 255], dtype=np.uint8)
    canvas[:12, :] = np.array([90, 90, 90], dtype=np.uint8)
    canvas[-12:, :] = np.array([90, 90, 90], dtype=np.uint8)
    canvas[:, :12] = np.array([90, 90, 90], dtype=np.uint8)
    canvas[:, -12:] = np.array([90, 90, 90], dtype=np.uint8)
    canvas[110:135, 50:430] = np.array([221, 132, 82], dtype=np.uint8)
    canvas[150:175, 50:300] = np.array([85, 168, 104], dtype=np.uint8)
    canvas[190:215, 50:380] = np.array([76, 114, 176], dtype=np.uint8)

    raw = b"".join(b"\x00" + row.tobytes() for row in canvas)

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    image_bytes = b"\x89PNG\r\n\x1a\n"
    image_bytes += png_chunk(b"IHDR", struct.pack("!IIBBBBB", canvas.shape[1], canvas.shape[0], 8, 2, 0, 0, 0))
    image_bytes += png_chunk(b"IDAT", zlib.compress(raw, level=9))
    image_bytes += png_chunk(b"IEND", b"")

    for output_path in (report_dir / "figures" / file_name, artifacts_dir / "figures" / file_name):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            continue
        output_path.write_bytes(image_bytes)


def generate_eda_figures(train_df: pd.DataFrame, report_dir: Path, artifacts_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[train] skip EDA figure generation: {exc}")
        write_placeholder_png(report_dir, artifacts_dir, "eda_overview.png")
        return

    feature_only = train_df.drop(columns=["isFraud"], errors="ignore")
    missing_rates = feature_only.isna().mean().sort_values(ascending=False).head(10)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax1, ax2, ax3, ax4 = axes.ravel()

    if "isFraud" in train_df.columns:
        label_counts = train_df["isFraud"].value_counts().sort_index()
        ax1.bar([str(idx) for idx in label_counts.index], label_counts.values, color=["#4C72B0", "#DD8452"])
        ax1.set_title("Label Distribution")
        ax1.set_xlabel("isFraud")
        ax1.set_ylabel("count")
    else:
        ax1.text(0.5, 0.5, "待补充", ha="center", va="center")
        ax1.set_axis_off()

    if not missing_rates.empty:
        ax2.barh(missing_rates.index[::-1], missing_rates.values[::-1], color="#55A868")
        ax2.set_title("Top Missing Rates")
        ax2.set_xlabel("missing rate")
    else:
        ax2.text(0.5, 0.5, "待补充", ha="center", va="center")
        ax2.set_axis_off()

    if "TransactionAmt" in train_df.columns:
        transaction_amt = pd.to_numeric(train_df["TransactionAmt"], errors="coerce").dropna()
        if not transaction_amt.empty:
            ax3.hist(np.log1p(transaction_amt.clip(lower=0)), bins=30, color="#C44E52", alpha=0.85)
            ax3.set_title("log1p(TransactionAmt)")
            ax3.set_xlabel("log amount")
            ax3.set_ylabel("count")
        else:
            ax3.text(0.5, 0.5, "待补充", ha="center", va="center")
            ax3.set_axis_off()
    else:
        ax3.text(0.5, 0.5, "待补充", ha="center", va="center")
        ax3.set_axis_off()

    row_missing = feature_only.isna().sum(axis=1)
    ax4.hist(row_missing, bins=30, color="#8172B2", alpha=0.85)
    ax4.set_title("Row Missing Count")
    ax4.set_xlabel("missing features per row")
    ax4.set_ylabel("count")

    fig.suptitle("IEEE-CIS Fraud Detection: EDA Overview")
    fig.tight_layout()
    save_figure_to_targets(report_dir, artifacts_dir, "eda_overview.png", fig)
    plt.close(fig)


def sample_for_projection(
    features: pd.DataFrame,
    target: pd.Series,
    sample_size: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series]:
    if len(features) <= sample_size:
        return features, target

    sampled_x, _, sampled_y, _ = train_test_split(
        features,
        target,
        train_size=sample_size,
        stratify=target,
        random_state=random_state,
    )
    return sampled_x, sampled_y


def generate_dimension_reduction_figure(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    report_dir: Path,
    artifacts_dir: Path,
    sample_size: int,
    random_state: int,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[train] skip dimension reduction figure generation: {exc}")
        write_placeholder_png(report_dir, artifacts_dir, "dimension_reduction.png")
        return

    sampled_x, sampled_y = sample_for_projection(train_x, train_y, sample_size=sample_size, random_state=random_state)
    projection = PCA(n_components=2, random_state=random_state).fit_transform(sampled_x)
    projected = pd.DataFrame({"pc1": projection[:, 0], "pc2": projection[:, 1], "isFraud": sampled_y.to_numpy()})

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, color in ((0, "#4C72B0"), (1, "#DD8452")):
        subset = projected[projected["isFraud"] == label]
        if subset.empty:
            continue
        ax.scatter(subset["pc1"], subset["pc2"], s=10, alpha=0.55, label=f"isFraud={label}", color=color)
    ax.set_title("PCA Projection of Engineered Features")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    fig.tight_layout()
    save_figure_to_targets(report_dir, artifacts_dir, "dimension_reduction.png", fig)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    repo_root = get_repo_root()
    args.data_dir = str(resolve_repo_path(args.data_dir, repo_root))
    args.artifacts_dir = str(resolve_repo_path(args.artifacts_dir, repo_root))
    args.report_dir = str(resolve_repo_path(args.report_dir, repo_root))
    args.submission_path = str(resolve_repo_path(args.submission_path, repo_root))

    artifacts_dir = Path(args.artifacts_dir)
    report_dir = Path(args.report_dir)
    models_dir = resolve_repo_path(args.models_dir, repo_root) if args.models_dir else artifacts_dir / "models"
    root_submission_path = resolve_optional_repo_path(args.root_submission_path, repo_root)
    run_tag = args.run_tag.strip() or datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")

    metrics_dir = artifacts_dir / "metrics"
    predictions_dir = artifacts_dir / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    requested_models = [name.strip() for name in args.models.split(",") if name.strip()]
    common_run_context = {
        "status": "failed",
        "run_tag": run_tag,
        "data_dir": args.data_dir,
        "artifacts_dir": str(artifacts_dir),
        "report_dir": str(report_dir),
        "models_dir": str(models_dir),
        "submission_path": args.submission_path,
        "root_submission_path": str(root_submission_path) if root_submission_path is not None else None,
        "requested_models": requested_models,
        "holdout_size": float(args.holdout_size),
        "max_rows": int(args.max_rows),
        "cv_folds": int(args.cv_folds),
        "cv_max_rows": int(args.cv_max_rows),
        "feature_profile": args.feature_profile,
    }

    overall_start = time.perf_counter()
    try:
        print(f"[train] loading data from {args.data_dir}")
        load_start = time.perf_counter()
        train_df, test_df, _sample_submission, data_source_metadata = load_competition_data_bundle(args.data_dir)
        train_df = maybe_sample(train_df, args.max_rows, args.random_state)
        data_load_seconds = time.perf_counter() - load_start
        print(f"[train] train shape={train_df.shape} test shape={test_df.shape}")

        data_profile, top_missing_df = build_data_profile(train_df, test_df, data_source_metadata=data_source_metadata)
        save_data_profile_artifacts(data_profile, top_missing_df, metrics_dir)
        data_sources_path = save_data_source_artifacts(data_source_metadata, metrics_dir)

        preprocess_start = time.perf_counter()
        train_x, train_y, test_x, test_ids, preprocess_metadata = prepare_feature_matrices(
            train_df,
            test_df,
            max_missing_rate=args.max_missing_rate,
            feature_profile=args.feature_profile,
        )
        preprocess_seconds = time.perf_counter() - preprocess_start
        save_preprocess_summary(preprocess_metadata, metrics_dir)

        figure_start = time.perf_counter()
        generate_eda_figures(train_df, report_dir, artifacts_dir)
        generate_dimension_reduction_figure(
            train_x,
            train_y,
            report_dir,
            artifacts_dir,
            sample_size=args.plot_sample_size,
            random_state=args.random_state,
        )
        figure_seconds = time.perf_counter() - figure_start

        split_start = time.perf_counter()
        x_train, x_valid, y_train, y_valid = safe_train_valid_split(
            train_x,
            train_y,
            holdout_size=args.holdout_size,
            random_state=args.random_state,
        )
        split_seconds = time.perf_counter() - split_start

        available_models = build_models(args.random_state, args.n_jobs)
        ignored_models = [name for name in requested_models if name not in available_models]
        if ignored_models:
            print(f"[train] ignore unknown models: {', '.join(ignored_models)}")
        selected_models = {name: available_models[name] for name in requested_models if name in available_models}
        if not selected_models:
            raise ValueError("未选择到可用模型，请检查 --models 参数。")

        metrics_rows: list[dict[str, float | int | str]] = []
        trained_models: dict[str, object] = {}
        best_valid_scores: dict[str, pd.Series] = {}
        model_failures: list[dict[str, str]] = []
        validation_prediction_frame = pd.DataFrame({"y_true": y_valid.reset_index(drop=True)})

        holdout_start = time.perf_counter()
        for model_name, model in selected_models.items():
            print(f"[train] fitting {model_name}")
            try:
                start = time.perf_counter()
                fit_model(model, x_train, y_train)
                fit_seconds = time.perf_counter() - start

                valid_proba = predict_scores(model, x_valid)
                validation_prediction_frame[f"{model_name}_score"] = valid_proba
                metrics_rows.append(
                    build_metric_row(
                        model_name=model_name,
                        y_true=y_valid,
                        y_score=valid_proba,
                        fit_seconds=fit_seconds,
                        train_rows=len(x_train),
                        valid_rows=len(x_valid),
                        random_state=args.random_state,
                        n_jobs=args.n_jobs,
                        note=MODEL_NOTES.get(model_name, "多模型基线的一部分。"),
                    )
                )
                trained_models[model_name] = model
                best_valid_scores[model_name] = pd.Series(valid_proba)
            except Exception as exc:
                error_message = f"{type(exc).__name__}: {exc}"
                print(f"[train] skip model={model_name}: {error_message}")
                model_failures.append(
                    {
                        "stage": "holdout_train",
                        "model": model_name,
                        "error": error_message,
                    }
                )

        save_model_failure_artifacts(metrics_dir, model_failures)
        if not metrics_rows:
            failed_models = ", ".join(item["model"] for item in model_failures) or "无"
            raise RuntimeError(f"所选模型均未成功完成训练。失败模型：{failed_models}")

        maybe_add_tree_blend(
            metrics_rows,
            validation_prediction_frame,
            best_valid_scores,
            y_valid,
            train_rows=len(x_train),
            valid_rows=len(x_valid),
            random_state=args.random_state,
            n_jobs=args.n_jobs,
        )
        holdout_eval_seconds = time.perf_counter() - holdout_start

        cv_start = time.perf_counter()
        cv_summary_df, cv_fold_df = run_cross_validation(
            model_names=requested_models,
            train_x=train_x,
            train_y=train_y,
            cv_folds=args.cv_folds,
            cv_max_rows=args.cv_max_rows,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
        )
        cv_seconds = time.perf_counter() - cv_start
        cv_summary_path, cv_fold_path = save_cross_validation_artifacts(cv_summary_df, cv_fold_df, metrics_dir)

        metrics_df = pd.DataFrame(metrics_rows).sort_values(
            by=["roc_auc", "average_precision", "f1"],
            ascending=False,
        ).reset_index(drop=True)
        best_row = metrics_df.iloc[0]
        best_model_name = str(best_row["model"])

        print(f"[train] best model={best_model_name} roc_auc={best_row['roc_auc']:.6f}")
        refit_start = time.perf_counter()
        best_model = fit_registered_model(
            best_model_name,
            trained_models,
            train_x,
            train_y,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            model_row=best_row,
        )
        test_proba = predict_registered_model(best_model_name, best_model, test_x)
        submission_path = write_submission(test_ids, test_proba, args.submission_path)
        root_submission_written = sync_root_submission(submission_path, root_submission_path)
        refit_seconds = time.perf_counter() - refit_start

        valid_prediction_path = predictions_dir / "validation_predictions.csv"
        pd.DataFrame(
            {
                "y_true": y_valid.reset_index(drop=True),
                "y_score": best_valid_scores[best_model_name].reset_index(drop=True),
            }
        ).to_csv(valid_prediction_path, index=False)
        model_validation_path = predictions_dir / "model_validation_predictions.csv"
        validation_prediction_frame.to_csv(model_validation_path, index=False)

        metrics_path = metrics_dir / "model_comparison.csv"
        metrics_df.to_csv(metrics_path, index=False)

        importance_df = extract_registered_feature_importance(
            best_model_name,
            best_model,
            train_x.columns.tolist(),
            top_k=args.top_feature_count,
        )
        save_feature_importance(importance_df, metrics_dir)

        generated_at = datetime.now(timezone.utc).astimezone().isoformat()
        model_bundle_info = persist_best_model_bundle(
            models_dir=models_dir,
            run_tag=run_tag,
            best_model_name=best_model_name,
            best_model=best_model,
            feature_names=train_x.columns.tolist(),
            decision_threshold=float(best_row["decision_threshold"]),
            generated_at=generated_at,
            blend_members=best_row.get("blend_members"),
            blend_weights=best_row.get("blend_weights"),
        )

        latest_run = {
            "generated_at": generated_at,
            "status": "success",
            "run_tag": run_tag,
            "best_model": best_model_name,
            "best_roc_auc": float(best_row["roc_auc"]),
            "best_average_precision": float(best_row["average_precision"]),
            "best_f1": float(best_row["f1"]),
            "best_threshold": float(best_row["decision_threshold"]),
            "train_rows": int(len(train_x)),
            "test_rows": int(len(test_x)),
            "data_dir": args.data_dir,
            "artifacts_dir": str(artifacts_dir),
            "report_dir": str(report_dir),
            "models_dir": str(models_dir),
            "submission_path": str(submission_path),
            "root_submission_path": str(root_submission_written) if root_submission_written is not None else None,
            "data_layout": data_source_metadata.get("layout"),
            "data_sources_path": str(data_sources_path),
            "feature_profile": str(preprocess_metadata.get("feature_profile", args.feature_profile)),
            "metrics_csv": str(metrics_path),
            "validation_prediction_path": str(valid_prediction_path),
            "model_validation_matrix_path": str(model_validation_path),
            "models_tried": metrics_df["model"].tolist(),
            "holdout_size": float(args.holdout_size),
            "max_rows": int(args.max_rows),
            "n_jobs": int(args.n_jobs),
            "plot_sample_size": int(args.plot_sample_size),
            "max_missing_rate": float(args.max_missing_rate),
            "top_feature_path": str(metrics_dir / "top_features.csv"),
            "data_profile_path": str(metrics_dir / "data_profile.json"),
            "preprocess_summary_path": str(metrics_dir / "preprocess_summary.json"),
            "best_model_bundle_path": model_bundle_info["latest_bundle_path"],
            "best_model_bundle_versioned_path": model_bundle_info["versioned_bundle_path"],
            "best_model_metadata_path": model_bundle_info["latest_metadata_path"],
            "best_model_metadata_versioned_path": model_bundle_info["versioned_metadata_path"],
            "feature_count": int(preprocess_metadata.get("train_feature_count", 0)),
            "dropped_column_count": int(preprocess_metadata.get("dropped_column_count", 0)),
            "frequency_feature_count": int(preprocess_metadata.get("frequency_feature_count", 0)),
            "nunique_feature_count": int(preprocess_metadata.get("nunique_feature_count", 0)),
            "temporal_feature_count": int(preprocess_metadata.get("temporal_feature_count", 0)),
            "cv_folds": int(args.cv_folds),
            "cv_max_rows": int(args.cv_max_rows),
            "cv_summary_path": str(cv_summary_path),
            "cv_fold_path": str(cv_fold_path),
            "cv_model_count": int(len(cv_summary_df)),
            "requested_models": requested_models,
            "ignored_models": ignored_models,
            "successful_models": list(trained_models.keys()),
            "failed_models": model_failures,
            "data_load_seconds": float(data_load_seconds),
            "preprocess_seconds": float(preprocess_seconds),
            "figure_seconds": float(figure_seconds),
            "split_seconds": float(split_seconds),
            "holdout_eval_seconds": float(holdout_eval_seconds),
            "cross_validation_seconds": float(cv_seconds),
            "refit_seconds": float(refit_seconds),
            "total_seconds": float(time.perf_counter() - overall_start),
        }
        (metrics_dir / "latest_run.json").write_text(json.dumps(latest_run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        append_run_history(metrics_dir, latest_run)
        write_experiment_summary(
            metrics_df,
            best_row,
            train_df,
            test_df,
            metrics_dir / "experiment_summary.md",
            data_profile,
            importance_df,
            preprocess_metadata,
            cv_summary_df,
            latest_run,
            data_source_metadata,
        )
        render_latex_report_tables(
            metrics_df,
            best_row,
            report_dir,
            data_profile,
            top_missing_df,
            importance_df,
            latest_run,
            preprocess_metadata,
            cv_summary_df,
        )

        print(f"[train] metrics saved to {metrics_path}")
        print(f"[train] submission saved to {submission_path}")
        if root_submission_written is not None:
            print(f"[train] root submission synced to {root_submission_written}")
        print(f"[train] best model bundle saved to {model_bundle_info['latest_bundle_path']}")
        return 0
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        write_failed_run_artifacts(metrics_dir, error_message, common_run_context)
        print(f"[train] failed: {error_message}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
