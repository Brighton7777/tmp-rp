from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from data_loader import load_competition_data_bundle
from preprocess import prepare_feature_matrices


def get_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    repo_root = get_repo_root()
    parser = argparse.ArgumentParser(description="Generate report figures for the IEEE-CIS report")
    parser.add_argument("--data-dir", default=str(repo_root / "data"))
    parser.add_argument("--artifacts-dir", default=str(repo_root / "artifacts"))
    parser.add_argument("--report-dir", default=str(repo_root / "report"))
    parser.add_argument("--latest-run", default=str(repo_root / "artifacts" / "metrics" / "latest_run.json"))
    return parser.parse_args()


def load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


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


def ensure_output_dirs(report_dir: Path, artifacts_dir: Path) -> tuple[Path, Path]:
    report_figures = report_dir / "figures"
    artifact_figures = artifacts_dir / "figures"
    report_figures.mkdir(parents=True, exist_ok=True)
    artifact_figures.mkdir(parents=True, exist_ok=True)
    return report_figures, artifact_figures


def save_figure(report_dir: Path, artifacts_dir: Path, file_name: str, figure) -> None:
    report_figures, artifact_figures = ensure_output_dirs(report_dir, artifacts_dir)
    figure.savefig(report_figures / file_name, dpi=180, bbox_inches="tight")
    figure.savefig(artifact_figures / file_name, dpi=180, bbox_inches="tight")


def load_metric_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def configure_matplotlib(matplotlib) -> None:
    from matplotlib import font_manager

    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message=r"Glyph .* missing from font\(s\).*", category=UserWarning)
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    font_name = "DejaVu Sans"
    for font_path in font_candidates:
        path = Path(font_path)
        if not path.exists():
            continue
        font_manager.fontManager.addfont(str(path))
        font_name = font_manager.FontProperties(fname=str(path)).get_name()
        break

    matplotlib.rcParams["font.family"] = [font_name]
    matplotlib.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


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


def split_validation_raw(train_df: pd.DataFrame, holdout_size: float, random_state: int) -> pd.DataFrame:
    if "isFraud" not in train_df.columns:
        return train_df.iloc[0:0].copy()
    train_y = train_df["isFraud"]
    class_counts = train_y.value_counts(dropna=False)
    stratify_target = train_y if len(class_counts) >= 2 and int(class_counts.min()) >= 2 else None
    _train_raw, valid_raw = train_test_split(
        train_df,
        test_size=holdout_size,
        random_state=random_state,
        stratify=stratify_target,
    )
    return valid_raw.reset_index(drop=True)


def generate_eda_overview(train_df: pd.DataFrame, report_dir: Path, artifacts_dir: Path) -> None:
    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    feature_only = train_df.drop(columns=["isFraud"], errors="ignore")
    missing_rates = feature_only.isna().mean().sort_values(ascending=False).head(10)
    row_missing = feature_only.isna().sum(axis=1)
    transaction_amt = pd.to_numeric(train_df.get("TransactionAmt"), errors="coerce")
    log_amt = np.log1p(transaction_amt.clip(lower=0))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax1, ax2, ax3, ax4 = axes.ravel()

    if "isFraud" in train_df.columns:
        label_counts = train_df["isFraud"].value_counts().sort_index()
        positive_rate = float(train_df["isFraud"].mean())
        ax1.bar([str(idx) for idx in label_counts.index], label_counts.values, color=["#4C72B0", "#DD8452"])
        ax1.set_title(f"标签分布（欺诈率={positive_rate:.3f}）")
        ax1.set_xlabel("isFraud")
        ax1.set_ylabel("样本数")

    ax2.barh(missing_rates.index[::-1], missing_rates.values[::-1], color="#55A868")
    ax2.set_title("缺失率最高的字段")
    ax2.set_xlabel("缺失率")

    if "isFraud" in train_df.columns and log_amt.notna().any():
        box_data = [log_amt[train_df["isFraud"] == 0].dropna(), log_amt[train_df["isFraud"] == 1].dropna()]
        ax3.boxplot(box_data, tick_labels=["非欺诈", "欺诈"], patch_artist=True, boxprops={"facecolor": "#C44E52", "alpha": 0.55})
        ax3.set_title("不同标签下的 log1p(TransactionAmt)")
        ax3.set_ylabel("对数金额")

    if "isFraud" in train_df.columns:
        for label, color, name in ((0, "#4C72B0", "非欺诈"), (1, "#DD8452", "欺诈")):
            subset = row_missing[train_df["isFraud"] == label]
            if subset.empty:
                continue
            ax4.hist(subset, bins=25, alpha=0.55, density=True, color=color, label=name)
        ax4.set_title("按标签划分的行级缺失数")
        ax4.set_xlabel("单条记录缺失字段数")
        ax4.set_ylabel("密度")
        ax4.legend()

    fig.suptitle("IEEE-CIS 欺诈检测：数据质量概览")
    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "eda_overview.png", fig)
    plt.close(fig)


def generate_temporal_patterns(train_df: pd.DataFrame, report_dir: Path, artifacts_dir: Path) -> None:
    if "TransactionDT" not in train_df.columns or "isFraud" not in train_df.columns:
        return

    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    transaction_dt = pd.to_numeric(train_df["TransactionDT"], errors="coerce").fillna(0)
    log_amt = np.log1p(pd.to_numeric(train_df.get("TransactionAmt"), errors="coerce").clip(lower=0))
    working = pd.DataFrame(
        {
            "isFraud": train_df["isFraud"].astype(int),
            "hour": ((transaction_dt // 3600) % 24).astype(int),
            "day_of_week": ((transaction_dt // 86400) % 7).astype(int),
            "log_amt": log_amt,
        }
    )

    hourly_count = working.groupby("hour").size().reindex(range(24), fill_value=0)
    hourly_fraud = working.groupby("hour")["isFraud"].mean().reindex(range(24), fill_value=0)
    daily_fraud = working.groupby("day_of_week")["isFraud"].mean().reindex(range(7), fill_value=0)
    hourly_amount = working.groupby(["hour", "isFraud"])["log_amt"].median().unstack(fill_value=np.nan).reindex(range(24))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax1, ax2, ax3, ax4 = axes.ravel()

    ax1.bar(hourly_count.index, hourly_count.values, color="#4C72B0")
    ax1.set_title("相对小时桶上的交易数量")
    ax1.set_xlabel("相对小时")
    ax1.set_ylabel("交易数")

    ax2.plot(hourly_fraud.index, hourly_fraud.values, color="#DD8452", marker="o", linewidth=2)
    ax2.set_title("相对小时桶上的欺诈率")
    ax2.set_xlabel("相对小时")
    ax2.set_ylabel("欺诈率")
    ax2.set_ylim(bottom=0)

    ax3.bar(daily_fraud.index, daily_fraud.values, color="#55A868")
    ax3.set_title("相对星期桶上的欺诈率")
    ax3.set_xlabel("相对星期桶")
    ax3.set_ylabel("欺诈率")
    ax3.set_ylim(bottom=0)

    if 0 in hourly_amount.columns:
        ax4.plot(hourly_amount.index, hourly_amount[0], label="非欺诈", color="#4C72B0")
    if 1 in hourly_amount.columns:
        ax4.plot(hourly_amount.index, hourly_amount[1], label="欺诈", color="#DD8452")
    ax4.set_title("不同小时桶的金额中位数")
    ax4.set_xlabel("相对小时")
    ax4.set_ylabel("金额对数中位数")
    ax4.legend()

    fig.suptitle("时间行为模式分析")
    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "temporal_patterns.png", fig)
    plt.close(fig)


def generate_dimension_reduction(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    report_dir: Path,
    artifacts_dir: Path,
    sample_size: int,
    random_state: int,
) -> None:
    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    sampled_x, sampled_y = sample_for_projection(train_x, train_y, sample_size=sample_size, random_state=random_state)
    projection = PCA(n_components=2, random_state=random_state).fit_transform(sampled_x)
    projected = pd.DataFrame({"pc1": projection[:, 0], "pc2": projection[:, 1], "isFraud": sampled_y.to_numpy()})

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for label, color in ((0, "#4C72B0"), (1, "#DD8452")):
        subset = projected[projected["isFraud"] == label]
        if subset.empty:
            continue
        ax.scatter(subset["pc1"], subset["pc2"], s=12, alpha=0.55, label=f"isFraud={label}", color=color)
    ax.set_title("工程化特征的 PCA 二维投影")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "dimension_reduction.png", fig)
    plt.close(fig)


def draw_box(ax, xy: tuple[float, float], width: float, height: float, text: str, color: str) -> None:
    import matplotlib.patches as patches

    rect = patches.FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.5,
        edgecolor=color,
        facecolor=color,
        alpha=0.18,
    )
    ax.add_patch(rect)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=10)


def generate_feature_engineering_overview(
    importance_df: pd.DataFrame,
    preprocess_summary: dict[str, object],
    data_profile: dict[str, object],
    report_dir: Path,
    artifacts_dir: Path,
) -> None:
    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.05, 1.2]})
    ax1, ax2 = axes
    ax1.set_axis_off()
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    raw_features = int(data_profile.get("feature_columns", 0))
    derived_count = int(preprocess_summary.get("derived_feature_count", 0))
    dropped_count = int(preprocess_summary.get("dropped_column_count", 0))
    aggregation_count = int(preprocess_summary.get("aggregation_feature_count", 0))
    frequency_count = int(preprocess_summary.get("frequency_feature_count", 0))
    final_count = int(preprocess_summary.get("train_feature_count", 0))

    nodes = [
        (0.07, 0.72, "原始字段\n{}".format(raw_features), "#4C72B0"),
        (0.38, 0.72, "衍生特征\n+{}".format(derived_count), "#55A868"),
        (0.69, 0.72, "筛列清理\n-{}".format(dropped_count), "#C44E52"),
        (0.22, 0.28, "分组统计\n+{}".format(aggregation_count), "#8172B2"),
        (0.53, 0.28, "频次编码\n+{}".format(frequency_count), "#CCB974"),
        (0.78, 0.28, "最终特征\n{}".format(final_count), "#64B5CD"),
    ]
    for x_pos, y_pos, text, color in nodes:
        draw_box(ax1, (x_pos, y_pos), 0.2, 0.16, text, color)

    arrow_style = dict(arrowstyle="->", lw=1.6, color="#4C4C4C")
    ax1.annotate("", xy=(0.38, 0.8), xytext=(0.27, 0.8), arrowprops=arrow_style)
    ax1.annotate("", xy=(0.69, 0.8), xytext=(0.58, 0.8), arrowprops=arrow_style)
    ax1.annotate("", xy=(0.32, 0.42), xytext=(0.74, 0.72), arrowprops=arrow_style)
    ax1.annotate("", xy=(0.63, 0.42), xytext=(0.74, 0.72), arrowprops=arrow_style)
    ax1.annotate("", xy=(0.78, 0.36), xytext=(0.73, 0.36), arrowprops=arrow_style)
    ax1.text(0.5, 0.05, "当前 stable 配置优先保留更稳健的频次与分组特征，避免更激进扩展带来线上波动。", ha="center", va="center", fontsize=9)
    ax1.set_title("特征工程流程图")

    top_importance = importance_df.head(12).iloc[::-1]
    ax2.barh(top_importance["feature"], top_importance["importance"], color="#4C72B0")
    ax2.set_title("关键特征重要性")
    ax2.set_xlabel("重要性")
    ax2.set_ylabel("特征")

    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "feature_engineering_overview.png", fig)
    plt.close(fig)


def generate_model_diagnostics(
    metrics_df: pd.DataFrame,
    cv_summary_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    best_model_name: str,
    report_dir: Path,
    artifacts_dir: Path,
) -> None:
    if metrics_df.empty:
        return

    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    ordered = metrics_df.copy()
    ordered["rank_key"] = ordered["roc_auc"] + ordered["average_precision"]
    ordered = ordered.sort_values(["rank_key", "f1"], ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax1, ax2, ax3, ax4 = axes.ravel()
    x_pos = np.arange(len(ordered))
    width = 0.24

    ax1.bar(x_pos - width, ordered["roc_auc"], width=width, label="ROC-AUC", color="#4C72B0")
    ax1.bar(x_pos, ordered["average_precision"], width=width, label="PR-AUC", color="#55A868")
    ax1.bar(x_pos + width, ordered["f1"], width=width, label="F1", color="#DD8452")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ordered["model"], rotation=25, ha="right")
    ax1.set_ylim(0, 1)
    ax1.set_title("不同模型的留出集指标")
    ax1.legend()

    ax2.bar(ordered["model"], ordered["fit_seconds"], color="#8172B2")
    ax2.set_title("不同模型的训练时间")
    ax2.set_ylabel("秒")
    ax2.tick_params(axis="x", rotation=25)

    if not cv_summary_df.empty:
        cv_ordered = cv_summary_df.set_index("model").reindex(ordered["model"]).dropna(how="all").reset_index()
        ax3.errorbar(
            cv_ordered["model"],
            cv_ordered["roc_auc_mean"],
            yerr=cv_ordered["roc_auc_std"],
            fmt="o-",
            linewidth=2,
            capsize=4,
            color="#C44E52",
        )
        ax3.set_title("交叉验证 ROC-AUC 稳定性")
        ax3.set_ylabel("ROC-AUC")
        ax3.tick_params(axis="x", rotation=25)
        ax3.set_ylim(bottom=0)

    score_column = f"{best_model_name}_score"
    if score_column in validation_df.columns and "y_true" in validation_df.columns:
        for label, color, name in ((0, "#4C72B0", "非欺诈"), (1, "#DD8452", "欺诈")):
            subset = validation_df.loc[validation_df["y_true"] == label, score_column]
            if subset.empty:
                continue
            ax4.hist(subset, bins=35, density=True, alpha=0.55, color=color, label=name)
        ax4.set_title(f"{best_model_name} 验证分数分布")
        ax4.set_xlabel("预测分数")
        ax4.set_ylabel("密度")
        ax4.legend()

    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "model_diagnostics.png", fig)
    plt.close(fig)


def generate_roc_pr_curves(
    metrics_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    report_dir: Path,
    artifacts_dir: Path,
) -> None:
    if metrics_df.empty or validation_df.empty or "y_true" not in validation_df.columns:
        return

    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    available_columns = {column.removesuffix("_score") for column in validation_df.columns if column.endswith("_score")}
    selected_models = [model for model in metrics_df["model"].tolist() if model in available_columns]
    if not selected_models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax1, ax2 = axes
    y_true = validation_df["y_true"].to_numpy()

    for model_name in selected_models:
        y_score = validation_df[f"{model_name}_score"].to_numpy()
        fpr, tpr, _ = roc_curve(y_true, y_score)
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ax1.plot(fpr, tpr, linewidth=1.8, label=model_name)
        ax2.plot(recall, precision, linewidth=1.8, label=model_name)

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#808080", linewidth=1)
    ax1.set_title("ROC 曲线对比")
    ax1.set_xlabel("假正例率")
    ax1.set_ylabel("真正例率")
    ax1.legend(fontsize=8)

    ax2.set_title("PR 曲线对比")
    ax2.set_xlabel("召回率")
    ax2.set_ylabel("精确率")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "roc_pr_curves.png", fig)
    plt.close(fig)


def generate_threshold_analysis(
    validation_df: pd.DataFrame,
    best_model_name: str,
    best_threshold: float,
    report_dir: Path,
    artifacts_dir: Path,
) -> None:
    score_column = f"{best_model_name}_score"
    if validation_df.empty or "y_true" not in validation_df.columns or score_column not in validation_df.columns:
        return

    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    y_true = validation_df["y_true"].to_numpy().astype(int)
    y_score = validation_df[score_column].to_numpy(dtype=float)
    thresholds = np.linspace(0.05, 0.95, 37)
    precision_values: list[float] = []
    recall_values: list[float] = []
    f1_values: list[float] = []

    for threshold in thresholds:
        y_pred = (y_score >= threshold).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    confusion = confusion_matrix(y_true, (y_score >= best_threshold).astype(int), labels=[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    ax1, ax2 = axes
    ax1.plot(thresholds, precision_values, label="Precision", color="#4C72B0")
    ax1.plot(thresholds, recall_values, label="Recall", color="#55A868")
    ax1.plot(thresholds, f1_values, label="F1", color="#DD8452")
    ax1.axvline(best_threshold, linestyle="--", color="#C44E52", label=f"最佳阈值={best_threshold:.2f}")
    ax1.set_title(f"{best_model_name} 阈值敏感性")
    ax1.set_xlabel("决策阈值")
    ax1.set_ylabel("指标值")
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize=8)

    image = ax2.imshow(confusion, cmap="Blues")
    ax2.set_title("最佳阈值下的混淆矩阵")
    ax2.set_xticks([0, 1], labels=["预测0", "预测1"])
    ax2.set_yticks([0, 1], labels=["真实0", "真实1"])
    for row_idx in range(confusion.shape[0]):
        for col_idx in range(confusion.shape[1]):
            ax2.text(col_idx, row_idx, str(confusion[row_idx, col_idx]), ha="center", va="center", color="#202020")
    fig.colorbar(image, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "threshold_analysis.png", fig)
    plt.close(fig)


def generate_model_score_correlation(
    validation_df: pd.DataFrame,
    report_dir: Path,
    artifacts_dir: Path,
) -> None:
    score_columns = [column for column in validation_df.columns if column.endswith("_score")]
    if len(score_columns) < 2:
        return

    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    correlation = validation_df[score_columns].corr()
    renamed = [column.removesuffix("_score") for column in correlation.columns]
    correlation.columns = renamed
    correlation.index = renamed

    fig, ax = plt.subplots(figsize=(8, 6.8))
    image = ax.imshow(correlation.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_title("不同模型验证分数的相关性")
    ax.set_xticks(range(len(renamed)), labels=renamed, rotation=35, ha="right")
    ax.set_yticks(range(len(renamed)), labels=renamed)
    for row_idx in range(correlation.shape[0]):
        for col_idx in range(correlation.shape[1]):
            ax.text(col_idx, row_idx, f"{correlation.iat[row_idx, col_idx]:.2f}", ha="center", va="center", fontsize=8, color="#1F1F1F")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "model_score_correlation.png", fig)
    plt.close(fig)


def generate_error_analysis(
    valid_raw_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    best_model_name: str,
    best_threshold: float,
    report_dir: Path,
    artifacts_dir: Path,
) -> None:
    score_column = f"{best_model_name}_score"
    if valid_raw_df.empty or validation_df.empty or score_column not in validation_df.columns or len(valid_raw_df) != len(validation_df):
        return

    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    working = valid_raw_df.reset_index(drop=True).copy()
    working["y_true"] = validation_df["y_true"].to_numpy().astype(int)
    working["score"] = validation_df[score_column].to_numpy(dtype=float)
    working["y_pred"] = (working["score"] >= best_threshold).astype(int)
    working["error_type"] = np.select(
        [
            (working["y_true"] == 1) & (working["y_pred"] == 1),
            (working["y_true"] == 1) & (working["y_pred"] == 0),
            (working["y_true"] == 0) & (working["y_pred"] == 1),
        ],
        ["TP", "FN", "FP"],
        default="TN",
    )
    working["row_missing_count"] = working.drop(columns=["isFraud"], errors="ignore").isna().sum(axis=1)
    working["log_amt"] = np.log1p(pd.to_numeric(working.get("TransactionAmt"), errors="coerce").clip(lower=0))
    if "TransactionDT" in working.columns:
        transaction_dt = pd.to_numeric(working["TransactionDT"], errors="coerce").fillna(0)
        working["hour"] = ((transaction_dt // 3600) % 24).astype(int)
    else:
        working["hour"] = 0

    ordered_types = ["TP", "FN", "FP", "TN"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    ax1, ax2, ax3, ax4 = axes.ravel()

    counts = working["error_type"].value_counts().reindex(ordered_types, fill_value=0)
    ax1.bar(counts.index, counts.values, color=["#55A868", "#DD8452", "#C44E52", "#4C72B0"])
    ax1.set_title("预测结果构成")
    ax1.set_ylabel("样本数")

    amount_data = [working.loc[working["error_type"] == label, "log_amt"].dropna() for label in ordered_types]
    ax2.boxplot(amount_data, tick_labels=ordered_types, patch_artist=True, boxprops={"facecolor": "#64B5CD", "alpha": 0.6})
    ax2.set_title("不同结果类型的金额分布")
    ax2.set_ylabel("log1p(TransactionAmt)")

    missing_data = [working.loc[working["error_type"] == label, "row_missing_count"].dropna() for label in ordered_types]
    ax3.boxplot(missing_data, tick_labels=ordered_types, patch_artist=True, boxprops={"facecolor": "#CCB974", "alpha": 0.6})
    ax3.set_title("不同结果类型的缺失模式")
    ax3.set_ylabel("行级缺失字段数")

    error_hour = (
        working[working["error_type"].isin(["FN", "FP"])]
        .groupby(["hour", "error_type"]).size().unstack(fill_value=0)
        .reindex(range(24), fill_value=0)
    )
    if "FN" in error_hour.columns:
        ax4.plot(error_hour.index, error_hour["FN"], label="FN", color="#DD8452", marker="o")
    if "FP" in error_hour.columns:
        ax4.plot(error_hour.index, error_hour["FP"], label="FP", color="#C44E52", marker="o")
    ax4.set_title("误判在相对小时上的分布")
    ax4.set_xlabel("相对小时")
    ax4.set_ylabel("误判数量")
    ax4.legend()

    fig.tight_layout()
    save_figure(report_dir, artifacts_dir, "error_analysis.png", fig)
    plt.close(fig)


def generate_proof_showcase_figures(repo_root: Path, report_dir: Path, artifacts_dir: Path) -> None:
    import matplotlib

    configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt

    score_path = repo_root / "kaggle_score_proof_root.png"
    rank_path = repo_root / "final-rank.png"

    if score_path.exists():
        score_image = plt.imread(score_path)
        fig = plt.figure(figsize=(14, 5.2), facecolor="#F6F7FB")
        grid = fig.add_gridspec(3, 1, height_ratios=[0.18, 0.62, 0.20])

        title_ax = fig.add_subplot(grid[0])
        title_ax.axis("off")
        title_ax.text(0.02, 0.58, "Kaggle 线上得分截图", fontsize=18, fontweight="bold")
        title_ax.text(0.02, 0.15, "用于证明最终提交的 Public / Private Score。", fontsize=10, color="#555555")

        image_ax = fig.add_subplot(grid[1])
        image_ax.imshow(score_image)
        image_ax.set_xticks([])
        image_ax.set_yticks([])
        for spine in image_ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor("#D9DCE5")

        info_ax = fig.add_subplot(grid[2])
        info_ax.axis("off")
        info_ax.text(0.02, 0.5, "Public Score: 0.951826", fontsize=12, color="#1F4E79", bbox=dict(boxstyle="round,pad=0.4", fc="#EAF3FF", ec="#BBD7F0"))
        info_ax.text(0.38, 0.5, "Private Score: 0.928489", fontsize=12, color="#7A3E00", bbox=dict(boxstyle="round,pad=0.4", fc="#FFF1E5", ec="#F0C9A4"))

        fig.tight_layout()
        save_figure(report_dir, artifacts_dir, "kaggle_score_proof_pretty.png", fig)
        plt.close(fig)

    if rank_path.exists():
        rank_image = plt.imread(rank_path)
        fig = plt.figure(figsize=(13, 4.6), facecolor="#F6F7FB")
        grid = fig.add_gridspec(3, 1, height_ratios=[0.2, 0.5, 0.3])

        title_ax = fig.add_subplot(grid[0])
        title_ax.axis("off")
        title_ax.text(0.02, 0.55, "Leaderboard 排名截图", fontsize=18, fontweight="bold")
        title_ax.text(0.02, 0.12, "用于辅助说明最终大致排名位置。", fontsize=10, color="#555555")

        image_ax = fig.add_subplot(grid[1])
        image_ax.imshow(rank_image)
        image_ax.set_xticks([])
        image_ax.set_yticks([])
        for spine in image_ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor("#D9DCE5")

        info_ax = fig.add_subplot(grid[2])
        info_ax.axis("off")
        info_ax.text(0.02, 0.5, "综合排名约 300 名", fontsize=12, color="#165D31", bbox=dict(boxstyle="round,pad=0.45", fc="#EAF7EE", ec="#B7DFC4"))
        info_ax.text(0.34, 0.5, "截图中对应分数: 0.928682", fontsize=12, color="#5B4B8A", bbox=dict(boxstyle="round,pad=0.45", fc="#F1ECFF", ec="#D7CBFF"))

        fig.tight_layout()
        save_figure(report_dir, artifacts_dir, "leaderboard_rank_pretty.png", fig)
        plt.close(fig)


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    artifacts_dir = Path(args.artifacts_dir)
    report_dir = Path(args.report_dir)
    latest_run = load_json(Path(args.latest_run))
    latest_metrics_dir = artifacts_dir / "metrics"
    latest_predictions_dir = artifacts_dir / "predictions"

    random_state = int(latest_run.get("random_state", 42))
    max_rows = int(latest_run.get("max_rows", 12000))
    plot_sample_size = int(latest_run.get("plot_sample_size", 2500))
    max_missing_rate = float(latest_run.get("max_missing_rate", 0.995))
    feature_profile = str(latest_run.get("feature_profile", "stable"))
    best_model_name = str(latest_run.get("best_model", "tree_blend"))
    best_threshold = float(latest_run.get("best_threshold", 0.5))
    holdout_size = float(latest_run.get("holdout_size", 0.2))

    print(f"[figures] loading data from {data_dir}")
    train_df, test_df, _sample_submission, data_source_metadata = load_competition_data_bundle(data_dir)
    train_df = maybe_sample(train_df, max_rows=max_rows, random_state=random_state)
    valid_raw_df = split_validation_raw(train_df, holdout_size=holdout_size, random_state=random_state)

    print(f"[figures] train shape={train_df.shape} test shape={test_df.shape}")
    generate_eda_overview(train_df, report_dir, artifacts_dir)
    generate_temporal_patterns(train_df, report_dir, artifacts_dir)

    train_x, train_y, _test_x, _test_ids, preprocess_summary = prepare_feature_matrices(
        train_df,
        test_df,
        max_missing_rate=max_missing_rate,
        feature_profile=feature_profile,
    )
    generate_dimension_reduction(
        train_x,
        train_y,
        report_dir,
        artifacts_dir,
        sample_size=plot_sample_size,
        random_state=random_state,
    )

    data_profile = load_json(latest_metrics_dir / "data_profile.json")
    if not data_profile:
        feature_only = train_df.drop(columns=["isFraud"], errors="ignore")
        numeric_columns = feature_only.select_dtypes(include=[np.number]).shape[1]
        categorical_columns = feature_only.shape[1] - numeric_columns
        data_profile = {
            "feature_columns": int(feature_only.shape[1]),
            "numeric_columns": int(numeric_columns),
            "categorical_columns": int(categorical_columns),
            "data_layout": data_source_metadata.get("layout"),
        }

    importance_df = load_metric_frame(latest_metrics_dir / "top_features.csv")
    metrics_df = load_metric_frame(latest_metrics_dir / "model_comparison.csv")
    cv_summary_df = load_metric_frame(latest_metrics_dir / "cross_validation_summary.csv")
    validation_df = load_metric_frame(latest_predictions_dir / "model_validation_predictions.csv")
    generate_proof_showcase_figures(get_repo_root(), report_dir, artifacts_dir)

    if not importance_df.empty:
        generate_feature_engineering_overview(
            importance_df,
            preprocess_summary,
            data_profile,
            report_dir,
            artifacts_dir,
        )
    if not metrics_df.empty:
        generate_model_diagnostics(
            metrics_df,
            cv_summary_df,
            validation_df,
            best_model_name,
            report_dir,
            artifacts_dir,
        )
        generate_model_score_correlation(validation_df, report_dir, artifacts_dir)
        generate_roc_pr_curves(metrics_df, validation_df, report_dir, artifacts_dir)
        generate_threshold_analysis(validation_df, best_model_name, best_threshold, report_dir, artifacts_dir)
        generate_error_analysis(valid_raw_df, validation_df, best_model_name, best_threshold, report_dir, artifacts_dir)

    print("[figures] report figures refreshed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
