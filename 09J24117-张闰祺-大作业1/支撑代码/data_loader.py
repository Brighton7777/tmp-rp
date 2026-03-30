from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype, is_object_dtype


READ_CSV_KWARGS = {
    "low_memory": False,
}


def _serialize_path(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path)


def _build_load_metadata(
    *,
    data_dir: Path,
    layout: str,
    train_sources: list[Path],
    test_sources: list[Path],
    sample_submission_path: Path | None,
    identity_joined: bool,
) -> dict[str, object]:
    return {
        "data_dir": str(data_dir),
        "layout": layout,
        "train_sources": [_serialize_path(path) for path in train_sources],
        "test_sources": [_serialize_path(path) for path in test_sources],
        "sample_submission_path": _serialize_path(sample_submission_path),
        "sample_submission_available": bool(sample_submission_path and sample_submission_path.exists()),
        "identity_joined": bool(identity_joined),
    }


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for column in df.columns:
        normalized = str(column).strip().replace("-", "_")
        renamed[column] = normalized
    return df.rename(columns=renamed)


def _optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    optimized = df
    for column in optimized.columns:
        series = optimized[column]
        if is_integer_dtype(series):
            optimized[column] = pd.to_numeric(series, downcast="integer")
        elif is_float_dtype(series):
            optimized[column] = pd.to_numeric(series, downcast="float")
        elif is_object_dtype(series):
            optimized[column] = series.astype("category")
    return optimized


def _read_csv(path: Path) -> pd.DataFrame:
    return _optimize_dtypes(_normalize_columns(pd.read_csv(path, **READ_CSV_KWARGS)))


def _first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _expected_layout_paths(data_dir: Path) -> list[Path]:
    return [
        data_dir / "train.csv",
        data_dir / "test.csv",
        data_dir / "sample_submission.csv",
        data_dir / "train" / "train_transaction.csv",
        data_dir / "train" / "train_identity.csv",
        data_dir / "test" / "test_transaction.csv",
        data_dir / "test" / "test_identity.csv",
        data_dir / "train_transaction.csv",
        data_dir / "train_identity.csv",
        data_dir / "test_transaction.csv",
        data_dir / "test_identity.csv",
    ]


def _load_direct_layout(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict[str, object]] | None:
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        return None

    sample_submission_path = data_dir / "sample_submission.csv"
    sample_submission = pd.read_csv(sample_submission_path, **READ_CSV_KWARGS) if sample_submission_path.exists() else None
    metadata = _build_load_metadata(
        data_dir=data_dir,
        layout="direct_train_test_csv",
        train_sources=[train_path],
        test_sources=[test_path],
        sample_submission_path=sample_submission_path if sample_submission_path.exists() else None,
        identity_joined=False,
    )
    return _read_csv(train_path), _read_csv(test_path), sample_submission, metadata


def _load_split_layout(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict[str, object]] | None:
    train_transaction_path = _first_existing([
        data_dir / "train" / "train_transaction.csv",
        data_dir / "train_transaction.csv",
    ])
    train_identity_path = _first_existing([
        data_dir / "train" / "train_identity.csv",
        data_dir / "train_identity.csv",
    ])
    test_transaction_path = _first_existing([
        data_dir / "test" / "test_transaction.csv",
        data_dir / "test_transaction.csv",
    ])
    test_identity_path = _first_existing([
        data_dir / "test" / "test_identity.csv",
        data_dir / "test_identity.csv",
    ])

    if not train_transaction_path or not test_transaction_path:
        return None

    train_transaction = _read_csv(train_transaction_path)
    test_transaction = _read_csv(test_transaction_path)

    if train_identity_path and test_identity_path:
        train_identity = _read_csv(train_identity_path)
        test_identity = _read_csv(test_identity_path)
        train = train_transaction.merge(train_identity, on="TransactionID", how="left")
        test = test_transaction.merge(test_identity, on="TransactionID", how="left")
    else:
        train = train_transaction
        test = test_transaction

    sample_submission_path = data_dir / "sample_submission.csv"
    sample_submission = pd.read_csv(sample_submission_path, **READ_CSV_KWARGS) if sample_submission_path.exists() else None
    metadata = _build_load_metadata(
        data_dir=data_dir,
        layout="split_transaction_identity" if train_identity_path and test_identity_path else "split_transaction_only",
        train_sources=[path for path in [train_transaction_path, train_identity_path] if path is not None],
        test_sources=[path for path in [test_transaction_path, test_identity_path] if path is not None],
        sample_submission_path=sample_submission_path if sample_submission_path.exists() else None,
        identity_joined=bool(train_identity_path and test_identity_path),
    )
    return train, test, sample_submission, metadata


def load_competition_data_bundle(
    data_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict[str, object]]:
    root = Path(data_dir)
    for loader in (_load_direct_layout, _load_split_layout):
        loaded = loader(root)
        if loaded is not None:
            return loaded

    checked_paths = "、".join(str(path) for path in _expected_layout_paths(root))
    raise FileNotFoundError(
        "未找到可识别的数据布局。请提供 `data/train.csv` + `data/test.csv`，"
        "或 IEEE 原始拆分文件 `train_transaction.csv` / `train_identity.csv` / `test_transaction.csv` / `test_identity.csv`。"
        f"已检查路径：{checked_paths}。"
    )


def load_competition_data(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    train_df, test_df, sample_submission, _metadata = load_competition_data_bundle(data_dir)
    return train_df, test_df, sample_submission
