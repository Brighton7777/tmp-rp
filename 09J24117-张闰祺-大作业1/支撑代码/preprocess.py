from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_categorical_dtype, is_numeric_dtype, is_object_dtype


ID_COLUMN = "TransactionID"
TARGET_COLUMN = "isFraud"
DEFAULT_MAX_MISSING_RATE = 0.995
DEFAULT_FREQ_COLUMNS = (
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
)


DEFAULT_GROUP_AGGREGATION_SPECS = (
    ("card1", "TransactionAmt_log1p"),
    ("card_addr_uid", "TransactionAmt_log1p"),
    ("card_uid", "TransactionAmt_log1p"),
    ("addr1", "TransactionAmt_log1p"),
    ("P_emaildomain", "TransactionAmt_log1p"),
    ("card1", "row_missing_count"),
)


DEFAULT_GROUP_NUNIQUE_SPECS = (
    ("card1", "addr1"),
    ("card1", "P_emaildomain"),
    ("card_uid", "P_emaildomain"),
    ("card_uid", "DeviceInfo"),
    ("card_addr_uid", "P_emaildomain"),
    ("addr1", "card1"),
)


DEFAULT_TEMPORAL_ACTIVITY_COLUMNS = (
    "card_uid",
    "card_addr_uid",
    "addr1",
    "P_emaildomain",
)


def _stringify_with_missing(series: pd.Series, missing_value: str = "missing") -> pd.Series:
    return series.astype("string").fillna(missing_value).astype(str)




def _normalize_group_key(series: pd.Series) -> pd.Series:
    if is_object_dtype(series.dtype) or is_categorical_dtype(series.dtype) or is_bool_dtype(series.dtype):
        return _stringify_with_missing(series, missing_value="__MISSING__")
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.fillna(-1).astype("float32")


def _safe_feature_name(name: str) -> str:
    return str(name).replace(" ", "_").replace("-", "_")


def _build_group_aggregation_features(
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    specs: tuple[tuple[str, str], ...] = DEFAULT_GROUP_AGGREGATION_SPECS,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    combined_length = len(train_x) + len(test_x)
    added_columns: list[str] = []
    combined_feature_map: dict[str, pd.Series] = {}

    for key_column, value_column in specs:
        if key_column not in train_x.columns and key_column not in test_x.columns:
            continue
        if value_column not in train_x.columns and value_column not in test_x.columns:
            continue

        train_key = _get_series(train_x, key_column, len(train_x))
        test_key = _get_series(test_x, key_column, len(test_x))
        train_value = pd.to_numeric(_get_series(train_x, value_column, len(train_x)), errors="coerce")
        test_value = pd.to_numeric(_get_series(test_x, value_column, len(test_x)), errors="coerce")

        combined_key = pd.concat([train_key, test_key], axis=0, ignore_index=True)
        combined_value = pd.concat([train_value, test_value], axis=0, ignore_index=True).fillna(0.0).astype("float32")
        normalized_key = _normalize_group_key(combined_key)
        grouped = pd.DataFrame({"key": normalized_key, "value": combined_value})
        grouped_stats = grouped.groupby("key", observed=True)["value"].agg(["count", "mean", "std"])

        feature_prefix = f"{_safe_feature_name(key_column)}_{_safe_feature_name(value_column)}"
        count_feature = f"{feature_prefix}_group_count"
        mean_feature = f"{feature_prefix}_group_mean"
        zscore_feature = f"{feature_prefix}_group_zscore"

        group_count = normalized_key.map(grouped_stats["count"]).fillna(0).astype("float32")
        group_mean = normalized_key.map(grouped_stats["mean"]).fillna(0.0).astype("float32")
        group_std = normalized_key.map(grouped_stats["std"]).fillna(0.0).astype("float32")
        group_zscore = ((combined_value - group_mean) / (group_std + 1e-3)).astype("float32")

        combined_feature_map[count_feature] = group_count
        combined_feature_map[mean_feature] = group_mean
        combined_feature_map[zscore_feature] = group_zscore
        added_columns.extend([count_feature, mean_feature, zscore_feature])

    if not combined_feature_map:
        return train_x, test_x, []

    combined_features = pd.DataFrame(combined_feature_map, index=range(combined_length))
    train_features = combined_features.iloc[: len(train_x)].reset_index(drop=True)
    test_features = combined_features.iloc[len(train_x):].reset_index(drop=True)
    train_augmented = pd.concat([train_x.reset_index(drop=True), train_features], axis=1)
    test_augmented = pd.concat([test_x.reset_index(drop=True), test_features], axis=1)
    return train_augmented, test_augmented, sorted(set(added_columns))


def _build_group_nunique_features(
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    specs: tuple[tuple[str, str], ...] = DEFAULT_GROUP_NUNIQUE_SPECS,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    combined_length = len(train_x) + len(test_x)
    added_columns: list[str] = []
    combined_feature_map: dict[str, pd.Series] = {}

    for key_column, value_column in specs:
        if key_column not in train_x.columns and key_column not in test_x.columns:
            continue
        if value_column not in train_x.columns and value_column not in test_x.columns:
            continue

        train_key = _get_series(train_x, key_column, len(train_x))
        test_key = _get_series(test_x, key_column, len(test_x))
        train_value = _get_series(train_x, value_column, len(train_x))
        test_value = _get_series(test_x, value_column, len(test_x))

        combined_key = _normalize_group_key(pd.concat([train_key, test_key], axis=0, ignore_index=True))
        combined_value = _stringify_with_missing(pd.concat([train_value, test_value], axis=0, ignore_index=True), missing_value="__MISSING__")
        grouped = pd.DataFrame({"key": combined_key, "value": combined_value})
        nunique_series = grouped.groupby("key", observed=True)["value"].nunique(dropna=False)

        feature_name = f"{_safe_feature_name(key_column)}_{_safe_feature_name(value_column)}_group_nunique"
        combined_feature_map[feature_name] = combined_key.map(nunique_series).fillna(0).astype("float32")
        added_columns.append(feature_name)

    if not combined_feature_map:
        return train_x, test_x, []

    combined_features = pd.DataFrame(combined_feature_map, index=range(combined_length))
    train_features = combined_features.iloc[: len(train_x)].reset_index(drop=True)
    test_features = combined_features.iloc[len(train_x):].reset_index(drop=True)
    train_augmented = pd.concat([train_x.reset_index(drop=True), train_features], axis=1)
    test_augmented = pd.concat([test_x.reset_index(drop=True), test_features], axis=1)
    return train_augmented, test_augmented, sorted(set(added_columns))


def _build_group_temporal_features(
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    key_columns: tuple[str, ...] = DEFAULT_TEMPORAL_ACTIVITY_COLUMNS,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    required_columns = {"TransactionDT_day", "TransactionDT_hour_of_day", "TransactionDT_is_weekend"}
    available_columns = set(train_x.columns) | set(test_x.columns)
    if not required_columns.issubset(available_columns):
        return train_x, test_x, []

    combined_length = len(train_x) + len(test_x)
    combined_day = pd.to_numeric(
        pd.concat(
            [
                _get_series(train_x, "TransactionDT_day", len(train_x)),
                _get_series(test_x, "TransactionDT_day", len(test_x)),
            ],
            axis=0,
            ignore_index=True,
        ),
        errors="coerce",
    ).fillna(-1).astype("int32")
    combined_hour = pd.to_numeric(
        pd.concat(
            [
                _get_series(train_x, "TransactionDT_hour_of_day", len(train_x)),
                _get_series(test_x, "TransactionDT_hour_of_day", len(test_x)),
            ],
            axis=0,
            ignore_index=True,
        ),
        errors="coerce",
    ).fillna(0.0).astype("float32")
    combined_weekend = pd.to_numeric(
        pd.concat(
            [
                _get_series(train_x, "TransactionDT_is_weekend", len(train_x)),
                _get_series(test_x, "TransactionDT_is_weekend", len(test_x)),
            ],
            axis=0,
            ignore_index=True,
        ),
        errors="coerce",
    ).fillna(0.0).astype("float32")

    added_columns: list[str] = []
    combined_feature_map: dict[str, pd.Series] = {}

    for key_column in key_columns:
        if key_column not in train_x.columns and key_column not in test_x.columns:
            continue

        train_key = _get_series(train_x, key_column, len(train_x))
        test_key = _get_series(test_x, key_column, len(test_x))
        combined_key = _normalize_group_key(pd.concat([train_key, test_key], axis=0, ignore_index=True))
        grouped = pd.DataFrame(
            {
                "key": combined_key,
                "day": combined_day,
                "hour": combined_hour,
                "is_weekend": combined_weekend,
            }
        )

        group_count = grouped.groupby("key", observed=True).size()
        group_day_nunique = grouped.loc[grouped["day"] >= 0].groupby("key", observed=True)["day"].nunique(dropna=True)
        group_hour_mean = grouped.groupby("key", observed=True)["hour"].mean()
        group_weekend_rate = grouped.groupby("key", observed=True)["is_weekend"].mean()

        feature_prefix = _safe_feature_name(key_column)
        day_nunique_feature = f"{feature_prefix}_active_day_nunique"
        active_density_feature = f"{feature_prefix}_active_day_density"
        hour_mean_feature = f"{feature_prefix}_hour_mean"
        hour_deviation_feature = f"{feature_prefix}_hour_abs_dev"
        weekend_rate_feature = f"{feature_prefix}_weekend_rate"

        mapped_count = combined_key.map(group_count).fillna(0).astype("float32")
        mapped_day_nunique = combined_key.map(group_day_nunique).fillna(0).astype("float32")
        mapped_hour_mean = combined_key.map(group_hour_mean).fillna(0.0).astype("float32")
        mapped_weekend_rate = combined_key.map(group_weekend_rate).fillna(0.0).astype("float32")
        active_density = np.divide(
            mapped_count,
            mapped_day_nunique + 1.0,
            out=np.zeros_like(mapped_count, dtype="float32"),
            where=(mapped_day_nunique + 1.0) > 0,
        ).astype("float32")
        hour_abs_dev = np.abs(combined_hour - mapped_hour_mean).astype("float32")

        combined_feature_map[day_nunique_feature] = mapped_day_nunique
        combined_feature_map[active_density_feature] = pd.Series(active_density, index=range(combined_length), name=active_density_feature)
        combined_feature_map[hour_mean_feature] = mapped_hour_mean
        combined_feature_map[hour_deviation_feature] = pd.Series(hour_abs_dev, index=range(combined_length), name=hour_deviation_feature)
        combined_feature_map[weekend_rate_feature] = mapped_weekend_rate
        added_columns.extend(
            [
                day_nunique_feature,
                active_density_feature,
                hour_mean_feature,
                hour_deviation_feature,
                weekend_rate_feature,
            ]
        )

    if not combined_feature_map:
        return train_x, test_x, []

    combined_features = pd.DataFrame(combined_feature_map, index=range(combined_length))
    train_features = combined_features.iloc[: len(train_x)].reset_index(drop=True)
    test_features = combined_features.iloc[len(train_x):].reset_index(drop=True)
    train_augmented = pd.concat([train_x.reset_index(drop=True), train_features], axis=1)
    test_augmented = pd.concat([test_x.reset_index(drop=True), test_features], axis=1)
    return train_augmented, test_augmented, sorted(set(added_columns))


def _build_combo_feature(df: pd.DataFrame, columns: tuple[str, ...], output_column: str) -> None:
    if not all(column in df.columns for column in columns):
        return
    combo = df[list(columns)].apply(_stringify_with_missing).agg("_".join, axis=1)
    df[output_column] = combo


def derive_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    features = df.copy()
    added_columns: list[str] = []

    if "TransactionAmt" in features.columns:
        amount = pd.to_numeric(features["TransactionAmt"], errors="coerce")
        safe_amount = amount.clip(lower=0).fillna(0.0)
        features["TransactionAmt_log1p"] = np.log1p(safe_amount).astype("float32")
        features["TransactionAmt_cents"] = np.modf(safe_amount)[0].round(4).astype("float32")
        features["TransactionAmt_is_zero"] = (safe_amount == 0).astype("int8")
        added_columns.extend(["TransactionAmt_log1p", "TransactionAmt_cents", "TransactionAmt_is_zero"])

    if "TransactionDT" in features.columns:
        transaction_dt = pd.to_numeric(features["TransactionDT"], errors="coerce").fillna(0)
        features["TransactionDT_hours"] = (transaction_dt / 3600.0).astype("float32")
        features["TransactionDT_day"] = (transaction_dt // 86400).astype("int32")
        features["TransactionDT_week"] = (transaction_dt // (86400 * 7)).astype("int32")
        features["TransactionDT_hour_of_day"] = ((transaction_dt // 3600) % 24).astype("int8")
        features["TransactionDT_day_of_week"] = ((transaction_dt // 86400) % 7).astype("int8")
        features["TransactionDT_is_weekend"] = (((transaction_dt // 86400) % 7) >= 5).astype("int8")
        added_columns.extend(
            [
                "TransactionDT_hours",
                "TransactionDT_day",
                "TransactionDT_week",
                "TransactionDT_hour_of_day",
                "TransactionDT_day_of_week",
                "TransactionDT_is_weekend",
            ]
        )

    for email_column in ("P_emaildomain", "R_emaildomain"):
        if email_column in features.columns:
            domain = _stringify_with_missing(features[email_column])
            provider_column = f"{email_column}_provider"
            suffix_column = f"{email_column}_suffix"
            features[provider_column] = domain.str.split(".").str[0]
            features[suffix_column] = domain.str.split(".").str[-1]
            added_columns.extend([provider_column, suffix_column])

    if "P_emaildomain" in features.columns and "R_emaildomain" in features.columns:
        features["email_domain_match"] = (
            _stringify_with_missing(features["P_emaildomain"])
            == _stringify_with_missing(features["R_emaildomain"])
        ).astype("int8")
        added_columns.append("email_domain_match")

    _build_combo_feature(features, ("card1", "card2", "card3", "card5"), "card_uid")
    _build_combo_feature(features, ("card1", "addr1"), "card_addr_uid")
    _build_combo_feature(features, ("id_30", "id_31"), "device_browser_uid")
    for combo_column in ("card_uid", "card_addr_uid", "device_browser_uid"):
        if combo_column in features.columns:
            added_columns.append(combo_column)

    row_missing_count = features.isna().sum(axis=1)
    features["row_missing_count"] = row_missing_count.astype("int32")
    features["row_missing_ratio"] = (row_missing_count / max(len(features.columns), 1)).astype("float32")
    added_columns.extend(["row_missing_count", "row_missing_ratio"])
    return features, added_columns


def _get_series(df: pd.DataFrame, column: str, length: int) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series(np.nan, index=range(length), name=column)


def _is_object_like(series: pd.Series) -> bool:
    return bool(is_object_dtype(series.dtype) or is_categorical_dtype(series.dtype) or is_bool_dtype(series.dtype))


def _select_drop_columns(
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    max_missing_rate: float,
) -> tuple[list[str], list[str]]:
    train_missing_rate = train_x.isna().mean()
    high_missing_columns = [
        column
        for column, missing_rate in train_missing_rate.items()
        if missing_rate >= max_missing_rate and column != ID_COLUMN
    ]

    constant_like_columns: list[str] = []
    all_columns = sorted(set(train_x.columns) | set(test_x.columns))
    for column in all_columns:
        if column == ID_COLUMN or column in high_missing_columns:
            continue
        train_col = _get_series(train_x, column, len(train_x))
        test_col = _get_series(test_x, column, len(test_x))
        non_null = pd.concat([train_col, test_col], axis=0, ignore_index=True).dropna()
        if non_null.empty or non_null.nunique(dropna=False) <= 1:
            constant_like_columns.append(column)

    return sorted(set(high_missing_columns)), sorted(set(constant_like_columns))


def _prepare_numeric_column(train_col: pd.Series, test_col: pd.Series) -> tuple[pd.Series, pd.Series]:
    train_numeric = pd.to_numeric(train_col, errors="coerce")
    test_numeric = pd.to_numeric(test_col, errors="coerce")
    combined_numeric = pd.concat([train_numeric, test_numeric], axis=0, ignore_index=True)
    median = combined_numeric.median()
    if pd.isna(median):
        median = 0.0
    train_filled = train_numeric.fillna(median).astype("float32")
    test_filled = test_numeric.fillna(median).astype("float32")
    return train_filled, test_filled


def _prepare_categorical_column(train_col: pd.Series, test_col: pd.Series) -> tuple[pd.Series, pd.Series]:
    combined = pd.concat([train_col, test_col], axis=0, ignore_index=True)
    encoded = pd.factorize(_stringify_with_missing(combined, missing_value="__MISSING__"), sort=False)[0].astype("int32")
    train_encoded = pd.Series(encoded[: len(train_col)], index=train_col.index, name=train_col.name)
    test_encoded = pd.Series(encoded[len(train_col) :], index=test_col.index, name=test_col.name)
    return train_encoded, test_encoded


def _build_frequency_feature(train_col: pd.Series, test_col: pd.Series, feature_name: str) -> tuple[pd.Series, pd.Series]:
    combined = _stringify_with_missing(pd.concat([train_col, test_col], axis=0, ignore_index=True), missing_value="__MISSING__")
    frequency = combined.value_counts(normalize=True)
    train_feature = _stringify_with_missing(train_col, missing_value="__MISSING__").map(frequency).fillna(0.0).astype("float32")
    test_feature = _stringify_with_missing(test_col, missing_value="__MISSING__").map(frequency).fillna(0.0).astype("float32")
    train_feature.name = feature_name
    test_feature.name = feature_name
    return train_feature, test_feature


def prepare_feature_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_missing_rate: float = DEFAULT_MAX_MISSING_RATE,
    feature_profile: str = "stable",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict[str, object]]:
    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(f"训练集缺少标签列 `{TARGET_COLUMN}`。")

    train_y = train_df[TARGET_COLUMN].copy()
    train_x = train_df.drop(columns=[TARGET_COLUMN], errors="ignore").copy()
    test_x = test_df.copy()
    test_ids = test_df[ID_COLUMN].copy() if ID_COLUMN in test_df.columns else pd.Series(range(len(test_df)))

    train_x, added_train_columns = derive_features(train_x)
    test_x, added_test_columns = derive_features(test_x)
    derived_feature_columns = sorted(set(added_train_columns) | set(added_test_columns))

    high_missing_columns, constant_like_columns = _select_drop_columns(train_x, test_x, max_missing_rate=max_missing_rate)
    drop_columns = sorted(set(high_missing_columns) | set(constant_like_columns))
    train_x = train_x.drop(columns=drop_columns, errors="ignore")
    test_x = test_x.drop(columns=drop_columns, errors="ignore")

    normalized_profile = str(feature_profile).strip().lower() or "stable"
    if normalized_profile not in {"stable", "extended"}:
        raise ValueError(f"不支持的 feature_profile: {feature_profile}")

    train_x, test_x, aggregation_feature_columns = _build_group_aggregation_features(train_x, test_x)
    if normalized_profile == "extended":
        train_x, test_x, nunique_feature_columns = _build_group_nunique_features(train_x, test_x)
        train_x, test_x, temporal_feature_columns = _build_group_temporal_features(train_x, test_x)
    else:
        nunique_feature_columns = []
        temporal_feature_columns = []

    all_columns = sorted(set(train_x.columns) | set(test_x.columns))
    object_columns = [
        column
        for column in all_columns
        if _is_object_like(_get_series(train_x, column, len(train_x)))
        or _is_object_like(_get_series(test_x, column, len(test_x)))
    ]

    high_cardinality_numeric_candidates = [
        column
        for column in DEFAULT_FREQ_COLUMNS
        if column in all_columns and column not in object_columns and column != ID_COLUMN
    ]
    frequency_source_columns = [column for column in DEFAULT_FREQ_COLUMNS if column in all_columns and column != ID_COLUMN]
    frequency_feature_sources = sorted(
        set(object_columns) | set(high_cardinality_numeric_candidates) | set(frequency_source_columns)
    )

    processed_train: dict[str, pd.Series] = {}
    processed_test: dict[str, pd.Series] = {}
    for column in all_columns:
        train_col = _get_series(train_x, column, len(train_x))
        test_col = _get_series(test_x, column, len(test_x))
        if column in object_columns:
            prepared_train, prepared_test = _prepare_categorical_column(train_col, test_col)
        else:
            prepared_train, prepared_test = _prepare_numeric_column(train_col, test_col)
        processed_train[column] = prepared_train
        processed_test[column] = prepared_test

    added_frequency_columns: list[str] = []
    for column in frequency_feature_sources:
        train_col = _get_series(train_x, column, len(train_x))
        test_col = _get_series(test_x, column, len(test_x))
        feature_name = f"{column}_freq"
        freq_train, freq_test = _build_frequency_feature(train_col, test_col, feature_name)
        processed_train[feature_name] = freq_train
        processed_test[feature_name] = freq_test
        added_frequency_columns.append(feature_name)

    ordered_columns = all_columns + added_frequency_columns
    train_matrix = pd.DataFrame(processed_train, columns=ordered_columns)
    test_matrix = pd.DataFrame(processed_test, columns=ordered_columns)

    metadata = {
        "derived_feature_columns": derived_feature_columns,
        "derived_feature_count": len(derived_feature_columns),
        "dropped_high_missing_columns": high_missing_columns,
        "dropped_constant_columns": constant_like_columns,
        "dropped_column_count": len(drop_columns),
        "object_columns": sorted(object_columns),
        "object_column_count": len(object_columns),
        "frequency_feature_columns": added_frequency_columns,
        "frequency_feature_count": len(added_frequency_columns),
        "aggregation_feature_columns": sorted(set(aggregation_feature_columns) | set(nunique_feature_columns) | set(temporal_feature_columns)),
        "aggregation_feature_count": len(set(aggregation_feature_columns) | set(nunique_feature_columns) | set(temporal_feature_columns)),
        "feature_profile": normalized_profile,
        "enable_group_nunique": bool(nunique_feature_columns),
        "enable_group_temporal": bool(temporal_feature_columns),
        "nunique_feature_columns": nunique_feature_columns,
        "nunique_feature_count": len(nunique_feature_columns),
        "temporal_feature_columns": temporal_feature_columns,
        "temporal_feature_count": len(temporal_feature_columns),
        "train_feature_count": int(train_matrix.shape[1]),
        "test_feature_count": int(test_matrix.shape[1]),
        "max_missing_rate": float(max_missing_rate),
    }
    return train_matrix, train_y, test_matrix, test_ids, metadata
