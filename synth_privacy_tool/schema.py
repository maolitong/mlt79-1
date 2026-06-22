from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd


class ColumnType(str, Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    TEXT = "text"


@dataclass
class ColumnSchema:
    name: str
    column_type: ColumnType
    nullable: bool = False
    missing_ratio: float = 0.0
    n_unique: int = 0
    stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["column_type"] = self.column_type.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColumnSchema":
        data = dict(data)
        data["column_type"] = ColumnType(data["column_type"])
        return cls(**data)


@dataclass
class DataSchema:
    columns: List[ColumnSchema] = field(default_factory=list)
    row_count: int = 0
    col_count: int = 0
    correlation_matrix: Optional[Dict[str, Dict[str, float]]] = None

    def get_column(self, name: str) -> Optional[ColumnSchema]:
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def get_columns_by_type(self, col_type: ColumnType) -> List[ColumnSchema]:
        return [c for c in self.columns if c.column_type == col_type]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "columns": [c.to_dict() for c in self.columns],
            "row_count": self.row_count,
            "col_count": self.col_count,
            "correlation_matrix": self.correlation_matrix,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DataSchema":
        return cls(
            columns=[ColumnSchema.from_dict(c) for c in data["columns"]],
            row_count=data["row_count"],
            col_count=data["col_count"],
            correlation_matrix=data.get("correlation_matrix"),
        )

    @classmethod
    def from_json(cls, json_str: str) -> "DataSchema":
        return cls.from_dict(json.loads(json_str))


class SchemaInferrer:
    def __init__(
        self,
        categorical_threshold: int = 20,
        datetime_formats: Optional[List[str]] = None,
    ) -> None:
        self.categorical_threshold = categorical_threshold
        self.datetime_formats = datetime_formats or [
            "%Y-%m-%d",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d",
            "%d/%m/%Y",
            "%m/%d/%Y",
        ]

    def infer(self, df: pd.DataFrame, compute_correlation: bool = True) -> DataSchema:
        columns: List[ColumnSchema] = []

        for col_name in df.columns:
            col_schema = self._infer_column(df[col_name], col_name)
            columns.append(col_schema)

        schema = DataSchema(
            columns=columns,
            row_count=len(df),
            col_count=len(df.columns),
        )

        if compute_correlation:
            schema.correlation_matrix = self._compute_correlation(df, columns)

        return schema

    def _infer_column(self, series: pd.Series, name: str) -> ColumnSchema:
        nullable = bool(series.isna().any())
        missing_ratio = float(series.isna().mean())
        n_unique = int(series.nunique(dropna=True))

        col_type = self._detect_type(series)
        stats = self._compute_stats(series, col_type)

        return ColumnSchema(
            name=name,
            column_type=col_type,
            nullable=nullable,
            missing_ratio=missing_ratio,
            n_unique=n_unique,
            stats=stats,
        )

    def _detect_type(self, series: pd.Series) -> ColumnType:
        non_null = series.dropna()

        if len(non_null) == 0:
            return ColumnType.TEXT

        dtype = non_null.dtype

        if pd.api.types.is_bool_dtype(dtype):
            return ColumnType.BOOLEAN

        if pd.api.types.is_numeric_dtype(dtype):
            unique_vals = non_null.nunique()
            if unique_vals == 2 and set(non_null.unique()).issubset({0, 1, True, False}):
                return ColumnType.BOOLEAN
            return ColumnType.NUMERIC

        if pd.api.types.is_datetime64_any_dtype(dtype):
            return ColumnType.DATETIME

        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            if self._is_datetime_string(non_null):
                return ColumnType.DATETIME

            unique_ratio = non_null.nunique() / len(non_null)
            if non_null.nunique() <= self.categorical_threshold or unique_ratio < 0.05:
                return ColumnType.CATEGORICAL

            return ColumnType.TEXT

        return ColumnType.TEXT

    def _is_datetime_string(self, series: pd.Series) -> bool:
        sample = series.astype(str).head(min(50, len(series)))
        parsed_count = 0
        for val in sample:
            for fmt in self.datetime_formats:
                try:
                    pd.to_datetime(val, format=fmt)
                    parsed_count += 1
                    break
                except (ValueError, TypeError):
                    continue
        return parsed_count / len(sample) >= 0.8

    def _compute_stats(self, series: pd.Series, col_type: ColumnType) -> Dict[str, Any]:
        non_null = series.dropna()
        stats: Dict[str, Any] = {}

        if col_type == ColumnType.NUMERIC:
            stats["mean"] = float(non_null.mean()) if len(non_null) > 0 else None
            stats["std"] = float(non_null.std()) if len(non_null) > 1 else None
            stats["min"] = float(non_null.min()) if len(non_null) > 0 else None
            stats["max"] = float(non_null.max()) if len(non_null) > 0 else None
            stats["median"] = float(non_null.median()) if len(non_null) > 0 else None
            try:
                stats["skewness"] = float(non_null.skew()) if len(non_null) > 2 else None
                stats["kurtosis"] = float(non_null.kurtosis()) if len(non_null) > 3 else None
            except Exception:
                stats["skewness"] = None
                stats["kurtosis"] = None
            stats["quantiles"] = {
                str(q): float(non_null.quantile(q)) if len(non_null) > 0 else None
                for q in [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
            }

        elif col_type in (ColumnType.CATEGORICAL, ColumnType.ORDINAL, ColumnType.BOOLEAN):
            value_counts = non_null.value_counts(normalize=True)
            stats["categories"] = list(value_counts.index.astype(str))
            stats["probabilities"] = [float(p) for p in value_counts.values]
            stats["mode"] = str(non_null.mode().iloc[0]) if len(non_null) > 0 else None
            stats["mode_frequency"] = float(value_counts.iloc[0]) if len(value_counts) > 0 else None

        elif col_type == ColumnType.DATETIME:
            try:
                dt_series = pd.to_datetime(non_null, errors="coerce").dropna()
                if len(dt_series) > 0:
                    stats["min"] = dt_series.min().isoformat()
                    stats["max"] = dt_series.max().isoformat()
                    stats["n_unique"] = int(dt_series.nunique())
                else:
                    stats["min"] = None
                    stats["max"] = None
                    stats["n_unique"] = 0
            except Exception:
                stats["min"] = None
                stats["max"] = None
                stats["n_unique"] = 0

        elif col_type == ColumnType.TEXT:
            lengths = non_null.astype(str).str.len()
            stats["avg_length"] = float(lengths.mean()) if len(lengths) > 0 else None
            stats["min_length"] = int(lengths.min()) if len(lengths) > 0 else None
            stats["max_length"] = int(lengths.max()) if len(lengths) > 0 else None

        return stats

    def _compute_correlation(
        self, df: pd.DataFrame, columns: List[ColumnSchema]
    ) -> Dict[str, Dict[str, float]]:
        numeric_cols = [c.name for c in columns if c.column_type == ColumnType.NUMERIC]

        if len(numeric_cols) < 2:
            return {}

        corr_df = df[numeric_cols].corr()
        result: Dict[str, Dict[str, float]] = {}
        for col in numeric_cols:
            result[col] = {}
            for other in numeric_cols:
                val = corr_df.loc[col, other]
                result[col][other] = float(val) if not pd.isna(val) else 0.0

        return result

    def save_schema(self, schema: DataSchema, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(schema.to_json())

    def load_schema(self, path: str) -> DataSchema:
        with open(path, "r", encoding="utf-8") as f:
            return DataSchema.from_json(f.read())
