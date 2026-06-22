from __future__ import annotations

import random
import string
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import multivariate_normal

from .schema import ColumnSchema, ColumnType, DataSchema


@dataclass
class GeneratorConfig:
    random_seed: int = 42
    preserve_correlation: bool = True
    noise_scale: float = 0.01
    sample_with_replacement: bool = False


class SyntheticDataGenerator:
    def __init__(
        self,
        schema: Optional[DataSchema] = None,
        config: Optional[GeneratorConfig] = None,
    ) -> None:
        self.schema = schema
        self.config = config or GeneratorConfig()
        self._rng = np.random.default_rng(self.config.random_seed)
        random.seed(self.config.random_seed)

    def fit(self, df: pd.DataFrame, schema: Optional[DataSchema] = None) -> None:
        if schema is not None:
            self.schema = schema
        if self.schema is None:
            from .schema import SchemaInferrer

            inferrer = SchemaInferrer()
            self.schema = inferrer.infer(df)
        self._original_df = df.copy()

    def generate(self, n_samples: int) -> pd.DataFrame:
        if self.schema is None:
            raise ValueError("Schema not set. Call fit() first or provide schema.")

        np.random.seed(self.config.random_seed)
        random.seed(self.config.random_seed)

        data: Dict[str, np.ndarray] = {}

        numeric_cols = self.schema.get_columns_by_type(ColumnType.NUMERIC)
        if numeric_cols and self.config.preserve_correlation:
            self._generate_correlated_numeric(data, n_samples, numeric_cols)
        else:
            for col in numeric_cols:
                data[col.name] = self._generate_numeric(n_samples, col)

        for col in self.schema.columns:
            if col.column_type == ColumnType.NUMERIC:
                continue
            if col.column_type == ColumnType.CATEGORICAL or col.column_type == ColumnType.ORDINAL:
                data[col.name] = self._generate_categorical(n_samples, col)
            elif col.column_type == ColumnType.BOOLEAN:
                data[col.name] = self._generate_boolean(n_samples, col)
            elif col.column_type == ColumnType.DATETIME:
                data[col.name] = self._generate_datetime(n_samples, col)
            elif col.column_type == ColumnType.TEXT:
                data[col.name] = self._generate_text(n_samples, col)

        ordered_cols = [c.name for c in self.schema.columns]
        result_df = pd.DataFrame({col: data[col] for col in ordered_cols})

        for col in self.schema.columns:
            if col.nullable and col.missing_ratio > 0:
                mask = np.random.random(n_samples) < col.missing_ratio
                result_df.loc[mask, col.name] = np.nan

        if self._original_df is not None:
            for col in ordered_cols:
                if col in self._original_df.columns:
                    try:
                        orig_dtype = self._original_df[col].dtype
                        if pd.api.types.is_integer_dtype(orig_dtype):
                            result_df[col] = result_df[col].astype("Int64")
                            result_df[col] = result_df[col].astype(orig_dtype)
                        elif pd.api.types.is_bool_dtype(orig_dtype):
                            result_df[col] = result_df[col].astype(bool)
                    except Exception:
                        pass

        return result_df

    def _generate_correlated_numeric(
        self, data: Dict[str, np.ndarray], n_samples: int, numeric_cols: List[ColumnSchema]
    ) -> None:
        col_names = [c.name for c in numeric_cols]
        n_cols = len(col_names)

        means = []
        stds = []
        for col in numeric_cols:
            means.append(col.stats.get("mean", 0.0) or 0.0)
            stds.append(col.stats.get("std", 1.0) or 1.0)

        corr_matrix = np.eye(n_cols)
        if self.schema and self.schema.correlation_matrix:
            for i, col_i in enumerate(col_names):
                for j, col_j in enumerate(col_names):
                    if col_i in self.schema.correlation_matrix and col_j in self.schema.correlation_matrix[col_i]:
                        corr_matrix[i, j] = self.schema.correlation_matrix[col_i][col_j]

        cov_matrix = np.outer(stds, stds) * corr_matrix
        cov_matrix = (cov_matrix + cov_matrix.T) / 2
        cov_matrix += np.eye(n_cols) * 1e-8

        try:
            samples = multivariate_normal.rvs(
                mean=means, cov=cov_matrix, size=n_samples, random_state=self.config.random_seed
            )
        except Exception:
            samples = np.zeros((n_samples, n_cols))
            for i in range(n_cols):
                samples[:, i] = self._rng.normal(means[i], stds[i], n_samples)

        for idx, col in enumerate(numeric_cols):
            values = samples[:, idx]
            col_min = col.stats.get("min")
            col_max = col.stats.get("max")
            if col_min is not None:
                values = np.maximum(values, col_min)
            if col_max is not None:
                values = np.minimum(values, col_max)

            if self._original_df is not None and self.config.sample_with_replacement:
                original_values = self._original_df[col.name].dropna().values
                if len(original_values) > 0:
                    values = np.random.choice(original_values, n_samples, replace=True)

            if np.issubdtype(self._original_df[col.name].dtype, np.integer) if self._original_df is not None else False:
                values = np.round(values).astype(int)

            data[col.name] = values

    def _generate_numeric(self, n_samples: int, col: ColumnSchema) -> np.ndarray:
        mean = col.stats.get("mean", 0.0) or 0.0
        std = col.stats.get("std", 1.0) or 1.0
        col_min = col.stats.get("min")
        col_max = col.stats.get("max")

        values = self._rng.normal(mean, std, n_samples)

        if col_min is not None:
            values = np.maximum(values, col_min)
        if col_max is not None:
            values = np.minimum(values, col_max)

        if self._original_df is not None:
            if np.issubdtype(self._original_df[col.name].dtype, np.integer):
                values = np.round(values).astype(int)

        return values

    def _generate_categorical(self, n_samples: int, col: ColumnSchema) -> np.ndarray:
        categories = col.stats.get("categories", [])
        probabilities = col.stats.get("probabilities", [])

        if not categories:
            return np.array([f"cat_{i}" for i in self._rng.integers(0, 10, n_samples)], dtype=object)

        if len(probabilities) != len(categories):
            probabilities = [1.0 / len(categories)] * len(categories)

        if self._original_df is not None and self.config.sample_with_replacement:
            original_values = self._original_df[col.name].dropna().values
            if len(original_values) > 0:
                return np.random.choice(original_values, n_samples, replace=True)

        if self._original_df is not None:
            original_values = self._original_df[col.name].dropna().values
            if len(original_values) > 0 and pd.api.types.is_numeric_dtype(original_values):
                categories = [type(original_values[0])(c) for c in categories]

        return np.random.choice(categories, n_samples, p=probabilities)

    def _generate_boolean(self, n_samples: int, col: ColumnSchema) -> np.ndarray:
        mode_freq = col.stats.get("mode_frequency", 0.5)
        mode = col.stats.get("mode", "True")
        prob_true = float(mode_freq) if str(mode).lower() in ("true", "1", "yes") else (1.0 - float(mode_freq))
        return self._rng.random(n_samples) < prob_true

    def _generate_datetime(self, n_samples: int, col: ColumnSchema) -> np.ndarray:
        min_str = col.stats.get("min")
        max_str = col.stats.get("max")

        if min_str and max_str:
            try:
                min_dt = pd.to_datetime(min_str)
                max_dt = pd.to_datetime(max_str)
                min_ts = min_dt.timestamp()
                max_ts = max_dt.timestamp()

                if min_ts == max_ts:
                    return np.array([min_dt] * n_samples, dtype="datetime64[ns]")

                timestamps = self._rng.uniform(min_ts, max_ts, n_samples)
                return pd.to_datetime(timestamps, unit="s").values
            except Exception:
                pass

        base = pd.Timestamp.now()
        offsets = self._rng.integers(-365 * 86400, 365 * 86400, n_samples)
        return pd.to_datetime([base + pd.Timedelta(seconds=int(o)) for o in offsets]).values

    def _generate_text(self, n_samples: int, col: ColumnSchema) -> np.ndarray:
        avg_len = int(col.stats.get("avg_length", 10) or 10)
        min_len = int(col.stats.get("min_length", 3) or 3)
        max_len = int(col.stats.get("max_length", 50) or 50)

        if self._original_df is not None and self.config.sample_with_replacement:
            original_values = self._original_df[col.name].dropna().values
            if len(original_values) > 0:
                return np.random.choice(original_values, n_samples, replace=True)

        def random_word(length: int) -> str:
            letters = string.ascii_lowercase + " "
            return "".join(random.choice(letters) for _ in range(length)).strip()

        lengths = self._rng.integers(min_len, max_len + 1, n_samples)
        return np.array([random_word(int(l)) for l in lengths], dtype=object)

    def generate_and_validate(
        self, n_samples: int, original_df: pd.DataFrame
    ) -> Dict[str, Any]:
        synthetic_df = self.generate(n_samples)

        validation = {
            "n_samples": len(synthetic_df),
            "n_columns": len(synthetic_df.columns),
            "column_match": list(synthetic_df.columns) == list(original_df.columns),
            "statistical_summary": self._compare_statistics(original_df, synthetic_df),
            "correlation_similarity": self._compare_correlations(original_df, synthetic_df),
        }

        return {"data": synthetic_df, "validation": validation}

    def _compare_statistics(
        self, original: pd.DataFrame, synthetic: pd.DataFrame
    ) -> Dict[str, Dict[str, float]]:
        result: Dict[str, Dict[str, float]] = {}
        numeric_cols = original.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            orig_stats = {
                "mean": float(original[col].mean()) if original[col].notna().any() else 0.0,
                "std": float(original[col].std()) if original[col].notna().sum() > 1 else 0.0,
            }
            synth_stats = {
                "mean": float(synthetic[col].mean()) if synthetic[col].notna().any() else 0.0,
                "std": float(synthetic[col].std()) if synthetic[col].notna().sum() > 1 else 0.0,
            }
            result[col] = {
                "original_mean": orig_stats["mean"],
                "synthetic_mean": synth_stats["mean"],
                "mean_abs_error": abs(orig_stats["mean"] - synth_stats["mean"]),
                "original_std": orig_stats["std"],
                "synthetic_std": synth_stats["std"],
                "std_abs_error": abs(orig_stats["std"] - synth_stats["std"]),
            }

        return result

    def _compare_correlations(
        self, original: pd.DataFrame, synthetic: pd.DataFrame
    ) -> float:
        numeric_cols = original.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return 1.0

        orig_corr = original[numeric_cols].corr().values
        synth_corr = synthetic[numeric_cols].corr().values

        mask = ~np.isnan(orig_corr) & ~np.isnan(synth_corr)
        if mask.sum() == 0:
            return 0.0

        diff = np.abs(orig_corr[mask] - synth_corr[mask])
        return float(1.0 - np.mean(diff))
