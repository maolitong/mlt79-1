from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR


@dataclass
class MLTaskResult:
    task_name: str
    target_column: str
    is_classification: bool
    metrics_original: Dict[str, float] = field(default_factory=dict)
    metrics_synthetic: Dict[str, float] = field(default_factory=dict)
    metric_differences: Dict[str, float] = field(default_factory=dict)
    model_used: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "target_column": self.target_column,
            "is_classification": self.is_classification,
            "model_used": self.model_used,
            "metrics_original": self.metrics_original,
            "metrics_synthetic": self.metrics_synthetic,
            "metric_differences": self.metric_differences,
        }


@dataclass
class UtilityReport:
    statistical_similarity: Dict[str, Any] = field(default_factory=dict)
    ml_task_results: List[MLTaskResult] = field(default_factory=list)
    overall_utility_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_utility_score": self.overall_utility_score,
            "statistical_similarity": self.statistical_similarity,
            "ml_task_results": [r.to_dict() for r in self.ml_task_results],
        }


class UtilityEvaluator:
    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def evaluate(
        self,
        original_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        target_columns: Optional[List[str]] = None,
        run_statistical: bool = True,
        run_ml_tasks: bool = True,
    ) -> UtilityReport:
        report = UtilityReport()

        if run_statistical:
            report.statistical_similarity = self._evaluate_statistical_similarity(
                original_data, synthetic_data
            )

        if run_ml_tasks:
            report.ml_task_results = self._evaluate_ml_tasks(
                original_data, synthetic_data, target_columns
            )

        scores: List[float] = []

        if report.statistical_similarity:
            scores.append(report.statistical_similarity.get("overall_similarity", 0.0))

        for result in report.ml_task_results:
            if result.is_classification:
                orig_acc = result.metrics_original.get("accuracy", 0.0)
                synth_acc = result.metrics_synthetic.get("accuracy", 0.0)
                if orig_acc > 0:
                    scores.append(max(0.0, 1.0 - abs(orig_acc - synth_acc)))
            else:
                orig_r2 = result.metrics_original.get("r2", 0.0)
                synth_r2 = result.metrics_synthetic.get("r2", 0.0)
                if orig_r2 > 0:
                    ratio = min(synth_r2 / orig_r2, 1.0) if orig_r2 > 0 else 0.0
                    scores.append(max(0.0, ratio))

        if scores:
            report.overall_utility_score = float(np.mean(scores))

        return report

    def _evaluate_statistical_similarity(
        self, original: pd.DataFrame, synthetic: pd.DataFrame
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        column_scores: Dict[str, Dict[str, float]] = {}
        all_scores: List[float] = []

        common_cols = [c for c in original.columns if c in synthetic.columns]

        for col in common_cols:
            col_score: Dict[str, float] = {}
            orig_series = original[col].dropna()
            synth_series = synthetic[col].dropna()

            if len(orig_series) == 0 or len(synth_series) == 0:
                continue

            if pd.api.types.is_numeric_dtype(orig_series):
                orig_mean = float(orig_series.mean())
                synth_mean = float(synth_series.mean())
                orig_std = float(orig_series.std()) if len(orig_series) > 1 else 1.0
                synth_std = float(synth_series.std()) if len(synth_series) > 1 else 1.0

                mean_diff_pct = abs(orig_mean - synth_mean) / (abs(orig_mean) + 1e-8)
                std_diff_pct = abs(orig_std - synth_std) / (abs(orig_std) + 1e-8)

                mean_similarity = max(0.0, 1.0 - min(mean_diff_pct, 1.0))
                std_similarity = max(0.0, 1.0 - min(std_diff_pct, 1.0))

                try:
                    from scipy.stats import ks_2samp

                    ks_stat, _ = ks_2samp(orig_series.values, synth_series.values)
                    ks_similarity = max(0.0, 1.0 - float(ks_stat))
                except Exception:
                    ks_similarity = (mean_similarity + std_similarity) / 2.0

                col_score["mean_similarity"] = mean_similarity
                col_score["std_similarity"] = std_similarity
                col_score["ks_similarity"] = ks_similarity
                col_score["overall"] = float(
                    np.mean([mean_similarity, std_similarity, ks_similarity])
                )

            else:
                orig_vc = orig_series.value_counts(normalize=True)
                synth_vc = synth_series.value_counts(normalize=True)

                all_cats = set(orig_vc.index) | set(synth_vc.index)
                total_diff = 0.0
                for cat in all_cats:
                    p1 = float(orig_vc.get(cat, 0.0))
                    p2 = float(synth_vc.get(cat, 0.0))
                    total_diff += abs(p1 - p2)

                tvd = total_diff / 2.0
                dist_similarity = max(0.0, 1.0 - tvd)

                orig_unique_ratio = len(orig_series.unique()) / len(orig_series)
                synth_unique_ratio = len(synth_series.unique()) / len(synth_series)
                unique_similarity = max(
                    0.0, 1.0 - abs(orig_unique_ratio - synth_unique_ratio)
                )

                col_score["distribution_similarity"] = dist_similarity
                col_score["uniqueness_similarity"] = unique_similarity
                col_score["overall"] = float(np.mean([dist_similarity, unique_similarity]))

            column_scores[col] = col_score
            all_scores.append(col_score["overall"])

        numeric_cols_orig = original.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols_orig if c in synthetic.columns]

        corr_similarity = 1.0
        if len(numeric_cols) >= 2:
            orig_corr = original[numeric_cols].corr().values
            synth_corr = synthetic[numeric_cols].corr().values
            mask = ~np.isnan(orig_corr) & ~np.isnan(synth_corr)
            if mask.sum() > 0:
                corr_diff = np.abs(orig_corr[mask] - synth_corr[mask])
                corr_similarity = max(0.0, float(1.0 - np.mean(corr_diff)))

        overall_sim = float(np.mean(all_scores)) if all_scores else 0.0

        result["column_scores"] = column_scores
        result["correlation_similarity"] = corr_similarity
        result["n_columns_compared"] = len(common_cols)
        result["overall_similarity"] = float(
            0.7 * overall_sim + 0.3 * corr_similarity
        )

        return result

    def _evaluate_ml_tasks(
        self,
        original: pd.DataFrame,
        synthetic: pd.DataFrame,
        target_columns: Optional[List[str]] = None,
    ) -> List[MLTaskResult]:
        results: List[MLTaskResult] = []

        if target_columns is None:
            target_columns = self._auto_detect_targets(original)

        for target_col in target_columns:
            if target_col not in original.columns or target_col not in synthetic.columns:
                continue

            is_classification = self._is_classification_task(original, target_col)

            if is_classification:
                result = self._run_classification_task(original, synthetic, target_col)
            else:
                result = self._run_regression_task(original, synthetic, target_col)

            results.append(result)

        return results

    def _auto_detect_targets(self, df: pd.DataFrame) -> List[str]:
        targets: List[str] = []

        for col in df.columns:
            if df[col].dtype == "object" or df[col].dtype.name == "category":
                if 2 <= df[col].nunique() <= 20:
                    targets.append(col)

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if 2 <= df[col].nunique() <= 10 and df[col].dtype != np.float64:
                if col not in targets:
                    targets.append(col)

        if not targets and len(numeric_cols) > 0:
            targets.append(numeric_cols[-1])

        if not targets:
            targets.append(df.columns[-1])

        return targets[:3]

    def _is_classification_task(self, df: pd.DataFrame, target_col: str) -> bool:
        series = df[target_col]
        if series.dtype == "object" or series.dtype.name == "category":
            return True
        if series.dtype == bool:
            return True
        if pd.api.types.is_numeric_dtype(series):
            if series.nunique() <= 20 and np.allclose(series.dropna(), series.dropna().astype(int)):
                return True
        return False

    def _run_classification_task(
        self, original: pd.DataFrame, synthetic: pd.DataFrame, target_col: str
    ) -> MLTaskResult:
        result = MLTaskResult(
            task_name=f"classification_{target_col}",
            target_column=target_col,
            is_classification=True,
            model_used="RandomForestClassifier",
        )

        feature_cols = [c for c in original.columns if c != target_col]

        X_orig, y_orig = self._prepare_ml_data(original, feature_cols, target_col)
        X_synth, y_synth = self._prepare_ml_data(synthetic, feature_cols, target_col)

        def _normalize_labels(values: np.ndarray) -> np.ndarray:
            def _norm(v):
                s = str(v).strip().lower()
                if s in ("true", "1", "yes", "t", "y"):
                    return "1"
                if s in ("false", "0", "no", "f", "n"):
                    return "0"
                return str(v)
            return np.array([_norm(v) for v in values])

        le = LabelEncoder()
        y_orig_str = _normalize_labels(pd.Series(y_orig).astype(str).values)
        y_synth_str = _normalize_labels(pd.Series(y_synth).astype(str).values)
        y_orig_combined = le.fit_transform(
            np.concatenate([y_orig_str, y_synth_str])
        )
        y_orig_enc = y_orig_combined[: len(y_orig)]
        y_synth_enc = y_orig_combined[len(y_orig) :]

        X_orig_train, X_orig_test, y_orig_train, y_orig_test = train_test_split(
            X_orig, y_orig_enc, test_size=0.3, random_state=self.random_state, stratify=y_orig_enc
        )

        n_classes = len(np.unique(y_orig_enc))
        if n_classes < 2:
            result.metrics_original = {"accuracy": 1.0, "f1_macro": 1.0}
            result.metrics_synthetic = {"accuracy": 1.0, "f1_macro": 1.0}
            result.metric_differences = {"accuracy": 0.0, "f1_macro": 0.0}
            return result

        model_orig = RandomForestClassifier(
            n_estimators=100, random_state=self.random_state, n_jobs=-1
        )
        model_orig.fit(X_orig_train, y_orig_train)

        y_orig_pred = model_orig.predict(X_orig_test)
        y_orig_pred_proba = model_orig.predict_proba(X_orig_test)

        result.metrics_original = {
            "accuracy": float(accuracy_score(y_orig_test, y_orig_pred)),
            "f1_macro": float(f1_score(y_orig_test, y_orig_pred, average="macro", zero_division=0)),
            "precision_macro": float(
                precision_score(y_orig_test, y_orig_pred, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(y_orig_test, y_orig_pred, average="macro", zero_division=0)
            ),
        }

        if n_classes == 2:
            result.metrics_original["roc_auc"] = float(
                roc_auc_score(y_orig_test, y_orig_pred_proba[:, 1])
            )

        scaler = StandardScaler()
        X_synth_scaled = scaler.fit_transform(X_synth)
        X_orig_test_scaled = scaler.transform(X_orig_test)

        model_synth = RandomForestClassifier(
            n_estimators=100, random_state=self.random_state, n_jobs=-1
        )
        model_synth.fit(X_synth_scaled, y_synth_enc)

        y_synth_pred = model_synth.predict(X_orig_test_scaled)
        y_synth_pred_proba = model_synth.predict_proba(X_orig_test_scaled)

        result.metrics_synthetic = {
            "accuracy": float(accuracy_score(y_orig_test, y_synth_pred)),
            "f1_macro": float(f1_score(y_orig_test, y_synth_pred, average="macro", zero_division=0)),
            "precision_macro": float(
                precision_score(y_orig_test, y_synth_pred, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(y_orig_test, y_synth_pred, average="macro", zero_division=0)
            ),
        }

        if n_classes == 2 and y_synth_pred_proba.shape[1] >= 2:
            result.metrics_synthetic["roc_auc"] = float(
                roc_auc_score(y_orig_test, y_synth_pred_proba[:, 1])
            )

        for key in result.metrics_original:
            if key in result.metrics_synthetic:
                result.metric_differences[key] = float(
                    result.metrics_synthetic[key] - result.metrics_original[key]
                )

        return result

    def _run_regression_task(
        self, original: pd.DataFrame, synthetic: pd.DataFrame, target_col: str
    ) -> MLTaskResult:
        result = MLTaskResult(
            task_name=f"regression_{target_col}",
            target_column=target_col,
            is_classification=False,
            model_used="RandomForestRegressor",
        )

        feature_cols = [c for c in original.columns if c != target_col]

        X_orig, y_orig = self._prepare_ml_data(original, feature_cols, target_col)
        X_synth, y_synth = self._prepare_ml_data(synthetic, feature_cols, target_col)

        y_orig = np.asarray(y_orig).astype(float)
        y_synth = np.asarray(y_synth).astype(float)

        X_orig_train, X_orig_test, y_orig_train, y_orig_test = train_test_split(
            X_orig, y_orig, test_size=0.3, random_state=self.random_state
        )

        model_orig = RandomForestRegressor(
            n_estimators=100, random_state=self.random_state, n_jobs=-1
        )
        model_orig.fit(X_orig_train, y_orig_train)

        y_orig_pred = model_orig.predict(X_orig_test)

        result.metrics_original = {
            "mae": float(mean_absolute_error(y_orig_test, y_orig_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_orig_test, y_orig_pred))),
            "r2": float(r2_score(y_orig_test, y_orig_pred)),
        }

        scaler = StandardScaler()
        X_synth_scaled = scaler.fit_transform(X_synth)
        X_orig_test_scaled = scaler.transform(X_orig_test)

        model_synth = RandomForestRegressor(
            n_estimators=100, random_state=self.random_state, n_jobs=-1
        )
        model_synth.fit(X_synth_scaled, y_synth)

        y_synth_pred = model_synth.predict(X_orig_test_scaled)

        result.metrics_synthetic = {
            "mae": float(mean_absolute_error(y_orig_test, y_synth_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_orig_test, y_synth_pred))),
            "r2": float(r2_score(y_orig_test, y_synth_pred)),
        }

        for key in result.metrics_original:
            if key in result.metrics_synthetic:
                result.metric_differences[key] = float(
                    result.metrics_synthetic[key] - result.metrics_original[key]
                )

        return result

    def _prepare_ml_data(
        self, df: pd.DataFrame, feature_cols: List[str], target_col: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        df = df.copy()

        df_subset = df[feature_cols + [target_col]].dropna()

        X = df_subset[feature_cols].copy()
        y = df_subset[target_col].copy()

        for col in X.columns:
            if X[col].dtype == "object" or X[col].dtype.name == "category":
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
            elif pd.api.types.is_datetime64_any_dtype(X[col]):
                X[col] = pd.to_datetime(X[col]).astype(int) / 10**18

        X = X.fillna(X.mean(numeric_only=True))

        return X.values.astype(float), y.values
