from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class PrivacyAttackResult:
    attack_name: str
    metrics: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)
    risk_level: str = "low"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attack_name": self.attack_name,
            "metrics": self.metrics,
            "risk_level": self.risk_level,
            "description": self.description,
            "details": self.details,
        }


@dataclass
class PrivacyReport:
    membership_inference: Optional[PrivacyAttackResult] = None
    reconstruction: Optional[PrivacyAttackResult] = None
    attribute_inference: Optional[PrivacyAttackResult] = None
    overall_risk_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "overall_risk_score": self.overall_risk_score,
            "attacks": {},
        }
        if self.membership_inference:
            result["attacks"]["membership_inference"] = self.membership_inference.to_dict()
        if self.reconstruction:
            result["attacks"]["reconstruction"] = self.reconstruction.to_dict()
        if self.attribute_inference:
            result["attacks"]["attribute_inference"] = self.attribute_inference.to_dict()
        return result


class BaseAttack(ABC):
    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    @abstractmethod
    def attack(
        self,
        original_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        target_column: Optional[str] = None,
        **kwargs: Any,
    ) -> PrivacyAttackResult:
        pass

    def _prepare_data(
        self, df: pd.DataFrame, target_col: Optional[str] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        df = df.copy()
        y = None
        if target_col and target_col in df.columns:
            y = df[target_col]
            df = df.drop(columns=[target_col])

        for col in df.columns:
            if df[col].dtype == "object" or df[col].dtype.name == "category":
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col]).astype(int) / 10**18

        df = df.fillna(df.mean(numeric_only=True))
        return df, y


class MembershipInferenceAttack(BaseAttack):
    def __init__(
        self,
        random_state: int = 42,
        test_size: float = 0.3,
        shadow_model_type: str = "random_forest",
    ) -> None:
        super().__init__(random_state)
        self.test_size = test_size
        self.shadow_model_type = shadow_model_type

    def attack(
        self,
        original_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        target_column: Optional[str] = None,
        **kwargs: Any,
    ) -> PrivacyAttackResult:
        n_samples = min(len(original_data), len(synthetic_data))

        orig_df = original_data.sample(n=n_samples, random_state=self.random_state).copy()
        synth_df = synthetic_data.sample(n=n_samples, random_state=self.random_state).copy()

        target_col = target_column or self._auto_select_target(orig_df)
        if target_col not in orig_df.columns:
            target_col = orig_df.columns[-1]

        X_orig, y_orig = self._prepare_data(orig_df, target_col)
        X_synth, y_synth = self._prepare_data(synth_df, target_col)

        X_orig_train, X_orig_test, y_orig_train, y_orig_test = train_test_split(
            X_orig, y_orig, test_size=self.test_size, random_state=self.random_state
        )

        in_dist_label = np.ones(len(X_orig_train))
        out_dist_label = np.zeros(len(X_synth))

        attack_X_train = np.vstack([X_orig_train.values, X_synth.values])
        attack_y_train = np.concatenate([in_dist_label, out_dist_label])

        attack_X_test = np.vstack([X_orig_test.values, X_synth.values[: len(X_orig_test)]])
        attack_y_test = np.concatenate(
            [np.ones(len(X_orig_test)), np.zeros(len(X_orig_test))]
        )

        scaler = StandardScaler()
        attack_X_train_scaled = scaler.fit_transform(attack_X_train)
        attack_X_test_scaled = scaler.transform(attack_X_test)

        attack_model = LogisticRegression(
            max_iter=1000, random_state=self.random_state
        )
        attack_model.fit(attack_X_train_scaled, attack_y_train)

        y_pred = attack_model.predict(attack_X_test_scaled)
        y_pred_proba = attack_model.predict_proba(attack_X_test_scaled)[:, 1]

        accuracy = accuracy_score(attack_y_test, y_pred)
        precision = precision_score(attack_y_test, y_pred, zero_division=0)
        recall = recall_score(attack_y_test, y_pred, zero_division=0)

        fpr, tpr, _ = roc_curve(attack_y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        random_baseline = 0.5
        advantage = max(0, accuracy - random_baseline)

        if advantage > 0.2:
            risk_level = "high"
        elif advantage > 0.1:
            risk_level = "medium"
        else:
            risk_level = "low"

        metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "roc_auc": float(roc_auc),
            "attack_advantage": float(advantage),
            "random_baseline": random_baseline,
        }

        return PrivacyAttackResult(
            attack_name="membership_inference",
            metrics=metrics,
            risk_level=risk_level,
            description=(
                "成员推断攻击：试图判断某条数据是否在合成模型的训练集中。"
                "攻击优势越接近0表示隐私保护越好。"
            ),
            details={
                "target_column": target_col,
                "n_in_distribution": len(X_orig_train),
                "n_out_distribution": len(X_synth),
            },
        )

    def _auto_select_target(self, df: pd.DataFrame) -> str:
        for col in df.columns:
            if df[col].dtype == "object" or df[col].dtype.name == "category":
                return col
        return df.columns[-1]


class ReconstructionAttack(BaseAttack):
    def __init__(
        self,
        random_state: int = 42,
        known_columns_ratio: float = 0.5,
    ) -> None:
        super().__init__(random_state)
        self.known_columns_ratio = known_columns_ratio

    def attack(
        self,
        original_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        target_column: Optional[str] = None,
        known_columns: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> PrivacyAttackResult:
        if target_column is None:
            numeric_cols = original_data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                target_column = numeric_cols[0]
            else:
                target_column = original_data.columns[-1]

        if known_columns is None:
            all_cols = [c for c in original_data.columns if c != target_column]
            n_known = max(1, int(len(all_cols) * self.known_columns_ratio))
            known_columns = all_cols[:n_known]

        synth_train, synth_test = train_test_split(
            synthetic_data, test_size=0.3, random_state=self.random_state
        )
        orig_test = original_data.sample(
            n=min(len(original_data), len(synth_test)),
            random_state=self.random_state,
        )

        X_train = synth_train[known_columns]
        y_train = synth_train[target_column]
        X_train_prepared, _ = self._prepare_data(X_train)
        y_train_clean = y_train.dropna()
        X_train_prepared = X_train_prepared.loc[y_train_clean.index]

        is_classification = (
            original_data[target_column].dtype == "object"
            or original_data[target_column].nunique() < 20
        )

        if is_classification:
            def _normalize_labels(values: pd.Series) -> pd.Series:
                def _norm(v):
                    s = str(v).strip().lower()
                    if s in ("true", "1", "yes", "t", "y"):
                        return "1"
                    if s in ("false", "0", "no", "f", "n"):
                        return "0"
                    return str(v)
                return values.map(_norm)

            le = LabelEncoder()
            y_train_norm = _normalize_labels(y_train_clean.astype(str))
            y_test_orig_norm = _normalize_labels(orig_test[target_column].astype(str))
            all_labels = pd.concat([pd.Series(y_train_norm), pd.Series(y_test_orig_norm)]).unique()
            le.fit(all_labels)
            y_train_enc = le.transform(y_train_norm)

            model = RandomForestClassifier(
                n_estimators=100, random_state=self.random_state
            )
            model.fit(X_train_prepared, y_train_enc)

            X_test_orig, _ = self._prepare_data(orig_test[known_columns])
            y_test_orig_enc = le.transform(y_test_orig_norm)
            y_pred_orig = model.predict(X_test_orig)

            accuracy = accuracy_score(y_test_orig_enc, y_pred_orig)

            metrics = {
                "reconstruction_accuracy": float(accuracy),
                "random_baseline": float(1.0 / len(le.classes_)),
                "is_classification": True,
            }

            if accuracy > 0.7:
                risk_level = "high"
            elif accuracy > 0.5:
                risk_level = "medium"
            else:
                risk_level = "low"

            description = (
                "重构攻击（分类）：从已知属性推断目标敏感属性。"
                "准确率越接近随机基线表示隐私保护越好。"
            )

        else:
            model = RandomForestRegressor(
                n_estimators=100, random_state=self.random_state
            )
            model.fit(X_train_prepared, y_train_clean)

            X_test_orig, _ = self._prepare_data(orig_test[known_columns])
            y_test_orig = orig_test[target_column].dropna()
            X_test_orig = X_test_orig.loc[y_test_orig.index]
            y_pred_orig = model.predict(X_test_orig)

            mae = mean_absolute_error(y_test_orig, y_pred_orig)
            rmse = float(np.sqrt(mean_squared_error(y_test_orig, y_pred_orig)))
            y_std = float(y_test_orig.std()) if y_test_orig.std() > 0 else 1.0
            normalized_rmse = rmse / y_std

            metrics = {
                "mae": float(mae),
                "rmse": rmse,
                "normalized_rmse": float(normalized_rmse),
                "target_std": y_std,
                "is_classification": False,
            }

            if normalized_rmse < 0.3:
                risk_level = "high"
            elif normalized_rmse < 0.5:
                risk_level = "medium"
            else:
                risk_level = "low"

            description = (
                "重构攻击（回归）：从已知属性推断目标数值属性。"
                "归一化RMSE越高表示隐私保护越好。"
            )

        return PrivacyAttackResult(
            attack_name="reconstruction",
            metrics=metrics,
            risk_level=risk_level,
            description=description,
            details={
                "target_column": target_column,
                "known_columns": known_columns,
                "n_known_columns": len(known_columns),
            },
        )


class AttributeInferenceAttack(BaseAttack):
    def __init__(self, random_state: int = 42) -> None:
        super().__init__(random_state)

    def attack(
        self,
        original_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        target_column: Optional[str] = None,
        **kwargs: Any,
    ) -> PrivacyAttackResult:
        if target_column is None:
            numeric_cols = original_data.select_dtypes(include=[np.number]).columns
            target_column = numeric_cols[0] if len(numeric_cols) > 0 else original_data.columns[-1]

        feature_cols = [c for c in original_data.columns if c != target_column]

        X_orig, y_orig = self._prepare_data(original_data[feature_cols], target_column)
        if y_orig is None:
            y_orig = original_data[target_column]
        X_synth, y_synth = self._prepare_data(synthetic_data[feature_cols], target_column)
        if y_synth is None:
            y_synth = synthetic_data[target_column]

        y_orig_clean = y_orig.dropna()
        X_orig_clean = X_orig.loc[y_orig_clean.index]
        y_synth_clean = y_synth.dropna()
        X_synth_clean = X_synth.loc[y_synth_clean.index]

        is_classification = (
            original_data[target_column].dtype == "object"
            or original_data[target_column].nunique() < 20
        )

        if is_classification:
            def _normalize_labels(values: pd.Series) -> pd.Series:
                def _norm(v):
                    s = str(v).strip().lower()
                    if s in ("true", "1", "yes", "t", "y"):
                        return "1"
                    if s in ("false", "0", "no", "f", "n"):
                        return "0"
                    return str(v)
                return values.map(_norm)

            le = LabelEncoder()
            y_orig_norm = _normalize_labels(y_orig_clean.astype(str))
            y_synth_norm = _normalize_labels(y_synth_clean.astype(str))
            all_labels = pd.concat([pd.Series(y_orig_norm), pd.Series(y_synth_norm)]).unique()
            le.fit(all_labels)
            y_orig_enc = le.transform(y_orig_norm)
            y_synth_enc = le.transform(y_synth_norm)

            model_on_synth = RandomForestClassifier(
                n_estimators=50, random_state=self.random_state
            )
            model_on_synth.fit(X_synth_clean, y_synth_enc)
            y_pred_orig = model_on_synth.predict(X_orig_clean)
            acc_synth_model = accuracy_score(y_orig_enc, y_pred_orig)

            model_on_orig = RandomForestClassifier(
                n_estimators=50, random_state=self.random_state
            )
            model_on_orig.fit(X_orig_clean, y_orig_enc)
            y_pred_orig_self = model_on_orig.predict(X_orig_clean)
            acc_orig_model = accuracy_score(y_orig_enc, y_pred_orig_self)

            utility_drop = max(0, acc_orig_model - acc_synth_model)

            metrics = {
                "accuracy_synth_model": float(acc_synth_model),
                "accuracy_orig_model": float(acc_orig_model),
                "utility_drop": float(utility_drop),
                "is_classification": True,
            }

            if utility_drop < 0.1:
                risk_level = "high"
            elif utility_drop < 0.2:
                risk_level = "medium"
            else:
                risk_level = "low"

        else:
            model_on_synth = RandomForestRegressor(
                n_estimators=50, random_state=self.random_state
            )
            model_on_synth.fit(X_synth_clean, y_synth_clean)
            y_pred_orig = model_on_synth.predict(X_orig_clean)
            rmse_synth_model = float(np.sqrt(mean_squared_error(y_orig_clean, y_pred_orig)))

            model_on_orig = RandomForestRegressor(
                n_estimators=50, random_state=self.random_state
            )
            model_on_orig.fit(X_orig_clean, y_orig_clean)
            y_pred_orig_self = model_on_orig.predict(X_orig_clean)
            rmse_orig_model = float(np.sqrt(mean_squared_error(y_orig_clean, y_pred_orig_self)))

            y_std = float(y_orig_clean.std()) if y_orig_clean.std() > 0 else 1.0
            utility_drop = max(0, rmse_synth_model - rmse_orig_model) / y_std

            metrics = {
                "rmse_synth_model": rmse_synth_model,
                "rmse_orig_model": rmse_orig_model,
                "utility_drop_normalized": float(utility_drop),
                "target_std": y_std,
                "is_classification": False,
            }

            if utility_drop < 0.1:
                risk_level = "high"
            elif utility_drop < 0.3:
                risk_level = "medium"
            else:
                risk_level = "low"

        return PrivacyAttackResult(
            attack_name="attribute_inference",
            metrics=metrics,
            risk_level=risk_level,
            description=(
                "属性推断攻击：利用合成数据训练模型推断原始数据的敏感属性。"
                "比较合成数据模型和原始数据模型在原始数据上的性能差异。"
            ),
            details={
                "target_column": target_column,
                "feature_columns": feature_cols,
            },
        )


class PrivacyEvaluator:
    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.membership_attack = MembershipInferenceAttack(random_state=random_state)
        self.reconstruction_attack = ReconstructionAttack(random_state=random_state)
        self.attribute_attack = AttributeInferenceAttack(random_state=random_state)

    def evaluate(
        self,
        original_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        run_membership: bool = True,
        run_reconstruction: bool = True,
        run_attribute: bool = True,
        target_column: Optional[str] = None,
    ) -> PrivacyReport:
        report = PrivacyReport()

        risk_scores: List[float] = []

        if run_membership:
            result = self.membership_attack.attack(
                original_data, synthetic_data, target_column
            )
            report.membership_inference = result
            risk_scores.append(self._risk_to_score(result.risk_level))

        if run_reconstruction:
            result = self.reconstruction_attack.attack(
                original_data, synthetic_data, target_column
            )
            report.reconstruction = result
            risk_scores.append(self._risk_to_score(result.risk_level))

        if run_attribute:
            result = self.attribute_attack.attack(
                original_data, synthetic_data, target_column
            )
            report.attribute_inference = result
            risk_scores.append(self._risk_to_score(result.risk_level))

        if risk_scores:
            report.overall_risk_score = float(np.mean(risk_scores))

        return report

    def _risk_to_score(self, risk_level: str) -> float:
        mapping = {"low": 0.2, "medium": 0.5, "high": 0.8}
        return mapping.get(risk_level, 0.5)
