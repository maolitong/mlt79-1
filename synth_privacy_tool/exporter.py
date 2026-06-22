from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from .privacy import PrivacyReport
from .schema import DataSchema
from .utility import UtilityReport


@dataclass
class ExportResult:
    format: str
    path: str
    size_bytes: int
    success: bool
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.format,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "success": self.success,
            "error_message": self.error_message,
        }


class DataExporter:
    def __init__(self, output_dir: str = "./output") -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def export_synthetic_data(
        self,
        df: pd.DataFrame,
        filename: str = "synthetic_data",
        format: str = "csv",
    ) -> ExportResult:
        format = format.lower()
        filepath = os.path.join(self.output_dir, f"{filename}.{format}")

        try:
            if format == "csv":
                df.to_csv(filepath, index=False, encoding="utf-8-sig")
            elif format == "xlsx" or format == "excel":
                filepath = os.path.join(self.output_dir, f"{filename}.xlsx")
                df.to_excel(filepath, index=False)
            elif format == "parquet":
                df.to_parquet(filepath, index=False)
            elif format == "json":
                df.to_json(filepath, orient="records", force_ascii=False, indent=2)
            elif format == "jsonl":
                df.to_json(filepath, orient="records", lines=True, force_ascii=False)
            else:
                raise ValueError(f"Unsupported format: {format}. Use csv, xlsx, parquet, json, or jsonl.")

            size = os.path.getsize(filepath)
            return ExportResult(
                format=format,
                path=os.path.abspath(filepath),
                size_bytes=size,
                success=True,
            )
        except Exception as e:
            return ExportResult(
                format=format,
                path=os.path.abspath(filepath),
                size_bytes=0,
                success=False,
                error_message=str(e),
            )

    def export_schema(
        self,
        schema: DataSchema,
        filename: str = "data_schema",
        format: str = "json",
    ) -> ExportResult:
        format = format.lower()
        if format not in ("json",):
            raise ValueError(f"Schema only supports json format, got: {format}")

        filepath = os.path.join(self.output_dir, f"{filename}.{format}")

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(schema.to_json())

            size = os.path.getsize(filepath)
            return ExportResult(
                format=format,
                path=os.path.abspath(filepath),
                size_bytes=size,
                success=True,
            )
        except Exception as e:
            return ExportResult(
                format=format,
                path=os.path.abspath(filepath),
                size_bytes=0,
                success=False,
                error_message=str(e),
            )

    def export_privacy_report(
        self,
        report: PrivacyReport,
        filename: str = "privacy_report",
        format: str = "json",
    ) -> ExportResult:
        format = format.lower()
        filepath = os.path.join(self.output_dir, f"{filename}.{format}")

        try:
            if format == "json":
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
            elif format == "md" or format == "markdown":
                filepath = os.path.join(self.output_dir, f"{filename}.md")
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(self._privacy_report_to_markdown(report))
            else:
                raise ValueError(f"Unsupported format: {format}. Use json or md.")

            size = os.path.getsize(filepath)
            return ExportResult(
                format=format,
                path=os.path.abspath(filepath),
                size_bytes=size,
                success=True,
            )
        except Exception as e:
            return ExportResult(
                format=format,
                path=os.path.abspath(filepath),
                size_bytes=0,
                success=False,
                error_message=str(e),
            )

    def export_utility_report(
        self,
        report: UtilityReport,
        filename: str = "utility_report",
        format: str = "json",
    ) -> ExportResult:
        format = format.lower()
        filepath = os.path.join(self.output_dir, f"{filename}.{format}")

        try:
            if format == "json":
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
            elif format == "md" or format == "markdown":
                filepath = os.path.join(self.output_dir, f"{filename}.md")
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(self._utility_report_to_markdown(report))
            else:
                raise ValueError(f"Unsupported format: {format}. Use json or md.")

            size = os.path.getsize(filepath)
            return ExportResult(
                format=format,
                path=os.path.abspath(filepath),
                size_bytes=size,
                success=True,
            )
        except Exception as e:
            return ExportResult(
                format=format,
                path=os.path.abspath(filepath),
                size_bytes=0,
                success=False,
                error_message=str(e),
            )

    def export_full_report(
        self,
        original_df: pd.DataFrame,
        synthetic_df: pd.DataFrame,
        schema: DataSchema,
        privacy_report: PrivacyReport,
        utility_report: UtilityReport,
        filename: str = "full_evaluation_report",
    ) -> ExportResult:
        filepath = os.path.join(self.output_dir, f"{filename}.md")

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write("# 数据合成与隐私评估报告\n\n")

                f.write("## 1. 数据集概览\n\n")
                f.write(f"- 原始数据行数: {len(original_df)}\n")
                f.write(f"- 合成数据行数: {len(synthetic_df)}\n")
                f.write(f"- 列数: {len(original_df.columns)}\n\n")

                f.write("### 1.1 Schema 信息\n\n")
                f.write("| 列名 | 类型 | 可空 | 缺失率 | 唯一值数 |\n")
                f.write("|------|------|------|--------|----------|\n")
                for col in schema.columns:
                    f.write(
                        f"| {col.name} | {col.column_type.value} | "
                        f"{col.nullable} | {col.missing_ratio:.4f} | {col.n_unique} |\n"
                    )
                f.write("\n")

                f.write(self._privacy_report_to_markdown(privacy_report))
                f.write("\n")
                f.write(self._utility_report_to_markdown(utility_report))

            size = os.path.getsize(filepath)
            return ExportResult(
                format="md",
                path=os.path.abspath(filepath),
                size_bytes=size,
                success=True,
            )
        except Exception as e:
            return ExportResult(
                format="md",
                path=os.path.abspath(filepath),
                size_bytes=0,
                success=False,
                error_message=str(e),
            )

    def export_all(
        self,
        synthetic_df: pd.DataFrame,
        schema: DataSchema,
        privacy_report: Optional[PrivacyReport] = None,
        utility_report: Optional[UtilityReport] = None,
        original_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, ExportResult]:
        results: Dict[str, ExportResult] = {}

        results["synthetic_data"] = self.export_synthetic_data(
            synthetic_df, filename="synthetic_data", format="csv"
        )
        results["synthetic_data_xlsx"] = self.export_synthetic_data(
            synthetic_df, filename="synthetic_data", format="xlsx"
        )
        results["schema"] = self.export_schema(schema)

        if privacy_report is not None:
            results["privacy_report"] = self.export_privacy_report(privacy_report)
            results["privacy_report_md"] = self.export_privacy_report(privacy_report, format="md")
        if utility_report is not None:
            results["utility_report"] = self.export_utility_report(utility_report)
            results["utility_report_md"] = self.export_utility_report(utility_report, format="md")

        if original_df is not None and privacy_report is not None and utility_report is not None:
            results["full_report"] = self.export_full_report(
                original_df, synthetic_df, schema, privacy_report, utility_report
            )

        return results

    def _privacy_report_to_markdown(self, report: PrivacyReport) -> str:
        lines: List[str] = []
        lines.append("## 2. 隐私评估报告\n")
        lines.append(f"\n**总体风险评分: {report.overall_risk_score:.4f}**\n")

        risk_map = {"low": "低", "medium": "中", "high": "高"}

        if report.membership_inference:
            res = report.membership_inference
            lines.append(f"\n### 2.1 成员推断攻击 ({res.attack_name})\n")
            lines.append(f"\n{res.description}\n")
            lines.append(f"\n**风险等级: {risk_map.get(res.risk_level, res.risk_level)}**\n")
            lines.append("\n| 指标 | 值 |\n|------|-----|\n")
            for k, v in res.metrics.items():
                if isinstance(v, float):
                    lines.append(f"| {k} | {v:.4f} |\n")
                else:
                    lines.append(f"| {k} | {v} |\n")

        if report.reconstruction:
            res = report.reconstruction
            lines.append(f"\n### 2.2 重构攻击 ({res.attack_name})\n")
            lines.append(f"\n{res.description}\n")
            lines.append(f"\n**风险等级: {risk_map.get(res.risk_level, res.risk_level)}**\n")
            lines.append("\n| 指标 | 值 |\n|------|-----|\n")
            for k, v in res.metrics.items():
                if isinstance(v, bool):
                    lines.append(f"| {k} | {'是' if v else '否'} |\n")
                elif isinstance(v, float):
                    lines.append(f"| {k} | {v:.4f} |\n")
                else:
                    lines.append(f"| {k} | {v} |\n")

        if report.attribute_inference:
            res = report.attribute_inference
            lines.append(f"\n### 2.3 属性推断攻击 ({res.attack_name})\n")
            lines.append(f"\n{res.description}\n")
            lines.append(f"\n**风险等级: {risk_map.get(res.risk_level, res.risk_level)}**\n")
            lines.append("\n| 指标 | 值 |\n|------|-----|\n")
            for k, v in res.metrics.items():
                if isinstance(v, bool):
                    lines.append(f"| {k} | {'是' if v else '否'} |\n")
                elif isinstance(v, float):
                    lines.append(f"| {k} | {v:.4f} |\n")
                else:
                    lines.append(f"| {k} | {v} |\n")

        return "".join(lines)

    def _utility_report_to_markdown(self, report: UtilityReport) -> str:
        lines: List[str] = []
        lines.append("## 3. 效用评估报告\n")
        lines.append(f"\n**总效用评分: {report.overall_utility_score:.4f}**\n")

        if report.statistical_similarity:
            sim = report.statistical_similarity
            lines.append("\n### 3.1 统计相似性\n")
            lines.append(
                f"\n- 比较列数: {sim.get('n_columns_compared', 0)}\n"
                f"- 整体相似性: {sim.get('overall_similarity', 0):.4f}\n"
                f"- 相关性相似性: {sim.get('correlation_similarity', 0):.4f}\n"
            )
            if "column_scores" in sim:
                lines.append("\n| 列名 | 整体相似性 |\n|------|----------|\n")
                for col, scores in sim["column_scores"].items():
                    lines.append(f"| {col} | {scores.get('overall', 0):.4f} |\n")

        if report.ml_task_results:
            lines.append("\n### 3.2 下游 ML 任务对比\n")

            for task in report.ml_task_results:
                task_type = "分类" if task.is_classification else "回归"
                lines.append(f"\n#### {task.task_name} ({task_type})\n")
                lines.append(f"\n- 目标列: {task.target_column}\n")
                lines.append(f"- 模型: {task.model_used}\n")

                lines.append("\n| 指标 | 原始数据 | 合成数据 | 差异 |\n")
                lines.append("|------|---------|---------|------|\n")

                for key in task.metrics_original:
                    orig_val = task.metrics_original.get(key, 0.0)
                    synth_val = task.metrics_synthetic.get(key, 0.0)
                    diff = task.metric_differences.get(key, 0.0)
                    lines.append(
                        f"| {key} | {orig_val:.4f} | {synth_val:.4f} | {diff:+.4f} |\n"
                    )

        return "".join(lines)
