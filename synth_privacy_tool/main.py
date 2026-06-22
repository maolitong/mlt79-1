from __future__ import annotations

import json
import os
import sys
from typing import Optional

import click
import pandas as pd

from .exporter import DataExporter
from .generator import GeneratorConfig, SyntheticDataGenerator
from .privacy import PrivacyEvaluator
from .schema import SchemaInferrer
from .utility import UtilityEvaluator


@click.group()
def cli() -> None:
    """表格数据合成与隐私评估工具"""
    pass


@cli.command()
@click.option(
    "--input", "-i",
    required=True,
    type=click.Path(exists=True),
    help="原始 CSV 文件路径",
)
@click.option(
    "--output", "-o",
    default="./output",
    type=click.Path(),
    help="输出目录",
)
@click.option(
    "--n-samples", "-n",
    default=None,
    type=int,
    help="生成的合成数据样本数（默认等于原始数据行数）",
)
@click.option(
    "--target-column", "-t",
    default=None,
    type=str,
    help="隐私评估的目标敏感列名",
)
@click.option(
    "--skip-privacy",
    is_flag=True,
    default=False,
    help="跳过隐私评估",
)
@click.option(
    "--skip-utility",
    is_flag=True,
    default=False,
    help="跳过效用评估",
)
@click.option(
    "--random-seed",
    default=42,
    type=int,
    help="随机种子",
)
@click.option(
    "--preserve-correlation/--no-preserve-correlation",
    default=True,
    help="是否保持列间相关性",
)
def run(
    input: str,
    output: str,
    n_samples: Optional[int],
    target_column: Optional[str],
    skip_privacy: bool,
    skip_utility: bool,
    random_seed: int,
    preserve_correlation: bool,
) -> None:
    """完整流程：上传 CSV -> Schema 推断 -> 合成生成 -> 隐私评估 -> 效用评估 -> 导出
    """
    click.echo("=" * 60)
    click.echo(" 表格数据合成与隐私评估工具")
    click.echo("=" * 60)
    click.echo(f" 原始文件: {input}")
    click.echo(f" 输出目录: {output}")
    click.echo()

    try:
        click.echo("[步骤 1/5] 读取原始数据...")
        original_df = pd.read_csv(input)
        click.echo(f"  -> 读取成功: {len(original_df)} 行 x {len(original_df.columns)} 列")
        click.echo()

        click.echo("[步骤 2/5] Schema 推断...")
        inferrer = SchemaInferrer()
        schema = inferrer.infer(original_df)
        click.echo(f"  -> 识别 {len(schema.columns)} 列:")
        for col in schema.columns:
            click.echo(f"     - {col.name}: {col.column_type.value} (唯一值={col.n_unique}, 缺失率={col.missing_ratio:.2%})")
        click.echo()

        click.echo("[步骤 3/5] 合成数据生成...")
        config = GeneratorConfig(
            random_seed=random_seed,
            preserve_correlation=preserve_correlation,
        )
        generator = SyntheticDataGenerator(schema=schema, config=config)
        generator.fit(original_df, schema=schema)
        n = n_samples if n_samples else len(original_df)
        synthetic_df = generator.generate(n)
        click.echo(f"  -> 生成 {len(synthetic_df)} 行合成数据")
        click.echo()

        privacy_report = None
        if not skip_privacy:
            click.echo("[步骤 4/5] 隐私攻击评估...")
            privacy_evaluator = PrivacyEvaluator(random_state=random_seed)
            privacy_report = privacy_evaluator.evaluate(
                original_df,
                synthetic_df,
                target_column=target_column,
            )
            click.echo(f"  -> 总体风险评分: {privacy_report.overall_risk_score:.4f}")
            if privacy_report.membership_inference:
                click.echo(
                    f"     - 成员推断: {privacy_report.membership_inference.risk_level} "
                    f"(优势={privacy_report.membership_inference.metrics.get('attack_advantage', 0):.4f})"
                )
            if privacy_report.reconstruction:
                click.echo(
                    f"     - 重构攻击: {privacy_report.reconstruction.risk_level}"
                )
            if privacy_report.attribute_inference:
                click.echo(
                    f"     - 属性推断: {privacy_report.attribute_inference.risk_level}"
                )
            click.echo()

        utility_report = None
        if not skip_utility:
            click.echo("[步骤 5/5] 效用对比评估...")
            utility_evaluator = UtilityEvaluator(random_state=random_seed)
            utility_report = utility_evaluator.evaluate(
                original_df,
                synthetic_df,
            )
            click.echo(f"  -> 总效用评分: {utility_report.overall_utility_score:.4f}")
            click.echo()

        click.echo("导出结果...")
        exporter = DataExporter(output_dir=output)
        export_results = exporter.export_all(
            synthetic_df=synthetic_df,
            schema=schema,
            privacy_report=privacy_report,
            utility_report=utility_report,
            original_df=original_df,
        )

        click.echo(" 导出结果:")
        for name, result in export_results.items():
            status = "成功" if result.success else "失败"
            click.echo(f"   - {name}: {status} ({result.path} [{result.format}])")
            if not result.success and result.error_message:
                click.echo(f"     错误: {result.error_message}")
        click.echo()

        click.echo(" 处理完成！")

    except Exception as e:
        click.echo(f" 错误: {e}", err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command()
@click.option(
    "--input", "-i",
    required=True,
    type=click.Path(exists=True),
    help="CSV 文件路径",
)
@click.option(
    "--output", "-o",
    default="schema.json",
    type=click.Path(),
    help="输出 schema JSON 文件路径",
)
def infer_schema(input: str, output: str) -> None:
    """仅推断 CSV 的 Schema"""
    df = pd.read_csv(input)
    inferrer = SchemaInferrer()
    schema = inferrer.infer(df)
    inferrer.save_schema(schema, output)
    click.echo(f"Schema 已保存至: {output}")
    click.echo(schema.to_json())


@cli.command()
@click.option(
    "--input", "-i",
    required=True,
    type=click.Path(exists=True),
    help="原始 CSV 文件路径",
)
@click.option(
    "--schema", "-s",
    default=None,
    type=click.Path(),
    help="Schema JSON 文件路径（可选）",
)
@click.option(
    "--output", "-o",
    default="synthetic_data.csv",
    type=click.Path(),
    help="输出合成数据 CSV 路径",
)
@click.option(
    "--n-samples", "-n",
    default=None,
    type=int,
    help="生成样本数",
)
def generate(
    input: str,
    schema: Optional[str],
    output: str,
    n_samples: Optional[int],
) -> None:
    """仅生成合成数据"""
    df = pd.read_csv(input)
    inferrer = SchemaInferrer()
    if schema:
        data_schema = inferrer.load_schema(schema)
    else:
        data_schema = inferrer.infer(df)

    generator = SyntheticDataGenerator(schema=data_schema)
    generator.fit(df, schema=data_schema)
    n = n_samples if n_samples else len(df)
    synthetic_df = generator.generate(n)

    out_dir = os.path.dirname(output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    synthetic_df.to_csv(output, index=False, encoding="utf-8-sig")
    click.echo(f"合成数据已保存至: {output} ({len(synthetic_df)} 行)")


@cli.command()
@click.option(
    "--original", "-o",
    required=True,
    type=click.Path(exists=True),
    help="原始数据 CSV",
)
@click.option(
    "--synthetic", "-s",
    required=True,
    type=click.Path(exists=True),
    help="合成数据 CSV",
)
@click.option(
    "--target-column", "-t",
    default=None,
    type=str,
    help="目标敏感列",
)
@click.option(
    "--output-dir",
    default="./output",
    type=click.Path(),
    help="输出目录",
)
def evaluate_privacy(
    original: str,
    synthetic: str,
    target_column: Optional[str],
    output_dir: str,
) -> None:
    """仅评估隐私风险"""
    orig_df = pd.read_csv(original)
    synth_df = pd.read_csv(synthetic)

    evaluator = PrivacyEvaluator()
    report = evaluator.evaluate(orig_df, synth_df, target_column=target_column)

    os.makedirs(output_dir, exist_ok=True)

    report_path = os.path.join(output_dir, "privacy_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)

    click.echo(f"隐私报告: {report_path}")
    click.echo(f"总体风险评分: {report.overall_risk_score:.4f}")


@cli.command()
@click.option(
    "--original", "-o",
    required=True,
    type=click.Path(exists=True),
    help="原始数据 CSV",
)
@click.option(
    "--synthetic", "-s",
    required=True,
    type=click.Path(exists=True),
    help="合成数据 CSV",
)
@click.option(
    "--target-columns",
    default=None,
    type=str,
    help="目标列（逗号分隔）",
)
@click.option(
    "--output-dir",
    default="./output",
    type=click.Path(),
    help="输出目录",
)
def evaluate_utility(
    original: str,
    synthetic: str,
    target_columns: Optional[str],
    output_dir: str,
) -> None:
    """仅评估数据效用"""
    orig_df = pd.read_csv(original)
    synth_df = pd.read_csv(synthetic)

    targets = target_columns.split(",") if target_columns else None

    evaluator = UtilityEvaluator()
    report = evaluator.evaluate(
        orig_df, synth_df, target_columns=targets
    )

    os.makedirs(output_dir, exist_ok=True)

    report_path = os.path.join(output_dir, "utility_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)

    click.echo(f"效用报告: {report_path}")
    click.echo(f"总效用评分: {report.overall_utility_score:.4f}")


if __name__ == "__main__":
    cli()
