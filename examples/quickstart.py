import pandas as pd

from synth_privacy_tool import (
    DataExporter,
    PrivacyEvaluator,
    SchemaInferrer,
    SyntheticDataGenerator,
    UtilityEvaluator,
)


def main():
    print("=" * 60)
    print(" 表格数据合成与隐私评估 - Quick Start")
    print("=" * 60)
    print()

    original_df = pd.read_csv("examples/sample_data.csv")
    print(f"[1] 读取原始数据: {len(original_df)} 行 x {len(original_df.columns)} 列")
    print(original_df.head())
    print()

    print("[2] Schema 推断...")
    inferrer = SchemaInferrer()
    schema = inferrer.infer(original_df)
    for col in schema.columns:
        print(f"  - {col.name}: {col.column_type.value}")
    print()

    print("[3] 合成数据生成...")
    generator = SyntheticDataGenerator(schema=schema)
    generator.fit(original_df, schema=schema)
    synthetic_df = generator.generate(len(original_df))
    print(f"  生成 {len(synthetic_df)} 行合成数据")
    print(synthetic_df.head())
    print()

    print("[4] 隐私评估...")
    privacy_evaluator = PrivacyEvaluator()
    privacy_report = privacy_evaluator.evaluate(
        original_df, synthetic_df, target_column="is_churned"
    )
    print(f"  总体风险评分: {privacy_report.overall_risk_score:.4f}")
    if privacy_report.membership_inference:
        print(
            f"  - 成员推断攻击: {privacy_report.membership_inference.risk_level}"
        )
    if privacy_report.reconstruction:
        print(f"  - 重构攻击: {privacy_report.reconstruction.risk_level}")
    if privacy_report.attribute_inference:
        print(f"  - 属性推断: {privacy_report.attribute_inference.risk_level}")
    print()

    print("[5] 效用评估...")
    utility_evaluator = UtilityEvaluator()
    utility_report = utility_evaluator.evaluate(original_df, synthetic_df)
    print(f"  总效用评分: {utility_report.overall_utility_score:.4f}")
    for task in utility_report.ml_task_results:
        print(f"  - {task.task_name}:")
        for key, val in task.metrics_original.items():
            synth_val = task.metrics_synthetic.get(key, 0)
            print(f"      {key}: orig={val:.4f}, synth={synth_val:.4f}")
    print()

    print("[6] 导出结果...")
    exporter = DataExporter(output_dir="./examples/output")
    results = exporter.export_all(
        synthetic_df,
        schema,
        privacy_report,
        utility_report,
        original_df=original_df,
    )
    for name, result in results.items():
        status = "OK" if result.success else "FAIL"
        print(f"  {name}: {status} -> {result.path}")
    print()
    print("完成！")


if __name__ == "__main__":
    main()
