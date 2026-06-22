## 2. 隐私评估报告

**总体风险评分: 0.5000**

### 2.1 成员推断攻击 (membership_inference)

成员推断攻击：试图判断某条数据是否在合成模型的训练集中。攻击优势越接近0表示隐私保护越好。

**风险等级: 低**

| 指标 | 值 |
|------|-----|
| accuracy | 0.5000 |
| precision | 0.0000 |
| recall | 0.0000 |
| roc_auc | 0.4918 |
| attack_advantage | 0.0000 |
| random_baseline | 0.5000 |

### 2.2 重构攻击 (reconstruction)

重构攻击（分类）：从已知属性推断目标敏感属性。准确率越接近随机基线表示隐私保护越好。

**风险等级: 高**

| 指标 | 值 |
|------|-----|
| reconstruction_accuracy | 0.8333 |
| random_baseline | 0.5000 |
| is_classification | 是 |

### 2.3 属性推断攻击 (attribute_inference)

属性推断攻击：利用合成数据训练模型推断原始数据的敏感属性。比较合成数据模型和原始数据模型在原始数据上的性能差异。

**风险等级: 中**

| 指标 | 值 |
|------|-----|
| accuracy_synth_model | 0.8590 |
| accuracy_orig_model | 1.0000 |
| utility_drop | 0.1410 |
| is_classification | 是 |
