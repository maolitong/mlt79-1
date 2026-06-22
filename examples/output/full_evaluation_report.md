# 数据合成与隐私评估报告

## 1. 数据集概览

- 原始数据行数: 1000
- 合成数据行数: 1000
- 列数: 7

### 1.1 Schema 信息

| 列名 | 类型 | 可空 | 缺失率 | 唯一值数 |
|------|------|------|--------|----------|
| age | numeric | False | 0.0000 | 47 |
| income | numeric | True | 0.0460 | 936 |
| gender | categorical | False | 0.0000 | 2 |
| education_level | categorical | False | 0.0000 | 4 |
| city | categorical | False | 0.0000 | 7 |
| purchase_amount | numeric | False | 0.0000 | 1000 |
| is_churned | boolean | False | 0.0000 | 2 |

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

## 3. 效用评估报告

**总效用评分: 0.9760**

### 3.1 统计相似性

- 比较列数: 7
- 整体相似性: 0.9773
- 相关性相似性: 0.9798

| 列名 | 整体相似性 |
|------|----------|
| age | 0.9705 |
| income | 0.9679 |
| gender | 0.9975 |
| education_level | 0.9905 |
| city | 0.9885 |
| purchase_amount | 0.9528 |
| is_churned | 0.9661 |

### 3.2 下游 ML 任务对比

#### classification_gender (分类)

- 目标列: gender
- 模型: RandomForestClassifier

| 指标 | 原始数据 | 合成数据 | 差异 |
|------|---------|---------|------|
| accuracy | 0.5052 | 0.4948 | -0.0105 |
| f1_macro | 0.5035 | 0.4912 | -0.0123 |
| precision_macro | 0.5044 | 0.4933 | -0.0111 |
| recall_macro | 0.5043 | 0.4935 | -0.0109 |
| roc_auc | 0.4687 | 0.4923 | +0.0236 |

#### classification_education_level (分类)

- 目标列: education_level
- 模型: RandomForestClassifier

| 指标 | 原始数据 | 合成数据 | 差异 |
|------|---------|---------|------|
| accuracy | 0.3798 | 0.4181 | +0.0383 |
| f1_macro | 0.2498 | 0.2824 | +0.0325 |
| precision_macro | 0.2641 | 0.3011 | +0.0369 |
| recall_macro | 0.2600 | 0.2915 | +0.0315 |

#### classification_city (分类)

- 目标列: city
- 模型: RandomForestClassifier

| 指标 | 原始数据 | 合成数据 | 差异 |
|------|---------|---------|------|
| accuracy | 0.2369 | 0.2125 | -0.0244 |
| f1_macro | 0.1434 | 0.1265 | -0.0170 |
| precision_macro | 0.1407 | 0.1247 | -0.0159 |
| recall_macro | 0.1533 | 0.1369 | -0.0164 |
