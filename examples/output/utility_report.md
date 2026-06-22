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
