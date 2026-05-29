# 电力负荷预测项目

## 项目概述

本项目基于XGBoost算法实现电力负荷预测，通过分析历史电力负荷数据和时间特征，构建预测模型以实现未来电力负荷的准确预测。

## 项目结构

```
Power_load_predict_project/
├── config/          # 配置文件目录
│   └── config.py    # 路径配置
├── data/            # 数据目录
│   ├── test.csv     # 测试数据
│   └── train.csv    # 训练数据
├── log/             # 日志目录
│   ├── test.log     # 测试日志
│   └── train.log    # 训练日志
├── models/          # 模型保存目录
│   └── xgb_model.pkl # XGBoost模型
├── results/         # 结果输出目录
│   ├── score_results.csv      # 模型评估指标
│   ├── test_predictions.csv   # 测试集预测结果
│   └── train_predictions.csv  # 训练集预测结果
├── src/             # 源代码目录
│   ├── score.py     # 模型评估脚本
│   ├── test.py      # 模型测试脚本
│   └── train.py     # 模型训练脚本
└── utils/           # 工具函数目录
    ├── commen.py    # 数据处理工具
    └── log.py       # 日志工具
```

## 技术栈

- **Python 3.x**: 项目开发语言
- **XGBoost**: 梯度提升树算法，用于构建预测模型
- **Pandas**: 数据处理与分析
- **NumPy**: 数值计算
- **Scikit-learn**: 机器学习工具库，用于模型评估
- **Matplotlib**: 数据可视化（可选）

## 数据说明

### 训练数据 (`data/train.csv`)
包含历史电力负荷数据，格式如下：
```csv
time,power_load
2023-01-01 00:00:00,100.5
2023-01-01 01:00:00,95.2
...
```

### 测试数据 (`data/test.csv`)
格式与训练数据一致，用于模型测试和评估。

## 特征工程

项目使用以下特征进行电力负荷预测：

1. **时间特征**：
   - 年份 (year)
   - 月份 (month)
   - 日期 (day)
   - 小时 (hour)

2. **滞后特征**：
   - 上一小时负荷 (last_hour_load)
   - 昨日同时段负荷 (yesterday_load)

## 模型训练

### 训练流程

1. 数据加载与预处理
2. 特征工程（时间特征提取、滞后特征构建）
3. XGBoost模型训练
4. 模型保存
5. 训练集预测结果保存

### 运行训练脚本

```bash
python src/train.py
```

训练完成后，模型将保存至 `models/xgb_model.pkl`，训练集预测结果保存至 `results/train_predictions.csv`。

## 模型测试

### 测试流程

1. 加载训练好的模型
2. 测试数据预处理
3. 滚动预测（每预测一个时间点后，将真实值加入训练数据）
4. 测试集预测结果保存

### 运行测试脚本

```bash
python src/test.py
```

测试完成后，测试集预测结果将保存至 `results/test_predictions.csv`。

## 模型评估

### 评估指标

项目使用以下指标评估模型性能：

- **MSE (均方误差)**: 衡量预测值与真实值之间的平均平方差
- **RMSE (均方根误差)**: MSE的平方根，具有与原始数据相同的量纲
- **MAE (平均绝对误差)**: 衡量预测值与真实值之间的平均绝对差
- **R² (决定系数)**: 衡量模型对数据的拟合程度，取值范围为[0,1]

### 运行评估脚本

```bash
python src/score.py
```

评估结果将保存至 `results/score_results.csv`，包含训练集和测试集的各项评估指标。

## 模型参数

XGBoost模型使用以下参数：

```python
XGBRegressor(
    learning_rate=0.08,
    max_depth=3,
    n_estimators=150,
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1
)
```

## 注意事项

1. 确保所有依赖库已正确安装
2. 数据文件需放置在 `data/` 目录下
3. 训练完成后再进行测试和评估
4. 日志文件将自动生成在 `log/` 目录下

## 扩展建议

1. **特征工程优化**：
   - 添加节假日特征
   - 添加天气特征（温度、湿度等）
   - 添加更复杂的滞后特征（如7天前同时段负荷）

2. **模型优化**：
   - 尝试其他算法（如LSTM、Prophet等）
   - 使用网格搜索或贝叶斯优化进行超参数调优
   - 实现模型集成（如XGBoost+LSTM）

3. **功能扩展**：
   - 添加数据可视化模块
   - 实现实时预测功能
   - 构建Web界面

## 许可证

本项目采用MIT许可证，详见LICENSE文件（如提供）。