# 融合社交媒体文本与股价数据的股票走势预测研究

## 项目简介

本项目旨在研究社交媒体情感与股票价格走势之间的关联，通过融合Twitter推文数据和股票历史价格数据，构建多模型股票涨跌预测系统，并进行模拟回测验证。研究覆盖6只科技股（AAPL、AMZN、GOOG、GOOGL、MSFT、TSLA），支持T+1和T+7两个时间维度的涨跌预测。

## 目录结构

```
final pj/
├── coding/                      # 核心代码目录
│   ├── data_preprocessing.py   # 数据预处理模块
│   ├── model_training.py       # 模型训练与评估模块
│   ├── backtest.py             # 模拟回测模块
│   └── topic_analysis.py       # 主题分析与可视化模块
├── Stock_price/                 # 股票价格数据
│   ├── AAPL.csv
│   ├── AMZN.csv
│   ├── GOOG.csv
│   ├── GOOGL.csv
│   ├── MSFT.csv
│   └── TSLA.csv
├── Tweet/                       # 推文原始数据
│   ├── Company.csv
│   ├── Company_Tweet.csv
│   └── Tweet.csv
├── model_predictions/           # 模型预测结果
│   ├── t1_*.csv                # T+1预测结果
│   └── t7_*.csv                # T+7预测结果
├── backtest_results/            # 回测结果
│   ├── backtest_daily_*.csv    # 每日回测明细
│   └── backtest_summary.csv    # 回测汇总
├── topic_plots/                 # 可视化图表输出
│   ├── wordcloud_*.png         # 词云图
│   ├── topwords_*.png          # 高频词柱状图
│   ├── sentiment_*.png         # 情感分布图
│   ├── dashboard_*.png         # 综合仪表盘
│   ├── daily_sentiment_*.png   # 每日情感趋势
│   ├── correlation_*.png       # 情感-股价相关性
│   └── ...
└── 融合社交媒体文本与股价数据的股票走势预测研究.pdf  # 研究论文
```

## 系统架构

项目采用模块化设计，包含四大核心模块，按数据流向依次执行：

```
原始数据 → 数据预处理 → 模型训练 → 回测验证
     ↓
 主题分析与可视化
```

### 1. 数据预处理模块 ([data_preprocessing.py](file:///c:/Users/1/Desktop/资料/程序设计与数据可视化/pj/final%20pj/coding/data_preprocessing.py))

**功能**：加载并清洗股票与推文数据，合并生成特征数据集与标签。

**核心流程**：
- **股票数据加载**：读取6只股票的OHLCV数据，标准化列名与日期格式
- **推文数据加载**：合并Tweet表与Company_Tweet关联表，筛选目标股票推文
- **日度聚合**：按股票代码和日期聚合推文数据（推文量、点赞数、转发数、评论数、文本拼接）
- **情感分析**：使用VADER情感分析器计算每日情感极性得分（兜底方案为简单词匹配）
- **特征工程**：计算日内振幅(`intraday_range`)、价格涨跌幅(`price_change_pct`)
- **标签构造**：
  - `label_t1`：次日收盘价是否高于当日（1=上涨，2=下跌/持平）
  - `label_t7`：7日后收盘价是否高于当日
- **数据筛选**：保留2015年之后且有推文记录的交易日
- **时序切分**：按7:2:1比例划分为训练集、验证集、测试集

**输出文件**：
- `features_dataset.csv` - 纯数值特征数据集
- `total_dataset.csv` - 含文本的完整数据集
- `train_set.csv` / `val_set.csv` / `test_set.csv` - 时序分割数据集
- `tweet_text_features.csv` - 推文文本特征表

### 2. 模型训练模块 ([model_training.py](file:///c:/Users/1/Desktop/资料/程序设计与数据可视化/pj/final%20pj/coding/model_training.py))

**功能**：训练多种分类模型，预测股票涨跌，并输出评估指标与预测结果。

**使用特征（13维）**：
| 类别 | 特征 |
|------|------|
| 价格特征 | open, high, low, close, adj_close, volume |
| 技术特征 | intraday_range, price_change_pct |
| 社交特征 | tweet_count, total_likes, total_retweets, total_comments |
| 情感特征 | sentiment_polarity |

**模型架构**：

#### 传统机器学习模型
- **Logistic Regression**：逻辑回归 + 标准化，`class_weight="balanced"`处理类别不平衡
- **Random Forest**：300棵树，最大深度15，`balanced_subsample`类别权重
- **SVM**：RBF核支持向量机 + 标准化，`class_weight="balanced"`

#### CNN 模型（纯NumPy实现）
采用双分支融合架构：
```
文本分支: TF-IDF(200维) → Conv1D(16,k=3)+ReLU → MaxPool → Conv1D(16,k=3)+ReLU → MaxPool → Flatten
数值分支: 13维数值特征 → StandardScaler
融合:     Concat → Dense(2) → Softmax
```
- 优化器：SGD with class weight
- 训练：100 epochs, batch_size=32, lr=0.05

**评估指标**：Accuracy、Precision、Recall、F1（上涨类）、F1-Macro

**输出**：各模型在测试集上的预测结果保存至`model_predictions/`目录

### 3. 回测模块 ([backtest.py](file:///c:/Users/1/Desktop/资料/程序设计与数据可视化/pj/final%20pj/coding/backtest.py))

**功能**：基于模型预测结果进行模拟炒股回测，评估策略的实际收益表现。

**回测规则**：
- 初始本金：$10,000
- 交易逻辑：
  - 空仓时预测上涨（标签1）→ 当日开盘价全仓买入
  - 持仓时预测下跌（标签2）→ 当日收盘价卖出
- 复利机制：每次交易结束后的全部金额作为下一次本金
- 支持单股票回测和多股票汇总回测

**输出指标**：
- 最终总资产
- 整体收益率
- 交易次数
- 胜率
- 平均单次交易收益率

**输出文件**：
- `backtest_daily_{task}_{model}.csv` - 每日资产明细
- `backtest_summary.csv` - 所有模型回测汇总

### 4. 主题分析模块 ([topic_analysis.py](file:///c:/Users/1/Desktop/资料/程序设计与数据可视化/pj/final%20pj/coding/topic_analysis.py))

**功能**：对高热度推文进行主题挖掘与可视化分析，探索社交媒体讨论内容与情感倾向。

**数据筛选**：仅保留点赞数≥5 且 转发数≥5 且 评论数≥5的高热度推文。

**分析维度**（按股票分组）：

| 图表类型 | 输出文件 | 说明 |
|---------|---------|------|
| 词云图 | `wordcloud_{ticker}.png` | 高频词视觉化展示 |
| Top-20高频词 | `topwords_{ticker}.png` | 词频排名柱状图 |
| 情感分布 | `sentiment_{ticker}.png` | 五档情感极性分布直方图 |
| 公司推文量对比 | `company_volume.png` | 各股票热度对比 |
| 综合仪表盘 | `dashboard_{ticker}.png` | 词云+Top词+情感分布三合一 |
| 每日情感趋势 | `daily_sentiment_{ticker}.png` | 情感均值/正负比例/波动率时序图 |
| 情感-股价相关性 | `correlation_{ticker}.png` | 情感得分与股价/涨跌幅的相关性分析 |

**情感计算**：优先使用VADER，失败则降级至TextBlob，再次降级为0。

**输出文件**：`topic_summary.csv` - 各公司推文统计与Top关键词汇总

## 运行顺序

```bash
# 1. 数据预处理
python coding/data_preprocessing.py

# 2. 模型训练
python coding/model_training.py

# 3. 回测验证
python coding/backtest.py

# 4. 主题分析（可选，依赖步骤1的输出）
python coding/topic_analysis.py
```

## 技术栈

- **数据处理**：NumPy, Pandas
- **机器学习**：Scikit-learn（LogisticRegression, RandomForest, SVM, TF-IDF）
- **深度学习**：纯NumPy实现的CNN（Conv1D + MaxPool + Dense）
- **自然语言处理**：NLTK (VADER), TextBlob
- **可视化**：Matplotlib, WordCloud
- **数据时间范围**：2015年起

## 研究对象

| 股票代码 | 公司名称 |
|---------|---------|
| AAPL | Apple Inc. |
| AMZN | Amazon.com Inc. |
| GOOG | Alphabet Inc. (Class C) |
| GOOGL | Alphabet Inc. (Class A) |
| MSFT | Microsoft Corp. |
| TSLA | Tesla Inc. |
