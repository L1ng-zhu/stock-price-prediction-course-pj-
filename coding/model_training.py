"""
股票涨跌二分类 — 模型训练与评估
"""
import os
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import time
import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def load_splits():
    """加载时序切分好的数据集."""
    col_dtypes = {
        "open": np.float32, "high": np.float32, "low": np.float32,
        "close": np.float32, "adj_close": np.float32, "volume": np.float32,
        "intraday_range": np.float32, "price_change_pct": np.float32,
        "tweet_count": np.float32, "total_likes": np.float32,
        "total_retweets": np.float32, "total_comments": np.float32,
        "sentiment_polarity": np.float32,
        "label_t1": np.int32, "label_t7": np.int32,
    }
    usecols = list(col_dtypes.keys()) + ["date", "ticker_symbol", "cleaned_text"]
    
    train = pd.read_csv(os.path.join(BASE, "train_set.csv"), usecols=usecols, dtype=col_dtypes)
    val   = pd.read_csv(os.path.join(BASE, "val_set.csv"),   usecols=usecols, dtype=col_dtypes)
    test  = pd.read_csv(os.path.join(BASE, "test_set.csv"),  usecols=usecols, dtype=col_dtypes)

    for df in [train, val, test]:
        df["date"] = pd.to_datetime(df["date"])
        df["cleaned_text"] = df["cleaned_text"].fillna("").astype(str)
    
    train = train.sort_values("date").reset_index(drop=True)
    val   = val.sort_values("date").reset_index(drop=True)
    test  = test.sort_values("date").reset_index(drop=True)

    print(f"[数据] train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def get_features(df):
    """选出用于模型训练的数值特征."""
    candidates = [
        "open", "high", "low", "close", "adj_close", "volume",
        "intraday_range", "price_change_pct",
        "tweet_count", "total_likes", "total_retweets", "total_comments",
        "sentiment_polarity",
    ]
    return [c for c in candidates if c in df.columns]


def prepare_data(train, val, test, feat_cols, label_col):
    """准备训练/验证/测试数据."""
    def extract_X(df):
        X = df[feat_cols].copy()
        for c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")
            X[c] = X[c].fillna(X[c].median() if not X[c].isna().all() else 0.0)
        return X.values.astype(np.float32)
    
    X_train = extract_X(train)
    X_val = extract_X(val)
    X_test = extract_X(test)
    
    y_train = train[label_col].values - 1  # 转为 0/1
    y_val = val[label_col].values - 1
    y_test = test[label_col].values - 1
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def define_models():
    """定义所有模型."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    
    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300,           # 增加树数量
                max_depth=15,               # 增加深度
                min_samples_split=5,        # 减小分裂样本数
                min_samples_leaf=5,         # 减小叶节点样本数
                class_weight="balanced_subsample",  # 更有效的类别权重
                criterion="gini",
                bootstrap=True,
                max_features="sqrt",
                n_jobs=-1, 
                random_state=RANDOM_STATE
            ))
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE))
        ]),
    }
    
    return models


def train_cnn_model(train, val, test, label_col, task_name):
    """
    训练 CNN 模型 (Conv1D + MaxPool + Dense, 纯 numpy 实现).
    
    架构: TF-IDF文本特征 -> Conv1D(16,k=3) -> ReLU -> MaxPool -> 
          Conv1D(16,k=3) -> ReLU -> MaxPool -> 
          Flatten -> Concat(numeric) -> Dense(2) -> Softmax
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    
    print("  [CNN] 准备特征...")
    
    def truncate_text(s, max_len=2000):
        s = str(s) if s else ""
        return s[:max_len]
    
    train_texts = train["cleaned_text"].fillna("").apply(truncate_text).tolist()
    val_texts = val["cleaned_text"].fillna("").apply(truncate_text).tolist()
    test_texts = test["cleaned_text"].fillna("").apply(truncate_text).tolist()
    
    tfidf = TfidfVectorizer(max_features=200, stop_words='english', max_df=0.9, min_df=3)
    tfidf.fit(train_texts)
    
    train_text = tfidf.transform(train_texts).toarray().astype(np.float32)
    val_text = tfidf.transform(val_texts).toarray().astype(np.float32)
    test_text = tfidf.transform(test_texts).toarray().astype(np.float32)
    
    num_cols = get_features(train)
    scaler = StandardScaler()
    train_num = scaler.fit_transform(train[num_cols].fillna(0).astype(np.float32))
    val_num = scaler.transform(val[num_cols].fillna(0).astype(np.float32))
    test_num = scaler.transform(test[num_cols].fillna(0).astype(np.float32))
    
    y_train = (train[label_col].values - 1).astype(np.int32)
    y_val = (val[label_col].values - 1).astype(np.int32)
    y_test = (test[label_col].values - 1).astype(np.int32)
    
    text_dim = train_text.shape[1]
    num_dim = train_num.shape[1]
    
    if text_dim < 20:
        print(f"  [CNN] 文本维度太小 ({text_dim}), 跳过 CNN")
        return None, None
    
    np.random.seed(RANDOM_STATE)
    
    class NumpyCNN:
        def __init__(self, text_dim, num_dim, n_filters=16, lr=0.05):
            self.text_dim = text_dim
            self.num_dim = num_dim
            self.lr = lr
            self.n_filters = n_filters
            
            # Conv1: kernel=3, 单通道输入, 输出 n_filters 个通道
            # W1: [kernel_size, n_filters], 输入通道数为1
            self.W1 = np.random.randn(3, n_filters).astype(np.float32) * 0.1
            self.b1 = np.zeros(n_filters, dtype=np.float32)
            
            # Conv2: kernel=3, n_filters 输入通道, 输出 n_filters 个通道
            # W2: [kernel_size, n_filters_in, n_filters_out]
            self.W2 = np.random.randn(3, n_filters, n_filters).astype(np.float32) * 0.1
            self.b2 = np.zeros(n_filters, dtype=np.float32)
            
            # 池化2次后维度
            # 实际计算: text_dim -> conv1(text_dim-2) -> pool1((text_dim-2)//2) -> conv2((text_dim-2)//2 - 2) -> pool2(...)
            L_after = (text_dim - 2) // 2  # conv1 + pool1 后
            L_after = max(1, (L_after - 2) // 2)  # conv2 + pool2 后
            self.pool_out_len = L_after
            self.flatten_dim = n_filters * self.pool_out_len
            self.fc_input_dim = self.flatten_dim + num_dim
            
            # FC (逻辑回归) - 初始化偏置考虑类别不平衡但不过度
            self.W_fc = np.random.randn(self.fc_input_dim, 2).astype(np.float32) * 0.01
            # 使用平衡的偏置初始化，根据类别比例调整
            pos_ratio = 0.5  # 默认平衡
            self.b_fc = np.array([np.log(pos_ratio), np.log(1 - pos_ratio)], dtype=np.float32)
        
        def _conv1d_v2(self, x, W, b):
            """
            通用 1D 卷积.
            x: [N, L] 或 [N, L, C_in]
            W: [K, C_out] 或 [K, C_in, C_out]
            b: [C_out]
            返回: [N, L-K+1, C_out]
            """
            if x.ndim == 2:
                x = x[:, :, None]  # [N, L, 1]
            N, L, C_in = x.shape
            
            if W.ndim == 2:
                # W: [K, C_out], 输入通道数必须为1
                K, C_out = W.shape
                assert C_in == 1
                out_len = L - K + 1
                out = np.zeros((N, out_len, C_out), dtype=np.float32)
                for i in range(out_len):
                    out[:, i, :] = x[:, i:i+K, 0] @ W + b
            else:
                # W: [K, C_in, C_out]
                K, W_cin, C_out = W.shape
                assert W_cin == C_in
                out_len = L - K + 1
                out = np.zeros((N, out_len, C_out), dtype=np.float32)
                for i in range(out_len):
                    out[:, i, :] = np.einsum('nkc,kco->no', x[:, i:i+K, :], W) + b
            return out
        
        def _maxpool1d(self, x, pool=2):
            """x: [N, L, C] -> [N, L//pool, C]"""
            N, L, C = x.shape
            out_len = L // pool
            out = np.zeros((N, out_len, C), dtype=np.float32)
            for i in range(out_len):
                out[:, i, :] = x[:, i*pool:(i+1)*pool, :].max(axis=1)
            return out
        
        def _softmax(self, x):
            e = np.exp(x - x.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        
        def extract_features(self, text, num):
            """CNN 特征提取"""
            # Conv1: [N, L] -> [N, L-2, n_filters]
            h1 = self._conv1d_v2(text, self.W1, self.b1)
            h1 = np.maximum(h1, 0)  # ReLU
            h1 = self._maxpool1d(h1, 2)  # [N, (L-2)//2, n_filters]
            
            # Conv2: [N, L', n_filters] -> [N, L'-2, n_filters]
            h2 = self._conv1d_v2(h1, self.W2, self.b2)
            h2 = np.maximum(h2, 0)  # ReLU
            h2 = self._maxpool1d(h2, 2)  # [N, (L'-2)//2, n_filters]
            
            # Flatten
            flat = h2.reshape(h2.shape[0], -1)
            combined = np.concatenate([flat, num], axis=1)
            return combined
        
        def forward(self, text, num):
            combined = self.extract_features(text, num)
            logits = combined @ self.W_fc + self.b_fc
            probs = self._softmax(logits)
            return probs, combined
        
        def train_step(self, text, num, y_true, class_weight=[1.0, 1.0]):
            N = text.shape[0]
            probs, combined = self.forward(text, num)
            
            d_logits = probs.copy()
            d_logits[np.arange(N), y_true] -= 1
            d_logits /= N
            
            # 类别加权
            weights = np.array([class_weight[int(y)] for y in y_true])
            d_logits *= weights[:, None]
            
            d_W_fc = combined.T @ d_logits
            d_b_fc = d_logits.sum(axis=0)
            
            self.W_fc -= self.lr * d_W_fc
            self.b_fc -= self.lr * d_b_fc
            
            # 加权损失
            loss = -np.log(np.clip(probs[np.arange(N), y_true], 1e-10, 1.0))
            loss = (loss * weights).mean()
            return loss
        
        def predict_proba(self, text, num):
            probs, _ = self.forward(text, num)
            return probs
    
    model = NumpyCNN(text_dim, num_dim, n_filters=16, lr=0.05)
    
    n_epochs = 100
    batch_size = 32
    
    # 计算类别权重 (处理不平衡)
    pos_ratio = (y_train == 0).mean()  # 上涨类比例
    neg_ratio = 1 - pos_ratio
    class_weight = [neg_ratio / pos_ratio if pos_ratio > 0 else 1.0, 1.0]  # 平衡的类别权重
    print(f"  [CNN] text_dim={text_dim}, num_dim={num_dim}, n_filters=16")
    print(f"  [CNN] flatten_dim={model.flatten_dim}, lr={model.lr}")
    print(f"  [CNN] 上涨比例={pos_ratio:.3f}, 类别权重={class_weight}")
    
    for epoch in range(n_epochs):
        idx = np.random.permutation(len(train_text))
        train_text_shuf = train_text[idx]
        train_num_shuf = train_num[idx]
        y_train_shuf = y_train[idx]
        
        total_loss = 0
        n_batches = 0
        
        for start in range(0, len(train_text), batch_size):
            end = min(start + batch_size, len(train_text))
            bt = train_text_shuf[start:end]
            bn = train_num_shuf[start:end]
            by = y_train_shuf[start:end]
            
            loss = model.train_step(bt, bn, by, class_weight)
            total_loss += loss
            n_batches += 1
        
        val_probs = model.predict_proba(val_text, val_num)
        val_pred = val_probs.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        val_pos_rate = (val_pred == 0).mean()  # 上涨类预测比例
        val_pos_true = (y_val == 0).mean()     # 验证集实际上涨比例
        
        print(f"  CNN Epoch {epoch+1}/{n_epochs}: Loss={total_loss/n_batches:.4f}, Val Acc={val_acc:.4f}, PosRate={val_pos_rate:.4f}, TruePos={val_pos_true:.4f}")
    
    test_probs = model.predict_proba(test_text, test_num)
    test_pred = test_probs.argmax(axis=1) + 1
    
    return test_pred, test_probs


def compute_metrics(y_true, y_pred, y_prob):
    """计算二分类评估指标."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    y_true = np.array(y_true) - 1  # 转为 0/1
    y_pred_bin = np.array(y_pred) - 1
    
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred_bin),
        "precision": precision_score(y_true, y_pred_bin, labels=[0], average=None, zero_division=0)[0],
        "recall": recall_score(y_true, y_pred_bin, labels=[0], average=None, zero_division=0)[0],
        "f1": f1_score(y_true, y_pred_bin, labels=[0], average=None, zero_division=0)[0],
        "f1_macro": f1_score(y_true, y_pred_bin, average="macro"),
    }
    return metrics


def print_metrics(metrics, model_name):
    """打印评估指标."""
    print(f"\n{model_name} 评估结果 (上涨类):")
    print(f"  准确率: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")


def save_predictions(test_df, y_pred, y_prob, task_name, model_name):
    """保存预测结果."""
    predictions = test_df[["date", "ticker_symbol"]].copy()
    predictions["true_label"] = test_df[f"label_{task_name}"].values
    predictions["pred_label"] = y_pred
    
    if y_prob is not None:
        predictions["prob_class_2"] = y_prob[:, 1] if y_prob.shape[1] > 1 else y_prob
    else:
        predictions["prob_class_2"] = (y_pred == 2).astype(float)
    
    predictions["date"] = predictions["date"].dt.strftime("%Y-%m-%d")
    
    output_path = os.path.join(BASE, f"{task_name}_{model_name}_predictions.csv")
    predictions.to_csv(output_path, index=False)
    print(f"  预测结果已保存: {os.path.basename(output_path)}")


def train_and_evaluate(models, X_train, X_val, X_test, y_train, y_val, y_test, task_name, test_df):
    """训练所有模型并评估."""
    all_metrics = []
    
    for model_name, model in models.items():
        print(f"\n{'='*60}")
        print(f"训练模型: {model_name}")
        print('='*60)
        
        t0 = time.time()
        model.fit(X_train, y_train)
        print(f"\n  训练完成, 耗时 {time.time()-t0:.1f}s")
        
        y_val_pred = model.predict(X_val)
        val_acc = (y_val_pred == y_val).mean()
        print(f"  Val 准确率: {val_acc:.4f}")
        
        y_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        
        # 对于 RandomForest，调整阈值以解决类别不平衡问题
        if model_name == "RandomForest" and y_prob is not None:
            # 分析预测概率分布
            avg_pos_prob = y_prob[:, 0].mean()
            print(f"  上涨类平均概率: {avg_pos_prob:.4f}")
            print(f"  上涨类概率范围: [{y_prob[:, 0].min():.4f}, {y_prob[:, 0].max():.4f}]")
            
            # 使用自适应阈值：取概率分布的中位数
            threshold = np.median(y_prob[:, 0]) * 0.8
            print(f"  使用自适应阈值 {threshold:.4f} 预测上涨类")
            
            y_pred = (y_prob[:, 0] >= threshold).astype(int) + 1  # 0->1, 1->2
            
            # 统计预测分布
            pred_counts = np.bincount(y_pred - 1, minlength=2)
            print(f"  预测分布 - 上涨: {pred_counts[0]}, 下跌: {pred_counts[1]}")
        else:
            y_pred = model.predict(X_test) + 1  # 转回 1/2
        
        metrics = compute_metrics(y_test + 1, y_pred, y_prob)  # y_test 是 0/1
        metrics["model"] = model_name
        metrics["task"] = task_name
        metrics["train_samples"] = len(y_train)
        metrics["test_samples"] = len(y_test)
        all_metrics.append(metrics)
        
        print_metrics(metrics, model_name)
        save_predictions(test_df, y_pred, y_prob, task_name, model_name)
    
    return all_metrics


def run_task(task_name, label_col, train, val, test):
    """运行单个预测任务."""
    print(f"\n{'='*70}")
    print(f"任务: {task_name} (预测 {label_col})")
    print('='*70)
    
    feat_cols = get_features(train)
    print(f"[特征] 使用 {len(feat_cols)} 个特征")
    
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(
        train, val, test, feat_cols, label_col
    )
    
    models = define_models()
    print(f"[模型] 共 {len(models)} 个模型: {', '.join(models.keys())}")
    
    all_metrics = train_and_evaluate(models, X_train, X_val, X_test, 
                                     y_train, y_val, y_test, task_name, test)
    
    # 训练 CNN
    print(f"\n{'='*60}")
    print("训练模型: CNN")
    print('='*60)
    
    cnn_pred, cnn_prob = train_cnn_model(train, val, test, label_col, task_name)
    if cnn_pred is not None:
        cnn_metrics = compute_metrics(test[label_col].values, cnn_pred, cnn_prob)
        cnn_metrics["model"] = "CNN"
        cnn_metrics["task"] = task_name
        cnn_metrics["train_samples"] = len(train)
        cnn_metrics["test_samples"] = len(test)
        all_metrics.append(cnn_metrics)
        
        print_metrics(cnn_metrics, "CNN")
        save_predictions(test, cnn_pred, cnn_prob, task_name, "CNN")
    
    return all_metrics


def main():
    print("="*70)
    print("股票涨跌二分类 — 模型训练与评估")
    print("="*70)
    
    train, val, test = load_splits()
    
    all_results = []
    
    results_t1 = run_task("t1", "label_t1", train, val, test)
    all_results.extend(results_t1)
    
    results_t7 = run_task("t7", "label_t7", train, val, test)
    all_results.extend(results_t7)
    
    summary_df = pd.DataFrame(all_results)
    summary_df = summary_df[[
        "model", "task", "train_samples", "test_samples",
        "accuracy", "precision", "recall", "f1", "f1_macro"
    ]]
    
    import time
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(BASE, f"evaluation_summary_{timestamp}.csv")
    summary_df.to_csv(summary_path, index=False, float_format="%.4f")
    print(f"\n{'='*70}")
    print(f"评估汇总已保存: {summary_path}")
    print('='*70)
    
    print("\n评估汇总表:")
    print(summary_df.to_string(index=False, float_format="%.4f"))
    
    print("\n" + "="*70)
    print("训练完成!")
    print("="*70)


if __name__ == "__main__":
    main()
