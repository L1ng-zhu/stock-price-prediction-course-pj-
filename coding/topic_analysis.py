# -*- coding: utf-8 -*-
"""
=============================================================================
主题分析与可视化
=============================================================================
数据源:
    tweet_text_features.csv  (来自 data_preprocessing.py 的输出)
    字段: tweet_id, ticker_symbol, post_date, body,
          like_num, retweet_num, comment_num

筛选条件:
    like_num >= 5 AND retweet_num >= 5 AND comment_num >= 5
    (高热度推文才有讨论价值, 避免垃圾推文污染主题)

分析维度 (按 ticker_symbol 分组分别执行):
    A. 词云图              -> topic_plots/wordcloud_{ticker}.png
    B. Top-20 高频词柱状图 -> topic_plots/topwords_{ticker}.png
    C. 情感极性分布        -> topic_plots/sentiment_{ticker}.png
    D. 各公司推文量对比    -> topic_plots/company_volume.png
    E. 综合仪表盘          -> topic_plots/dashboard_{ticker}.png

输出文件:
    topic_summary.csv      — 每家公司的推文数 / 情感均值 / 关键词 Top-N
=============================================================================
"""
import os
import re
import sys
import warnings
from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无 GUI 环境下仍能保存图片
import matplotlib.pyplot as plt
from matplotlib import rcParams

warnings.filterwarnings("ignore")

# ========== 中文/英文混排字体设置 ==========
try:
    rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False
except Exception:
    pass

# ============================================================
# 路径
# ============================================================
BASE = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE, "topic_plots")
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# 1. 文本预处理模块 (用于主题分析的清洗, 与建模清洗保持一致)
# ============================================================
def clean_for_topic(text: str) -> str:
    """
    轻量级清洗: 去 URL / @提及 / #话题标签 / $股票代码 / RT 转发标记 / 纯数字.
    与建模端的清洗略有区别: 这里更强调保留语义完整词, 不去停用词 (词云会自己过滤).
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    t = text.lower()
    t = re.sub(r"https?://\S+|www\.\S+", "", t)        # URL
    t = re.sub(r"@\w+", "", t)                           # @mention
    t = re.sub(r"\$\w+", "", t)                          # $AAPL 股票代码
    t = re.sub(r"#\w+", "", t)                           # #hashtag
    t = re.sub(r"\b(rt|retweet)\b", "", t)               # 转发标记
    t = re.sub(r"[^a-zA-Z\s]", "", t)                    # 仅保留字母/空格
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tokenize(text: str, stopwords: set) -> List[str]:
    """分词 + 去停用词 + 去短词."""
    if not text:
        return []
    toks = text.split()
    toks = [w for w in toks if w not in stopwords and len(w) > 2]
    return toks


# ============================================================
# 2. 可视化模块 (按公司生成词云 / Top 词 / 情感分布)
# ============================================================
def load_stopwords() -> set:
    """加载英文停用词."""
    from nltk.corpus import stopwords as _sw
    return set(_sw.words("english")+["today","week","year","month","day","see","may","one","thats"])
    

def plot_wordcloud(tokens: List[str], ticker: str, output_path: str) -> None:
    try:
        from wordcloud import WordCloud
    except Exception:
        print(f"  [词云] wordcloud 未安装, 跳过 {ticker} 的词云图")
        return

    if len(tokens) < 5:
        return

    wc = WordCloud(
        width=1000, height=500,
        background_color="white",
        max_words=150,
        colormap="viridis",
        collocations=False,
    ).generate(" ".join(tokens))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"{ticker} — Word Cloud (Hot Tweets)", fontsize=14, pad=10)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_words(word_counts: Counter, ticker: str, output_path: str, top_n: int = 20) -> None:
    """Top-N 高频词柱状图."""
    if not word_counts:
        return
    items = word_counts.most_common(top_n)
    words = [w for w, _ in items]
    freqs = [c for _, c in items]

    fig, ax = plt.subplots(figsize=(11, 6))
    y_pos = np.arange(len(words))
    ax.barh(y_pos, freqs, color="#4C72B0", edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(words, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Frequency", fontsize=11)
    ax.set_title(f"{ticker} — Top-{top_n} Words", fontsize=13, pad=10)
    for i, (w, f) in enumerate(items):
        ax.text(f + max(freqs) * 0.005, i, str(f), va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sentiment(sentiments: List[float], ticker: str, output_path: str) -> None:
    """Sentiment polarity distribution histogram."""
    if not sentiments:
        return
    bins = [-1.0, -0.5, 0.0, 0.0001, 0.5, 1.0]
    labels = ["-1.0 ~ -0.5\n(Strong Neg)", "-0.5 ~ 0.0\n(Weak Neg)",
              "=0 (Neutral)", "0.0 ~ 0.5\n(Weak Pos)", "0.5 ~ 1.0\n(Strong Pos)"]
    dig = np.digitize(sentiments, bins) - 1
    counts = [int((dig == i).sum()) for i in range(len(labels))]

    colors = ["#C44E52", "#D68A85", "#9E9E9E", "#7FB88A", "#2E8B57"]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white")
    ax.set_ylabel("Tweet Count")
    ax.set_title(f"{ticker} — Sentiment Distribution (n={len(sentiments)})", fontsize=13, pad=10)
    for bar, c in zip(bars, counts):
        if c > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    str(c), ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_company_volume(company_counts: Dict[str, int], output_path: str) -> None:
    """Hot tweet volume comparison across companies."""
    if not company_counts:
        return
    tickers = list(company_counts.keys())
    counts = [company_counts[t] for t in tickers]
    order = sorted(range(len(tickers)), key=lambda i: counts[i], reverse=True)
    tickers = [tickers[i] for i in order]
    counts = [counts[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(tickers, counts, color=["#4C72B0", "#55A868", "#C44E52",
                                           "#8172B2", "#CCB974", "#64B5CD"][:len(tickers)],
                  edgecolor="white")
    ax.set_ylabel("Hot Tweets (like/retweet/comment >= 5)")
    ax.set_title("Hot Tweet Volume by Company", fontsize=13, pad=10)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                str(c), ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_daily_sentiment_analysis(df: pd.DataFrame, output_dir: str) -> None:
    """
    Plot sentiment analysis charts aggregated by date and company:
    - Daily average sentiment score: reflects overall market sentiment
    - Positive/negative tweet ratio: reflects sentiment structure
    - Sentiment volatility: standard deviation of sentiment scores
    """
    if "post_date" not in df.columns or "sentiment_polarity" not in df.columns:
        print("  [Sentiment Trend] Missing required columns (post_date or sentiment_polarity), skipping")
        return

    df_agg = df.copy()
    df_agg["positive"] = (df_agg["sentiment_polarity"] > 0).astype(int)
    df_agg["negative"] = (df_agg["sentiment_polarity"] < 0).astype(int)
    
    daily_stats = df_agg.groupby("post_date").agg(
        avg_sentiment=("sentiment_polarity", "mean"),
        sentiment_std=("sentiment_polarity", "std"),
        positive_ratio=("positive", "mean"),
        negative_ratio=("negative", "mean"),
        tweet_count=("sentiment_polarity", "count")
    ).reset_index()
    
    daily_stats["post_date"] = pd.to_datetime(daily_stats["post_date"])
    daily_stats = daily_stats.sort_values("post_date")
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 12))
    
    axes[0].plot(daily_stats["post_date"], daily_stats["avg_sentiment"], 
                 color="#4C72B0", linewidth=2, marker="o", markersize=4)
    axes[0].axhline(y=0, color="#9E9E9E", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Avg Sentiment Score", fontsize=11)
    axes[0].set_title("Daily Average Sentiment (Overall Market Sentiment)", fontsize=13, pad=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].tick_params(axis="x", rotation=45)
    
    axes[1].plot(daily_stats["post_date"], daily_stats["positive_ratio"], 
                 color="#55A868", linewidth=2, marker="o", markersize=4, label="Positive")
    axes[1].plot(daily_stats["post_date"], daily_stats["negative_ratio"], 
                 color="#C44E52", linewidth=2, marker="s", markersize=4, label="Negative")
    axes[1].set_ylabel("Ratio", fontsize=11)
    axes[1].set_title("Daily Positive/Negative Tweet Ratio (Sentiment Structure)", fontsize=13, pad=10)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].tick_params(axis="x", rotation=45)
    
    axes[2].plot(daily_stats["post_date"], daily_stats["sentiment_std"], 
                 color="#8172B2", linewidth=2, marker="^", markersize=4)
    axes[2].set_xlabel("Date", fontsize=11)
    axes[2].set_ylabel("Sentiment Std", fontsize=11)
    axes[2].set_title("Daily Sentiment Volatility (Sentiment Divergence)", fontsize=13, pad=10)
    axes[2].grid(True, alpha=0.3)
    axes[2].tick_params(axis="x", rotation=45)
    
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "daily_sentiment_trend.png"), 
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    for ticker in sorted(df["ticker_symbol"].unique()):
        ticker_df = df_agg[df_agg["ticker_symbol"] == ticker]
        if len(ticker_df) < 5:
            continue
            
        ticker_daily = ticker_df.groupby("post_date").agg(
            avg_sentiment=("sentiment_polarity", "mean"),
            sentiment_std=("sentiment_polarity", "std"),
            positive_ratio=("positive", "mean"),
            negative_ratio=("negative", "mean")
        ).reset_index()
        
        ticker_daily["post_date"] = pd.to_datetime(ticker_daily["post_date"])
        ticker_daily = ticker_daily.sort_values("post_date")
        
        fig, axes = plt.subplots(3, 1, figsize=(10, 9))
        
        axes[0].plot(ticker_daily["post_date"], ticker_daily["avg_sentiment"], 
                     color="#4C72B0", linewidth=2, marker="o", markersize=4)
        axes[0].axhline(y=0, color="#9E9E9E", linestyle="--", linewidth=1)
        axes[0].set_ylabel("Avg Sentiment", fontsize=10)
        axes[0].set_title(f"{ticker} - Daily Avg Sentiment", fontsize=12, pad=10)
        axes[0].grid(True, alpha=0.3)
        axes[0].tick_params(axis="x", rotation=45)
        
        axes[1].plot(ticker_daily["post_date"], ticker_daily["positive_ratio"], 
                     color="#55A868", linewidth=2, marker="o", markersize=4, label="Positive")
        axes[1].plot(ticker_daily["post_date"], ticker_daily["negative_ratio"], 
                     color="#C44E52", linewidth=2, marker="s", markersize=4, label="Negative")
        axes[1].set_ylabel("Ratio", fontsize=10)
        axes[1].set_title(f"{ticker} - Positive/Negative Ratio", fontsize=12, pad=10)
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.3)
        axes[1].tick_params(axis="x", rotation=45)
        
        axes[2].plot(ticker_daily["post_date"], ticker_daily["sentiment_std"], 
                     color="#8172B2", linewidth=2, marker="^", markersize=4)
        axes[2].set_xlabel("Date", fontsize=10)
        axes[2].set_ylabel("Sentiment Std", fontsize=10)
        axes[2].set_title(f"{ticker} - Sentiment Volatility", fontsize=12, pad=10)
        axes[2].grid(True, alpha=0.3)
        axes[2].tick_params(axis="x", rotation=45)
        
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"daily_sentiment_{ticker}.png"), 
                    dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_sentiment_stock_correlation(df_tweets: pd.DataFrame, df_stock: pd.DataFrame, 
                                      output_dir: str) -> None:
    """
    Calculate and plot correlation between daily sentiment and stock price metrics.
    Generates separate charts for each company.
    """
    if "post_date" not in df_tweets.columns or "sentiment_polarity" not in df_tweets.columns:
        print("  [Correlation] Missing required columns, skipping")
        return
    
    if "date" not in df_stock.columns or "close" not in df_stock.columns:
        print("  [Correlation] Stock data missing required columns, skipping")
        return
    
    # Calculate daily sentiment by ticker
    daily_sentiment = df_tweets.groupby(["post_date", "ticker_symbol"]).agg(
        avg_sentiment=("sentiment_polarity", "mean"),
        tweet_count=("sentiment_polarity", "count")
    ).reset_index()
    
    # Prepare stock data
    df_stock = df_stock.copy()
    df_stock["date"] = pd.to_datetime(df_stock["date"])
    daily_sentiment["post_date"] = pd.to_datetime(daily_sentiment["post_date"])
    
    # Merge sentiment with stock data
    merged = pd.merge(
        daily_sentiment,
        df_stock[["ticker_symbol", "date", "close", "price_change_pct"]],
        left_on=["ticker_symbol", "post_date"],
        right_on=["ticker_symbol", "date"],
        how="inner"
    )
    
    if len(merged) < 10:
        print("  [Correlation] Insufficient merged data, skipping")
        return
    
    # Calculate correlations for each ticker
    tickers = sorted(merged["ticker_symbol"].unique())
    correlations = []
    
    for ticker in tickers:
        ticker_data = merged[merged["ticker_symbol"] == ticker]
        if len(ticker_data) < 5:
            continue
        
        corr_price = ticker_data["avg_sentiment"].corr(ticker_data["close"])
        corr_change = ticker_data["avg_sentiment"].corr(ticker_data["price_change_pct"])
        
        correlations.append({
            "ticker": ticker,
            "sentiment_close_corr": corr_price,
            "sentiment_change_corr": corr_change,
            "n_days": len(ticker_data)
        })
    
    if not correlations:
        print("  [Correlation] No valid correlations calculated")
        return
    
    corr_df = pd.DataFrame(correlations)
    
    # Generate separate plots for each company
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]
    color_idx = 0
    
    for ticker in tickers:
        ticker_data = merged[merged["ticker_symbol"] == ticker].copy()
        if len(ticker_data) < 5:
            continue
        
        corr_price = ticker_data["avg_sentiment"].corr(ticker_data["close"])
        corr_change = ticker_data["avg_sentiment"].corr(ticker_data["price_change_pct"])
        
        # Sort by date for time series plot
        ticker_data = ticker_data.sort_values("post_date")
        
        # Normalize sentiment and price for comparison
        ticker_data["sentiment_norm"] = (ticker_data["avg_sentiment"] - ticker_data["avg_sentiment"].mean()) / ticker_data["avg_sentiment"].std()
        ticker_data["price_norm"] = (ticker_data["close"] - ticker_data["close"].mean()) / ticker_data["close"].std()
        
        # Create figure with 3 subplots for each company
        fig, axes = plt.subplots(3, 1, figsize=(12, 12))
        
        # Plot 1: Time series - Sentiment vs Price (normalized)
        ax1 = axes[0]
        ax1_twin = ax1.twinx()
        
        line1 = ax1.plot(ticker_data["post_date"], ticker_data["sentiment_norm"], 
                         color=colors[color_idx % len(colors)], linewidth=2, marker="o", 
                         markersize=4, label="Sentiment (Normalized)")
        line2 = ax1_twin.plot(ticker_data["post_date"], ticker_data["price_norm"], 
                             color="#C44E52", linewidth=2, marker="s", 
                             markersize=4, label="Price (Normalized)")
        
        ax1.set_ylabel("Sentiment (Normalized)", fontsize=10, color=colors[color_idx % len(colors)])
        ax1_twin.set_ylabel("Price (Normalized)", fontsize=10, color="#C44E52")
        ax1.set_title(f"{ticker} - Sentiment vs Stock Price Over Time", fontsize=13, pad=10)
        ax1.tick_params(axis="x", rotation=45)
        ax1.grid(True, alpha=0.3)
        
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, fontsize=9, loc="upper left")
        
        # Plot 2: Scatter plot with regression line
        ax2 = axes[1]
        ax2.scatter(ticker_data["avg_sentiment"], ticker_data["price_change_pct"],
                   alpha=0.6, color=colors[color_idx % len(colors)], s=60, edgecolors="white")
        
        # Add regression line
        if len(ticker_data) > 2:
            z = np.polyfit(ticker_data["avg_sentiment"], ticker_data["price_change_pct"], 1)
            p = np.poly1d(z)
            x_line = np.linspace(ticker_data["avg_sentiment"].min(), 
                                  ticker_data["avg_sentiment"].max(), 100)
            ax2.plot(x_line, p(x_line), color="#C44E52", linewidth=2, 
                    linestyle="--", label=f"Trend (r={corr_change:.2f})")
        
        ax2.set_xlabel("Average Daily Sentiment", fontsize=11)
        ax2.set_ylabel("Daily Price Change %", fontsize=11)
        ax2.set_title(f"{ticker} - Sentiment vs Price Change (r={corr_change:.3f})", fontsize=13, pad=10)
        ax2.axhline(y=0, color="#9E9E9E", linestyle="--", linewidth=1)
        ax2.axvline(x=0, color="#9E9E9E", linestyle="--", linewidth=1)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=10)
        
        # Plot 3: Bar chart of correlation coefficients
        ax3 = axes[2]
        x_pos = np.arange(2)
        bars = ax3.bar(x_pos, [corr_price, corr_change], 
                      color=[colors[color_idx % len(colors)], "#55A868"], 
                      edgecolor="white", width=0.5)
        
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(["Sentiment vs Close Price", "Sentiment vs Price Change"], fontsize=10)
        ax3.set_ylabel("Correlation Coefficient", fontsize=11)
        ax3.set_title(f"{ticker} - Correlation Coefficients", fontsize=13, pad=10)
        ax3.axhline(y=0, color="#9E9E9E", linestyle="--", linewidth=1)
        ax3.set_ylim(-1, 1)
        ax3.grid(True, alpha=0.3, axis="y")
        
        for bar, val in zip(bars, [corr_price, corr_change]):
            ax3.text(bar.get_x() + bar.get_width()/2., val,
                    f'{val:.3f}', ha="center", va="bottom" if val >= 0 else "top", fontsize=11)
        
        # Add annotation for correlation strength
        strength_price = "Strong" if abs(corr_price) > 0.5 else "Moderate" if abs(corr_price) > 0.3 else "Weak"
        strength_change = "Strong" if abs(corr_change) > 0.5 else "Moderate" if abs(corr_change) > 0.3 else "Weak"
        direction_price = "Positive" if corr_price > 0 else "Negative"
        direction_change = "Positive" if corr_change > 0 else "Negative"
        
        ax3.annotate(f"r = {corr_price:.3f}\n({strength_price} {direction_price})", 
                    xy=(0, corr_price), xytext=(0.3, corr_price + 0.2 if corr_price >= 0 else corr_price - 0.2),
                    fontsize=9, ha="left")
        ax3.annotate(f"r = {corr_change:.3f}\n({strength_change} {direction_change})", 
                    xy=(1, corr_change), xytext=(1.3, corr_change + 0.2 if corr_change >= 0 else corr_change - 0.2),
                    fontsize=9, ha="left")
        
        color_idx += 1
        
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"correlation_{ticker}.png"), 
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
    
    # Plot: Overall comparison bar chart
    if len(corr_df) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(corr_df))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, corr_df["sentiment_close_corr"], width, 
                         label="Sentiment vs Close Price", color="#4C72B0", edgecolor="white")
        bars2 = ax.bar(x + width/2, corr_df["sentiment_change_corr"], width, 
                         label="Sentiment vs Price Change %", color="#55A868", edgecolor="white")
        
        ax.set_ylabel("Correlation Coefficient", fontsize=11)
        ax.set_title("Sentiment-Stock Correlation Comparison by Company", fontsize=13, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(corr_df["ticker"], fontsize=11)
        ax.legend(fontsize=10)
        ax.axhline(y=0, color="#9E9E9E", linestyle="--", linewidth=1)
        ax.set_ylim(-1, 1)
        ax.grid(True, alpha=0.3, axis="y")
        
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.2f}', ha="center", va="bottom" if height >= 0 else "top", fontsize=10)
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.2f}', ha="center", va="bottom" if height >= 0 else "top", fontsize=10)
        
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "sentiment_stock_correlation_comparison.png"), 
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
    
    # Print summary statistics
    print(f"  [Correlation] Sentiment-Stock Analysis Results:")
    for _, row in corr_df.iterrows():
        direction = "Positive" if row["sentiment_change_corr"] > 0 else "Negative"
        print(f"     {row['ticker']}: sentiment-price r={row['sentiment_close_corr']:.3f}, "
              f"sentiment-change r={row['sentiment_change_corr']:.3f} ({direction})")
    print(f"     Average sentiment-change correlation: {corr_df['sentiment_change_corr'].mean():.3f}")
    print(f"     Positive correlations: {(corr_df['sentiment_change_corr'] > 0).sum()}/{len(corr_df)}")


def plot_dashboard(tokens: List[str], word_counts: Counter, sentiments: List[float],
                   ticker: str, tweet_count: int, output_path: str) -> None:
    """Dashboard: Word Cloud + Top Words + Sentiment Distribution."""
    try:
        from wordcloud import WordCloud
        has_wc = True
    except Exception:
        has_wc = False

    nrows = 3 if has_wc else 2
    fig, axes = plt.subplots(nrows, 1, figsize=(12, 5 + 4 * nrows))
    fig.suptitle(f"{ticker} — Topic Analysis Dashboard (n={tweet_count})", fontsize=15, y=0.995)

    row = 0
    # 1. Word Cloud
    if has_wc and len(tokens) >= 5:
        wc = WordCloud(width=1200, height=300, background_color="white",
                       max_words=100, colormap="viridis", collocations=False
                       ).generate(" ".join(tokens))
        axes[row].imshow(wc, interpolation="bilinear")
        axes[row].axis("off")
        axes[row].set_title("Word Cloud")
        row += 1

    # 2. Top-15 Words
    top_items = word_counts.most_common(15)
    words = [w for w, _ in top_items]
    freqs = [c for _, c in top_items]
    axes[row].barh(range(len(words)), freqs, color="#4C72B0", edgecolor="white")
    axes[row].set_yticks(range(len(words)))
    axes[row].set_yticklabels(words)
    axes[row].invert_yaxis()
    axes[row].set_xlabel("Frequency")
    axes[row].set_title("Top-15 Words")
    row += 1

    # 3. Sentiment Distribution
    if sentiments:
        bins = [-1.0, -0.5, 0.0, 0.0001, 0.5, 1.0]
        labels = ["Strong Neg", "Weak Neg", "Neutral", "Weak Pos", "Strong Pos"]
        dig = np.digitize(sentiments, bins) - 1
        counts = [int((dig == i).sum()) for i in range(len(labels))]
        axes[row].bar(labels, counts,
                      color=["#C44E52", "#D68A85", "#9E9E9E", "#7FB88A", "#2E8B57"],
                      edgecolor="white")
        axes[row].set_ylabel("Tweet Count")
        axes[row].set_title("Sentiment Distribution")
    else:
        axes[row].text(0.5, 0.5, "Insufficient Data", ha="center", va="center", fontsize=12)
        axes[row].axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 3. 情感计算 (轻量 TextBlob, 失败则降级)
# ============================================================
def compute_sentiment(text: str) -> float:
    try:
        from textblob import TextBlob
        return float(TextBlob(text).sentiment.polarity)
    except Exception:
        return 0.0


def compute_sentiment_batch(texts: List[str], batch_size: int = 1000) -> List[float]:
    """
    Batch compute sentiment scores for better performance on large datasets.
    Uses VADER if available (faster), otherwise falls back to simple lexicon.
    """
    from textblob import TextBlob
    
    # Try VADER first (faster for social media)
    try:
        import nltk
        from nltk.sentiment import SentimentIntensityAnalyzer
        nltk.download('vader_lexicon', quiet=True)
        sid = SentimentIntensityAnalyzer()
        
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            for text in batch:
                if not text or pd.isna(text):
                    results.append(0.0)
                else:
                    scores = sid.polarity_scores(str(text))
                    results.append(scores['compound'])
        return results
    except Exception:
        # Fallback to TextBlob
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            for text in batch:
                if not text or pd.isna(text):
                    results.append(0.0)
                else:
                    try:
                        results.append(float(TextBlob(str(text)).sentiment.polarity))
                    except Exception:
                        results.append(0.0)
        return results


# ============================================================
# 4. 主流程: 筛选 → 分组 → 分析 → 可视化 → 摘要输出
# ============================================================
def main():
    print("=" * 60)
    print("主题分析与可视化")
    print("=" * 60)

    # 加载数据
    csv_path = os.path.join(BASE, "tweet_text_features.csv")
    if not os.path.exists(csv_path):
        print(f"[错误] 找不到 {csv_path}, 请先运行 data_preprocessing.py")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"[加载] 原始推文总数: {len(df)}")

    # 必要字段校验
    required = ["ticker_symbol", "body", "like_num", "retweet_num", "comment_num"]
    for c in required:
        if c not in df.columns:
            print(f"[错误] 缺少列: {c}. 当前列: {list(df.columns)}")
            sys.exit(1)

    # 类型转换 (防止字段被读成 object)
    for c in ["like_num", "retweet_num", "comment_num"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    df["body"] = df["body"].fillna("").astype(str)

    # 筛选: like_num >= 5 AND retweet_num >= 5 AND comment_num >= 5
    mask = (df["like_num"] >= 5) & (df["retweet_num"] >= 5) & (df["comment_num"] >= 5)
    df_hot = df[mask].copy()
    print(f"[筛选] 高热度推文: {len(df_hot)} / {len(df)} (筛选条件: like/retweet/comment >= 5)")

    if len(df_hot) == 0:
        print("[警告] 没有满足条件的高热度推文, 无法做主题分析. 可尝试降低筛选阈值.")
        return

    stopwords = load_stopwords()

    # 按公司分组分析
    summary_rows = []
    company_counts: Dict[str, int] = {}

    for ticker in sorted(df_hot["ticker_symbol"].unique()):
        sub = df_hot[df_hot["ticker_symbol"] == ticker].copy()
        print(f"\n--- {ticker}: {len(sub)} 条高热度推文 ---")

        # 预处理 + 分词
        sub["cleaned"] = sub["body"].apply(clean_for_topic)
        all_tokens: List[str] = []
        for txt in sub["cleaned"].tolist():
            all_tokens.extend(tokenize(txt, stopwords))

        word_counts = Counter(all_tokens)

        # 情感得分 (用原始 body 计算, 结果更稳定)
        sentiments = [compute_sentiment(t) for t in sub["body"].tolist() if t.strip()]

        # 绘图
        plot_wordcloud(all_tokens, ticker,
                       os.path.join(PLOT_DIR, f"wordcloud_{ticker}.png"))
        plot_top_words(word_counts, ticker,
                       os.path.join(PLOT_DIR, f"topwords_{ticker}.png"))
        plot_sentiment(sentiments, ticker,
                       os.path.join(PLOT_DIR, f"sentiment_{ticker}.png"))
        plot_dashboard(all_tokens, word_counts, sentiments, ticker, len(sub),
                       os.path.join(PLOT_DIR, f"dashboard_{ticker}.png"))

        # 摘要信息
        top_k = word_counts.most_common(10)
        summary_rows.append({
            "ticker_symbol": ticker,
            "hot_tweet_count": len(sub),
            "avg_likes": round(sub["like_num"].mean(), 2),
            "avg_retweets": round(sub["retweet_num"].mean(), 2),
            "avg_comments": round(sub["comment_num"].mean(), 2),
            "mean_sentiment": round(float(np.mean(sentiments)), 4) if sentiments else 0.0,
            "median_sentiment": round(float(np.median(sentiments)), 4) if sentiments else 0.0,
            "top10_words": " | ".join([f"{w}({c})" for w, c in top_k]),
            "unique_tokens": len(word_counts),
        })
        company_counts[ticker] = len(sub)

    # 整体: 公司热度对比
    plot_company_volume(company_counts, os.path.join(PLOT_DIR, "company_volume.png"))

    # 情感趋势分析: 按日期和公司聚合
    print("\n[情感趋势] 绘制每日情感分析图表...")
    print("  计算情感得分 (使用批量处理)...")
    texts = df_hot["body"].fillna("").tolist()
    sentiments = compute_sentiment_batch(texts, batch_size=5000)
    df_hot["sentiment_polarity"] = sentiments
    print(f"  情感计算完成: {len(sentiments)} 条记录")
    plot_daily_sentiment_analysis(df_hot, PLOT_DIR)

    # 情感-股价相关性分析
    print("\n[相关性分析] 绘制情感与股价相关系数图...")
    stock_csv = os.path.join(BASE, "total_dataset.csv")
    if os.path.exists(stock_csv):
        df_stock = pd.read_csv(stock_csv)
        plot_sentiment_stock_correlation(df_hot, df_stock, PLOT_DIR)
    else:
        print("  [相关性] 未找到 total_dataset.csv, 跳过情感-股价相关性分析")

    # 摘要表输出
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(BASE, "topic_summary.csv"), index=False)
    print("\n" + "=" * 60)
    print("topic_summary.csv:")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    # 诊断: 保存筛选后的推文清单到一个小文件, 便于后续查看
    df_hot[["ticker_symbol", "post_date", "like_num", "retweet_num",
            "comment_num", "body"]].to_csv(os.path.join(BASE, "tweet_diagnostics.csv"), index=False)
    print(f"\n共生成 {len([f for f in os.listdir(PLOT_DIR) if f.endswith('.png')])} 张图, 位于: {PLOT_DIR}")
    print("全部完成 ✓")


if __name__ == "__main__":
    main()
