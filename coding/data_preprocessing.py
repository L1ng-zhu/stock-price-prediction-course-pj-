# -*- coding: utf-8 -*-
"""
数据预处理
功能: 加载股票数据和推文数据, 合并处理, 生成特征和标签
"""
import os
import re
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
STOCK_DIR = os.path.join(BASE, "Stock_price")
TWEET_DIR = os.path.join(BASE, "Tweet")

# 初始化 VADER 情感分析器
USE_VADER = False
sid = None

try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    nltk.download('vader_lexicon', quiet=True)
    sid = SentimentIntensityAnalyzer()
    USE_VADER = True
    print("[INFO] VADER sentiment analyzer loaded successfully")
except Exception as e:
    USE_VADER = False
    print(f"[WARNING] VADER not available: {e}. Using fallback method.")

def clean_text(text):
    """清洗英文文本"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(text.split())
    return text

def get_sentiment(text):
    """计算情感极性得分 - 使用 VADER (优先) 或简单词匹配(兜底)"""
    if not text or pd.isna(text):
        return 0.0
    
    if USE_VADER:
        # 使用 VADER 进行情感分析
        scores = sid.polarity_scores(str(text))
        return scores['compound']
    else:
        # 兜底方法：简单词匹配
        positive_words = ['good', 'great', 'excellent', 'amazing', 'love', 'best', 'positive', 'happy', 'success', 'profit', 'up', 'rise', 'bullish']
        negative_words = ['bad', 'terrible', 'awful', 'hate', 'worst', 'negative', 'sad', 'failure', 'loss', 'down', 'drop', 'bearish']
        
        words = str(text).split()
        pos_count = sum(1 for w in words if w in positive_words)
        neg_count = sum(1 for w in words if w in negative_words)
        
        total = pos_count + neg_count
        if total == 0:
            return 0.0
        return (pos_count - neg_count) / total

def main():
    print("=" * 60)
    print("Data Preprocessing - Start")
    print("=" * 60)

    print("\n[1/6] Loading stock data...")
    tickers = ['AAPL', 'AMZN', 'GOOG', 'GOOGL', 'MSFT', 'TSLA']
    stock_data = {}
    for t in tickers:
        df = pd.read_csv(os.path.join(STOCK_DIR, t + ".csv"))
        df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        stock_data[t] = df
        print(f"  {t}: {len(df)} rows")

    print("\n[2/6] Loading tweet data...")
    tweet_df = pd.read_csv(os.path.join(TWEET_DIR, "tweet.csv"))
    ct_df = pd.read_csv(os.path.join(TWEET_DIR, "company_tweet.csv"))
    print(f"  Tweets: {len(tweet_df)}")
    print(f"  Tweet-company links: {len(ct_df)}")

    print("\n[3/6] Merging data...")
    merged = ct_df.merge(tweet_df, on='tweet_id', how='inner')
    print(f"  Merged: {len(merged)} tweets with stock tags")
    
    filtered = merged[merged['ticker_symbol'].isin(tickers)]
    print(f"  Target stock tweets: {len(filtered)}")

    print("\n[4/6] Aggregating daily features...")
    filtered['post_date'] = pd.to_datetime(filtered['post_date'], unit='s').dt.date
    filtered['date'] = pd.to_datetime(filtered['post_date'])
    
    tweet_agg = filtered.groupby(['ticker_symbol', 'date']).agg({
        'tweet_id': 'count',
        'like_num': 'sum',
        'retweet_num': 'sum',
        'comment_num': 'sum',
        'body': lambda x: ' '.join(str(s) for s in x if pd.notna(s))
    }).reset_index()
    
    tweet_agg = tweet_agg.rename(columns={
        'tweet_id': 'tweet_count',
        'like_num': 'total_likes',
        'retweet_num': 'total_retweets',
        'comment_num': 'total_comments',
        'body': 'combined_text'
    })
    
    tweet_agg['cleaned_text'] = tweet_agg['combined_text'].apply(clean_text)
    tweet_agg['sentiment_polarity'] = tweet_agg['cleaned_text'].apply(get_sentiment)
    print(f"  Aggregation done: {len(tweet_agg)} records")

    print("\n[5/6] Merging with stock data...")
    all_dfs = []
    for ticker, df in stock_data.items():
        ticker_tweets = tweet_agg[tweet_agg['ticker_symbol'] == ticker]
        base_cols = ['ticker_symbol', 'date', 'tweet_count', 'total_likes', 'total_retweets',
                     'total_comments', 'combined_text', 'cleaned_text', 'sentiment_polarity']
        available_cols = [c for c in base_cols if c in ticker_tweets.columns]
        
        merged_df = df.merge(ticker_tweets[available_cols], on=['date'], how='left')
        merged_df['ticker_symbol'] = ticker
        all_dfs.append(merged_df)
    
    final_df = pd.concat(all_dfs, ignore_index=True)
    
    for df in [final_df]:
        for c in ['tweet_count', 'total_likes', 'total_retweets', 'total_comments']:
            if c in df.columns:
                df[c] = df[c].fillna(0).astype(int)
        for c in ['combined_text', 'cleaned_text']:
            if c in df.columns:
                df[c] = df[c].fillna('')
        if 'sentiment_polarity' in df.columns:
            df['sentiment_polarity'] = df['sentiment_polarity'].fillna(0.0)
    
    print(f"  Combined: {len(final_df)} rows")

    print("\n[6/6] Creating labels and splitting...")
    final_df = final_df.sort_values(['ticker_symbol', 'date']).reset_index(drop=True)
    
    for i in [1, 7]:
        label_col = f'label_t{i}'
        final_df[label_col] = final_df.groupby('ticker_symbol')['adj_close'].shift(-i)
        final_df[label_col] = (final_df[label_col] > final_df['adj_close']).astype(int) + 1
        final_df.loc[final_df.groupby('ticker_symbol').tail(i).index, label_col] = 2
    
    final_df['intraday_range'] = (final_df['high'] - final_df['low']) / final_df['open']
    final_df['price_change_pct'] = final_df['adj_close'].pct_change()
    
    MIN_DATE = pd.Timestamp("2015-01-01")
    n_before = len(final_df)
    final_df = final_df[final_df['date'] >= MIN_DATE].reset_index(drop=True)
    print(f"  [Filter pre-2015] {n_before} -> {len(final_df)} rows")
    
    n_before = len(final_df)
    final_df = final_df[final_df['tweet_count'] > 0].reset_index(drop=True)
    print(f"  [Filter tweet_count=0] {n_before} -> {len(final_df)} rows")

    ordered = [c for c in ['ticker_symbol', 'date', 'open', 'high', 'low', 'close', 'adj_close', 'volume',
                           'intraday_range', 'price_change_pct',
                           'tweet_count', 'total_likes', 'total_retweets', 'total_comments',
                           'sentiment_polarity', 'label_t1', 'label_t7',
                           'combined_text', 'cleaned_text'] if c in final_df.columns]
    final_df = final_df[ordered]

    
    n_total = len(final_df)
    train_size = int(n_total * 0.7)
    val_size = int(n_total * 0.2)
    
    train_df = final_df.iloc[:train_size].reset_index(drop=True)
    val_df = final_df.iloc[train_size:train_size+val_size].reset_index(drop=True)
    test_df = final_df.iloc[train_size+val_size:].reset_index(drop=True)
    
    print(f"  Train: {len(train_df)}")
    print(f"  Val: {len(val_df)}")
    print(f"  Test: {len(test_df)}")


    feat_cols_only = [c for c in ordered if c not in ['combined_text', 'cleaned_text']]
    feat_only_df = final_df[feat_cols_only].copy()
    feat_only_df.to_csv(os.path.join(BASE, "features_dataset.csv"), index=False)
    final_df.to_csv(os.path.join(BASE, "total_dataset.csv"), index=False)
    print(f"  features_dataset.csv saved ({len(feat_only_df)} rows)")

    for split_df, name in [(train_df, "train_set"), (val_df, "val_set"), (test_df, "test_set")]:
        cols_to_save = [c for c in split_df.columns if c != 'combined_text']
        split_df[cols_to_save].to_csv(os.path.join(BASE, f"{name}.csv"), index=False)
    print("  train_set.csv / val_set.csv / test_set.csv saved (with cleaned_text)")

    tweet_text = filtered[['tweet_id', 'ticker_symbol', 'post_date', 'body', 'like_num', 'retweet_num', 'comment_num']].copy()
    tweet_text['post_date'] = pd.to_datetime(tweet_text['post_date'])
    tweet_text.to_csv(os.path.join(BASE, "tweet_text_features.csv"), index=False)
    print(f"  tweet_text_features.csv saved ({len(tweet_text)} rows)")

    print("\n" + "=" * 60)
    print("All Done")
    print("=" * 60)

if __name__ == "__main__":
    main()
