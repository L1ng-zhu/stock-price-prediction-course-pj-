# -*- coding: utf-8 -*-
"""
=============================================================================
模拟炒股回测代码
=============================================================================
功能:
    1. 复用模型预测结果 (t+1 / t+7)
    2. 初始本金 10000 美元
    3. 交易逻辑: 预测上涨(标签1) → 开盘全仓买入; 预测下跌/持平(标签2) → 卖出
    4. 本金 = 前一次交易结束后的全部金额 (复利)
    5. 输出: 最终总资产、整体收益率、平均单次交易收益
=============================================================================
"""
import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple

BASE = os.path.dirname(os.path.abspath(__file__))
INITIAL_CAPITAL = 10000.0  # 初始本金


def load_test_data() -> pd.DataFrame:
    """加载测试集数据, 获取 open/close 价格."""
    print("加载测试集数据...")
    test = pd.read_csv(os.path.join(BASE, "test_set.csv"))
    test["date"] = pd.to_datetime(test["date"])
    print(f"测试集样本数: {len(test)}")
    return test


def load_predictions(task: str) -> Dict[str, pd.DataFrame]:
    """
    加载预测结果文件.
    
    Args:
        task: "t1" 或 "t7"
    
    Returns:
        dict: {模型名: 预测结果DataFrame}
    """
    preds = {}
    
    model_names = ["LogisticRegression", "RandomForest", "SVM", "XGBoost", "CNN"]
    for model in model_names:
        path = os.path.join(BASE, f"{task}_{model}_predictions.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["date"] = pd.to_datetime(df["date"])
            preds[model] = df
            print(f"  加载 {task}_{model}_predictions.csv: {len(df)} 条")
    
    tuned_path = os.path.join(BASE, f"tuned_{task}_predictions.csv")
    if os.path.exists(tuned_path):
        df = pd.read_csv(tuned_path)
        df["date"] = pd.to_datetime(df["date"])
        preds["TunedModel"] = df
        print(f"  加载 tuned_{task}_predictions.csv: {len(df)} 条")
    
    company_path = os.path.join(BASE, "company_predictions.csv")
    if os.path.exists(company_path):
        df = pd.read_csv(company_path)
        df["date"] = pd.to_datetime(df["date"])
        for model_type in df["model_type"].unique():
            model_df = df[df["model_type"] == model_type].copy()
            preds[f"Company_{model_type.upper()}"] = model_df
            print(f"  加载 company_predictions.csv ({model_type}): {len(model_df)} 条")
    
    return preds


def create_demo_predictions(test_df: pd.DataFrame, task: str) -> pd.DataFrame:
    """
    创建演示预测结果 (使用真实标签作为预测).
    
    当没有模型预测文件时, 使用真实标签进行回测演示.
    """
    label_col = "label_t1" if task == "t1" else "label_t7"
    
    demo = test_df[["date", "ticker_symbol", label_col]].copy()
    demo = demo.rename(columns={label_col: "pred_label"})
    demo["true_label"] = test_df[label_col].values
    
    return demo


def merge_with_prices(pred_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    合并预测结果与价格数据.
    """
    price_cols = ["date", "ticker_symbol", "open", "close", "adj_close"]
    price_df = test_df[price_cols].copy()
    
    merged = pred_df.merge(price_df, on=["date", "ticker_symbol"], how="left")
    merged = merged.dropna(subset=["open", "close"])
    
    return merged


def run_backtest(merged_df: pd.DataFrame, model_name: str, task: str) -> Dict:
    """
    执行回测.
    
    交易逻辑:
        - 空仓时, 预测上涨(标签1) → 按当日开盘价全仓买入
        - 持仓时, 预测下跌/持平(标签2) → 按当日收盘价卖出
        - 本金 = 前一次交易结束后的全部金额 (复利)
    
    Args:
        merged_df: 合并后的数据 (date, open, close, pred_label, ...)
        model_name: 模型名称
        task: 任务名称 (t1/t7)
    
    Returns:
        dict: 回测结果
    """
    df = merged_df.sort_values("date").reset_index(drop=True)
    
    capital = INITIAL_CAPITAL
    shares = 0.0
    in_position = False
    buy_price = 0.0
    
    total_trades = 0
    winning_trades = 0
    trade_returns = []
    
    daily_capital = []
    
    for idx, row in df.iterrows():
        open_price = row["open"]
        close_price = row["close"]
        pred_label = row["pred_label"]
        
        if in_position:
            if pred_label == 2:
                capital = shares * close_price
                trade_return = (close_price - buy_price) / buy_price
                trade_returns.append(trade_return)
                total_trades += 1
                if close_price > buy_price:
                    winning_trades += 1
                shares = 0.0
                in_position = False
        else:
            if pred_label == 1 and capital > 0:
                shares = capital / open_price
                buy_price = open_price
                in_position = True
        
        total_asset = capital + (shares * close_price if in_position else 0)
        daily_capital.append({
            "date": row["date"],
            "ticker_symbol": row["ticker_symbol"],
            "capital": capital,
            "shares": shares,
            "in_position": in_position,
            "total_asset": total_asset
        })
    
    if in_position:
        final_close = df.iloc[-1]["close"]
        capital = shares * final_close
        trade_return = (final_close - buy_price) / buy_price
        trade_returns.append(trade_return)
        total_trades += 1
        if final_close > buy_price:
            winning_trades += 1
    
    final_capital = capital
    total_return = (final_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    avg_trade_return = np.mean(trade_returns) * 100 if trade_returns else 0
    win_rate = winning_trades / total_trades * 100 if total_trades > 0 else 0
    
    daily_df = pd.DataFrame(daily_capital)
    daily_df.to_csv(os.path.join(BASE, f"backtest_daily_{task}_{model_name}.csv"), index=False)
    
    return {
        "model": model_name,
        "task": task,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": final_capital,
        "total_return_pct": total_return,
        "total_trades": total_trades,
        "winning_trades": winning_trades,
        "win_rate_pct": win_rate,
        "avg_trade_return_pct": avg_trade_return
    }


def run_backtest_by_company(merged_df: pd.DataFrame, model_name: str, task: str) -> Dict:
    """按公司分别回测, 然后汇总."""
    results_by_company = []
    
    for ticker in merged_df["ticker_symbol"].unique():
        ticker_df = merged_df[merged_df["ticker_symbol"] == ticker].copy()
        if len(ticker_df) < 10:
            continue
        
        result = run_backtest(ticker_df, f"{model_name}_{ticker}", task)
        results_by_company.append(result)
    
    if not results_by_company:
        return None
    
    avg_final = np.mean([r["final_capital"] for r in results_by_company])
    avg_return = np.mean([r["total_return_pct"] for r in results_by_company])
    total_trades = sum([r["total_trades"] for r in results_by_company])
    winning_trades = sum([r["winning_trades"] for r in results_by_company])
    avg_trade_return = np.mean([r["avg_trade_return_pct"] for r in results_by_company if r["total_trades"] > 0])
    
    return {
        "model": model_name,
        "task": task,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": avg_final,
        "total_return_pct": avg_return,
        "total_trades": total_trades,
        "winning_trades": winning_trades,
        "win_rate_pct": winning_trades / total_trades * 100 if total_trades > 0 else 0,
        "avg_trade_return_pct": avg_trade_return
    }


def print_results(results: list, task: str):
    """打印回测结果."""
    print("\n" + "=" * 80)
    print(f"回测结果 - {task} 预测任务")
    print("=" * 80)
    print(f"{'模型':<25} {'初始资金':>12} {'最终资金':>12} {'总收益率':>10} {'交易次数':>8} {'胜率':>8} {'单次收益':>10}")
    print("-" * 80)
    
    for r in results:
        win_rate = r.get("win_rate_pct", 0)
        print(f"{r['model']:<25} ${r['initial_capital']:>10.0f} ${r['final_capital']:>10.2f} "
              f"{r['total_return_pct']:>9.2f}% {r['total_trades']:>8} {win_rate:>7.1f}% "
              f"{r['avg_trade_return_pct']:>9.4f}%")
    
    print("=" * 80)


def main():
    print("=" * 80)
    print("模拟炒股回测")
    print("=" * 80)
    print(f"初始本金: ${INITIAL_CAPITAL:,.0f}")
    print("交易规则: 预测上涨 → 开盘全仓买入; 预测下跌/持平 → 卖出持仓")
    print("复利机制: 前一次交易结束后的全部金额作为下一次交易的本金")
    
    test_df = load_test_data()
    
    all_results = []
    
    for task in ["t1", "t7"]:
        print(f"\n{'='*80}")
        print(f"加载 {task} 预测结果...")
        print("=" * 80)
        
        preds = load_predictions(task)
        
        if not preds:
            print(f"未找到 {task} 预测结果文件, 使用真实标签进行演示回测")
            demo_pred = create_demo_predictions(test_df, task)
            preds["Demo_TrueLabel"] = demo_pred
        
        task_results = []
        
        for model_name, pred_df in preds.items():
            print(f"\n回测模型: {model_name}")
            
            merged = merge_with_prices(pred_df, test_df)
            
            if len(merged) == 0:
                print(f"  警告: 合并后无有效数据")
                continue
            
            print(f"  有效样本数: {len(merged)}")
            
            if "model_type" in pred_df.columns:
                result = run_backtest_by_company(merged, model_name, task)
            else:
                result = run_backtest(merged, model_name, task)
            
            if result:
                task_results.append(result)
                print(f"  最终资金: ${result['final_capital']:.2f}")
                print(f"  总收益率: {result['total_return_pct']:.2f}%")
                print(f"  交易次数: {result['total_trades']}")
                print(f"  胜率: {result['win_rate_pct']:.1f}%")
                print(f"  平均单次收益: {result['avg_trade_return_pct']:.4f}%")
        
        if task_results:
            print_results(task_results, task)
            all_results.extend(task_results)
    
    if all_results:
        summary_df = pd.DataFrame(all_results)
        summary_df.to_csv(os.path.join(BASE, "backtest_summary.csv"), index=False, float_format="%.4f")
        print(f"\n回测汇总已保存: backtest_summary.csv")
    
    print("\n回测完成!")


if __name__ == "__main__":
    main()
