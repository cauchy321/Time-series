"""
动态双向耦合：ARIMA + LSTM 残差建模 + 随机森林集成（含 pmdarima.auto_arima 自动网格搜索）
保存路径: dynamic_coupled_arima_lstm_rf.py
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import random
import math
import time
from pmdarima import auto_arima

# -------------------------
# 配置
# -------------------------
TICKERS = ["AMD", "NVDA", "AVGO"]
PERIOD_DAYS = 90
LOOKBACK = 30               # LSTM 回看窗口
TEST_RATIO = 0.15
VAL_RATIO = 0.15
SCA_POP = 6                 # SCA 种群大小（调小以节省时间）
SCA_ITERS = 8               # SCA 迭代次数（调小）
SCA_EPOCHS_TRIAL = 8        # SCA 评估时 LSTM 训练 epoch（短）
FINAL_LSTM_EPOCHS = 30      # 最终训练 LSTM 时的 epoch
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# -------------------------
# 工具函数
# -------------------------
def fetch_close_series(ticker, period_days=90):
    end = datetime.now()
    start = end - timedelta(days=period_days)
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise RuntimeError(f"No data for {ticker}")
    return df[['Open','High','Low','Close','Volume']].copy()

def add_technical_indicators(df):
    df = df.copy()
    df['MA_5'] = df['Close'].rolling(5).mean()
    df['MA_10'] = df['Close'].rolling(10).mean()
    df['MA_20'] = df['Close'].rolling(20).mean()
    # RSI 简化实现
    delta = df['Close'].diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = -delta.clip(upper=0).rolling(14).mean()
    rs = up / (down + 1e-8)
    df['RSI'] = 100 - 100 / (1 + rs)
    df['Return'] = df['Close'].pct_change()
    df = df.dropna()
    return df

def train_test_split_series(series, test_ratio=0.15, val_ratio=0.15):
    n = len(series)
    test_size = int(n * test_ratio)
    val_size = int(n * val_ratio)
    train_end = n - test_size - val_size
    train = series[:train_end]
    val = series[train_end:train_end+val_size]
    test = series[train_end+val_size:]
    return train, val, test

# -------------------------
# ARIMA（使用 pmdarima.auto_arima 自动搜索 p,d,q）
# -------------------------

def fit_arima_and_forecast_auto(series, test_len, seasonal=False, max_p=5, max_q=5, max_P=0, m=1):
    """
    使用 pmdarima.auto_arima 在训练序列上自动搜索 ARIMA 超参数并对未来 test_len 步进行预测
    返回 (fitted_model, forecast_array, in_sample_pred_array)
    """
    # auto_arima 将自动选择 d，如果设置 d=None
    model = auto_arima(series,
                       start_p=0, start_q=0,
                       max_p=max_p, max_q=max_q,
                       seasonal=seasonal, m=m,
                       max_P=max_P,
                       stepwise=True,
                       suppress_warnings=True,
                       error_action='ignore',
                       trace=False)
    # 预测未来
    forecast = model.predict(n_periods=test_len)
    # 取得训练区的 in-sample 预测（用于残差计算）
    try:
        in_sample = model.predict_in_sample()
    except Exception:
        # 备用：使用 fittedvalues 如果可用
        try:
            in_sample = model.arima_res_.fittedvalues
        except Exception:
            # 最后退化为原序列
            in_sample = np.asarray(series)
    return model, np.asarray(forecast), np.asarray(in_sample)

# -------------------------
# LSTM：训练与递归预测残差
# -------------------------

def create_sequences(values, lookback):
    X, y = [], []
    for i in range(len(values) - lookback):
        X.append(values[i:i+lookback])
        y.append(values[i+lookback])
    return np.array(X), np.array(y)

def build_lstm_model(input_shape, units=32, lr=1e-3):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(units, activation='tanh'),
        layers.Dropout(0.2),
        layers.Dense(1)
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss='mse')
    return model

def recursive_lstm_predict(model, last_window, pred_len, scaler=None):
    window = last_window.copy().tolist()
    preds = []
    for _ in range(pred_len):
        arr = np.array(window[-len(last_window):]).reshape(1, len(last_window), 1)
        p = model.predict(arr, verbose=0)[0,0]
        preds.append(p)
        window.append(p)
    preds = np.array(preds)
    return preds

# -------------------------
# Sine-Cosine Algorithm (简化版) 用于 LSTM 超参搜索
# -------------------------

def sca_optimize_lstm(X_train, y_train, X_val, y_val, lookback, pop=6, iters=8):
    ub = np.array([128, -2.0])  # units, log10(lr)
    lb = np.array([16, -4.0])
    pop_mat = np.zeros((pop, 2))
    pop_mat[:,0] = np.random.randint(16, 129, size=pop)
    pop_mat[:,1] = np.random.uniform(-4.0, -2.0, size=pop)

    def fitness_of(candidate):
        units = int(round(candidate[0]))
        lr = 10 ** candidate[1]
        model = build_lstm_model((lookback,1), units=units, lr=lr)
        model.fit(X_train, y_train, epochs=SCA_EPOCHS_TRIAL, batch_size=16, verbose=0)
        loss = model.evaluate(X_val, y_val, verbose=0)
        tf.keras.backend.clear_session()
        return loss

    fitness = np.array([fitness_of(ind) for ind in pop_mat])
    best_idx = np.argmin(fitness)
    best = pop_mat[best_idx].copy()
    best_fit = fitness[best_idx]

    for t in range(iters):
        a = 2 - t * (2/iters)
        for i in range(pop):
            r1 = random.random(); r2 = random.random(); r3 = random.random(); r4 = random.random()
            A = 2 * a * r1 - a
            C = 2 * r2
            if r4 < 0.5:
                new_pos = pop_mat[i] + A * math.sin(r3) * abs(C * best - pop_mat[i])
            else:
                new_pos = pop_mat[i] + A * math.cos(r3) * abs(C * best - pop_mat[i])
            new_pos[0] = np.clip(new_pos[0], 16, 128)
            new_pos[1] = np.clip(new_pos[1], -4.0, -2.0)
            new_fit = fitness_of(new_pos)
            if new_fit < fitness[i]:
                pop_mat[i] = new_pos
                fitness[i] = new_fit
                if new_fit < best_fit:
                    best = new_pos.copy(); best_fit = new_fit
    best_units = int(round(best[0]))
    best_lr = 10 ** best[1]
    return best_units, best_lr

# -------------------------
# 主流程：逐只股票
# -------------------------
def evaluate_pipeline_for_ticker(ticker):
    print(f"\n==== Processing {ticker} ====")
    df = fetch_close_series(ticker, PERIOD_DAYS)
    df = add_technical_indicators(df)

    close = df['Close']
    train_s, val_s, test_s = train_test_split_series(close, test_ratio=TEST_RATIO, val_ratio=VAL_RATIO)

    # ARIMA: 自动搜索并预测
    arima_model, arima_fore, in_sample_pred = fit_arima_and_forecast_auto(train_s, test_len=len(test_s))

    # 训练段残差
    in_sample_pred = in_sample_pred[:len(train_s)]
    residuals_train = train_s.values - in_sample_pred

    # LSTM: 用 residuals_train 建模残差
    scaler_res = MinMaxScaler()
    res_scaled = scaler_res.fit_transform(residuals_train.reshape(-1,1)).flatten()

    X_seq, y_seq = create_sequences(res_scaled, LOOKBACK)
    if len(X_seq) < 5:
        raise RuntimeError("Not enough residual samples for LSTM training. Reduce LOOKBACK or collect more data.")

    val_portion = max(1, int(0.15 * len(X_seq)))
    X_train = X_seq[:-val_portion]; y_train = y_seq[:-val_portion]
    X_val = X_seq[-val_portion:]; y_val = y_seq[-val_portion:]

    X_train = X_train.reshape((-1, LOOKBACK, 1))
    X_val = X_val.reshape((-1, LOOKBACK, 1))
    y_train = y_train.reshape((-1, 1))
    y_val = y_val.reshape((-1, 1))

    print("SCA optimizing LSTM hyperparameters (quick trial)...")
    start_time = time.time()
    best_units, best_lr = sca_optimize_lstm(X_train, y_train, X_val, y_val, LOOKBACK, pop=SCA_POP, iters=SCA_ITERS)
    print(f"SCA best: units={best_units}, lr={best_lr:.4g}, time={time.time()-start_time:.1f}s")

    X_all, y_all = create_sequences(res_scaled, LOOKBACK)
    X_all = X_all.reshape((-1, LOOKBACK, 1)); y_all = y_all.reshape((-1,1))
    lstm_model = build_lstm_model((LOOKBACK,1), units=best_units, lr=best_lr)
    lstm_model.fit(X_all, y_all, epochs=FINAL_LSTM_EPOCHS, batch_size=16, verbose=0)

    # ARIMA 预测
    arima_pred = arima_fore.flatten()

    # LSTM 残差递归预测
    last_window = res_scaled[-LOOKBACK:]
    lstm_resid_pred_scaled = recursive_lstm_predict(lstm_model, last_window, pred_len=len(test_s))
    lstm_resid_pred = scaler_res.inverse_transform(lstm_resid_pred_scaled.reshape(-1,1)).flatten()

    # ARIMA + LSTM 残差
    arima_plus_lstm = arima_pred + lstm_resid_pred

    # 构建 RandomForest 特征
    test_idx = test_s.index
    features = []
    for i, idx in enumerate(test_idx):
        row = df.loc[idx]
        feat = [
            arima_pred[i],
            lstm_resid_pred[i],
            arima_plus_lstm[i],
            row['MA_5'],
            row['MA_10'],
            row['MA_20'],
            row['RSI'],
            row['Return']
        ]
        features.append(feat)
    X_test_feat = np.array(features)

    # 构造训练区特征-目标用于 RF
    train_features = []
    train_targets = []
    for i in range(LOOKBACK, len(residuals_train)):
        idx_full = train_s.index[i]
        arima_val = in_sample_pred[i]
        lstm_input_window = res_scaled[i-LOOKBACK:i]
        lstm_pred_scaled = lstm_model.predict(lstm_input_window.reshape(1,LOOKBACK,1), verbose=0)[0,0]
        lstm_pred = scaler_res.inverse_transform(np.array([[lstm_pred_scaled]]))[0,0]
        price_feat_row = df.loc[idx_full]
        feat = [
            arima_val,
            lstm_pred,
            arima_val + lstm_pred,
            price_feat_row['MA_5'],
            price_feat_row['MA_10'],
            price_feat_row['MA_20'],
            price_feat_row['RSI'],
            price_feat_row['Return']
        ]
        train_features.append(feat)
        train_targets.append(train_s.values[i])

    if len(train_features) < 5:
        final_pred = arima_plus_lstm
    else:
        rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED)
        rf.fit(np.array(train_features), np.array(train_targets))
        final_pred = rf.predict(X_test_feat)

    y_true = test_s.values
    preds = final_pred
    r2 = r2_score(y_true, preds)
    rmse = np.sqrt(mean_squared_error(y_true, preds))
    mae = mean_absolute_error(y_true, preds)

    print(f"{ticker} Results on test: R2={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}")
    return {
        'ticker': ticker,
        'y_true': y_true,
        'arima_pred': arima_pred,
        'lstm_resid_pred': lstm_resid_pred,
        'arima_plus_lstm': arima_plus_lstm,
        'final_pred': preds,
        'r2': r2, 'rmse': rmse, 'mae': mae
    }


def main():
    results = []
    for ticker in TICKERS:
        try:
            res = evaluate_pipeline_for_ticker(ticker)
            results.append(res)
        except Exception as e:
            print(f"Error for {ticker}: {e}")

    print("\n==== Summary ====")
    for r in results:
        print(f"{r['ticker']}: R2={r['r2']:.4f}, RMSE={r['rmse']:.4f}, MAE={r['mae']:.4f}")

if __name__ == "__main__":
    main()
