"""
Live Data Pipeline - Volatility Forecasting
============================================
Fetches real data from Alpha Vantage and runs the model.

IMPORTANT: Free tier has strict rate limits (5 calls/min, 500/day)
This script is designed to be efficient with API calls.
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import warnings
warnings.filterwarnings('ignore')

API_KEY = "4ODRF5IC28I0TOJQ"
BASE_URL = "https://www.alphavantage.co/query"
RATE_LIMIT_DELAY = 15


def fetch_daily_data(symbol: str) -> pd.DataFrame:
    """Fetch daily OHLCV data."""
    print(f"Fetching {symbol} daily data...")
    
    url = f"{BASE_URL}?function=TIME_SERIES_DAILY&symbol={symbol}&outputsize=full&apikey={API_KEY}"
    r = requests.get(url)
    data = r.json()
    
    if "Time Series (Daily)" not in data:
        print(f"Error: {data.get('Note', data.get('Error Message', 'Unknown'))}")
        return pd.DataFrame()
    
    ts = data["Time Series (Daily)"]
    df = pd.DataFrame.from_dict(ts, orient='index')
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = ['open', 'high', 'low', 'close', 'volume']
    df = df.astype(float)
    
    print(f"  Got {len(df)} days: {df.index[0].date()} to {df.index[-1].date()}")
    return df


def calculate_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate all volatility features."""
    
    features = df.copy()
    
    # Realized volatility
    for window in [5, 10, 20, 60]:
        log_returns = np.log(df['close'] / df['close'].shift(1))
        features[f'rv_{window}d'] = log_returns.rolling(window).std() * np.sqrt(252)
        
        # Parkinson
        log_hl = np.log(df['high'] / df['low'])
        features[f'parkinson_{window}d'] = np.sqrt(
            (1 / (4 * np.log(2))) * (log_hl ** 2).rolling(window).mean()
        ) * np.sqrt(252)
        
        # Garman-Klass
        log_co = np.log(df['close'] / df['open'])
        gk = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)
        features[f'gk_{window}d'] = np.sqrt(gk.rolling(window).mean()) * np.sqrt(252)
    
    # Volatility ratios
    features['rv_ratio_5_20'] = features['rv_5d'] / features['rv_20d']
    features['rv_ratio_10_60'] = features['rv_10d'] / features['rv_60d']
    
    # Volatility changes
    features['rv_5d_chg_1d'] = features['rv_5d'].pct_change(1)
    features['rv_5d_chg_5d'] = features['rv_5d'].pct_change(5)
    features['rv_20d_chg_5d'] = features['rv_20d'].pct_change(5)
    
    # Returns
    features['return_1d'] = df['close'].pct_change(1)
    features['return_5d'] = df['close'].pct_change(5)
    features['return_10d'] = df['close'].pct_change(10)
    features['return_20d'] = df['close'].pct_change(20)
    
    # Absolute returns
    features['abs_return_1d'] = np.abs(features['return_1d'])
    features['abs_return_5d'] = np.abs(features['return_5d'])
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    features['rsi_14'] = 100 - (100 / (1 + rs))
    
    # Bollinger Band position
    sma = df['close'].rolling(20).mean()
    std = df['close'].rolling(20).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    features['bb_position'] = (df['close'] - lower) / (upper - lower)
    
    # Volume
    features['volume_sma_20'] = df['volume'].rolling(20).mean()
    features['volume_ratio'] = df['volume'] / features['volume_sma_20']
    
    # Day of week
    features['day_of_week'] = df.index.dayofweek
    
    # Lagged features
    for col in ['rv_5d', 'rv_10d', 'return_1d', 'abs_return_1d', 'volume_ratio']:
        features[f'{col}_lag1'] = features[col].shift(1)
    
    return features


def add_vix_features(features: pd.DataFrame, vix_df: pd.DataFrame) -> pd.DataFrame:
    """Add VIX-based features."""
    
    if vix_df.empty:
        return features
    
    vix = vix_df.reindex(features.index)
    
    features['vix_level'] = vix['close']
    features['vix_sma_10'] = vix['close'].rolling(10).mean()
    features['vix_sma_20'] = vix['close'].rolling(20).mean()
    features['vix_chg_1d'] = vix['close'].pct_change(1)
    features['vix_chg_5d'] = vix['close'].pct_change(5)
    features['vix_vs_sma20'] = features['vix_level'] / features['vix_sma_20'] - 1
    
    # VIX percentile
    def percentile_rank(x):
        if len(x) < 2:
            return np.nan
        return (x.iloc[:-1] < x.iloc[-1]).sum() / (len(x) - 1) * 100
    
    features['vix_percentile'] = vix['close'].rolling(252).apply(percentile_rank)
    
    return features


def create_target(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Create target variable."""
    
    log_returns = np.log(df['close'] / df['close'].shift(1))
    future_rv = log_returns.rolling(horizon).std().shift(-horizon) * np.sqrt(252)
    
    df['future_rv'] = future_rv
    df['iv_proxy'] = df['rv_20d']
    df['target'] = (future_rv > df['rv_20d']).astype(int)
    
    return df


def run_live_pipeline(ticker: str = "SPY"):
    """
    Run the full pipeline with live data.
    """
    print("="*60)
    print("LIVE DATA VOLATILITY FORECASTING")
    print("="*60)
    print(f"Ticker: {ticker}")
    print(f"Time: {datetime.now()}")
    print("="*60)
    
    # Fetch main ticker
    price_df = fetch_daily_data(ticker)
    if price_df.empty:
        print("Failed to get price data")
        return None
    
    time.sleep(RATE_LIMIT_DELAY)
    
    # Fetch VIX proxy (VIXY ETF)
    print("\nFetching VIX proxy (VIXY)...")
    vix_df = fetch_daily_data("VIXY")
    
    # Engineer features
    print("\nEngineering features...")
    features = calculate_all_features(price_df)
    
    if not vix_df.empty:
        features = add_vix_features(features, vix_df)
    
    # Create target
    print("Creating target...")
    model_df = create_target(features)
    
    # Select feature columns
# Core features only (top 10 by importance)
    feature_cols = [
    'return_10d',
    'bb_position',
    'rv_20d',
    'rsi_14',
    'return_5d',
    'volume_ratio',
    'vix_vs_sma20',
    'parkinson_20d',
    'rv_ratio_5_20',
    'vix_percentile',
    ]
    print(f"Features: {len(feature_cols)}")
    
    # Prepare data
    clean = model_df[feature_cols + ['target']].dropna()
    split_idx = int(len(clean) * 0.8)
    
    train = clean.iloc[:split_idx]
    test = clean.iloc[split_idx:]
    
    X_train = train[feature_cols]
    y_train = train['target']
    X_test = test[feature_cols]
    y_test = test['target']
    
    print(f"Train: {len(X_train)} samples")
    print(f"Test: {len(X_test)} samples")
    
    # Train models
    print("\n--- Training Logistic Regression ---")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
    
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_train_sc, y_train)
    
    lr_pred = lr.predict(X_test_sc)
    lr_prob = lr.predict_proba(X_test_sc)[:, 1]
    
    print(f"Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, lr_prob):.4f}")
    
    print("\n--- Training XGBoost ---")
    import xgboost as xgb
    
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        random_state=42,
        eval_metric='auc',
        early_stopping_rounds=20
    )
    
    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    xgb_pred = xgb_model.predict(X_test)
    xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
    
    print(f"Accuracy: {accuracy_score(y_test, xgb_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, xgb_prob):.4f}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Features:")
    print(importance.head(10).to_string(index=False))
    
    # Save
    importance.to_csv(f'{ticker}_feature_importance.csv', index=False)
    
    # Current prediction
    latest = model_df[feature_cols].dropna().iloc[-1:]
    if len(latest) > 0:
        latest_sc = scaler.transform(latest)
        lr_current = lr.predict_proba(latest_sc)[0, 1]
        xgb_current = xgb_model.predict_proba(latest)[0, 1]
        
        # ENSEMBLE: Average both models
        ensemble = (lr_current + xgb_current) / 2
        
        print("\n" + "="*60)
        print("CURRENT PREDICTION")
        print("="*60)
        print(f"Date: {model_df.index[-1].date()}")
        print(f"Current RV(20d): {model_df['rv_20d'].iloc[-1]:.2%}")
        print(f"Logistic: {lr_current:.2%}")
        print(f"XGBoost:  {xgb_current:.2%}")
        print(f"Ensemble: {ensemble:.2%}")
        
        # Only trade when models are within 15% of each other
        spread = abs(lr_current - xgb_current)
        
        if spread > 0.15:
            print(f"\n=> NO TRADE (model spread {spread:.0%} too wide)")
        elif ensemble > 0.55:
            print(f"\n=> Signal: LONG VOLATILITY")
        elif ensemble < 0.45:
            print(f"\n=> Signal: SHORT VOLATILITY")
        else:
            print(f"\n=> Signal: NEUTRAL")
    
    return {
        'model_df': model_df,
        'lr_model': lr,
        'xgb_model': xgb_model,
        'importance': importance
    }


if __name__ == "__main__":
    results = run_live_pipeline("SPY")
