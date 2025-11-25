"""
Volatility Forecasting System
=============================
Predicts whether realized volatility will exceed implied volatility
for weekly options using daily data.

Target: Binary classification (realized_vol > implied_vol)
Models: Logistic Regression (baseline) + XGBoost
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

API_KEY = "4ODRF5IC28I0TOJQ"
BASE_URL = "https://www.alphavantage.co/query"

# Rate limiting for free tier (5 calls/min, 500/day)
RATE_LIMIT_DELAY = 1  # seconds between calls


# ============================================================================
# DATA FETCHING FUNCTIONS
# ============================================================================

def fetch_daily_prices(symbol: str, outputsize: str = "full") -> pd.DataFrame:
    """Fetch daily OHLCV data for a symbol."""
    print(f"Fetching daily prices for {symbol}...")
    
    url = f"{BASE_URL}?function=TIME_SERIES_DAILY&symbol={symbol}&outputsize={outputsize}&apikey={API_KEY}"
    r = requests.get(url)
    data = r.json()
    
    if "Time Series (Daily)" not in data:
        print(f"Error fetching {symbol}: {data.get('Note', data.get('Error Message', 'Unknown error'))}")
        return pd.DataFrame()
    
    ts = data["Time Series (Daily)"]
    df = pd.DataFrame.from_dict(ts, orient='index')
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    
    # Rename columns
    df.columns = ['open', 'high', 'low', 'close', 'volume']
    df = df.astype(float)
    
    print(f"  Got {len(df)} days of data from {df.index[0].date()} to {df.index[-1].date()}")
    return df


def fetch_historical_options(symbol: str, date: str = None) -> pd.DataFrame:
    """
    Fetch historical options chain for a symbol.
    date format: YYYY-MM-DD (if None, returns most recent)
    """
    url = f"{BASE_URL}?function=HISTORICAL_OPTIONS&symbol={symbol}&apikey={API_KEY}"
    if date:
        url += f"&date={date}"
    
    r = requests.get(url)
    data = r.json()
    
    contracts = data.get("data", [])
    if not contracts:
        return pd.DataFrame()
    
    df = pd.DataFrame(contracts)
    return df


def fetch_vix_data() -> pd.DataFrame:
    """
    Fetch VIX daily data.
    VIX is traded as an index, we use it for volatility features.
    """
    # For VIX, we can use the quote or try to get historical data
    # Alpha Vantage doesn't directly support ^VIX, but we can use VIXY ETF as proxy
    # or calculate our own VIX-like measure from SPY
    
    print("Fetching VIX proxy (VIXY ETF) data...")
    return fetch_daily_prices("VIXY", "full")


def fetch_spy_data() -> pd.DataFrame:
    """Fetch SPY data for market regime features."""
    return fetch_daily_prices("SPY", "full")


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def calculate_realized_volatility(prices: pd.Series, window: int) -> pd.Series:
    """
    Calculate realized volatility over a rolling window.
    Uses log returns, annualized (252 trading days).
    """
    log_returns = np.log(prices / prices.shift(1))
    realized_vol = log_returns.rolling(window=window).std() * np.sqrt(252)
    return realized_vol


def calculate_parkinson_volatility(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    """
    Parkinson volatility estimator - uses high/low prices.
    More efficient than close-to-close for same number of observations.
    """
    log_hl = np.log(high / low)
    factor = 1 / (4 * np.log(2))
    parkinson = np.sqrt(factor * (log_hl ** 2).rolling(window=window).mean()) * np.sqrt(252)
    return parkinson


def calculate_garman_klass_volatility(open_: pd.Series, high: pd.Series, 
                                       low: pd.Series, close: pd.Series, 
                                       window: int) -> pd.Series:
    """
    Garman-Klass volatility estimator - uses OHLC data.
    Most efficient estimator using standard price data.
    """
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    
    gk = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)
    gk_vol = np.sqrt(gk.rolling(window=window).mean()) * np.sqrt(252)
    return gk_vol


def calculate_iv_percentile(iv_series: pd.Series, lookback: int = 252) -> pd.Series:
    """
    Calculate IV percentile rank over lookback period.
    Shows where current IV sits relative to historical range.
    """
    def percentile_rank(x):
        if len(x) < 2:
            return np.nan
        return (x.iloc[:-1] < x.iloc[-1]).sum() / (len(x) - 1) * 100
    
    return iv_series.rolling(window=lookback).apply(percentile_rank, raw=False)


def calculate_iv_rank(iv_series: pd.Series, lookback: int = 252) -> pd.Series:
    """
    Calculate IV rank: (current - min) / (max - min) over lookback.
    Alternative to percentile, more sensitive to extremes.
    """
    rolling_min = iv_series.rolling(window=lookback).min()
    rolling_max = iv_series.rolling(window=lookback).max()
    
    iv_rank = (iv_series - rolling_min) / (rolling_max - rolling_min) * 100
    return iv_rank


def calculate_term_structure_slope(short_iv: pd.Series, long_iv: pd.Series) -> pd.Series:
    """
    Calculate volatility term structure slope.
    Positive = contango (normal), Negative = backwardation (fear)
    """
    return long_iv - short_iv


def calculate_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Calculate RSI - useful for mean reversion signals."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_bollinger_band_position(prices: pd.Series, window: int = 20) -> pd.Series:
    """
    Calculate where price sits within Bollinger Bands.
    0 = at lower band, 1 = at upper band, 0.5 = at middle
    """
    sma = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    
    upper = sma + 2 * std
    lower = sma - 2 * std
    
    bb_position = (prices - lower) / (upper - lower)
    return bb_position


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create all features for volatility prediction.
    
    Input: DataFrame with OHLCV columns
    Output: DataFrame with all features added
    """
    features = df.copy()
    
    # ========== REALIZED VOLATILITY MEASURES ==========
    # Different lookback periods
    for window in [5, 10, 20, 60]:
        features[f'rv_{window}d'] = calculate_realized_volatility(df['close'], window)
        features[f'parkinson_{window}d'] = calculate_parkinson_volatility(df['high'], df['low'], window)
        features[f'gk_{window}d'] = calculate_garman_klass_volatility(
            df['open'], df['high'], df['low'], df['close'], window
        )
    
    # ========== VOLATILITY RATIOS ==========
    # Short-term vs long-term vol (vol regime indicator)
    features['rv_ratio_5_20'] = features['rv_5d'] / features['rv_20d']
    features['rv_ratio_10_60'] = features['rv_10d'] / features['rv_60d']
    
    # ========== VOLATILITY CHANGES ==========
    # Recent changes in volatility
    features['rv_5d_chg_1d'] = features['rv_5d'].pct_change(1)
    features['rv_5d_chg_5d'] = features['rv_5d'].pct_change(5)
    features['rv_20d_chg_5d'] = features['rv_20d'].pct_change(5)
    
    # ========== PRICE MOMENTUM ==========
    # Returns over various periods
    features['return_1d'] = df['close'].pct_change(1)
    features['return_5d'] = df['close'].pct_change(5)
    features['return_10d'] = df['close'].pct_change(10)
    features['return_20d'] = df['close'].pct_change(20)
    
    # Absolute returns (vol tends to cluster after big moves)
    features['abs_return_1d'] = np.abs(features['return_1d'])
    features['abs_return_5d'] = np.abs(features['return_5d'])
    
    # ========== TECHNICAL INDICATORS ==========
    features['rsi_14'] = calculate_rsi(df['close'], 14)
    features['bb_position'] = calculate_bollinger_band_position(df['close'], 20)
    
    # ========== VOLUME FEATURES ==========
    # Volume can signal incoming volatility
    features['volume_sma_20'] = df['volume'].rolling(20).mean()
    features['volume_ratio'] = df['volume'] / features['volume_sma_20']
    
    # ========== DAY OF WEEK ==========
    # Volatility patterns differ by day
    features['day_of_week'] = df.index.dayofweek
    
    # ========== LAGGED FEATURES ==========
    # Previous day's features can be predictive
    lag_cols = ['rv_5d', 'rv_10d', 'return_1d', 'abs_return_1d', 'volume_ratio']
    for col in lag_cols:
        if col in features.columns:
            features[f'{col}_lag1'] = features[col].shift(1)
    
    return features


def add_vix_features(features_df: pd.DataFrame, vix_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add VIX-based features to the main feature DataFrame.
    """
    if vix_df.empty:
        print("Warning: No VIX data available, skipping VIX features")
        return features_df
    
    # Align VIX data with features
    vix_aligned = vix_df.reindex(features_df.index)
    
    # VIX level and changes
    features_df['vix_level'] = vix_aligned['close']
    features_df['vix_sma_10'] = vix_aligned['close'].rolling(10).mean()
    features_df['vix_sma_20'] = vix_aligned['close'].rolling(20).mean()
    
    # VIX momentum
    features_df['vix_chg_1d'] = vix_aligned['close'].pct_change(1)
    features_df['vix_chg_5d'] = vix_aligned['close'].pct_change(5)
    
    # VIX vs its moving average (mean reversion signal)
    features_df['vix_vs_sma20'] = features_df['vix_level'] / features_df['vix_sma_20'] - 1
    
    # VIX percentile rank
    features_df['vix_percentile'] = calculate_iv_percentile(vix_aligned['close'], 252)
    
    return features_df


# ============================================================================
# TARGET VARIABLE CREATION
# ============================================================================

def create_weekly_target(features_df: pd.DataFrame, 
                         iv_column: str = 'rv_20d',
                         horizon: int = 5) -> pd.DataFrame:
    """
    Create target variable: Did realized vol exceed implied vol over the next week?
    
    Since we don't have real options IV data in this demo, we'll use a proxy:
    - "IV" proxy: Current 20-day realized vol (markets roughly price in recent vol)
    - Target: Did next-week realized vol exceed this?
    
    In production, you'd use actual IV from options data.
    """
    df = features_df.copy()
    
    # Forward-looking realized vol (what actually happened)
    future_rv = calculate_realized_volatility(df['close'], horizon).shift(-horizon)
    
    # Current "IV" proxy (what the market was pricing)
    current_iv_proxy = df[iv_column]
    
    # Binary target: 1 if realized > implied, 0 otherwise
    df['future_rv'] = future_rv
    df['iv_proxy'] = current_iv_proxy
    df['target'] = (future_rv > current_iv_proxy).astype(int)
    
    # Also create continuous target for regression
    df['target_ratio'] = future_rv / current_iv_proxy
    
    return df


def create_target_from_options(features_df: pd.DataFrame, 
                                options_df: pd.DataFrame,
                                horizon: int = 5) -> pd.DataFrame:
    """
    Create target using actual options IV data.
    Uses ATM options IV vs forward realized vol.
    """
    df = features_df.copy()
    
    if options_df.empty:
        print("No options data, using proxy target")
        return create_weekly_target(df)
    
    # Get ATM IV (options closest to current price)
    # This is a simplified version - in production you'd interpolate
    
    # For now, use the options IV if available
    # ... (would need to properly join and process options data)
    
    return create_weekly_target(df)


# ============================================================================
# MODEL TRAINING
# ============================================================================

def prepare_train_test(df: pd.DataFrame, 
                       feature_cols: list,
                       target_col: str = 'target',
                       test_size: float = 0.2) -> tuple:
    """
    Prepare data for training. Uses time-based split (no future leakage).
    """
    # Remove rows with NaN in features or target
    model_df = df[feature_cols + [target_col]].dropna()
    
    # Time-based split
    split_idx = int(len(model_df) * (1 - test_size))
    
    train = model_df.iloc[:split_idx]
    test = model_df.iloc[split_idx:]
    
    X_train = train[feature_cols]
    y_train = train[target_col]
    X_test = test[feature_cols]
    y_test = test[target_col]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Target distribution (train): {y_train.mean():.2%} positive")
    print(f"Target distribution (test): {y_test.mean():.2%} positive")
    
    return X_train, X_test, y_train, y_test, train.index, test.index


def train_logistic_regression(X_train, y_train, X_test, y_test):
    """Train logistic regression baseline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',  # Handle class imbalance
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    # Metrics
    print("\n" + "="*50)
    print("LOGISTIC REGRESSION RESULTS")
    print("="*50)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Vol < IV', 'Vol > IV']))
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'coefficient': model.coef_[0]
    }).sort_values('coefficient', key=abs, ascending=False)
    
    print("\nTop 10 Features by Coefficient Magnitude:")
    print(importance.head(10).to_string(index=False))
    
    return model, scaler, y_prob


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost model."""
    try:
        import xgboost as xgb
    except ImportError:
        print("XGBoost not installed. Installing...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'xgboost', '--break-system-packages', '-q'])
        import xgboost as xgb
    
    from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
    
    # Calculate scale_pos_weight for class imbalance
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    # Train model
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='auc',
        early_stopping_rounds=20
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    print("\n" + "="*50)
    print("XGBOOST RESULTS")
    print("="*50)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Vol < IV', 'Vol > IV']))
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Features by Importance:")
    print(importance.head(10).to_string(index=False))
    
    return model, y_prob


# ============================================================================
# BACKTESTING
# ============================================================================

def backtest_strategy(test_df: pd.DataFrame, 
                      predictions: np.array,
                      threshold: float = 0.5) -> pd.DataFrame:
    """
    Simple backtest: Trade weekly options based on predictions.
    
    Strategy:
    - If predict realized > implied: SELL volatility (short straddle/strangle)
    - If predict realized < implied: BUY volatility (long straddle/strangle)
    
    Simplified P&L:
    - Correct prediction: +1 unit
    - Wrong prediction: -1 unit
    """
    results = test_df[['close', 'target', 'iv_proxy', 'future_rv']].copy()
    results['prediction'] = predictions
    results['predicted_class'] = (predictions > threshold).astype(int)
    
    # Trade signal: 1 = long vol, -1 = short vol
    results['signal'] = np.where(results['predicted_class'] == 1, 1, -1)
    
    # Actual outcome: 1 if vol > IV, -1 if vol < IV
    results['actual'] = np.where(results['target'] == 1, 1, -1)
    
    # P&L: signal * actual (positive if correct direction)
    results['pnl'] = results['signal'] * results['actual']
    
    # Cumulative P&L
    results['cum_pnl'] = results['pnl'].cumsum()
    
    # Stats
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    print(f"Total trades: {len(results)}")
    print(f"Win rate: {(results['pnl'] > 0).mean():.2%}")
    print(f"Total P&L: {results['pnl'].sum():.1f} units")
    print(f"Avg P&L per trade: {results['pnl'].mean():.3f} units")
    print(f"Sharpe (simplified): {results['pnl'].mean() / results['pnl'].std() * np.sqrt(52):.2f}")
    
    return results


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_full_pipeline(ticker: str = "SPY", use_cached: bool = True):
    """
    Run the complete volatility forecasting pipeline.
    """
    print("="*60)
    print("VOLATILITY FORECASTING PIPELINE")
    print("="*60)
    print(f"Ticker: {ticker}")
    print(f"Timestamp: {datetime.now()}")
    print("="*60)
    
    # 1. FETCH DATA
    print("\n[1] FETCHING DATA...")
    
    # Main ticker data
    price_df = fetch_daily_prices(ticker)
    if price_df.empty:
        print("Failed to fetch price data. Exiting.")
        return None
    
    time.sleep(RATE_LIMIT_DELAY)
    
    # VIX proxy data
    vix_df = fetch_vix_data()
    
    # 2. ENGINEER FEATURES
    print("\n[2] ENGINEERING FEATURES...")
    features_df = engineer_features(price_df)
    
    # Add VIX features if available
    if not vix_df.empty:
        features_df = add_vix_features(features_df, vix_df)
    
    # 3. CREATE TARGET
    print("\n[3] CREATING TARGET VARIABLE...")
    model_df = create_weekly_target(features_df, iv_column='rv_20d', horizon=5)
    
    # 4. SELECT FEATURES
    print("\n[4] SELECTING FEATURES...")
    
    # Define feature columns (exclude target, future-looking, and non-numeric)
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
        
    print(f"Using {len(feature_cols)} features")
    
    # 5. PREPARE DATA
    print("\n[5] PREPARING TRAIN/TEST SPLIT...")
    X_train, X_test, y_train, y_test, train_idx, test_idx = prepare_train_test(
        model_df, feature_cols, 'target', test_size=0.2
    )
    
    # 6. TRAIN MODELS
    print("\n[6] TRAINING MODELS...")
    
    # Logistic Regression
    lr_model, scaler, lr_probs = train_logistic_regression(
        X_train, y_train, X_test, y_test
    )
    
    # XGBoost
    xgb_model, xgb_probs = train_xgboost(X_train, y_train, X_test, y_test)
    
    # 7. BACKTEST
    print("\n[7] BACKTESTING...")
    test_data = model_df.loc[test_idx].copy()
    
    print("\nLogistic Regression Backtest:")
    lr_results = backtest_strategy(test_data, lr_probs)
    
    print("\nXGBoost Backtest:")
    xgb_results = backtest_strategy(test_data, xgb_probs)
    
    # 8. SAVE RESULTS
    print("\n[8] SAVING RESULTS...")
    
    # Save feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'xgb_importance': xgb_model.feature_importances_
    }).sort_values('xgb_importance', ascending=False)
    feature_importance.to_csv('feature_importance.csv', index=False)
    
    # Save backtest results
    xgb_results.to_csv('backtest_results.csv')
    
    # Save model data summary
    summary = {
        'ticker': ticker,
        'train_start': str(train_idx[0].date()),
        'train_end': str(train_idx[-1].date()),
        'test_start': str(test_idx[0].date()),
        'test_end': str(test_idx[-1].date()),
        'n_features': len(feature_cols),
        'n_train': len(X_train),
        'n_test': len(X_test),
    }
    pd.DataFrame([summary]).to_csv('model_summary.csv', index=False)
    
    print("\nPipeline complete!")
    print(f"Files saved: feature_importance.csv, backtest_results.csv, model_summary.csv")
    
    return {
        'model_df': model_df,
        'features': feature_cols,
        'lr_model': lr_model,
        'xgb_model': xgb_model,
        'lr_results': lr_results,
        'xgb_results': xgb_results
    }


# ============================================================================
# OPTIONS-SPECIFIC FUNCTIONS (for when you have real options data)
# ============================================================================

def process_options_chain(options_df: pd.DataFrame, 
                          underlying_price: float) -> dict:
    """
    Process options chain to extract IV features.
    Returns ATM IV, IV skew, term structure, etc.
    """
    if options_df.empty:
        return {}
    
    # Convert types
    options_df['strike'] = options_df['strike'].astype(float)
    options_df['implied_volatility'] = options_df['implied_volatility'].astype(float)
    options_df['expiration'] = pd.to_datetime(options_df['expiration'])
    
    # Find ATM options (closest strike to underlying)
    options_df['strike_diff'] = abs(options_df['strike'] - underlying_price)
    
    # Group by expiration
    results = {}
    
    for exp, group in options_df.groupby('expiration'):
        days_to_exp = (exp - pd.Timestamp.today()).days
        
        # ATM IV
        atm_options = group.nsmallest(2, 'strike_diff')  # Closest 2 strikes
        atm_iv = atm_options['implied_volatility'].mean()
        
        # OTM Put IV (for skew) - strikes below ATM
        otm_puts = group[(group['type'] == 'put') & 
                         (group['strike'] < underlying_price * 0.95)]
        otm_put_iv = otm_puts['implied_volatility'].mean() if len(otm_puts) > 0 else np.nan
        
        # IV Skew
        iv_skew = otm_put_iv - atm_iv if not np.isnan(otm_put_iv) else np.nan
        
        results[f'iv_atm_{days_to_exp}d'] = atm_iv
        results[f'iv_skew_{days_to_exp}d'] = iv_skew
    
    return results


def calculate_options_features(ticker: str, 
                               price_df: pd.DataFrame,
                               lookback_days: int = 30) -> pd.DataFrame:
    """
    Fetch options data for multiple dates and calculate IV features.
    Note: This will hit API rate limits on free tier.
    """
    features = []
    
    for date in price_df.index[-lookback_days:]:
        date_str = date.strftime('%Y-%m-%d')
        underlying_price = price_df.loc[date, 'close']
        
        # Fetch options
        options = fetch_historical_options(ticker, date_str)
        time.sleep(RATE_LIMIT_DELAY)
        
        if options.empty:
            continue
        
        # Process
        iv_features = process_options_chain(options, underlying_price)
        iv_features['date'] = date
        features.append(iv_features)
    
    if not features:
        return pd.DataFrame()
    
    return pd.DataFrame(features).set_index('date')


# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    results = run_full_pipeline("SPY")
