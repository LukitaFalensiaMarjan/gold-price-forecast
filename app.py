import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Konfigurasi Halaman
st.set_page_config(page_title="Gold Price Forecaster", layout="wide")

st.title("Gold Price Prediction Dashboard (2025-2026)")
st.markdown("""
Aplikasi ini memprediksi harga emas global menggunakan teknik **Ensemble Machine Learning** (kombinasi *Linear Regression* dan *Random Forest*).
""")

# Fungsi Loading Data (Cached agar cepat)
# --- 1. Fungsi Loading Data LIVE (YFINANCE) ---
@st.cache_data
def load_data():
    # st.write("Sedang mengambil data live dari Yahoo Finance...") # Debugging (Opsional)
    
    # A. Ambil Data Emas (Gold Futures)
    # Start dari 2001 biar sama kayak sejarah kita
    gold_data = yf.download('GC=F', start='2001-01-01', progress=False)
    
    # Ambil kolom 'Close' (Harga Penutupan)
    # Kadang yfinance return MultiIndex, kita pastikan ambil kolom yang benar
    if 'Close' in gold_data.columns:
        gold_series = gold_data['Close']
    else:
        gold_series = gold_data.iloc[:, 0] # Ambil kolom pertama jika struktur beda
        
    # Resample ke Bulanan (Ambil rata-rata bulan itu)
    gold_monthly = gold_series.resample('MS').mean()
    
    # B. Ambil Data Kurs (USD to IDR)
    kurs_data = yf.download('IDR=X', start='2001-01-01', progress=False)
    
    if 'Close' in kurs_data.columns:
        kurs_series = kurs_data['Close']
    else:
        kurs_series = kurs_data.iloc[:, 0]
        
    # Resample ke Bulanan
    kurs_monthly = kurs_series.resample('MS').mean()
    
    # C. Bersihkan Timezone (PENTING!)
    # Data API biasanya ada info jam/zona waktu (UTC), ini bikin error pas di-merge
    # Kita buang zona waktunya.
    gold_monthly.index = gold_monthly.index.tz_localize(None)
    kurs_monthly.index = kurs_monthly.index.tz_localize(None)
    
    # D. Gabungkan (Merge)
    df = pd.merge(gold_monthly, kurs_monthly, left_index=True, right_index=True, how='inner')
    df.columns = ['Gold_USD', 'Kurs_IDR']
    
    # Urutkan
    df.sort_index(inplace=True)
    
    return df

# Feature Engineering & Training 
def train_models(df):
    df_feat = df.copy()
    
    # Fitur Trend (Linear Regression)
    df_feat['Gold_Lag1'] = df_feat['Gold_USD']
    df_feat['Gold_Lag2'] = df_feat['Gold_USD'].shift(1)
    df_feat['Gold_Lag3'] = df_feat['Gold_USD'].shift(2)
    df_feat['Roll_3'] = df_feat['Gold_USD'].rolling(3).mean()
    df_feat['Roll_6'] = df_feat['Gold_USD'].rolling(6).mean()
    
    # Fitur Diff (Random Forest)
    df_feat['Gold_Diff'] = df_feat['Gold_USD'].diff()
    df_feat['Kurs_Diff'] = df_feat['Kurs_IDR'].diff()
    df_feat['Diff_Lag1'] = df_feat['Gold_Diff']
    df_feat['Diff_Lag2'] = df_feat['Gold_Diff'].shift(1)
    df_feat['Diff_Lag3'] = df_feat['Gold_Diff'].shift(2)
    df_feat['Roll_Diff_3'] = df_feat['Gold_Diff'].rolling(3).mean()
    df_feat['Roll_Diff_6'] = df_feat['Gold_Diff'].rolling(6).mean()
    
    # Target
    df_feat['Target_Next'] = df_feat['Gold_USD'].shift(-1)
    df_feat['Target_Diff'] = df_feat['Gold_Diff'].shift(-1)
    
    df_clean = df_feat.dropna()
    
    # Train LR
    feat_lr = ['Gold_Lag1', 'Gold_Lag2', 'Gold_Lag3', 'Roll_3', 'Roll_6', 'Kurs_IDR']
    model_lr = LinearRegression()
    model_lr.fit(df_clean[feat_lr], df_clean['Target_Next'])
    
    # Train RF
    feat_rf = ['Diff_Lag1', 'Diff_Lag2', 'Diff_Lag3', 'Roll_Diff_3', 'Roll_Diff_6', 'Kurs_Diff']
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
    model_rf.fit(df_clean[feat_rf], df_clean['Target_Diff'])
    
    return model_lr, model_rf, df_clean, feat_lr, feat_rf

# Main App Logic 
try:
    df = load_data()
    
    # Sidebar Controls
    st.sidebar.header("Pengaturan Prediksi")
    months_to_predict = st.sidebar.slider("Jumlah Bulan Prediksi", 6, 24, 17)
    
    with st.spinner('Sedang melatih model...'):
        model_lr, model_rf, df_train, f_lr, f_rf = train_models(df)
    
    # Lakukan Forecasting
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=months_to_predict, freq='MS')
    
    # Init History Lists
    hist_prices = df['Gold_USD'].iloc[-6:].values.tolist()
    hist_diffs = (df['Gold_USD'].diff()).iloc[-6:].values.tolist()
    last_kurs = df['Kurs_IDR'].iloc[-1]
    last_kurs_diff = (df['Kurs_IDR'].diff()).iloc[-1]
    last_real_price = df['Gold_USD'].iloc[-1]
    
    preds_lr = []
    preds_rf_diff = []
    
    for _ in future_dates:
        # LR Predict
        in_lr = np.array([[hist_prices[-1], hist_prices[-2], hist_prices[-3], 
                           np.mean(hist_prices[-3:]), np.mean(hist_prices[-6:]), last_kurs]])
        p_lr = model_lr.predict(in_lr)[0]
        preds_lr.append(p_lr)
        hist_prices.append(p_lr)
        hist_prices.pop(0)
        
        # RF Predict
        in_rf = np.array([[hist_diffs[-1], hist_diffs[-2], hist_diffs[-3], 
                           np.mean(hist_diffs[-3:]), np.mean(hist_diffs[-6:]), last_kurs_diff]])
        p_diff = model_rf.predict(in_rf)[0]
        preds_rf_diff.append(p_diff)
        hist_diffs.append(p_diff)
        hist_diffs.pop(0)
        
    # Gabungkan Hasil
    rf_prices = last_real_price + np.cumsum(preds_rf_diff)
    ensemble_prices = (np.array(preds_lr) + rf_prices) / 2
    
    df_future = pd.DataFrame({
        'Linear Regression': preds_lr,
        'Random Forest': rf_prices,
        'Ensemble (Final)': ensemble_prices
    }, index=future_dates)

    # TAMPILAN DASHBOARD 
    
    # Metric Utama
    col1, col2, col3 = st.columns(3)
    final_price = ensemble_prices[-1]
    start_price = df['Gold_USD'].iloc[-1]
    delta = final_price - start_price
    
    col1.metric("Harga Terakhir (Data)", f"${start_price:.2f}")
    col2.metric(f"Prediksi Akhir ({future_dates[-1].strftime('%b %Y')})", f"${final_price:.2f}", f"{delta:.2f}")
    col3.metric("Metode", "Ensemble (LR + RF)")
    
    # Grafik Utama
    st.subheader("Grafik Prediksi Harga Emas")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    # Plot Data Lama
    ax.plot(df.index[-24:], df['Gold_USD'].iloc[-24:], label='Data Historis (2 Tahun Terakhir)', color='black', linewidth=2)
    # Plot Prediksi
    ax.plot(df_future.index, df_future['Linear Regression'], '--', color='green', alpha=0.5, label='Linear Regression (Conservative)')
    ax.plot(df_future.index, df_future['Random Forest'], '--', color='red', alpha=0.5, label='Random Forest (Aggressive)')
    ax.plot(df_future.index, df_future['Ensemble (Final)'], color='purple', linewidth=3, label='Ensemble (Recommended)')
    
    ax.set_title("Forecast Harga Emas")
    ax.set_ylabel("USD")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    # Tabel Data
    with st.expander("Lihat Detail Angka Prediksi"):
        st.dataframe(df_future)

except FileNotFoundError:
    st.error("File CSV tidak ditemukan! Pastikan file 'gold_prices_global.csv' dan 'usd_idr_historical.clsx' ada di folder 'data/'.")
except Exception as e:
    st.error(f"Terjadi kesalahan: {e}")