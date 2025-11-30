# Gold Price Prediction & Forecasting (End-to-End ML Project)

Aplikasi web interaktif untuk memprediksi harga emas global (XAU/USD) hingga tahun 2026 menggunakan teknik Ensemble Machine Learning.

## Tujuan Project
Membangun pipeline Machine Learning yang mampu:
1. Mengambil data real-time dari Yahoo Finance API.
2. Melakukan cleaning & resampling data Time Series.
3. Melatih model Ensemble (Linear Regression + Random Forest).
4. Melakukan Recursive Forecasting untuk prediksi jangka panjang.

## 🛠️ Tech Stack
- **Python**: Bahasa pemrograman utama.
- **Streamlit**: Framework untuk Dashboard Web Interaktif.
- **Scikit-Learn**: Library Machine Learning.
- **Pandas & NumPy**: Manipulasi data.
- **Yfinance**: Data ingestion real-time.

## Cara Menjalankan Lokal
1. Clone repository ini.
2. Install library: `pip install -r requirements.txt`
3. Jalankan aplikasi: `streamlit run app.py`

## Hasil Model
Model berhasil memprediksi tren kenaikan harga emas di 2025 dengan Error Rate < 2% dibandingkan harga pasar real-time.