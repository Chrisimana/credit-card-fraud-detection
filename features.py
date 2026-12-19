"""Fungsi pendukung untuk proyek Credit Card Fraud Detection.

Dipakai bersama oleh notebook dan aplikasi Streamlit agar logika
feature engineering identik saat training dan saat prediksi.
"""
import numpy as np
import pandas as pd

V_COLS = [f'V{i}' for i in range(1, 29)]                      # komponen PCA hasil anonimisasi
FEATURES = V_COLS + ['log_amount', 'hour_sin', 'hour_cos']   # fitur yang masuk ke model
RAW_COLS = ['Time'] + V_COLS + ['Amount']                    # kolom mentah yang harus ada pada input


def add_features(df):
    """Feature engineering baris-per-baris (tidak memakai statistik seluruh data,
    sehingga aman dari data leakage).

    - log_amount        : log(1 + jumlah transaksi), meredam ekor kanan yang sangat panjang
    - hour_sin/hour_cos : jam relatif terhadap transaksi pertama (Time / 3600 mod 24), dikodekan
                          sirkular agar jam 23 dan jam 0 tampak berdekatan
    """
    df = df.copy()
    df['log_amount'] = np.log1p(df['Amount'])
    hour = (df['Time'] // 3600) % 24
    df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    return df
