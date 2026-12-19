"""Demo interaktif: deteksi penipuan kartu kredit.

Jalankan secara lokal:  streamlit run app.py
(jalankan notebook terlebih dahulu agar folder models/ terisi)
"""
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from features import FEATURES, RAW_COLS, add_features

st.set_page_config(page_title='Fraud Detector', page_icon='🛡️', layout='wide')


@st.cache_resource
def load_artifacts():
    model = joblib.load('models/fraud_pipeline.joblib')
    clf = model.named_steps['model']
    clf.set_params(n_jobs=1)                      # batasi thread agar hemat memori di server kecil
    clf.get_booster().set_param({'nthread': 1})
    with open('models/meta.json', encoding='utf-8') as f:
        meta = json.load(f)
    sample = pd.read_csv('models/sample_transactions.csv')
    return model, meta, sample


model, meta, sample = load_artifacts()
pol = meta['policy']
RULES = ['Skor tetap (threshold)', 'Skor x jumlah (sadar nominal)']


def score_frame(raw):
    """Skor risiko penipuan untuk DataFrame yang memuat kolom mentah (Time, V1..V28, Amount)."""
    return model.predict_proba(add_features(raw)[FEATURES])[:, 1]


def alert_of(score, amount, rule):
    if rule == RULES[0]:
        return score >= pol['threshold_fixed']
    return score * amount >= pol['tau_amount']


@st.cache_data
def sample_scores():
    return score_frame(sample[RAW_COLS])


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header('Tentang model')
    st.write(meta['model'])
    m = meta['metrics_test']
    st.caption(f"Dievaluasi pada {m['n_test']:,} transaksi test (berisi {m['n_fraud_test']} penipuan) "
               'yang lebih baru daripada data latih.')
    c1, c2 = st.columns(2)
    c1.metric('PR-AUC', f"{m['pr_auc']:.3f}")
    c2.metric('ROC-AUC', f"{m['roc_auc']:.3f}")
    c1.metric('Recall @FPR 0,1%', f"{m['recall_fpr_0_1pct']:.1%}")
    c2.metric('Latensi p50', f"{meta['latency']['p50_ms']:.1f} ms")
    st.divider()
    st.subheader('Aturan peringatan')
    rule = st.radio('Kapan transaksi diperingatkan?', RULES,
                    help='Skor tetap: skor >= threshold. Sadar nominal: skor x jumlah transaksi >= ambang, sehingga '
                         'transaksi bernilai besar lebih mudah diperingatkan.')
    st.caption(f"Threshold {pol['threshold_fixed']:.2f} | ambang skor x jumlah {pol['tau_amount']:.1f} USD | "
               f"biaya tinjau {pol['review_cost']:.0f} USD (asumsi ilustratif)")
    st.divider()
    st.caption('Data: Credit Card Fraud Detection (ULB/Kaggle). Fitur V1-V28 adalah komponen PCA yang '
               'dianonimkan, sehingga tidak dapat dibaca sebagai atribut nyata. Skor adalah skor risiko untuk '
               'pemeringkatan, bukan probabilitas yang terkalibrasi.')

# ----------------------------------------------------------------------------- header
st.title('🛡️ Fraud Detector')
st.write('Model memberi **skor risiko penipuan** untuk transaksi kartu kredit dan memutuskan apakah transaksi '
         'perlu diperingatkan untuk ditinjau. Coba satu transaksi contoh, atau nilai banyak transaksi sekaligus.')

tab1, tab2 = st.tabs(['Satu transaksi', 'Banyak transaksi (CSV)'])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    c_a, c_b = st.columns(2)
    kind = c_a.selectbox('Jenis contoh', ['Transaksi sah', 'Transaksi penipuan'])
    pool = sample[sample['Class'] == (1 if kind == 'Transaksi penipuan' else 0)].reset_index(drop=True)
    n_opt = min(len(pool), 15)
    idx = c_b.selectbox('Nomor contoh', list(range(1, n_opt + 1)))
    row = pool.iloc[idx - 1]
    sid = f'{kind}-{idx}'

    st.subheader('Atur transaksi')
    k1, k2 = st.columns(2)
    amount = k1.number_input('Jumlah transaksi (USD)', min_value=0.0, max_value=30000.0, value=float(row['Amount']),
                             step=1.0, key=f'amt_{sid}')
    hour = k2.slider('Jam (relatif terhadap transaksi pertama)', 0, 23, int((row['Time'] // 3600) % 24), key=f'hr_{sid}')

    st.caption('Komponen paling berpengaruh (hasil PCA, tanpa satuan). Komponen lain mengikuti contoh terpilih.')
    cols = st.columns(3)
    overrides = {}
    slider_feats = [f for f in meta['top_features'] if f in meta['feature_ranges']]   # hanya komponen V
    for i, feat in enumerate(slider_feats):
        lo, hi = meta['feature_ranges'][feat]
        lo, hi = min(lo, float(row[feat])), max(hi, float(row[feat]))
        overrides[feat] = cols[i % 3].slider(feat, float(lo), float(hi), float(row[feat]), key=f'{feat}_{sid}')

    if st.button('Nilai transaksi', type='primary'):
        raw = row[RAW_COLS].to_frame().T.astype(float)
        raw['Amount'] = amount
        raw['Time'] = hour * 3600 + (row['Time'] % 3600)
        for feat, val in overrides.items():
            raw[feat] = val
        feats = add_features(raw)[FEATURES]
        score = float(model.predict_proba(feats)[0, 1])
        alert = bool(alert_of(score, amount, rule))
        pct = float((sample_scores()[sample['Class'] == 0] < score).mean() * 100)

        left, right = st.columns([1, 2])
        with left:
            st.metric('Skor risiko penipuan', f'{score:.3f}')
            st.progress(min(max(score, 0.0), 1.0))
            if alert:
                st.error('**Diperingatkan.** Transaksi ini perlu ditinjau.')
            else:
                st.success('**Tidak diperingatkan.** Transaksi dianggap sah.')
            st.caption(f'Skor lebih tinggi daripada {pct:.1f}% transaksi sah pada sampel contoh.')
            st.caption(f"Label sebenarnya contoh asli: **{'penipuan' if row['Class'] == 1 else 'sah'}** "
                       '(bisa berbeda dari penilaian bila nilai di atas diubah).')

        with right:
            st.subheader('Faktor yang paling memengaruhi skor')
            scaled = model.named_steps['sc'].transform(feats)
            contribs = model.named_steps['model'].get_booster().predict(xgb.DMatrix(scaled), pred_contribs=True)[0][:-1]
            labels = [f'{f} = {float(feats.iloc[0][f]):.2f}' for f in FEATURES]
            top = pd.Series(contribs, index=labels).sort_values(key=np.abs, ascending=False).head(8).sort_values()
            st.bar_chart(top.rename('Pengaruh terhadap skor (log-odds)'), horizontal=True)
            st.caption('Batang ke kanan (positif) menaikkan skor penipuan, ke kiri menurunkannya. '
                       'Dihitung langsung dari model (kontribusi SHAP bawaan XGBoost).')
    else:
        st.info('Pilih contoh, ubah nilainya bila perlu, lalu klik **Nilai transaksi**.')

# ----------------------------------------------------------------------------- tab 2
with tab2:
    st.write('Unggah CSV berisi kolom `Time`, `V1`-`V28`, dan `Amount` (kolom `Class` bersifat opsional, '
             'untuk menghitung ketepatan).')
    up = st.file_uploader('Berkas CSV', type='csv')
    use_sample = st.button('Gunakan data contoh')
    if use_sample:
        st.session_state['use_sample'] = True
    data = None
    if up is not None:
        data = pd.read_csv(up, nrows=50000)
    elif st.session_state.get('use_sample'):
        data = sample.copy()
        st.caption('Data contoh memuat seluruh penipuan pada test set dan sebagian transaksi sah, sehingga '
                   'proporsi penipuannya jauh lebih tinggi daripada kenyataan.')

    if data is not None:
        missing = [c for c in RAW_COLS if c not in data.columns]
        if missing:
            st.error(f'Kolom berikut belum ada: {", ".join(missing[:8])}')
        else:
            scores = score_frame(data[RAW_COLS].astype(float))
            alerts = alert_of(scores, data['Amount'].values, rule)
            out = data.assign(skor=scores, peringatan=alerts)
            a, b, c = st.columns(3)
            a.metric('Jumlah transaksi', f'{len(out):,}')
            b.metric('Diperingatkan', f'{int(alerts.sum()):,}')
            c.metric('Porsi diperingatkan', f'{alerts.mean():.2%}')
            if 'Class' in out.columns:
                y = out['Class'].values
                caught = int((alerts & (y == 1)).sum())
                d, e, f = st.columns(3)
                d.metric('Penipuan tertangkap', f'{caught} dari {int(y.sum())}')
                e.metric('Precision', f'{caught / max(int(alerts.sum()), 1):.1%}')
                saved = pol['prevent'] * out.loc[alerts & (y == 1), 'Amount'].sum() - pol['review_cost'] * alerts.sum()
                f.metric('Penghematan bersih (asumsi)', f'{saved:,.0f} USD')
            st.subheader('20 transaksi dengan skor tertinggi')
            cols_show = ['Amount', 'skor', 'peringatan'] + (['Class'] if 'Class' in out.columns else [])
            st.dataframe(out.sort_values('skor', ascending=False).head(20)[cols_show], width='stretch')
            st.download_button('Unduh hasil (CSV)', out.to_csv(index=False).encode('utf-8'), 'hasil_skor.csv', 'text/csv')
    else:
        st.info('Unggah CSV atau klik **Gunakan data contoh**.')
