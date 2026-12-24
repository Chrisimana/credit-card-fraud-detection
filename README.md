# Credit Card Fraud Detection

Model machine learning yang mendeteksi transaksi kartu kredit **penipuan** di antara transaksi yang sangat didominasi transaksi sah, lengkap dengan evaluasi berbasis waktu, kebijakan peringatan yang mempertimbangkan biaya, pengukuran kecepatan, dan demo interaktif.

> **Demo live:** https://credit-card-fraud-detection-jnsmjifdjye7aeytqzqzdi.streamlit.app/

---

## Proyek ini tentang apa?

Penipuan kartu kredit harus dideteksi dalam hitungan milidetik, padahal hanya sekitar 0,17% transaksi yang merupakan penipuan. Tim analis juga hanya mampu meninjau sejumlah peringatan per hari. Proyek ini menjawab empat pertanyaan:

1. **Dapatkah penipuan dikenali** dari transaksi lain, dan teknik penanganan data tidak seimbang mana yang benar-benar membantu?
2. **Seberapa andal hasilnya** pada transaksi yang lebih baru daripada data latih, lengkap dengan selang kepercayaannya?
3. **Transaksi mana yang sebaiknya diperingatkan** dengan mempertimbangkan biaya tinjau, nilai transaksi, dan kapasitas analis?
4. **Cukup cepatkah** untuk dipakai saat transaksi diproses?

## Mengapa pendekatannya begini?

| Keputusan | Alasan |
|---|---|
| **PR-AUC sebagai metrik utama**, bukan akurasi atau ROC-AUC | Model yang selalu menjawab "sah" sudah mencapai akurasi 99,83%. ROC-AUC juga terlalu optimistis: Logistic Regression mencapai ROC-AUC 0,941 pada validasi, tetapi PR-AUC hanya 0,531. |
| **Pembagian dan validasi berbasis waktu** | Data masa depan tidak tersedia saat model dilatih. Pembagian acak mencampur periode dan menghasilkan skor yang terlalu optimistis. |
| **Selang kepercayaan bootstrap** | Test set hanya memuat 74 penipuan, sehingga hasil tunggal dapat menyesatkan. |
| **Perbandingan teknik data tidak seimbang** | Pembobotan kelas, SMOTE, dan undersampling dibandingkan secara jujur. Pada XGBoost tidak ada yang membantu, dan semuanya menggeser skala skor. |
| **Isolation Forest sebagai pembanding** | Mengukur nilai tambah label penipuan dibanding sekadar mencari transaksi yang "aneh". |
| **Kebijakan peringatan berbasis penghematan bersih** | Yang penting adalah uang yang berhasil dicegah dikurangi biaya tinjau, bukan sekadar jumlah penipuan yang tertangkap. |
| **Analisis sensitivitas** | Biaya tinjau dan peluang pencegahan hanyalah asumsi, sehingga kesimpulan diuji pada berbagai nilai. |
| **Pengukuran latensi** | Deteksi penipuan hanya berguna bila hasilnya tersedia saat transaksi diproses. |

## Data

*Credit Card Fraud Detection* (Worldline dan ULB, Kaggle): transaksi kartu kredit pemegang kartu di Eropa selama dua hari pada September 2013. Setelah membuang 1.081 duplikat tersisa 283.726 transaksi dengan 473 penipuan (0,167%). Fitur `V1`-`V28` adalah komponen PCA yang dianonimkan, ditambah `Time`, `Amount`, dan target `Class`.

Berkas data berukuran sekitar 100 MB dan tidak disertakan di repositori. Notebook mengunduhnya otomatis ke folder `data/`.

## Hasil

Dievaluasi pada 20% transaksi terbaru (56.746 transaksi, 74 penipuan) yang tidak dipakai untuk memilih model, parameter, maupun kebijakan:

| Metrik | XGBoost (tuned) | Selang kepercayaan 95% | Logistic Regression |
|---|---|---|---|
| PR-AUC | **0,780** | 0,676 - 0,870 | 0,753 |
| ROC-AUC | **0,984** | 0,970 - 0,996 | 0,978 |
| Recall @ FPR 0,1% | **79,7%** | 68,7% - 87,8% | 81,1% |
| Recall @ FPR 1% | **86,5%** | 78,2% - 94,1% | 86,5% |

Pada test set, Logistic Regression hampir menyamai XGBoost dan selisihnya tidak dapat dibedakan dari kebetulan (hanya 74 penipuan). Keunggulan XGBoost lebih jelas pada validasi silang berbasis waktu (PR-AUC 0,771 vs 0,531).

### Teknik penanganan data tidak seimbang

![Perbandingan teknik imbalance](images/imbalance.png)

Pada XGBoost, tidak ada teknik yang meningkatkan hasil, dan semuanya menggelembungkan skor (rasio skor rata-rata terhadap prevalensi naik dari 0,89 menjadi 2,2 sampai 4,9 kali). Model akhir dilatih tanpa teknik tersebut.

### Kapasitas tinjauan

![Kapasitas tinjauan](images/capacity.png)

Meninjau hanya 0,1% transaksi dengan skor tertinggi (57 dari 56.746) menangkap 73% penipuan dengan precision 94,7%. Menambah anggaran hingga 0,5% tidak menambah penipuan yang tertangkap.

### Kebijakan peringatan

Dengan asumsi ilustratif (biaya tinjau 10 USD, peluang pencegahan 90%), pada test set:

| Kebijakan | Peringatan | Precision | Recall | Penghematan bersih |
|---|---|---|---|---|
| Threshold skor tetap | 58 | 94,8% | 74,3% | 3.104 USD |
| **Skor × jumlah transaksi** | 60 | 35,0% | 28,4% | **4.133 USD** |
| Kapasitas tetap (0,2% teratas) | 113 | 52,2% | 79,7% | 3.667 USD |
| Oracle (batas atas) | 74 | 100% | 100% | 6.215 USD |

![Perbandingan kebijakan](images/policy.png)

Aturan sadar-nominal menghemat paling banyak meskipun menangkap lebih sedikit kasus, karena 45 dari 74 penipuan bernilai 11 USD atau kurang dan tidak sepadan dengan biaya tinjau. Hasil sangat sensitif terhadap biaya tinjau per peringatan:

![Sensitivitas](images/sensitivity.png)

### Kecepatan

Dengan satu thread, menilai satu transaksi memerlukan median 4,7 ms (persentil ke-95: 6,8 ms), dan pemrosesan massal mencapai ±126.500 transaksi per detik. Pengukuran ini hanya mencakup waktu model, bukan jaringan maupun pengambilan fitur.

### Faktor yang paling memengaruhi skor

![SHAP summary](images/shap_summary.png)

Komponen `V4`, `V14`, `V12`, `V8`, dan `V11` paling berpengaruh. Karena fitur dianonimkan, SHAP menunjukkan komponen mana yang berpengaruh, bukan alasan bisnisnya.

## Aplikasi demo

Aplikasi Streamlit menyediakan dua mode: **satu transaksi** (pilih contoh transaksi sah atau penipuan, ubah nilainya, lalu lihat skor, keputusan peringatan, dan faktor penyebabnya) dan **banyak transaksi** (unggah CSV atau pakai data contoh untuk melihat peringatan teratas dan penghematan bersih). Aturan peringatan dapat dipilih di panel samping.

## Struktur repositori

```
.
├── Credit_Card_Fraud_Detection.ipynb   # analisis lengkap: data → model → kebijakan → SHAP
├── app.py                              # aplikasi demo Streamlit
├── features.py                         # feature engineering (dipakai notebook dan aplikasi)
├── requirements.txt                    # dependensi aplikasi (versi disematkan)
├── data/                               # data diunduh otomatis ke sini (tidak ikut Git)
├── models/
│   ├── fraud_pipeline.joblib           # pipeline terlatih (scaling + model)
│   ├── meta.json                       # parameter kebijakan, metrik test, latensi
│   └── sample_transactions.csv         # contoh transaksi untuk demo
└── images/                             # gambar untuk README
```

## Cara menjalankan

```bash
git clone https://github.com/Chrisimana/credit-card-fraud-detection.git
cd REPO
python -m venv .venv
.venv\Scripts\activate            # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

**Menjalankan ulang analisis:** buka notebook, pilih kernel `.venv`, lalu **Run All** (±10-15 menit; unduhan data dan tuning Optuna paling lama). Folder `models/` dan `images/` terisi ulang, dan `requirements.txt` diperbarui sesuai versi library yang dipakai.

**Deploy ke Streamlit Community Cloud:** buka [share.streamlit.io](https://share.streamlit.io), pilih *New app*, arahkan ke repositori ini dengan *Main file path* `app.py`, pilih **Python 3.12** pada *Advanced settings*, lalu *Deploy*.

> Berkas `models/fraud_pipeline.joblib` dibuat dengan scikit-learn 1.8.0 dan XGBoost 3.4.1. Versi lain dapat gagal memuatnya, itulah sebabnya `requirements.txt` menyematkan versi.

## Keterbatasan

- **Periode data yang pendek dan lama:** dua hari pada tahun 2013, tanpa musim, hari libur, maupun perubahan modus penipuan jangka panjang.
- **Fitur dianonimkan:** `V1`-`V28` tidak dapat ditafsirkan secara bisnis, dan fitur perilaku per kartu atau merchant tidak tersedia.
- **Jumlah penipuan sedikit:** hanya 74 kasus di test set, sehingga selang kepercayaan lebar dan selisih kecil antar-model tidak dapat dianggap nyata.
- **Keterlambatan label dan pergeseran konsep** tidak disimulasikan: pada praktik, label baru diketahui belakangan dan pola penipuan terus berubah.
- **Asumsi biaya ilustratif:** biaya tinjau dan peluang pencegahan bukan data nyata, jadi angka penghematan bukan klaim keuangan.
- **Kecepatan:** hanya waktu model pada satu mesin, belum termasuk jaringan dan beban puncak.

## Pengembangan lanjutan

Fitur perilaku per kartu (frekuensi dan jarak antar-transaksi), pelatihan ulang terjadwal dengan pemantauan *drift*, pendekatan semi-terawasi, fitur berbasis graf, dan pembelajaran peka-biaya yang langsung mengoptimalkan penghematan bersih.

## Kredit

Dataset: *Credit Card Fraud Detection* (Worldline dan Machine Learning Group, ULB, Kaggle). Library: scikit-learn, XGBoost, LightGBM, imbalanced-learn, Optuna, SHAP, Streamlit.

## Lisensi

Kode pada repositori ini berlisensi [MIT](LICENSE.md). Model dilatih sendiri dalam proyek ini, tetapi pemakaiannya tetap mengikuti ketentuan sumber data yang digunakan.
