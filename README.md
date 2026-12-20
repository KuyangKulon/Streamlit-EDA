# Analisis Ketersediaan & Kepuasan Civitas Akademika terhadap Fasilitas Kampus

Aplikasi interaktif **Streamlit** dan notebook **Jupyter (`.ipynb`)** untuk Evaluasi Akhir Semester (EAS) mata kuliah **Analisis Data Eksploratif**.

## Struktur File
- `app.py` — Aplikasi web Streamlit (11 bagian terurut, mode **Presentasi** ringkas & **Mode Belajar**, tombol **Next Bagian →**).
- `Analisis_Kepuasan_Fasilitas_Final.ipynb` — Notebook analisis lengkap (sinkron 100% dengan `app.py` dan sudah memuat seluruh output tabel & grafik).
- `Data_Fasilitas_Analisis.xlsx` — Dataset kuesioner (`Data_Asli` 165 responden, `Sampling_150`, `Data_Clean_150`).
- `requirements.txt` — Daftar dependensi Python untuk menjalankan lokal maupun deploy ke Streamlit Community Cloud.

## Pembagian Metode & Presenter
| Presenter | Metode Klasifikasi | Fokus Pembahasan |
|---|---|---|
| **Anggota A** | **Logistic Regression** | Persamaan logit, tuning `C`, evaluasi uji, & interpretasi **Odds Ratio** |
| **Anggota B** | **Random Forest** | Voting ansambel pohon, dampak tuning pada F1/Recall, **Feature Importance**, & aturan Jika–Maka |
| **Anggota C** | **Gaussian Naive Bayes** | Kurva normal & **Prior**, perbandingan 50× Repeated CV (uji *t* Nadeau–Bengio), Simulator, & Kesimpulan |

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy ke Streamlit Community Cloud (Streamlit Share)
1. Upload seluruh isi folder ini ke repositori GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io/), pilih repositori tersebut, branch utama, dan **Main file path**: `app.py`.
3. Klik **Deploy**.
# Streamlit-EDA
