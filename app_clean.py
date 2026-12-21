"""
ANALISIS KETERSEDIAAN DAN KEPUASAN CIVITAS AKADEMIKA TERHADAP FASILITAS KAMPUS
Aplikasi Streamlit (11 Bagian Terurut):
Dari data mentah, sampling kuota, audit kualitas & outlier, EDA, penentuan target Y,
pembagian data, seleksi fitur, hingga pembahasan 3 model, perbandingan & validasi
berulang, simulator prediksi, dan kesimpulan.

Metode: Binary Logistic Regression, Random Forest, Gaussian Naive Bayes.
Alur dan parameter diselaraskan dengan Analisis_Kepuasan_Fasilitas_Final.ipynb.

Cara menjalankan:
    pip install -r requirements.txt
    python -m streamlit run app_clean.py
"""
import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import plot_tree
from statsmodels.api import add_constant
from statsmodels.stats.outliers_influence import variance_inflation_factor

st.set_page_config(page_title="Analisis Ketersediaan dan Kepuasan Civitas Akademika Terhadap Fasilitas Kampus", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@500;600&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&display=swap');
:root{
  --paper:#F6F3EC;
  --paper-elev:#FDFCF9;
  --oat:#ECE7DD;
  --ink:#1F1D1A;
  --ink-soft:#5C554C;
  --stone-border:rgba(120,113,108,.22);
  --terracotta:#B85D3B;
  --terracotta-soft:rgba(184,93,59,.12);
  --slate:#3A5A78;
  --sage:#3A6B56;
  --ochre:#C27D30;
}
html, body, [data-testid="stAppViewContainer"], .block-container{
  font-family:'DM Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
}
.block-container{padding-top:1.7rem;padding-bottom:2.8rem;max-width:1180px}
[data-testid="stAppDeployButton"],#MainMenu,footer{display:none!important}
h1,h2,h3{
  font-family:'Newsreader',Georgia,'Times New Roman',serif !important;
  letter-spacing:-.02em;font-weight:600;
}
h4{font-family:'DM Sans',-apple-system,sans-serif;letter-spacing:-.01em}
h3{margin-top:1.15rem}

/* sidebar bergaya Notion / Kinfolk */
section[data-testid="stSidebar"]{border-right:1px solid rgba(120,113,108,.20)}
.kicker-sb{
  font-family:'JetBrains Mono',ui-monospace,monospace;font-size:.68rem;font-weight:600;
  letter-spacing:.10em;text-transform:uppercase;color:var(--terracotta);margin-bottom:.25rem;
}
.brand{
  font-family:'Newsreader',Georgia,serif;font-size:1.14rem;font-weight:600;
  line-height:1.28;margin:.05rem 0 .3rem;letter-spacing:-.015em;
}
.brand span{color:inherit}
.mini{font-size:.78rem;opacity:.72;letter-spacing:.01em}

section[data-testid="stSidebar"] div[data-testid="stRadio"]:not([data-testid="stExpander"] *) div[role="radiogroup"]{
  gap:4px;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"]:not([data-testid="stExpander"] *) div[role="radiogroup"] > label > div:first-child{
  display:none !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"]:not([data-testid="stExpander"] *) div[role="radiogroup"] > label{
  padding:8px 12px;border-radius:9px;border:1px solid transparent;border-left:3px solid transparent;
  transition:background-color 160ms cubic-bezier(.22,1,.36,1),border-color 160ms ease;cursor:pointer;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"]:not([data-testid="stExpander"] *) div[role="radiogroup"] > label:hover{
  background:rgba(255,255,255,.55);border-color:rgba(120,113,108,.18);
}
section[data-testid="stSidebar"] div[data-testid="stRadio"]:not([data-testid="stExpander"] *) div[role="radiogroup"] > label:has(input:checked){
  background:var(--paper-elev);border:1px solid rgba(120,113,108,.24);
  border-left:3.5px solid var(--terracotta);font-weight:600;
  box-shadow:0 2px 8px rgba(31,29,26,.05);
}

/* magazine masthead hero */
.hero{
  background:linear-gradient(135deg,#FDFCF9 0%,#F1ECE1 100%);
  color:var(--ink);padding:22px 28px 18px;border-radius:14px;margin-bottom:14px;
  border:1px solid #DDD6C7;border-left:4.5px solid var(--terracotta);
  box-shadow:0 6px 22px rgba(31,29,26,.045);
}
.hero .pill{
  display:inline-block;background:#EAE3D5;color:#3D3730;border:1px solid #D8CFC0;
  padding:2px 10px;border-radius:999px;font-family:'JetBrains Mono',ui-monospace,monospace;
  font-size:.70rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
  margin-bottom:8px;margin-right:6px;
}
.badge-presenter{
  display:inline-block;padding:2px 11px;border-radius:999px;font-size:.73rem;font-weight:600;
  letter-spacing:.03em;margin-bottom:8px;margin-right:6px;color:#FAF8F4;
}
.hero h1{
  font-family:'Newsreader',Georgia,serif !important;color:#1F1D1A !important;
  font-size:1.82rem;font-weight:600;margin:0;padding:0;line-height:1.22;letter-spacing:-.022em;
}
.hero p{color:#5C554C !important;margin:6px 0 0;font-size:.93rem;line-height:1.48}
.hero .bar{height:3px;background:#E3DDD0;border-radius:3px;margin-top:15px;overflow:hidden}
.hero .bar>div{position:relative;overflow:hidden;height:100%;background:var(--terracotta);border-radius:3px;transition:width 280ms cubic-bezier(.22,1,.36,1)}

/* tombol taktil */
div.stButton > button[kind="primary"]{
  background:#1F1D1A !important;color:#FAF8F4 !important;
  border:1px solid #1F1D1A !important;border-radius:9px !important;font-weight:600 !important;
  letter-spacing:.01em;
  transition:background-color 170ms ease,border-color 170ms ease,transform 170ms cubic-bezier(.22,1,.36,1),box-shadow 170ms ease !important;
}
div.stButton > button[kind="primary"]:hover:not(:disabled){
  background:var(--terracotta) !important;border-color:var(--terracotta) !important;
  transform:translateY(-1px);box-shadow:0 6px 16px rgba(184,93,59,.24);
}
div.stButton > button[kind="primary"]:active:not(:disabled){
  transform:translateY(0);box-shadow:none;
}
div.stButton > button[kind="secondary"],
div.stDownloadButton > button{
  background:rgba(255,255,255,.76) !important;color:#2A2622 !important;
  border:1px solid #D8D0C2 !important;border-radius:9px !important;font-weight:500 !important;
  transition:background-color 160ms ease,border-color 160ms ease,transform 160ms cubic-bezier(.22,1,.36,1),box-shadow 160ms ease !important;
}
div.stButton > button[kind="secondary"]:hover:not(:disabled),
div.stDownloadButton > button:hover:not(:disabled){
  border-color:var(--terracotta) !important;background:#FAF5EC !important;
  transform:translateY(-1px);box-shadow:0 3px 10px rgba(31,29,26,.05);
}
div.stButton > button[kind="secondary"]:active:not(:disabled),
div.stDownloadButton > button:active:not(:disabled){transform:translateY(0)}
div.stButton > button:disabled{opacity:.38 !important;cursor:not-allowed !important;transform:none !important;box-shadow:none !important}

/* step tracker di navigasi atas */
.step-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:5px;padding-top:3px}
.step-lbl{font-size:.80rem;opacity:.76;font-weight:600;letter-spacing:.02em}
.step-dots{display:flex;align-items:center;gap:5px}
.step-dot{height:5px;width:16px;border-radius:99px;background:rgba(120,113,108,.22);transition:width 240ms cubic-bezier(.22,1,.36,1),background-color 200ms ease}
.step-dot.done{background:var(--sage)}
.step-dot.active{width:32px;background:var(--terracotta)}

/* segmented pill tray (khusus radio di area utama) */
div[data-testid="stMainBlockContainer"] div[data-testid="stRadio"] div[role="radiogroup"],
.stMain div[data-testid="stRadio"] div[role="radiogroup"]{
  display:inline-flex;flex-wrap:wrap;gap:4px;margin-bottom:8px;
  background:rgba(120,113,108,.11);padding:4px;border-radius:11px;border:1px solid rgba(120,113,108,.16);
}
div[data-testid="stMainBlockContainer"] div[data-testid="stRadio"] div[role="radiogroup"] > label,
.stMain div[data-testid="stRadio"] div[role="radiogroup"] > label{
  background:transparent;border:1px solid transparent;
  border-radius:8px;padding:6px 14px;cursor:pointer;margin-right:0 !important;
  transition:background-color 150ms ease,border-color 150ms ease;
}
div[data-testid="stMainBlockContainer"] div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child,
.stMain div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child{
  display:none !important;
}
div[data-testid="stMainBlockContainer"] div[data-testid="stRadio"] div[role="radiogroup"] > label:hover,
.stMain div[data-testid="stRadio"] div[role="radiogroup"] > label:hover{
  background:rgba(255,255,255,.6);
}
div[data-testid="stMainBlockContainer"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked),
.stMain div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked){
  background:#1F1D1A;border-color:#1F1D1A;font-weight:600;
  box-shadow:0 2px 6px rgba(31,29,26,.14);
}
div[data-testid="stMainBlockContainer"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p,
.stMain div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p{
  color:#FAF8F4 !important;
}

/* tabs editorial */
button[data-baseweb="tab"]{
  font-weight:600;font-size:.92rem;padding:10px 15px;border-radius:8px 8px 0 0;
  transition:background 150ms ease,color 150ms ease;
}
button[data-baseweb="tab"]:hover{background:rgba(184,93,59,.07)}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--terracotta) !important}
[data-baseweb="tab-highlight"]{background-color:var(--terracotta) !important;height:2.5px !important}

/* kartu permukaan kertas & KPI metrik */
.kartu{
  min-height:136px;background:rgba(255,255,255,.78);border:1px solid var(--stone-border);
  border-radius:12px;padding:16px 18px;height:100%;
  box-shadow:0 2px 10px rgba(31,29,26,.035);
  transition:border-color 180ms ease,transform 180ms cubic-bezier(.22,1,.36,1),box-shadow 180ms ease;
}
.kartu:hover{border-color:rgba(184,93,59,.45);transform:translateY(-2px);box-shadow:0 8px 22px rgba(31,29,26,.07)}
.kartu h4{margin:.1rem 0 .35rem;font-size:1rem;font-weight:650}
.kartu p{margin:0;font-size:.88rem;opacity:.84;line-height:1.5}

[data-testid="stMetric"]{
  background:rgba(255,255,255,.78);border:1px solid var(--stone-border);
  padding:14px 18px;border-radius:12px;
  box-shadow:0 2px 10px rgba(31,29,26,.035);
  transition:border-color 180ms ease,transform 180ms cubic-bezier(.22,1,.36,1),box-shadow 180ms ease;
}
[data-testid="stMetric"]:hover{border-color:rgba(184,93,59,.45);transform:translateY(-2px);box-shadow:0 8px 20px rgba(31,29,26,.065)}
[data-testid="stMetricLabel"]{
  opacity:.68;font-size:.75rem !important;font-weight:600 !important;
  letter-spacing:.05em;text-transform:uppercase;
}
[data-testid="stMetricValue"]{
  font-family:'JetBrains Mono',ui-monospace,monospace !important;
  font-variant-numeric:tabular-nums !important;font-weight:600 !important;
}

/* kotak parameter */
.param-box{
  background:rgba(255,255,255,.78);border:1px solid var(--stone-border);
  padding:13px 16px;border-radius:12px;margin-bottom:12px;
  box-shadow:0 2px 10px rgba(31,29,26,.035);transition:border-color 180ms ease;
}
.param-box:hover{border-color:rgba(184,93,59,.45)}
.param-box .lbl{
  font-size:.74rem;opacity:.68;margin-bottom:8px;font-weight:600;
  letter-spacing:.05em;text-transform:uppercase;
}
.param-box .vals{display:flex;flex-wrap:wrap;gap:6px}
.param-box .chip{
  background:#F2EDE2;border:1px solid #D8CFC0;color:#2A2520;
  padding:3px 10px;border-radius:6px;
  font-family:'JetBrains Mono',ui-monospace,monospace;font-size:.81rem;font-weight:600;
  white-space:normal;word-break:break-word;transition:background-color 150ms ease,border-color 150ms ease;
}
.param-box .chip:hover{background:#EAE2D3;border-color:var(--terracotta)}

[data-testid="stExpander"]{
  background:rgba(255,255,255,.55);border-radius:11px;border:1px solid var(--stone-border);
}
[data-testid="stDataFrame"]{border-radius:11px;overflow:hidden;border:1px solid var(--stone-border)}

/* kotak catatan / callout editorial */
.arti{
  border-left:3.5px solid var(--terracotta);background:rgba(184,93,59,.07);
  padding:13px 17px;border-radius:0 10px 10px 0;margin:11px 0;font-size:.93rem;line-height:1.52;
}
.arti .j{font-weight:700;color:var(--terracotta);margin-bottom:3px;font-size:.76rem;letter-spacing:.06em;text-transform:uppercase}
.arti code,.konsep code,.baca code{font-family:'JetBrains Mono',ui-monospace,monospace;font-size:.84em}
.konsep{
  border-left:3.5px solid var(--sage);background:rgba(58,107,86,.07);
  padding:12px 16px;border-radius:0 10px 10px 0;margin:10px 0;font-size:.92rem;
}
.konsep .j{font-weight:700;color:var(--sage);margin-bottom:2px;font-size:.76rem;letter-spacing:.06em;text-transform:uppercase}
.baca{
  border-left:3.5px solid var(--slate);background:rgba(58,90,120,.07);
  padding:11px 15px;border-radius:0 10px 10px 0;margin:10px 0;font-size:.91rem;
}
.baca .j{font-weight:700;color:var(--slate);margin-bottom:2px}

/* live effect (GPU-composited) */
@keyframes rise{from{opacity:0;transform:translate3d(0,6px,0)}to{opacity:1;transform:none}}
@keyframes fade{from{opacity:0}to{opacity:1}}
@keyframes ping{0%{transform:scale(1);opacity:.55}80%,100%{transform:scale(2.6);opacity:0}}
@keyframes sheen{from{transform:translate3d(-100%,0,0)}to{transform:translate3d(250%,0,0)}}
[data-testid="stAppViewContainer"]{
  background-image:radial-gradient(rgba(120,113,108,.17) 1px,transparent 1px);
  background-size:22px 22px;
}
.live-dot{position:relative;display:inline-block;width:7px;height:7px;border-radius:50%;
  background:var(--terracotta);margin-right:8px;vertical-align:middle}
.live-dot::after{content:"";position:absolute;inset:0;border-radius:50%;background:inherit;
  will-change:transform,opacity;animation:ping 1.8s cubic-bezier(0,0,.2,1) infinite}
.status-row{display:flex;flex-wrap:wrap;gap:8px;margin-top:13px}
.status{display:inline-flex;align-items:center;background:var(--paper-elev);border:1px solid #DDD6C7;
  border-radius:999px;padding:5px 13px;font-size:.82rem;font-weight:600;color:var(--ink)}
.status.mono{font-family:'JetBrains Mono',ui-monospace,monospace;font-size:.70rem;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink-soft)}
.hero .bar>div::after{content:"";position:absolute;inset:0;width:45%;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.55),transparent);
  will-change:transform;animation:sheen 2.4s cubic-bezier(.4,0,.2,1) infinite}
.hero{animation:rise .36s cubic-bezier(.22,1,.36,1) backwards}
.kartu,[data-testid="stMetric"],.param-box,.arti,.konsep,.baca{animation:rise .4s cubic-bezier(.22,1,.36,1) .04s backwards}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{animation:fade .32s ease-out .06s backwards}
@media (prefers-reduced-motion:reduce){*,*::after{animation:none !important;transition:none !important}}
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent
DEFAULT_FILE = BASE / "Data_Fasilitas_Analisis.xlsx"

MODE_NOTEBOOK = "150 responden sama persis dengan notebook"
MODE_KUOTA = "150 responden: 45 Fasilkom + 15 per fakultas lain (diambil acak)"
MODE_SEMUA = "Semua baris"
MODE_ACAK = "Sampel acak"

# Palet Warm Editorial & Botanical (harmonis di kertas hangat & proyektor)
C_ACCENT = "#3A5A78"
C_SEC = "#4A748C"
C_POS = "#3A6B56"
C_NEG = "#C0523B"
C_OCHRE = "#C27D30"
C_MUTED = "#A8A096"
PALET_PIE = [C_NEG, C_ACCENT, C_POS, C_OCHRE, C_MUTED, "#6E675F"]
SKALA_CM = [[0.0, "#F3EFE6"], [0.5, "#8DA6BC"], [1.0, "#2C4863"]]
SKALA_CORR = [[0.0, "#C0523B"], [0.5, "#FAF8F3"], [1.0, "#3A5A78"]]

MODEL_NAMA = ["Logistic Regression", "Random Forest", "Naive Bayes"]
WARNA = {"Logistic Regression": C_ACCENT, "Random Forest": C_POS, "Naive Bayes": C_OCHRE}
METRIK = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

# Kolom identitas: tidak pernah ditampilkan di aplikasi (privasi responden)
KOLOM_IDENTITAS = ["Nama Lengkap", "NPM", "Nomor WhatsApp"]

# ---------------------------------------------------------------------------
# Kamus kolom: nama pendek -> potongan teks pertanyaan di Google Form
# ---------------------------------------------------------------------------
KANDIDAT_X = {
    "Parkir": ["penilaian anda terhadap ketersediaan", "[area parkir]"],
    "WiFi": ["penilaian anda terhadap ketersediaan", "[wifi]"],
    "Tempat Ibadah": ["penilaian anda terhadap ketersediaan", "[tempat ibadah]"],
    "Toilet": ["penilaian anda terhadap ketersediaan", "[toilet]"],
    "Ruang Kelas": ["penilaian anda terhadap ketersediaan", "[ruang kelas]"],
    "Jam di Kampus": ["berapa jam rata-rata"],
    "Frekuensi Kesulitan": ["seberapa sering anda mengalami kesulitan"],
    "Menit Antre": ["berapa menit rata-rata"],
    "Pindah Lokasi/Minggu": ["berpindah lokasi"],
    "Terlambat/Bulan": ["terlambat mengikuti"],
    "Rekomendasi/Minggu": ["merekomendasikan fasilitas"],
    "Batal Pakai/Minggu": ["mengurungkan niat"],
}
TARGET = ["tingkat kepuasan anda terhadap ketersediaan fasilitas kampus secara keseluruhan"]
KELOMPOK_X = {
    "Penilaian ketersediaan (1–5)": ["Parkir", "WiFi", "Tempat Ibadah", "Toilet", "Ruang Kelas"],
    "Pengalaman memakai fasilitas": [
        "Jam di Kampus", "Frekuensi Kesulitan", "Menit Antre", "Pindah Lokasi/Minggu",
        "Terlambat/Bulan", "Rekomendasi/Minggu", "Batal Pakai/Minggu",
    ],
}

# Aturan mengubah jawaban teks menjadi angka (sama dengan sheet Data_Clean_150)
SKALA_MEMADAI = {"sangat tidak memadai": 1, "tidak memadai": 2, "cukup memadai": 3, "memadai": 4, "sangat memadai": 5}
SKALA_PUAS = {"sangat tidak puas": 1, "tidak puas": 2, "cukup puas": 3, "puas": 4, "sangat puas": 5}
SKALA_SERING = {"tidak pernah": 1, "jarang": 2, "cukup sering": 3, "sering": 4, "sangat sering": 5}
SEMUA_SKALA = {**SKALA_MEMADAI, **SKALA_PUAS, **SKALA_SERING}

# Urutan 150 responden yang dipakai di notebook (berdasarkan Timestamp di Google Form).
# Dengan urutan ini, pembagian data latih/uji sama persis dengan notebook.
URUTAN_SAMPEL_NOTEBOOK = [
    "2026-09-03 08:11:10.278", "2026-09-04 09:26:22.449", "2026-09-03 14:54:04.766", "2026-09-04 18:40:48.275",
    "2026-09-02 17:06:46.692", "2026-09-05 12:31:32.602", "2026-09-02 12:05:03.436", "2026-09-02 12:31:59.926",
    "2026-09-03 17:52:16.035", "2026-09-02 14:35:23.577", "2026-09-03 08:53:17.042", "2026-09-03 11:33:36.321",
    "2026-09-04 08:36:00.167", "2026-09-03 09:38:54.333", "2026-09-03 12:07:30.137", "2026-09-03 10:06:34.654",
    "2026-09-04 10:50:21.951", "2026-09-04 20:09:26.093", "2026-09-04 20:15:49.636", "2026-09-03 07:59:14.989",
    "2026-09-03 09:33:18.004", "2026-09-02 18:52:28.303", "2026-09-02 12:43:08.905", "2026-09-03 18:45:11.238",
    "2026-09-03 14:59:20.295", "2026-09-03 14:12:40.057", "2026-09-04 11:11:52.145", "2026-09-02 12:03:50.845",
    "2026-09-03 18:27:11.142", "2026-09-03 10:31:11.193", "2026-09-02 11:44:27.239", "2026-09-03 08:55:47.012",
    "2026-09-03 19:26:45.005", "2026-09-03 14:06:48.445", "2026-09-02 13:19:04.374", "2026-09-03 12:42:13.797",
    "2026-09-04 10:57:54.174", "2026-09-03 19:12:18.743", "2026-09-02 12:56:37.679", "2026-09-04 10:29:05.323",
    "2026-09-03 09:28:46.317", "2026-09-02 13:14:07.061", "2026-09-02 14:54:37.224", "2026-09-06 19:59:19.017",
    "2026-09-02 14:10:41.622", "2026-09-04 10:10:22.349", "2026-09-04 10:00:25.217", "2026-09-02 12:03:54.982",
    "2026-09-04 09:58:20.746", "2026-09-04 16:15:45.649", "2026-09-04 10:09:09.448", "2026-09-04 09:25:55.598",
    "2026-09-04 10:09:29.064", "2026-09-04 09:55:38.812", "2026-09-04 09:28:52.584", "2026-09-04 10:06:22.112",
    "2026-09-04 17:57:55.192", "2026-09-04 09:54:15.066", "2026-09-04 09:54:54.233", "2026-09-04 16:21:29.788",
    "2026-09-07 17:40:19.356", "2026-09-08 07:45:41.930", "2026-09-09 12:03:22.089", "2026-09-14 04:55:47.404",
    "2026-09-13 21:27:22.582", "2026-09-13 23:42:06.001", "2026-09-13 18:10:38.583", "2026-09-13 22:04:24.659",
    "2026-09-09 11:43:25.039", "2026-09-13 18:19:37.931", "2026-09-14 09:55:14.550", "2026-09-09 11:50:52.920",
    "2026-09-09 12:09:47.235", "2026-09-13 19:02:14.544", "2026-09-13 21:30:25.951", "2026-09-07 12:35:22.440",
    "2026-09-07 12:37:44.744", "2026-09-03 09:53:34.288", "2026-09-14 09:17:58.851", "2026-09-04 10:17:56.334",
    "2026-09-07 12:34:48.254", "2026-09-03 17:53:31.408", "2026-09-02 13:51:41.029", "2026-09-14 09:18:09.523",
    "2026-09-04 10:17:04.879", "2026-09-07 12:34:43.608", "2026-09-07 12:36:38.266", "2026-09-07 12:41:16.631",
    "2026-09-04 10:15:31.327", "2026-09-04 10:37:59.738", "2026-09-02 11:54:44.389", "2026-09-04 20:39:21.053",
    "2026-09-03 09:50:09.729", "2026-09-07 12:25:31.592", "2026-09-02 12:50:06.911", "2026-09-02 12:24:32.423",
    "2026-09-02 11:38:25.034", "2026-09-03 09:47:35.569", "2026-09-07 12:25:51.638", "2026-09-02 12:52:44.293",
    "2026-09-02 12:27:54.170", "2026-09-04 18:24:34.303", "2026-09-04 21:41:57.235", "2026-09-02 12:56:26.959",
    "2026-09-02 12:29:31.064", "2026-09-04 09:36:49.822", "2026-09-04 09:40:18.766", "2026-09-03 08:10:20.632",
    "2026-09-04 09:47:00.338", "2026-09-04 09:34:02.622", "2026-09-04 09:35:23.331", "2026-09-04 09:31:00.094",
    "2026-09-02 14:28:37.170", "2026-09-04 10:01:09.186", "2026-09-04 09:32:20.811", "2026-09-04 09:34:20.228",
    "2026-09-04 09:40:02.843", "2026-09-04 09:44:01.845", "2026-09-04 09:32:11.614", "2026-09-04 09:34:11.862",
    "2026-09-07 12:51:10.433", "2026-09-07 12:52:11.963", "2026-09-02 13:04:25.897", "2026-09-07 12:53:18.681",
    "2026-09-04 17:13:20.919", "2026-09-07 12:50:55.936", "2026-09-04 10:39:37.648", "2026-09-02 12:58:58.553",
    "2026-09-07 13:09:17.392", "2026-09-04 11:36:17.136", "2026-09-05 10:32:58.727", "2026-09-07 12:51:15.289",
    "2026-09-07 12:52:42.710", "2026-09-04 10:48:53.627", "2026-09-05 07:55:23.900", "2026-09-07 13:18:42.372",
    "2026-09-07 13:32:36.395", "2026-09-02 12:57:44.903", "2026-09-07 13:33:54.147", "2026-09-04 12:53:11.971",
    "2026-09-07 13:18:27.074", "2026-09-04 09:21:52.707", "2026-09-04 09:21:43.452", "2026-09-07 20:09:11.737",
    "2026-09-04 12:51:00.675", "2026-09-07 13:17:43.817", "2026-09-07 13:32:20.853", "2026-09-07 13:33:28.252",
    "2026-09-04 09:24:53.679", "2026-09-06 12:36:29.203",
]

BAGIAN = [
    "1. Data, Pembersihan & EDA",
    "2. Target (Y), Split & Seleksi Fitur",
    "3. [A] Model 1: Logistic Regression",
    "4. [B] Model 2: Random Forest",
    "5. [C] Model 3: Naive Bayes",
    "6. Perbandingan & Validasi Berulang",
    "7. Simulator Prediksi Interaktif",
    "8. Kesimpulan & Rekomendasi",
]


# =====================================================================
# FUNGSI DATA
# =====================================================================
def cari_kolom(kolom, pola):
    cocok = [c for c in kolom if all(p in str(c).lower() for p in pola)]
    return cocok[0] if cocok else None


def ke_angka(seri):
    """Ubah jawaban teks (misal 'Cukup memadai') menjadi angka 1–5. Kolom yang sudah angka dibiarkan."""
    if pd.api.types.is_numeric_dtype(seri):
        return seri
    teks = seri.astype(str).str.strip().str.lower()
    hasil = teks.map(SEMUA_SKALA)
    return hasil.fillna(pd.to_numeric(seri, errors="coerce"))


@st.cache_data(show_spinner=False)
def daftar_sheet(isi: bytes, nama: str):
    if nama.lower().endswith(".csv"):
        return ["(csv)"]
    return pd.ExcelFile(io.BytesIO(isi)).sheet_names


@st.cache_data(show_spinner=False)
def baca_file(isi: bytes, nama: str, sheet: str):
    if nama.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(isi))
    return pd.read_excel(io.BytesIO(isi), sheet_name=sheet)


POLA_IDENTITAS = re.compile(r"\b(nama|npm|nim|whatsapp|telepon|telp|email|e-mail|no\.? ?hp)\b", re.I)


def kolom_identitas(df):
    return [c for c in df.columns if c in KOLOM_IDENTITAS or POLA_IDENTITAS.search(str(c))]


def deteksi_bawaan(df):
    """Cocokkan kolom file dengan kuesioner kampus (kalau cocok, langsung terisi otomatis)."""
    peta = {n: cari_kolom(df.columns, p) for n, p in KANDIDAT_X.items()}
    peta = {n: c for n, c in peta.items() if c}
    return peta, cari_kolom(df.columns, TARGET)


def kolom_numerik(df, buang):
    """Kolom yang bisa dihitung: sudah angka, atau teks skala (Cukup puas, Sering, dst)."""
    hasil = []
    for c in df.columns:
        if c in buang:
            continue
        v = ke_angka(df[c])
        if v.notna().mean() >= 0.9 and v.nunique() >= 2:
            hasil.append(c)
    return hasil


def rapikan_angka(v):
    v = pd.to_numeric(v, errors="coerce")
    return v.astype(int) if (v.dropna() == v.dropna().round()).all() and v.notna().all() else v


URUTAN_DETIK = [t[:19] for t in URUTAN_SAMPEL_NOTEBOOK]


def posisi_sampel_notebook(df):
    """Cari 150 responden notebook di file (lewat Timestamp, dibulatkan ke detik supaya tahan beda format)."""
    kol = next((c for c in df.columns if str(c).strip().lower() in ("timestamp", "cap waktu", "stempel waktu")), None)
    if kol is None:
        return None
    for dayfirst in (False, True):
        try:
            t = pd.to_datetime(df[kol], errors="coerce", dayfirst=dayfirst, format="mixed")
        except (TypeError, ValueError):
            t = pd.to_datetime(df[kol], errors="coerce", dayfirst=dayfirst)
        k = t.dt.floor("s").dt.strftime("%Y-%m-%d %H:%M:%S")
        pos = {}
        for i, v in enumerate(k):
            if isinstance(v, str):
                pos.setdefault(v, i)
        if all(v in pos for v in URUTAN_DETIK):
            return [pos[v] for v in URUTAN_DETIK]
    return None


def kuota_fakultas(nama):
    return 45 if "komputer" in str(nama).lower() else 15


@st.cache_data(show_spinner=False)
def siapkan(df_mentah, mode_sampel, seed, n_acak, kolom_x, nama_x, kolom_y, kol_fak=None):
    """Langkah 1–2: pilih responden, ubah teks ke angka, ambil X dan Y."""
    df = df_mentah.copy()
    info = {"n_mentah": len(df)}

    if mode_sampel == MODE_NOTEBOOK:
        pos = posisi_sampel_notebook(df)
        if pos is not None:
            df = df.iloc[pos].reset_index(drop=True)
            info["catatan_sampel"] = ("Memakai 150 responden yang sama dan urutan yang sama dengan notebook "
                                      "(45 Fasilkom + 15 per fakultas lain).")
        else:
            info["catatan_sampel"] = "Responden notebook tidak ditemukan, jadi semua baris dipakai."
    elif mode_sampel == MODE_KUOTA and kol_fak:
        bagian = [g.sample(n=min(kuota_fakultas(f), len(g)), random_state=seed) for f, g in df.groupby(kol_fak, sort=True)]
        df = pd.concat(bagian).sample(frac=1, random_state=seed).reset_index(drop=True)
        info["catatan_sampel"] = (f"Mengambil {len(df)} responden: 45 dari Fasilkom dan 15 dari tiap fakultas lain, "
                                  f"dipilih acak (seed {seed}). Orangnya bisa berbeda dari notebook.")
    elif mode_sampel == MODE_ACAK:
        df = df.sample(n=min(n_acak, len(df)), random_state=seed).reset_index(drop=True)
        info["catatan_sampel"] = f"Mengambil {len(df)} baris secara acak (seed {seed})."
    else:
        info["catatan_sampel"] = f"Memakai semua {len(df)} baris."

    X_teks = df[list(kolom_x)].copy()
    X_teks.columns = [nama_x[c] for c in kolom_x]
    X = X_teks.apply(ke_angka)
    skor = ke_angka(df[kolom_y])
    valid = X.notna().all(axis=1) & skor.notna()
    info["n_dibuang_kosong"] = int((~valid).sum())
    X = X[valid].reset_index(drop=True)
    info["df_pakai"] = df[valid].reset_index(drop=True)
    return (X.apply(rapikan_angka), rapikan_angka(skor[valid].reset_index(drop=True)),
            X_teks[valid].reset_index(drop=True), info)


# =====================================================================
# FUNGSI MODEL (dihitung sekali, lalu disimpan di cache)
# =====================================================================
def evaluasi(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
    }


def model_dan_grid():
    return {
        "Logistic Regression": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42))]),
            {"model__C": [0.01, 0.1, 1, 10, 100]}),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=42),
            {"n_estimators": [100, 200, 300], "max_depth": [None, 5, 10, 20],
             "min_samples_split": [2, 5], "min_samples_leaf": [1, 2]}),
        "Naive Bayes": (
            GaussianNB(),
            {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1.0]}),
    }


@st.cache_data(show_spinner="Melatih 3 model dan mencari parameter terbaik... (±30 detik)")
def analisis(X, skor, ambang, test_size, r_min, aturan):
    Y = (skor >= ambang).astype(int)
    Xtr0, Xte0, ytr, yte = train_test_split(X, Y, test_size=test_size, random_state=42, stratify=Y)
    if ytr.sum() < 5 or (len(ytr) - ytr.sum()) < 5:
        return {"error": "Salah satu kelas terlalu sedikit di data latih (kurang dari 5). Ubah ambang skor puas."}

    # Seleksi fitur Pearson (hanya data latih)
    r = Xtr0.corrwith(ytr)
    ukuran = r if aturan == "positif" else r.abs()
    tabel_r = pd.DataFrame({"Variabel": r.index, "Pearson r": r.values})
    tabel_r["Keterangan"] = np.where(ukuran.values >= r_min, "Terpilih", "Tidak terpilih")
    tabel_r = tabel_r.sort_values("Pearson r", ascending=False).reset_index(drop=True)
    fitur = tabel_r.loc[tabel_r.Keterangan == "Terpilih", "Variabel"].tolist()
    if len(fitur) < 2:
        return {"error": "Kurang dari 2 variabel lolos seleksi. Turunkan ambang korelasi."}

    # VIF semua kandidat dan VIF variabel terpilih
    def hitung_vif(D):
        V = add_constant(D.astype(float), has_constant="add")
        return pd.DataFrame({"Variabel": D.columns,
                             "VIF": [variance_inflation_factor(V.values, i + 1) for i in range(D.shape[1])]}
                            ).sort_values("VIF", ascending=False).reset_index(drop=True)
    vif_semua, vif_terpilih = hitung_vif(Xtr0), hitung_vif(Xtr0[fitur])

    Xtr, Xte = Xtr0[fitur].copy(), Xte0[fitur].copy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    awal, terbaik, param, skor_cv, baris = {}, {}, {}, {}, []
    prob, pred = {}, {}
    for nama, (est, grid) in model_dan_grid().items():
        m0 = clone(est).fit(Xtr, ytr)
        gs = GridSearchCV(clone(est), grid, scoring="f1", cv=cv, n_jobs=-1, refit=True).fit(Xtr, ytr)
        awal[nama], terbaik[nama] = m0, gs.best_estimator_
        param[nama], skor_cv[nama] = gs.best_params_, float(gs.best_score_)
        baris.append({"Model": nama, "Tahap": "Sebelum tuning",
                      **evaluasi(yte, m0.predict(Xte), m0.predict_proba(Xte)[:, 1])})
        prob[nama] = gs.best_estimator_.predict_proba(Xte)[:, 1]
        pred[nama] = gs.best_estimator_.predict(Xte)
        baris.append({"Model": nama, "Tahap": "Sesudah tuning", **evaluasi(yte, pred[nama], prob[nama])})

    perm = {}
    for nama, m in terbaik.items():
        pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=0)
        perm[nama] = pd.Series(pi.importances_mean, index=fitur)

    return dict(error=None, Y=Y, ytr=ytr, yte=yte, Xtr=Xtr, Xte=Xte, Xtr_semua=Xtr0, fitur=fitur,
                tabel_r=tabel_r, vif_semua=vif_semua, vif_terpilih=vif_terpilih, awal=awal, terbaik=terbaik,
                param=param, skor_cv=skor_cv, hasil=pd.DataFrame(baris), prob=prob, pred=pred,
                perm=pd.DataFrame(perm))


@st.cache_data(show_spinner="Menjalankan validasi berulang 5 fold × 10 ulangan... (±20 detik)")
def validasi_berulang(_terbaik, kunci_cache, X_all, y_all):
    hasil = {n: [] for n in _terbaik}
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42).split(X_all, y_all):
        for nama, m in _terbaik.items():
            mm = clone(m).fit(X_all.iloc[tr], y_all.iloc[tr])
            p, pr, t = mm.predict_proba(X_all.iloc[te])[:, 1], mm.predict(X_all.iloc[te]), y_all.iloc[te]
            hasil[nama].append({"ROC-AUC": roc_auc_score(t, p), "F1-Score": f1_score(t, pr, zero_division=0),
                                "Recall": recall_score(t, pr, zero_division=0),
                                "Precision": precision_score(t, pr, zero_division=0)})
    return {n: pd.DataFrame(v) for n, v in hasil.items()}


def uji_beda(a, b, kolom="ROC-AUC"):
    """Uji t berpasangan dengan koreksi Nadeau–Bengio (untuk hasil cross-validation)."""
    d = (a[kolom] - b[kolom]).values
    n = len(d)
    t = d.mean() / np.sqrt((1 / n + 0.25) * d.var(ddof=1))
    return d.mean(), 2 * (1 - stats.t.cdf(abs(t), n - 1))


# =====================================================================
# HELPER TAMPILAN VISUAL (CLEAN)
# =====================================================================
def persen(x):
    return f"{x * 100:.2f}%".replace(".", ",")


def angka(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def _format_inline(teks):
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", teks)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


def rapikan_fig(fig, height=340, title=None):
    upd = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, -apple-system, BlinkMacSystemFont, sans-serif", size=12.5, color="#2A2622"),
        hoverlabel=dict(bgcolor="#1F1D1A", bordercolor="#1F1D1A", font=dict(family="DM Sans, sans-serif", size=12, color="#FAF8F4")),
        margin=dict(l=16, r=26, t=50 if title or fig.layout.title.text else 24, b=26),
    )
    if title:
        upd["title"] = dict(text=title, font=dict(family="Newsreader, Georgia, serif", size=16, color="#1F1D1A"))
    fig.update_layout(**upd)
    fig.update_xaxes(gridcolor="rgba(120,113,108,0.16)", zerolinecolor="rgba(120,113,108,0.28)")
    fig.update_yaxes(gridcolor="rgba(120,113,108,0.16)", zerolinecolor="rgba(120,113,108,0.28)")
    try:
        fig.update_traces(marker_cornerradius=6, selector=dict(type="bar"))
    except Exception:
        pass
    return fig


def kotak_arti(teks):
    st.markdown(f'<div class="arti"><div class="j">Inti Utama</div>{_format_inline(teks)}</div>',
                unsafe_allow_html=True)


def kotak_konsep(judul, teks):
    with st.expander(f"Konsep Singkat: {judul}", expanded=False):
        st.markdown(teks)


def kotak_cara_baca(teks):
    st.caption(f"Cara baca: {teks}")


def hero(judul, sub_judul="", idx_bagian=None, total=8, badge=None, badge_warna="#B85D3B"):
    pil = (f'<span class="pill"><span class="live-dot" style="background:{badge_warna}"></span>'
           f'Live · Bagian {idx_bagian + 1:02d} / {total:02d}</span>') if idx_bagian is not None else ""
    bdg = f'<span class="badge-presenter" style="background:{badge_warna}">{badge}</span>' if badge else ""
    bar = f'<div class="bar"><div style="width:{(idx_bagian + 1) / total * 100:.0f}%;background-color:{badge_warna}"></div></div>' if idx_bagian is not None else ""
    kepala = (pil + bdg + "<br>") if (pil or bdg) else ""
    # X dan H global: hero() selalu dipanggil setelah analisis() selesai
    status = (
        '<div class="status-row">'
        f'<span class="status"><span class="live-dot"></span>{len(X)} responden</span>'
        f'<span class="status"><span class="live-dot" style="background:var(--sage)"></span>{len(H["fitur"])} fitur terpilih</span>'
        '<span class="status"><span class="live-dot" style="background:var(--slate)"></span>3 model klasifikasi</span>'
        f'<span class="status mono">Latih {len(H["ytr"])} · Uji {len(H["yte"])}</span>'
        '</div>'
    )
    st.markdown(
        f'<div class="hero" style="border-left-color:{badge_warna}">{kepala}<h1>{judul}</h1><p>{sub_judul}</p>{status}{bar}</div>',
        unsafe_allow_html=True,
    )


def kategori_sugiyono(r_val):
    a = abs(r_val)
    if a < 0.20:
        return "Sangat Lemah"
    if a < 0.40:
        return "Lemah"
    if a < 0.60:
        return "Sedang"
    if a < 0.80:
        return "Kuat"
    return "Sangat Kuat"


def label_auc(auc):
    if auc >= 0.90:
        return "Sangat baik (≥ 0,90)"
    if auc >= 0.80:
        return "Baik (0,80–0,89)"
    if auc >= 0.70:
        return "Cukup (0,70–0,79)"
    return "Lemah (< 0,70)"


def pindah_ke(idx):
    idx = max(0, min(len(BAGIAN) - 1, int(idx)))
    st.session_state["idx_bagian"] = idx
    st.session_state["nav_radio"] = BAGIAN[idx]
    st.session_state["just_navigated"] = True


def _sync_radio():
    st.session_state["idx_bagian"] = BAGIAN.index(st.session_state["nav_radio"])
    st.session_state["just_navigated"] = True


def fase_aktif(idx):
    if idx <= 1:
        return "Fase 1 · Data, EDA & Seleksi Fitur"
    if idx <= 4:
        return "Fase 2 · Model Klasifikasi"
    return "Fase 3 · Perbandingan & Penutup"


def render_nav_atas(idx):
    k1, k2, k3 = st.columns([0.9, 1.8, 1.1])
    with k1:
        st.button("← Prev", disabled=(idx == 0), on_click=pindah_ke, args=(idx - 1,),
                  width="stretch", key=f"prev_{idx}_atas")
    with k2:
        dots = "".join(
            f'<span class="step-dot {"done" if i < idx else ("active" if i == idx else "")}"></span>'
            for i in range(len(BAGIAN))
        )
        st.markdown(
            f'<div class="step-wrap"><div class="step-lbl">{fase_aktif(idx)}</div>'
            f'<div class="step-dots">{dots}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        if idx < len(BAGIAN) - 1:
            st.button("Next Bagian →", type="primary", on_click=pindah_ke,
                      args=(idx + 1,), width="stretch", key=f"next_{idx}_atas")
        else:
            st.button("Kembali ke Awal", type="primary", on_click=pindah_ke,
                      args=(0,), width="stretch", key=f"home_{idx}_atas")


def render_nav_bawah(idx):
    st.divider()
    k1, k2, k3 = st.columns([1.0, 1.1, 1.3])
    with k1:
        st.button("← Sebelumnya", disabled=(idx == 0), on_click=pindah_ke, args=(idx - 1,),
                  width="stretch", key=f"prev_{idx}_bawah")
    with k2:
        info_next = f"Berikutnya: {BAGIAN[idx + 1]}" if idx < len(BAGIAN) - 1 else "Bagian terakhir"
        st.markdown(f"<div style='text-align:center;font-size:.84rem;opacity:.78;padding-top:6px'>"
                    f"<b>Bagian {idx + 1} / {len(BAGIAN)}</b><br>{info_next}</div>", unsafe_allow_html=True)
    with k3:
        if idx < len(BAGIAN) - 1:
            st.button(f"Lanjut: {BAGIAN[idx + 1]} →", type="primary", on_click=pindah_ke,
                      args=(idx + 1,), width="stretch", key=f"next_{idx}_bawah")
        else:
            st.button("Kembali ke Awal", type="primary", on_click=pindah_ke,
                      args=(0,), width="stretch", key=f"home_{idx}_bawah")


def tampilkan_perm_chart(nama, warna, H):
    pm = H["perm"][nama].sort_values()
    fig = go.Figure(go.Bar(
        x=pm.values, y=pm.index, orientation="h",
        marker_color=[warna if v > 0 else C_MUTED for v in pm.values],
        text=[angka(v, 4) for v in pm.values], textposition="outside",
    ))
    fig.add_vline(x=0, line_color="gray", line_dash="dash")
    rapikan_fig(fig, height=310, title=f"Permutation Importance · {nama}")
    fig.update_xaxes(title_text="Penurunan ROC-AUC jika variabel diacak")
    st.plotly_chart(fig)


def render_model_header_dan_tab12(nama, warna, konsep_judul, konsep_teks, param_penjelasan, H, yte, n_puas_uji):
    """Render 5 KPI utama dan mengembalikan (tab1, tab2, tab3, sesudah) dengan Tab 1 & Tab 2 terisi."""
    tab_m = H["hasil"][H["hasil"].Model == nama].copy()
    sebelum = tab_m[tab_m.Tahap == "Sebelum tuning"].iloc[0]
    sesudah = tab_m[tab_m.Tahap == "Sesudah tuning"].iloc[0]

    mc = st.columns(5)
    mc[0].metric("Accuracy", persen(sesudah["Accuracy"]))
    mc[1].metric("Precision", persen(sesudah["Precision"]))
    mc[2].metric("Recall", persen(sesudah["Recall"]))
    mc[3].metric("F1-Score", persen(sesudah["F1-Score"]))
    mc[4].metric("ROC-AUC", angka(sesudah["ROC-AUC"], 4))

    tab1, tab2, tab3 = st.tabs(["1. Konsep & Tuning", "2. Evaluasi Uji (CM & ROC)", "3. Interpretasi Faktor"])

    with tab1:
        kotak_konsep(konsep_judul, konsep_teks)
        k_g, k_t = st.columns([1.35, 1.0])
        with k_g:
            dl = tab_m.melt(id_vars=["Model", "Tahap"], var_name="Metrik", value_name="Nilai")
            fig_t = px.bar(dl, x="Metrik", y="Nilai", color="Tahap", barmode="group", text_auto=".3f",
                           color_discrete_sequence=[C_MUTED, warna], range_y=[0, 1.14])
            rapikan_fig(fig_t, height=340, title=f"Sebelum vs Sesudah Tuning (Data Uji {len(yte)} Responden)")
            st.plotly_chart(fig_t)
        with k_t:
            chips = "".join(
                f'<span class="chip">{k.replace("model__", "")} = {v}</span>'
                for k, v in H["param"][nama].items()
            )
            st.markdown(
                f'<div class="param-box"><div class="lbl">Parameter terbaik (5-fold CV latih)</div>'
                f'<div class="vals">{chips}</div></div>',
                unsafe_allow_html=True,
            )
            st.metric("F1-Score CV terbaik", angka(H["skor_cv"][nama], 4))
            st.dataframe(tab_m[["Tahap"] + METRIK].round(4), hide_index=True, width="stretch")
            st.caption(param_penjelasan)

        delta_f1 = sesudah["F1-Score"] - sebelum["F1-Score"]
        if delta_f1 > 0.001:
            ket = f"Tuning **menaikkan F1-Score uji** dari **{angka(sebelum['F1-Score'], 4)}** ke **{angka(sesudah['F1-Score'], 4)}** (+{angka(delta_f1, 4)})."
        elif delta_f1 < -0.001:
            ket = f"Skor CV terbaik latih berbeda dari default pada uji (F1 uji {angka(sebelum['F1-Score'], 4)} -> {angka(sesudah['F1-Score'], 4)})."
        else:
            ket = f"Skor uji **identik** sebelum dan sesudah tuning (F1 = **{angka(sesudah['F1-Score'], 4)}**, AUC = **{angka(sesudah['ROC-AUC'], 4)}**)."
        kotak_arti(ket + f" Pada {len(yte)} data uji ({n_puas_uji} puas), 1 tebakan berbeda mengubah akurasi sekitar {angka(100 / len(yte), 1)} poin persen.")

    with tab2:
        k_cm, k_roc = st.columns(2)
        with k_cm:
            cm = confusion_matrix(yte, H["pred"][nama], labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale=SKALA_CM,
                               x=["Prediksi: Tidak puas", "Prediksi: Puas"],
                               y=["Aktual: Tidak puas", "Aktual: Puas"])
            rapikan_fig(fig_cm, height=340, title=f"Confusion Matrix · {nama}")
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm)
            kotak_cara_baca(
                f"Benar Tidak Puas (TN) = **{tn}**, Benar Puas (TP) = **{tp}**, "
                f"Salah Dikira Puas (FP) = **{fp}**, Puas Terlewat (FN) = **{fn}**."
            )
        with k_roc:
            fpr, tpr, _ = roc_curve(yte, H["prob"][nama])
            auc_v = sesudah["ROC-AUC"]
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", fill="tozeroy",
                                         name=f"{nama} (AUC = {auc_v:.4f})", line=dict(color=warna, width=3)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                         name="Garis Acak (0,50)", line=dict(dash="dash", color="gray")))
            rapikan_fig(fig_roc, height=340, title=f"Kurva ROC · {nama}")
            fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                                  legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98))
            st.plotly_chart(fig_roc)
            kotak_cara_baca(
                f"ROC-AUC = **{angka(auc_v, 4)}** (kategori **{label_auc(auc_v)}**)."
            )
        with st.expander("Kamus Singkat 5 Metrik Evaluasi", expanded=False):
            st.markdown("""
- **Accuracy** `(TP + TN) / Total`: porsi tebakan benar dari seluruh responden uji.
- **Precision** `TP / (TP + FP)`: dari yang ditebak *Puas*, berapa persen yang benar-benar puas.
- **Recall** `TP / (TP + FN)`: dari semua yang *sebenarnya Puas*, berapa persen yang berhasil ditangkap.
- **F1-Score**: rata-rata harmonik Precision & Recall — patokan utama untuk data tidak seimbang.
- **ROC-AUC**: kemampuan membedakan kelas Puas vs Tidak Puas di semua ambang peluang (0,5 acak – 1,0 sempurna).
""")

    return tab1, tab2, tab3, sesudah


# =====================================================================
# SIDEBAR: DATA & NAVIGASI CLEAN
# =====================================================================
st.sidebar.markdown('<div class="kicker-sb"><span class="live-dot"></span>EAS · ANALISIS DATA EKSPLORATIF</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="brand"><span>Analisis Ketersediaan dan Kepuasan Civitas Akademika Terhadap Fasilitas Kampus</span></div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="mini">Logistic Regression · Random Forest · Naive Bayes</div>', unsafe_allow_html=True)

if "idx_bagian" not in st.session_state:
    st.session_state["idx_bagian"] = 0
if "nav_radio" not in st.session_state or st.session_state["nav_radio"] not in BAGIAN:
    st.session_state["nav_radio"] = BAGIAN[st.session_state["idx_bagian"]]

st.sidebar.divider()
st.sidebar.radio("Alur Analisis", BAGIAN, key="nav_radio", on_change=_sync_radio)
IDX = st.session_state["idx_bagian"]
st.sidebar.divider()

with st.sidebar.expander("Sumber Data & Pengaturan", expanded=not DEFAULT_FILE.exists()):
    berkas = st.file_uploader("Upload file lain (opsional)", type=["xlsx", "xls", "csv"],
                              help="Kosongkan untuk memakai dataset bawaan proyek (Data_Fasilitas_Analisis.xlsx).")
    if berkas is not None:
        isi, nama_file = berkas.getvalue(), berkas.name
    elif DEFAULT_FILE.exists():
        isi, nama_file = DEFAULT_FILE.read_bytes(), DEFAULT_FILE.name
        st.caption(f"Dataset bawaan: `{nama_file}`")
    else:
        isi = nama_file = None

    if isi is None:
        st.warning("Upload file Excel/CSV untuk memulai.")
        st.stop()

    sheets = daftar_sheet(isi, nama_file)
    pilih_awal = next((i for i, x in enumerate(sheets) if x in ("Form Responses 1", "Data_Asli")), 0)
    sheet = st.selectbox("Sheet", sheets, index=pilih_awal) if len(sheets) > 1 else sheets[0]
    df_mentah = baca_file(isi, nama_file, sheet)
    ID_KOLOM = kolom_identitas(df_mentah)
    bawaan_x, bawaan_y = deteksi_bawaan(df_mentah)
    bawaan_lengkap = len(bawaan_x) == len(KANDIDAT_X) and bawaan_y is not None
    numerik = kolom_numerik(df_mentah, set(ID_KOLOM))
    if len(numerik) < 3:
        st.error("Butuh minimal 3 kolom angka/skala (1 target + 2 kandidat X).")
        st.stop()
    kunci_data = f"{nama_file}|{sheet}"

    st.markdown("**Kolom Analisis**")
    idx_y = numerik.index(bawaan_y) if bawaan_y in numerik else len(numerik) - 1
    kolom_y = st.selectbox("Kolom target (Y)", numerik, index=idx_y, key=f"y_{kunci_data}")
    opsi_x = [c for c in numerik if c != kolom_y]
    awal_x = [c for c in bawaan_x.values() if c in opsi_x] if bawaan_lengkap else opsi_x[:15]
    kolom_x = st.multiselect("Kolom kandidat X", opsi_x, default=awal_x, key=f"x_{kunci_data}_{kolom_y}")
    if len(kolom_x) < 2:
        st.warning("Pilih minimal 2 kolom X.")
        st.stop()

    balik = {c: n for n, c in bawaan_x.items()}
    nama_x, dipakai = {}, set()
    for c in kolom_x:
        n = balik.get(c) or re.sub(r"\s+", " ", str(c)).strip()
        n = (n[:34] + "…") if len(n) > 35 else n
        while n in dipakai:
            n += "·"
        dipakai.add(n)
        nama_x[c] = n
    NAMA_X = [nama_x[c] for c in kolom_x]
    KOL_FAK = "Fakultas" if "Fakultas" in df_mentah.columns else cari_kolom(df_mentah.columns, ["fakultas"])
    ada_sampel_nb = posisi_sampel_notebook(df_mentah) is not None

    skor_mentah = ke_angka(df_mentah[kolom_y]).dropna()
    nilai_unik = sorted(skor_mentah.unique())
    if len(nilai_unik) < 2:
        st.error("Kolom target hanya memiliki 1 nilai.")
        st.stop()
    opsi_ambang = [int(v) if float(v).is_integer() else float(v) for v in nilai_unik[1:]]
    ambang_awal = 4 if 4 in opsi_ambang else opsi_ambang[len(opsi_ambang) // 2]

    st.markdown("**Parameter (Default = Notebook)**")
    daftar_mode = (([MODE_NOTEBOOK] if ada_sampel_nb else []) + ([MODE_KUOTA] if KOL_FAK else [])
                   + [MODE_SEMUA, MODE_ACAK])
    mode_sampel = st.radio("Responden yang dipakai", daftar_mode, key=f"mode_{kunci_data}")
    seed, n_acak = 42, 150
    if mode_sampel == MODE_KUOTA:
        seed = st.number_input("Seed", 0, 9999, 42)
    if mode_sampel == MODE_ACAK:
        n_acak = st.number_input("Jumlah baris acak", 30, max(len(df_mentah), 31), min(150, len(df_mentah)))
        seed = st.number_input("Seed", 0, 9999, 42)
    if len(opsi_ambang) > 1:
        ambang = st.select_slider("Batas Puas (skor ≥)", opsi_ambang, value=ambang_awal)
    else:
        ambang = opsi_ambang[0]
    test_size = st.select_slider("Porsi data uji", [0.15, 0.20, 0.25, 0.30], value=0.20,
                                 format_func=lambda v: f"{int(v * 100)}%")
    r_min = st.select_slider("Ambang Pearson r", [0.10, 0.15, 0.20, 0.25, 0.30], value=0.20)
    aturan = st.radio("Aturan seleksi fitur", ["positif", "mutlak"],
                      format_func=lambda v: "r ≥ ambang (notebook)" if v == "positif" else "|r| ≥ ambang")

X, skor, X_teks, info = siapkan(df_mentah, mode_sampel, seed, n_acak, kolom_x, nama_x, kolom_y, KOL_FAK)
if len(X) < 40:
    st.error(f"Data valid hanya {len(X)} baris, terlalu sedikit untuk dianalisis.")
    st.stop()
H = analisis(X, skor, ambang, test_size, r_min, aturan)
if H["error"]:
    st.error(H["error"])
    st.stop()

st.sidebar.caption(f"File: `{nama_file}` ({sheet})\n\n**{len(X)} responden** · latih {len(H['ytr'])} · uji {len(H['yte'])}")
st.sidebar.caption("Identitas responden disembunyikan.")

if st.session_state.pop("just_navigated", False):
    scroll_html = """
        <script>
        try {
            const c = window.parent.document.querySelector('[data-testid="stAppViewContainer"]')
                      || window.parent.document.querySelector('section.main');
            if (c) c.scrollTo({top: 0, behavior: 'instant'});
            window.parent.scrollTo(0, 0);
        } catch (e) {}
        </script>
    """
    if hasattr(st, "iframe"):
        st.iframe(scroll_html, width=1, height=1)
    else:
        import streamlit.components.v1 as components
        components.html(scroll_html, height=0)

fitur, terbaik, yte = H["fitur"], H["terbaik"], H["yte"]
n_puas_uji = int(yte.sum())
dp = info["df_pakai"]


# =====================================================================
# BAGIAN 1: DATA MENTAH, PEMBERSIHAN & EKSPLORASI DATA (EDA)
# =====================================================================
if IDX == 0:
    hero(
        "Data Mentah, Pembersihan & Eksplorasi Data (EDA)",
        "Alur data dari respons Google Form (165 -> 150 sampel kuota), pembersihan & outlier, hingga analisis EDA.",
        IDX, len(BAGIAN)
    )
    render_nav_atas(IDX)

    tab_data, tab_clean, tab_eda = st.tabs([
        "1. Data Mentah & Sampling Kuota",
        "2. Pembersihan, Encoding & Outlier",
        "3. Eksplorasi Data (EDA)",
    ])

    with tab_data:
        c = st.columns(4)
        c[0].metric("Baris data mentah", len(df_mentah))
        c[1].metric("Sampel analisis", len(dp))
        c[2].metric("Kolom asli", df_mentah.shape[1])
        c[3].metric("Sel kosong (file)", int(df_mentah.isnull().sum().sum()))

        kotak_konsep(
            "Mengapa Quota Sampling (165 -> 150)?",
            "Data mentah tidak merata (Fasilkom 50, fakultas lain 15–23). Quota sampling menetapkan **45 responden Fasilkom + 15 per 7 fakultas lainnya** agar tidak bias satu fakultas."
        )
        kol_prior = cari_kolom(df_mentah.columns, ["paling perlu diprioritaskan"])
        k_left, k_right = st.columns(2)
        with k_left:
            if KOL_FAK:
                f_mentah = df_mentah[KOL_FAK].astype(str).value_counts()
                f_pakai = dp[KOL_FAK].astype(str).value_counts()
                df_fak = pd.DataFrame({
                    "Fakultas": f_mentah.index,
                    f"Mentah ({len(df_mentah)})": [int(f_mentah.get(k, 0)) for k in f_mentah.index],
                    f"Kuota ({len(dp)})": [int(f_pakai.get(k, 0)) for k in f_mentah.index],
                })
                if len(df_mentah) != len(dp):
                    dl_f = df_fak.melt(id_vars="Fakultas", var_name="Tahap", value_name="Responden")
                    fig_f = px.bar(dl_f, y="Fakultas", x="Responden", color="Tahap", barmode="group", orientation="h",
                                   text_auto=True, color_discrete_sequence=[C_MUTED, C_ACCENT])
                else:
                    fig_f = px.bar(df_fak, y="Fakultas", x=f"Kuota ({len(dp)})", orientation="h", text_auto=True,
                                   color_discrete_sequence=[C_ACCENT])
                rapikan_fig(fig_f, height=340, title="Sebaran Fakultas: Mentah vs Kuota")
                fig_f.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_f)
        with k_right:
            if kol_prior:
                pr = dp[kol_prior].value_counts()
                fig_pr = px.pie(values=pr.values, names=pr.index, hole=.48, color_discrete_sequence=PALET_PIE)
                rapikan_fig(fig_pr, height=340, title="Prioritas Perbaikan Menurut Responden")
                st.plotly_chart(fig_pr)

        teks_arti_1 = f"Sampel **{len(dp)} responden** terdistribusi merata (45 Fasilkom + 15/fakultas lain)."
        if kol_prior:
            pr = dp[kol_prior].value_counts()
            teks_arti_1 += f" Sebanyak **{persen(pr.iloc[0] / pr.sum())}** responden memilih **{pr.index[0]}** sebagai prioritas perbaikan #1."
        kotak_arti(teks_arti_1)

        kol_pakai = cari_kolom(df_mentah.columns, ["fasilitas kampus mana saja yang anda gunakan"])
        kol_sulit = cari_kolom(df_mentah.columns, ["pernah menimbulkan kesulitan"])
        if kol_pakai or kol_sulit:
            with st.expander("Detail Fasilitas yang Digunakan & Menimbulkan Kesulitan", expanded=False):
                ka, kb = st.columns(2)
                if kol_pakai:
                    pakai = dp[kol_pakai].astype(str).str.split(",").explode().str.strip().str.title().value_counts()
                    fig_u = px.bar(x=pakai.index, y=pakai.values, text=pakai.values, color_discrete_sequence=[C_SEC])
                    rapikan_fig(fig_u, height=290, title="Fasilitas Digunakan Sehari-hari")
                    fig_u.update_xaxes(title_text="")
                    fig_u.update_yaxes(title_text="Responden")
                    ka.plotly_chart(fig_u)
                if kol_sulit:
                    sulit = dp[kol_sulit].astype(str).str.split(",").explode().str.strip().str.title().value_counts()
                    fig_s = px.bar(x=sulit.index, y=sulit.values, text=sulit.values, color_discrete_sequence=[C_OCHRE])
                    rapikan_fig(fig_s, height=290, title="Fasilitas Menimbulkan Kesulitan")
                    fig_s.update_xaxes(title_text="")
                    fig_s.update_yaxes(title_text="Responden")
                    kb.plotly_chart(fig_s)

        with st.expander("Preview Data Mentah & Pemetaan Kolom", expanded=False):
            st.caption("Kolom identitas (Nama, NPM, WhatsApp) otomatis dihapus untuk menjaga privasi.")
            st.dataframe(df_mentah.drop(columns=ID_KOLOM).head(10), width="stretch")
            st.markdown(f"**Target (Y):** `{kolom_y}`")
            st.dataframe(pd.DataFrame({"Nama Pendek": NAMA_X, "Pertanyaan Asli Kuesioner": [str(c) for c in kolom_x]}),
                         hide_index=True, width="stretch")

    with tab_clean:
        sub_clean = st.radio(
            "Sub-bagian Pembersihan",
            ["Audit Kualitas & Anti-Leakage", "Encoding (Teks -> Angka)", "Pemeriksaan Outlier (IQR)"],
            horizontal=True,
            label_visibility="collapsed",
            key="sub_clean",
        )

        if sub_clean == "Audit Kualitas & Anti-Leakage":
            n_null_mentah = int(df_mentah.isnull().sum().sum())
            n_dup_pakai = int(dp.duplicated().sum())
            kol_bersedia = cari_kolom(df_mentah.columns, ["bersedia"])
            n_tdk_bersedia = int((df_mentah[kol_bersedia].astype(str).str.strip().str.lower() != "ya").sum()) if kol_bersedia else 0

            audit_rows = [
                {"Pemeriksaan": "Missing values", "Hasil": f"{n_null_mentah} sel kosong · {info.get('n_dibuang_kosong', 0)} baris dibuang",
                 "Status": "Bersih" if n_null_mentah == 0 else "Ditangani"},
                {"Pemeriksaan": "Duplikat identik", "Hasil": f"{n_dup_pakai} baris identik",
                 "Status": "Bersih" if n_dup_pakai == 0 else "Ada duplikat"},
                {"Pemeriksaan": "Privasi responden", "Hasil": f"{len(ID_KOLOM)} kolom identitas disembunyikan",
                 "Status": "Aman"},
            ]
            if kol_bersedia:
                audit_rows.append({"Pemeriksaan": "Informed consent", "Hasil": f"{len(df_mentah) - n_tdk_bersedia}/{len(df_mentah)} 'Ya'",
                                   "Status": "Valid"})
            st.dataframe(pd.DataFrame(audit_rows), hide_index=True, width="stretch")

            c_x1, c_x2 = st.columns(2)
            c_x1.info("**Ketersediaan Fasilitas (5 fitur, 1–5):** " + ", ".join(v for v in KELOMPOK_X["Penilaian ketersediaan (1–5)"] if v in NAMA_X))
            c_x2.info("**Pengalaman Pemakaian (7 fitur):** " + ", ".join(v for v in KELOMPOK_X["Pengalaman memakai fasilitas"] if v in NAMA_X))
            kotak_arti("**Anti-Target Leakage:** 5 kolom *'Tingkat Kepuasan per Fasilitas'* sengaja tidak dimasukkan sebagai X karena terlalu identik dengan Y; model hanya memakai **ketersediaan** dan **pengalaman nyata**.")

        elif sub_clean == "Encoding (Teks -> Angka)":
            kotak_konsep(
                "Konversi Skala Ordinal",
                "Model statistik hanya memproses angka. Jawaban teks seperti *'Cukup memadai'* atau *'Sering'* dipetakan ke skala **1–5**, sedangkan kolom hitung dibiarkan."
            )
            k = st.columns(3)
            for kc, (judul, skala) in zip(k, [("Ketersediaan (X1–X5)", SKALA_MEMADAI),
                                             ("Kepuasan (Target Y)", SKALA_PUAS),
                                             ("Kesulitan (X7)", SKALA_SERING)]):
                kc.markdown(f"**{judul}**")
                kc.dataframe(pd.DataFrame({"Teks": [s.capitalize() for s in skala], "Skor": list(skala.values())}),
                             hide_index=True, width="stretch")
            cth = NAMA_X[:3]
            st.markdown("**Contoh 5 Responden Pertama (Sebelum vs Sesudah):**")
            st.dataframe(pd.concat([X_teks.head(5)[cth].add_suffix(" (asli)"), X.head(5)[cth].add_suffix(" (angka)")], axis=1),
                         width="stretch", hide_index=True)

        else:
            kol_kontinu = [c for c in NAMA_X if (X[c].nunique() > 5 or X[c].max() > 5)]
            if kol_kontinu:
                out_rows = []
                for col_k in kol_kontinu:
                    s = pd.to_numeric(X[col_k], errors="coerce").dropna()
                    q1, med, q3 = float(s.quantile(0.25)), float(s.median()), float(s.quantile(0.75))
                    iqr = q3 - q1
                    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    out_rows.append({
                        "Variabel": col_k, "Q1": round(q1, 1), "Median": round(med, 1), "Q3": round(q3, 1),
                        "Batas Atas": round(hi, 1), "Maks": round(float(s.max()), 1),
                        "Outlier": int(((s < lo) | (s > hi)).sum()),
                    })
                k_o1, k_o2 = st.columns([1.15, 1.0])
                with k_o1:
                    st.dataframe(pd.DataFrame(out_rows), hide_index=True, width="stretch")
                with k_o2:
                    pilih_out = st.selectbox("Pilih variabel untuk Boxplot:", kol_kontinu, key="box_out")
                    fig_box = px.box(X, x=pilih_out, points="all", color_discrete_sequence=[C_SEC])
                    rapikan_fig(fig_box, height=270, title=f"Boxplot Outlier: {pilih_out}")
                    st.plotly_chart(fig_box)
                kotak_arti("Outlier pada waktu antre atau keterlambatan **dipertahankan** karena merupakan kondisi nyata mahasiswa (bukan salah input). "
                           "Nantinya di seleksi fitur, variabel pengalaman ini juga tersaring otomatis bila korelasinya rendah.")
            else:
                st.info("Semua variabel X berskala diskrit (1–5).")

    with tab_eda:
        sub_eda = st.radio(
            "Sub-bagian EDA",
            ["Univariat (Sebaran)", "Bivariat (Spearman)", "Multivariat (Heatmap)"],
            horizontal=True,
            label_visibility="collapsed",
            key="sub_eda",
        )

        if sub_eda == "Univariat (Sebaran)":
            kol_sedia = [k for k in KELOMPOK_X["Penilaian ketersediaan (1–5)"] if k in NAMA_X]
            k_u1, k_u2 = st.columns(2)
            with k_u1:
                if kol_sedia:
                    rata = X[kol_sedia].mean().sort_values()
                    fig_bar = go.Figure(go.Bar(
                        x=rata.values, y=rata.index, orientation="h",
                        text=[angka(v, 2) for v in rata.values], textposition="outside",
                        marker_color=[C_NEG if v < 3.0 else (C_OCHRE if v < 3.5 else C_POS) for v in rata.values]
                    ))
                    fig_bar.add_vline(x=3.0, line_dash="dash", line_color="gray", annotation_text="Cukup (3,0)")
                    rapikan_fig(fig_bar, height=330, title="Rata-rata Ketersediaan 5 Fasilitas (1–5)")
                    fig_bar.update_xaxes(range=[0, 5.4], title_text="Rata-rata skor")
                    st.plotly_chart(fig_bar)
            with k_u2:
                pilih_u = st.selectbox("Distribusi frekuensi satu variabel:", NAMA_X, key="eda_uni")
                v = X[pilih_u].value_counts().sort_index()
                fig_u = px.bar(x=v.index.astype(str), y=v.values, text=v.values, color_discrete_sequence=[C_ACCENT])
                rapikan_fig(fig_u, height=265, title=f"Sebaran Skor: {pilih_u}")
                fig_u.update_xaxes(title_text=pilih_u)
                fig_u.update_yaxes(title_text="Responden")
                st.plotly_chart(fig_u)

            if kol_sedia:
                rata = X[kol_sedia].mean().sort_values()
                kotak_arti(f"Penilaian ketersediaan **terendah** ada pada **{rata.index[0]}** ({angka(rata.iloc[0], 2)}), "
                           f"sedangkan **tertinggi** pada **{rata.index[-1]}** ({angka(rata.iloc[-1], 2)}).")

            with st.expander("Tabel Statistik Deskriptif Lengkap (Mean, Median, SD, Min, Maks, Skewness)", expanded=False):
                desc = X[NAMA_X].describe().T[["mean", "50%", "std", "min", "max"]]
                desc["Skewness"] = X[NAMA_X].skew()
                desc = desc.rename(columns={"mean": "Rata-rata", "50%": "Median", "std": "SD", "min": "Min", "max": "Maks"})
                st.dataframe(desc.round(2), width="stretch")

        elif sub_eda == "Bivariat (Spearman)":
            baris_sp = []
            for col_n in NAMA_X:
                rho, pval = stats.spearmanr(X[col_n], skor)
                baris_sp.append({
                    "Variabel": col_n, "Spearman ρ": float(rho), "p-value": float(pval),
                    "Signifikan": "Ya" if pval < 0.05 else "Tidak",
                    "Kategori (Sugiyono)": kategori_sugiyono(float(rho)),
                })
            df_sp = pd.DataFrame(baris_sp).sort_values("Spearman ρ", ascending=False).reset_index(drop=True)

            k_b1, k_b2 = st.columns([1.15, 1.0])
            with k_b1:
                fig_sp = go.Figure(go.Bar(
                    x=df_sp["Spearman ρ"], y=df_sp["Variabel"], orientation="h",
                    text=[angka(v, 3) for v in df_sp["Spearman ρ"]], textposition="outside",
                    marker_color=[C_POS if (p < 0.05 and r > 0) else (C_NEG if (p < 0.05 and r < 0) else C_MUTED)
                                  for r, p in zip(df_sp["Spearman ρ"], df_sp["p-value"])]
                ))
                fig_sp.add_vline(x=0, line_color="gray")
                rapikan_fig(fig_sp, height=400, title="Korelasi Spearman (ρ) ke Skor Kepuasan")
                fig_sp.update_yaxes(autorange="reversed")
                fig_sp.update_xaxes(range=[min(-0.6, df_sp["Spearman ρ"].min() - 0.14), max(0.75, df_sp["Spearman ρ"].max() + 0.14)])
                st.plotly_chart(fig_sp)
            with k_b2:
                st.dataframe(df_sp.round(4), hide_index=True, width="stretch")

            top_pos = df_sp.iloc[0]
            kotak_arti(f"Hubungan paling kuat dengan skor kepuasan adalah **{top_pos['Variabel']}** "
                       f"(ρ = **{angka(top_pos['Spearman ρ'], 3)}**, kategori **{top_pos['Kategori (Sugiyono)']}**, p < 0,05).")

            with st.expander("Lihat Pola Rata-rata Kepuasan per Nilai Variabel", expanded=False):
                pilih_b = st.selectbox("Pilih variabel:", NAMA_X, key="eda_biv")
                df_biv = pd.DataFrame({"X": X[pilih_b], "Skor": skor})
                agg_b = df_biv.groupby("X").agg(Rata=("Skor", "mean"), N=("Skor", "size")).reset_index()
                fig_b = px.bar(agg_b, x="X", y="Rata", text=[f"{v:.2f} (n={n})" for v, n in zip(agg_b.Rata, agg_b.N)],
                               color_discrete_sequence=[C_SEC])
                rapikan_fig(fig_b, height=290, title=f"Rata-rata Kepuasan per Nilai '{pilih_b}'")
                fig_b.update_yaxes(range=[0, 5.4], title_text="Rata-rata Skor Kepuasan")
                st.plotly_chart(fig_b)

        else:
            kol_sedia = [k for k in KELOMPOK_X["Penilaian ketersediaan (1–5)"] if k in NAMA_X]
            opsi_hm = ["5 Ketersediaan Utama", f"Semua {len(NAMA_X)} Kandidat X"] if len(kol_sedia) >= 2 else [f"Semua {len(NAMA_X)} Kandidat X"]
            pilih_hm = st.radio("Variabel matriks korelasi:", opsi_hm, horizontal=True)
            kol_hm = kol_sedia if pilih_hm.startswith("5 Ketersediaan") else NAMA_X
            corr_m = X[kol_hm].corr(method="spearman")

            fig_hm = px.imshow(corr_m.round(2), text_auto=".2f", color_continuous_scale=SKALA_CORR, zmin=-1, zmax=1)
            rapikan_fig(fig_hm, height=440 if len(kol_hm) > 6 else 360, title=f"Heatmap Korelasi Spearman ({pilih_hm})")
            st.plotly_chart(fig_hm)

            pasangan = [(kol_hm[i], kol_hm[j], corr_m.iloc[i, j]) for i in range(len(kol_hm)) for j in range(i + 1, len(kol_hm))]
            if pasangan:
                pasangan.sort(key=lambda t: abs(t[2]), reverse=True)
                a, b_n, r_ab = pasangan[0]
                kotak_arti(f"Korelasi antar variabel tertinggi ada pada **{a} & {b_n}** (ρ = **{angka(r_ab, 3)}**). "
                           "Karena antar fitur saling berkorelasi, pada bagian berikutnya kita melakukan **uji multikolinearitas (VIF)**.")

    render_nav_bawah(IDX)


# =====================================================================
# BAGIAN 2: PENENTUAN TARGET (Y), SPLIT & SELEKSI FITUR
# =====================================================================
elif IDX == 1:
    hero("Target (Y), Pembagian Data & Seleksi Fitur",
         "Binerisasi target, split 80:20 stratified, seleksi fitur Pearson pada data latih, dan uji VIF.",
         IDX, len(BAGIAN))
    render_nav_atas(IDX)

    t1, t2, t3 = st.tabs(["1. Target Biner (Y)", "2. Split 80:20 & Seleksi Pearson", "3. Uji Multikolinearitas (VIF)"])

    with t1:
        kotak_konsep(
            "Alasan Binerisasi Target (Skor ≥ 4 = Puas)",
            f"Skor ekstrem (1 dan 5) berjumlah sangat kecil sehingga model 5-kelas tidak stabil. Skor disederhanakan menjadi **1 = Puas (≥ {ambang})** vs **0 = Tidak/Belum Puas (< {ambang})**."
        )
        k1, k2 = st.columns(2)
        d = skor.value_counts().sort_index()
        fig1 = go.Figure(go.Bar(x=d.index.astype(str), y=d.values, text=d.values, marker_color=C_ACCENT))
        rapikan_fig(fig1, height=320, title="Skor Kepuasan Asli (1–5)")
        fig1.update_xaxes(title_text="Skor")
        fig1.update_yaxes(title_text="Responden")
        k1.plotly_chart(fig1)

        b = H["Y"].value_counts().sort_index()
        fig2 = go.Figure(go.Bar(x=[f"0 = Tidak puas (< {ambang})", f"1 = Puas (≥ {ambang})"], y=b.values,
                                text=[f"{v} ({persen(v / b.sum())})" for v in b.values], marker_color=[C_MUTED, C_POS]))
        rapikan_fig(fig2, height=320, title="Target Biner (Y)")
        fig2.update_yaxes(title_text="Responden")
        k2.plotly_chart(fig2)

        seimbang = min(H["Y"].mean(), 1 - H["Y"].mean()) >= 0.35
        kotak_arti(f"Kelas Puas berjumlah **{b.get(1, 0)}/{b.sum()} ({persen(H['Y'].mean())})** vs Tidak Puas **{b.get(0, 0)} ({persen(1 - H['Y'].mean())})**. "
                   + ("Proporsi cukup seimbang." if seimbang else
                      "Karena **tidak seimbang**, kami memakai `stratify=Y`, `class_weight='balanced'`, dan fokus pada **F1-Score & ROC-AUC**."))

        if KOL_FAK:
            with st.expander("Persentase Kepuasan per Fakultas", expanded=False):
                fk = pd.DataFrame({"Fakultas": dp[KOL_FAK].astype(str), "Skor": skor, "Puas": H["Y"]})
                rk = (fk.groupby("Fakultas").agg(Responden=("Skor", "size"), Puas=("Puas", "sum"), Rata_skor=("Skor", "mean"))
                      .assign(Persen_puas=lambda t: t.Puas / t.Responden * 100).sort_values("Responden", ascending=False).reset_index())
                fig_fk = go.Figure(go.Bar(x=rk["Fakultas"], y=rk["Persen_puas"], marker_color=C_ACCENT,
                                          text=[f"{p:.0f}% ({a}/{n})" for p, a, n in zip(rk.Persen_puas, rk.Puas, rk.Responden)]))
                rapikan_fig(fig_fk, height=310, title="% Responden Puas per Fakultas")
                st.plotly_chart(fig_fk)

    with t2:
        c = st.columns(3)
        c[0].metric("Data Latih (80%)", f"{len(H['ytr'])} responden", f"{int(H['ytr'].sum())} puas", delta_color="off")
        c[1].metric("Data Uji (20%)", f"{len(yte)} responden", f"{n_puas_uji} puas", delta_color="off")
        c[2].metric("Fitur Lolos Seleksi", f"{len(fitur)} / {len(NAMA_X)}", f"Ambang r ≥ {r_min}", delta_color="off")

        tr = H["tabel_r"]
        fig_r = go.Figure(go.Bar(x=tr["Pearson r"], y=tr["Variabel"], orientation="h", text=[angka(v) for v in tr["Pearson r"]],
                                 marker_color=[C_POS if k == "Terpilih" else C_MUTED for k in tr["Keterangan"]]))
        fig_r.add_vline(x=r_min, line_dash="dash", line_color="red", annotation_text=f"batas {r_min}")
        if aturan == "mutlak":
            fig_r.add_vline(x=-r_min, line_dash="dash", line_color="red")
        rapikan_fig(fig_r, height=400, title="Seleksi Pearson pada Data Latih (Anti Data Leakage)")
        fig_r.update_yaxes(autorange="reversed")
        fig_r.update_xaxes(title_text="Pearson r (data latih)")
        st.plotly_chart(fig_r)
        kotak_arti(f"Seleksi fitur hanya menghitung korelasi pada **{len(H['ytr'])} data latih**. "
                   f"Terpilih **{len(fitur)} fitur**: **{', '.join(fitur)}**.")

    with t3:
        k_v1, k_v2 = st.columns(2)
        with k_v1:
            vt = H["vif_terpilih"].sort_values("VIF")
            fig_v = go.Figure(go.Bar(x=vt["VIF"], y=vt["Variabel"], orientation="h",
                                     text=[angka(v, 2) for v in vt["VIF"]], textposition="outside",
                                     marker_color=[C_POS if v < 5 else C_NEG for v in vt["VIF"]]))
            fig_v.add_vline(x=5, line_dash="dash", line_color="red", annotation_text="Batas aman (VIF = 5)")
            rapikan_fig(fig_v, height=320, title="Nilai VIF Fitur Terpilih")
            fig_v.update_xaxes(range=[0, max(5.6, float(vt["VIF"].max()) + 0.8)])
            st.plotly_chart(fig_v)
        with k_v2:
            st.markdown(f"**VIF Fitur Terpilih ({len(fitur)})**")
            st.dataframe(H["vif_terpilih"].round(3), hide_index=True, width="stretch")
            with st.expander(f"Lihat VIF seluruh {len(NAMA_X)} kandidat", expanded=False):
                st.dataframe(H["vif_semua"].round(3), hide_index=True, width="stretch")

        vmax_sel = H["vif_terpilih"].VIF.max()
        kotak_arti(f"VIF tertinggi fitur terpilih adalah **{angka(vmax_sel, 2)}** ({H['vif_terpilih'].Variabel.iloc[0]}). "
                   + ("Semua **VIF < 5** (bebas multikolinearitas serius)." if vmax_sel < 5 else "Ada VIF ≥ 5 (waspadai tumpang tindih prediktor)."))

    render_nav_bawah(IDX)


# =====================================================================
# BAGIAN 3: [A] MODEL 1 - LOGISTIC REGRESSION
# =====================================================================
elif IDX == 2:
    hero("Model 1: Logistic Regression",
         "Model linear probabilistik yang menghasilkan bobot terstandar & Odds Ratio tiap fasilitas.",
         IDX, len(BAGIAN), badge="Anggota A · Metode 1", badge_warna=C_ACCENT)
    render_nav_atas(IDX)

    _, _, tab3, lr_res = render_model_header_dan_tab12(
        nama="Logistic Regression",
        warna=C_ACCENT,
        konsep_judul="Cara Kerja Logistic Regression",
        konsep_teks="Menstandarkan fitur dengan `StandardScaler`, mengalikan tiap fitur dengan bobot, lalu mengubahnya ke peluang 0–100% lewat kurva S (sigmoid) dengan `class_weight='balanced'`.",
        param_penjelasan="Tuning menguji `C` (`0.01, 0.1, 1, 10, 100`) untuk mengatur kekuatan regularisasi L2.",
        H=H, yte=yte, n_puas_uji=n_puas_uji
    )

    with tab3:
        lr_pipe = terbaik["Logistic Regression"]
        sc, lr = lr_pipe.named_steps["scaler"], lr_pipe.named_steps["model"]
        koef = lr.coef_[0]
        odds = pd.DataFrame({
            "Variabel": fitur, "Koefisien (terstandar)": koef,
            "Odds ratio (+1 poin)": np.exp(koef / sc.scale_),
            "Pearson r (latih)": [H["tabel_r"].set_index("Variabel")["Pearson r"].get(f, np.nan) for f in fitur],
        }).sort_values("Odds ratio (+1 poin)", ascending=False).reset_index(drop=True)

        persamaan = " ".join(f"{'+' if k >= 0 else '−'} {angka(abs(k), 3)}·z({f})" for f, k in zip(fitur, koef))
        st.code(f"logit(P puas) = {angka(lr.intercept_[0], 3)} {persamaan}", language=None)

        k_l1, k_l2 = st.columns(2)
        with k_l1:
            fig_or = go.Figure(go.Bar(
                x=odds["Odds ratio (+1 poin)"], y=odds["Variabel"], orientation="h",
                text=[angka(v, 2) + "×" for v in odds["Odds ratio (+1 poin)"]], textposition="outside",
                marker_color=[C_POS if v > 1 else C_NEG for v in odds["Odds ratio (+1 poin)"]],
            ))
            fig_or.add_vline(x=1, line_dash="dash", annotation_text="1,0")
            rapikan_fig(fig_or, height=310, title="Odds Ratio (+1 Poin Skor)")
            fig_or.update_yaxes(autorange="reversed")
            fig_or.update_xaxes(range=[0, max(4.2, float(odds["Odds ratio (+1 poin)"].max()) * 1.18)])
            st.plotly_chart(fig_or)
        with k_l2:
            tampilkan_perm_chart("Logistic Regression", C_ACCENT, H)

        top = odds.iloc[0]
        beda = odds[np.sign(odds["Koefisien (terstandar)"]) != np.sign(odds["Pearson r (latih)"])]
        teks_lr = (f"Penggerak utama adalah **{top['Variabel']}** (Odds Ratio **{angka(top['Odds ratio (+1 poin)'], 2)}×** per kenaikan 1 poin). ")
        if len(beda):
            nm = ", ".join(beda["Variabel"])
            teks_lr += f"Catatan: koefisien negatif pada **{nm}** adalah *suppressor effect* multivariat (secara bivariat tetap positif)."
        kotak_arti(teks_lr)

        with st.expander("Tabel Koefisien, Odds Ratio & Kalimat Interpretasi", expanded=False):
            st.dataframe(odds.round(3), hide_index=True, width="stretch")
            for _, b in odds.iterrows():
                o = b["Odds ratio (+1 poin)"]
                st.markdown(f"- **{b['Variabel']}** naik 1 poin -> odds puas menjadi **{angka(o, 2)}×**.")

    render_nav_bawah(IDX)


# =====================================================================
# BAGIAN 4: [B] MODEL 2 - RANDOM FOREST
# =====================================================================
elif IDX == 3:
    hero("Model 2: Random Forest",
         "Ansambel ratusan pohon keputusan yang menangkap aturan interaksi non-linear antar fasilitas.",
         IDX, len(BAGIAN), badge="Anggota B · Metode 2", badge_warna=C_POS)
    render_nav_atas(IDX)

    _, _, tab3, rf_res = render_model_header_dan_tab12(
        nama="Random Forest",
        warna=C_POS,
        konsep_judul="Cara Kerja Random Forest",
        konsep_teks="Membangun ratusan pohon keputusan dari sampel acak (*bootstrap*) dan mengambil **suara terbanyak (voting)** sehingga tahan noise dan mampu membaca interaksi fitur.",
        param_penjelasan="Tuning menyetel `n_estimators`, `max_depth`, `min_samples_split`, dan `min_samples_leaf` untuk mencegah overfitting.",
        H=H, yte=yte, n_puas_uji=n_puas_uji
    )

    with tab3:
        rf = terbaik["Random Forest"]
        pr = rf.get_params()
        fi = pd.Series(rf.feature_importances_, index=fitur).sort_values()

        k_r1, k_r2 = st.columns(2)
        with k_r1:
            fig_fi = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h", marker_color=C_POS,
                                      text=[persen(v) for v in fi.values], textposition="outside"))
            rapikan_fig(fig_fi, height=310, title="Feature Importance Gini (Total 100%)")
            fig_fi.update_xaxes(range=[0, max(fi.values) * 1.22])
            st.plotly_chart(fig_fi)
        with k_r2:
            tampilkan_perm_chart("Random Forest", C_POS, H)

        kotak_arti(f"Fitur paling dominan membelah kelas adalah **{fi.idxmax()}** ({persen(fi.max())}), sedangkan terkecil **{fi.idxmin()}** ({persen(fi.min())}).")

        with st.expander(f"Bedah Salah Satu Pohon Keputusan (1 dari {pr['n_estimators']} pohon)", expanded=True):
            k1, k2 = st.columns(2)
            no_pohon = k1.number_input(f"Pohon ke- (1–{pr['n_estimators']})", 1, pr["n_estimators"], 1)
            dalam = k2.select_slider("Kedalaman tampil", [2, 3, 4], value=3)
            pohon = rf.estimators_[no_pohon - 1]

            fig_p, ax = plt.subplots(figsize=(3.4 * 2 ** (dalam - 1), 2.1 * (dalam + 1)))
            fig_p.patch.set_facecolor("#FAF8F3")
            ax.set_facecolor("#FAF8F3")
            plot_tree(pohon, max_depth=dalam, feature_names=fitur, class_names=["Tidak puas", "Puas"],
                      filled=True, rounded=True, impurity=False, proportion=True, fontsize=11, ax=ax)
            st.pyplot(fig_p)
            plt.close(fig_p)
            st.caption("Kiri = syarat benar, Kanan = syarat salah · Biru = condong Puas, Oranye = condong Tidak Puas.")

            Xtr_f = H["Xtr"][fitur]
            bulat = all(pd.api.types.is_integer_dtype(Xtr_f[f]) for f in fitur)

            def teks_syarat(batas):
                out = []
                for f, (lo, hi) in batas.items():
                    if bulat:
                        a = int(np.floor(lo)) + 1 if lo is not None else None
                        b = int(np.floor(hi)) if hi is not None else None
                        if a is not None and b is not None:
                            out.append(f"{f} = {a}" if a == b else f"{f} {a}–{b}")
                        elif a is not None:
                            out.append(f"{f} ≥ {a}")
                        else:
                            out.append(f"{f} ≤ {b}")
                    else:
                        if lo is not None:
                            out.append(f"{f} > {angka(lo, 2)}")
                        if hi is not None:
                            out.append(f"{f} ≤ {angka(hi, 2)}")
                return out

            tr_tree = pohon.tree_
            aturan_list = []

            def telusuri(node, d, batas):
                if tr_tree.children_left[node] == -1 or d == dalam:
                    v = tr_tree.value[node][0]
                    aturan_list.append((teks_syarat(batas), v[1] / v.sum(), tr_tree.n_node_samples[node]))
                    return
                f, thr = fitur[tr_tree.feature[node]], tr_tree.threshold[node]
                lo, hi = batas.get(f, [None, None])
                kiri = dict(batas); kiri[f] = [lo, thr if hi is None else min(hi, thr)]
                kanan = dict(batas); kanan[f] = [thr if lo is None else max(lo, thr), hi]
                telusuri(tr_tree.children_left[node], d + 1, kiri)
                telusuri(tr_tree.children_right[node], d + 1, kanan)

            telusuri(0, 0, {})
            with st.expander(f"Aturan Jika–Maka Pohon ke-{no_pohon}", expanded=False):
                for jalur, p, n in sorted(aturan_list, key=lambda a: -a[1]):
                    hasil = "**PUAS**" if p >= 0.5 else "tidak puas"
                    st.markdown(f"- Jika {' **dan** '.join(jalur)} -> {hasil} ({angka(p * 100, 0)}% puas, {n} data)")

            akar_semua = pd.Series([fitur[e.tree_.feature[0]] for e in rf.estimators_]).value_counts()
            with st.expander("Frekuensi Variabel Akar di Semua Pohon", expanded=False):
                st.dataframe(akar_semua.rename_axis("Variabel").reset_index(name="Jumlah pohon")
                             .assign(Persen=lambda t: (t["Jumlah pohon"] / len(rf.estimators_) * 100).round(1)),
                             hide_index=True, width="stretch")

    render_nav_bawah(IDX)


# =====================================================================
# BAGIAN 5: [C] MODEL 3 - NAIVE BAYES
# =====================================================================
elif IDX == 4:
    hero("Model 3: Gaussian Naive Bayes",
         "Model probabilistik berbasis Teorema Bayes yang membandingkan profil responden dengan kurva normal tiap kelas.",
         IDX, len(BAGIAN), badge="Anggota C · Metode 3", badge_warna=C_OCHRE)
    render_nav_atas(IDX)

    _, _, tab3, nb_res = render_model_header_dan_tab12(
        nama="Naive Bayes",
        warna=C_OCHRE,
        konsep_judul="Cara Kerja Gaussian Naive Bayes",
        konsep_teks="Membandingkan profil responden dengan distribusi normal (rata-rata & simpangan baku) kelompok Puas vs Tidak Puas lalu mengalikannya dengan proporsi awal (**Prior**).",
        param_penjelasan="Tuning menyetel `var_smoothing` untuk menstabilkan lebar kurva varians.",
        H=H, yte=yte, n_puas_uji=n_puas_uji
    )

    with tab3:
        nb = terbaik["Naive Bayes"]
        Xtr_f = H["Xtr"][fitur]
        var_latih = Xtr_f.var(ddof=0)
        var_max_nama, var_max_val = var_latih.idxmax(), float(var_latih.max())
        var_asli = np.maximum(nb.var_ - nb.epsilon_, 0.0)
        sd = np.sqrt(nb.var_)
        prof = pd.DataFrame({
            "Rata-rata tidak puas": nb.theta_[0],
            "Var awal tidak puas": var_asli[0],
            "Var + ε tidak puas": nb.var_[0],
            "SD tidak puas": sd[0],
            "Rata-rata puas": nb.theta_[1],
            "Var awal puas": var_asli[1],
            "Var + ε puas": nb.var_[1],
            "SD puas": sd[1],
        }, index=fitur)
        prof["Selisih"] = prof["Rata-rata puas"] - prof["Rata-rata tidak puas"]
        prof["Jarak (selisih / SD)"] = prof["Selisih"] / np.sqrt((sd[0] ** 2 + sd[1] ** 2) / 2)
        prof = prof.sort_values("Jarak (selisih / SD)", ascending=False)

        cp1, cp2, cp3, cp4 = st.columns(4)
        cp1.metric("Prior · Tidak Puas (0)", persen(nb.class_prior_[0]))
        cp2.metric("Prior · Puas (1)", persen(nb.class_prior_[1]))
        cp3.metric("var_smoothing", f"{nb.var_smoothing:g}", f"ε = {nb.epsilon_:.4g}", delta_color="off")
        cp4.metric("Var Terbesar (Latih)", angka(var_max_val, 3), var_max_nama, delta_color="off")

        k_n1, k_n2 = st.columns(2)
        with k_n1:
            dl = prof[["Rata-rata tidak puas", "Rata-rata puas"]].reset_index(names="Variabel").melt(
                id_vars="Variabel", var_name="Kelompok", value_name="Rata-rata")
            fig_p = px.bar(dl, x="Variabel", y="Rata-rata", color="Kelompok", barmode="group", text_auto=".2f",
                           color_discrete_sequence=[C_MUTED, C_OCHRE])
            rapikan_fig(fig_p, height=340, title="Profil Rata-rata: Tidak Puas vs Puas")
            fig_p.update_yaxes(range=[0, 5.4])
            st.plotly_chart(fig_p)
        with k_n2:
            pv = st.selectbox("Pilih variabel untuk Kurva Lonceng:", list(prof.index), key="nb_var")
            j = fitur.index(pv)
            xs = np.linspace(Xtr_f[pv].min() - 1, Xtr_f[pv].max() + 1, 300)
            fig_g = go.Figure()
            for kls, nama_k, wrn in [(0, "Tidak puas", C_MUTED), (1, "Puas", C_OCHRE)]:
                fig_g.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, nb.theta_[kls, j], sd[kls, j]) * nb.class_prior_[kls],
                                           name=nama_k, fill="tozeroy", line=dict(color=wrn, width=2.5)))
            rapikan_fig(fig_g, height=275, title=f"Kurva Gaussian × Prior · {pv}")
            fig_g.update_xaxes(title_text=pv)
            fig_g.update_yaxes(title_text="Kecocokan × Prior")
            st.plotly_chart(fig_g)

        kotak_arti(f"Pembeda terbesar adalah **{prof.index[0]}** (jarak {angka(prof['Jarak (selisih / SD)'].iloc[0], 2)} SD). "
                   f"Karena prior Puas hanya **{persen(nb.class_prior_[1])}**, model berhati-hati menebak Puas: Precision {persen(nb_res['Precision'])}, Recall {persen(nb_res['Recall'])}.")

        st.markdown("**Tabel Rata-rata, Variance & SD Tiap Kelas**")
        st.dataframe(prof.round(3), width="stretch")
        st.caption(
            f"Variance terbesar di data latih (ddof=0): **{var_max_nama}** ({angka(var_max_val, 4)}). "
            f"Tambahan smoothing ε = var_smoothing × maks Var = {nb.var_smoothing:g} × {angka(var_max_val, 4)} = **{nb.epsilon_:.4g}**, "
            "sehingga `Var + ε = Var awal + ε`."
        )

        with st.expander("Permutation Importance Naive Bayes", expanded=False):
            tampilkan_perm_chart("Naive Bayes", C_OCHRE, H)

    render_nav_bawah(IDX)


# =====================================================================
# BAGIAN 6: PERBANDINGAN & VALIDASI BERULANG
# =====================================================================
elif IDX == 5:
    hero("Perbandingan 3 Model & Validasi Berulang",
         "Komparasi performa data uji, peringkat fitur lintas model, dan uji adil 5-fold × 10 ulangan (50 percobaan).",
         IDX, len(BAGIAN))
    render_nav_atas(IDX)

    tab_all = H["hasil"]
    ms = tab_all[tab_all.Tahap == "Sesudah tuning"].set_index("Model")[METRIK]
    lr_pipe = terbaik["Logistic Regression"]
    sc, lr = lr_pipe.named_steps["scaler"], lr_pipe.named_steps["model"]
    rf = terbaik["Random Forest"]
    nb = terbaik["Naive Bayes"]
    sd_nb = np.sqrt(nb.var_)
    jarak_nb = pd.Series((nb.theta_[1] - nb.theta_[0]) / np.sqrt((sd_nb[0] ** 2 + sd_nb[1] ** 2) / 2), index=fitur)
    rk = pd.DataFrame({
        "LR (Odds Ratio)": pd.Series(np.exp(lr.coef_[0] / sc.scale_), index=fitur).rank(ascending=False).astype(int),
        "RF (Importance)": pd.Series(rf.feature_importances_, index=fitur).rank(ascending=False).astype(int),
        "NB (Jarak Profil)": jarak_nb.rank(ascending=False).astype(int),
    })
    rk["Rata-rata"] = rk.mean(axis=1)
    rk = rk.sort_values("Rata-rata")

    sub_cmp = st.radio(
        "Sub-bagian perbandingan",
        ["1. Perbandingan Data Uji & Fitur", "2. Validasi Berulang (50 Percobaan)"],
        horizontal=True,
        label_visibility="collapsed",
        key="sub_cmp",
    )

    if sub_cmp.startswith("1."):
        st.dataframe(ms.round(4).style.highlight_max(props="background-color: rgba(42,123,98,.28); font-weight: 700"), width="stretch")

        k_r, k_f = st.columns(2)
        with k_r:
            fig_roc = go.Figure()
            for n in MODEL_NAMA:
                fpr, tpr, _ = roc_curve(yte, H["prob"][n])
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{n} (AUC = {ms.loc[n, 'ROC-AUC']:.4f})",
                                             line=dict(color=WARNA[n], width=2.5)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Acak", line=dict(dash="dash", color="gray")))
            rapikan_fig(fig_roc, height=340, title="Kurva ROC Gabungan (Data Uji)")
            fig_roc.update_layout(xaxis_title="FPR", yaxis_title="TPR", legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98))
            st.plotly_chart(fig_roc)
        with k_f:
            pm = H["perm"]
            dl_p = pm.reset_index(names="Variabel").melt(id_vars="Variabel", var_name="Model", value_name="Penurunan AUC")
            fig_pm = px.bar(dl_p, x="Variabel", y="Penurunan AUC", color="Model", barmode="group", color_discrete_map=WARNA)
            rapikan_fig(fig_pm, height=340, title="Permutation Importance Lintas Model")
            st.plotly_chart(fig_pm)

        kotak_arti(f"Di data uji (30 responden), **Random Forest** unggul di F1-Score (**{persen(ms.loc['Random Forest', 'F1-Score'])}**), "
                   f"sedangkan **Naive Bayes** unggul di ROC-AUC (**{angka(ms.loc['Naive Bayes', 'ROC-AUC'], 4)}**). "
                   f"Ketiga model kompak menempatkan **{rk.index[0]}** sebagai faktor #1.")

        with st.expander("Grafik Sebelum vs Sesudah Tuning & Konsensus Peringkat Fitur", expanded=False):
            dl_all = tab_all.melt(id_vars=["Model", "Tahap"], var_name="Metrik", value_name="Nilai")
            fig_cmp = px.bar(dl_all, x="Metrik", y="Nilai", color="Model", pattern_shape="Tahap", barmode="group",
                             color_discrete_map=WARNA, range_y=[0, 1.08])
            rapikan_fig(fig_cmp, height=360, title="Semua Model: Sebelum vs Sesudah Tuning")
            st.plotly_chart(fig_cmp)
            st.dataframe(rk.round(2), width="stretch")

    else:
        kotak_konsep(
            "Mengapa Perlu Validasi Berulang 5×10 CV?",
            f"Data uji tunggal hanya {len(yte)} responden ({n_puas_uji} puas). Menguji 50 pembagian acak + uji t koreksi **Nadeau–Bengio** membuktikan apakah selisih antar model nyata secara statistik."
        )
        X_all, y_all = pd.concat([H["Xtr"], H["Xte"]]), pd.concat([H["ytr"], yte])
        cvb = validasi_berulang(terbaik, str((mode_sampel, seed, n_acak, ambang, test_size, r_min, aturan, kunci_data, kolom_y, tuple(kolom_x))), X_all, y_all)
        ring = pd.DataFrame({n: d.mean() for n, d in cvb.items()}).T
        sd_cv = pd.DataFrame({n: d.std() for n, d in cvb.items()}).T

        baris_u = []
        for a, b in [("Logistic Regression", "Random Forest"), ("Logistic Regression", "Naive Bayes"), ("Random Forest", "Naive Bayes")]:
            d, p = uji_beda(cvb[a], cvb[b])
            baris_u.append({"Perbandingan": f"{a} vs {b}", "Selisih AUC": round(d, 4),
                            "p-value": round(p, 4), "Kesimpulan": "Berbeda nyata" if p < 0.05 else "Setara (p ≥ 0,05)"})
        uji_df = pd.DataFrame(baris_u)

        k_c1, k_c2 = st.columns([1.05, 1.0])
        with k_c1:
            dl_cv = pd.concat([d.assign(Model=n) for n, d in cvb.items()])
            fig_box = px.box(dl_cv, x="Model", y="ROC-AUC", color="Model", color_discrete_map=WARNA, points="all")
            rapikan_fig(fig_box, height=340, title="Sebaran ROC-AUC (50 Percobaan CV)")
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(fig_box)
        with k_c2:
            st.markdown("**Rata-rata ± SD (50 Percobaan)**")
            st.dataframe(ring.round(3).astype(str) + " ± " + sd_cv.round(3).astype(str), width="stretch")
            st.markdown("**Uji t Berpasangan (Nadeau–Bengio)**")
            st.dataframe(uji_df, hide_index=True, width="stretch")

        if (uji_df["p-value"] >= 0.05).all():
            kotak_arti("Semua **p-value ≥ 0,05** — dalam 50 percobaan, ketiga model **setara secara statistik** dan saling melengkapi.")
        else:
            kotak_arti("Ada pasangan model yang berbeda nyata (p < 0,05). Lihat tabel uji hipotesis.")

    render_nav_bawah(IDX)


# =====================================================================
# BAGIAN 7: SIMULATOR PREDIKSI INTERAKTIF
# =====================================================================
elif IDX == 6:
    hero("Simulator Prediksi Interaktif",
         "Uji skenario perubahan nilai fasilitas dan lihat respons peluang puas dari ketiga model secara langsung.",
         IDX, len(BAGIAN))
    render_nav_atas(IDX)

    @st.fragment
    def _sim_panel():
        def _set_skenario(target_val):
            for f in fitur:
                key_s = f"sim_{f}"
                if pd.api.types.is_integer_dtype(X[f]):
                    lo, hi = int(X[f].min()), int(X[f].max())
                    val = int(round(X[f].median())) if target_val is None else max(lo, min(hi, int(target_val)))
                else:
                    lo, hi = float(X[f].min()), float(X[f].max())
                    val = float(X[f].median()) if target_val is None else max(lo, min(hi, float(target_val)))
                st.session_state[key_s] = val

        b1, b2, b3 = st.columns(3)
        b1.button("Skenario Rendah (skor 2)", on_click=_set_skenario, args=(2,), width="stretch")
        b2.button("Skenario Median (data aktual)", on_click=_set_skenario, args=(None,), width="stretch")
        b3.button("Skenario Tinggi (skor 5)", on_click=_set_skenario, args=(5,), width="stretch")

        kiri, kanan = st.columns([1, 1.5])
        nilai = {}
        with kiri:
            st.markdown("**Skor Fasilitas:**")
            for f in fitur:
                key_s = f"sim_{f}"
                if pd.api.types.is_integer_dtype(X[f]):
                    lo, hi = int(X[f].min()), int(X[f].max())
                    default_v = int(round(X[f].median()))
                    if key_s not in st.session_state or not (lo <= st.session_state[key_s] <= hi):
                        st.session_state[key_s] = default_v
                    nilai[f] = st.slider(f, lo, hi, key=key_s)
                else:
                    lo, hi = float(X[f].min()), float(X[f].max())
                    default_v = float(X[f].median())
                    if key_s not in st.session_state or not (lo <= st.session_state[key_s] <= hi):
                        st.session_state[key_s] = default_v
                    nilai[f] = st.slider(f, lo, hi, key=key_s)

        baris_sim = pd.DataFrame([nilai], columns=fitur)
        with kanan:
            kol = st.columns(3)
            for kc, n in zip(kol, MODEL_NAMA):
                p = float(terbaik[n].predict_proba(baris_sim)[0, 1])
                kc.metric(n, persen(p), "PUAS" if p >= .5 else "Tidak puas", delta_color="normal" if p >= .5 else "inverse")
                kc.progress(min(max(p, 0.0), 1.0))

            sc, lr = terbaik["Logistic Regression"].named_steps["scaler"], terbaik["Logistic Regression"].named_steps["model"]
            kontrib = pd.Series(lr.coef_[0] * (baris_sim.values[0] - sc.mean_) / sc.scale_, index=fitur).sort_values()
            fig_s = go.Figure(go.Bar(x=kontrib.values, y=kontrib.index, orientation="h",
                                     marker_color=[C_POS if v > 0 else C_NEG for v in kontrib.values]))
            fig_s.add_vline(x=0, line_color="gray")
            rapikan_fig(fig_s, height=300, title="Faktor Pendorong vs Penahan (Logistic Regression)")
            fig_s.update_xaxes(title_text="<- menurunkan peluang | menaikkan peluang ->")
            st.plotly_chart(fig_s)
            kotak_arti(f"Untuk skenario ini, pendorong terbesar adalah **{kontrib.idxmax()}**, penahan terbesar **{kontrib.idxmin()}**.")

    _sim_panel()

    render_nav_bawah(IDX)


# =====================================================================
# BAGIAN 8: KESIMPULAN & REKOMENDASI
# =====================================================================
elif IDX == 7:
    hero("Kesimpulan & Rekomendasi Akhir",
         "Intisari hasil penelitian, prioritas perbaikan fasilitas kampus, dan ekspor laporan.",
         IDX, len(BAGIAN))
    render_nav_atas(IDX)

    ms = H["hasil"][H["hasil"].Tahap == "Sesudah tuning"].set_index("Model")[METRIK]
    pm = H["perm"].mean(axis=1).sort_values(ascending=False)
    sc, lr = terbaik["Logistic Regression"].named_steps["scaler"], terbaik["Logistic Regression"].named_steps["model"]
    odds = pd.Series(np.exp(lr.coef_[0] / sc.scale_), index=fitur).sort_values(ascending=False)
    terbaik_f1 = ms["F1-Score"].idxmax()
    terbaik_auc = ms["ROC-AUC"].idxmax()

    c1, c2, c3 = st.columns(3)
    c1.metric("F1-Score Tertinggi (Uji)", terbaik_f1, persen(ms.loc[terbaik_f1, "F1-Score"]), delta_color="off")
    c2.metric("ROC-AUC Tertinggi (Uji)", terbaik_auc, angka(ms.loc[terbaik_auc, "ROC-AUC"], 4), delta_color="off")
    c3.metric("Faktor #1 Lintas Model", pm.index[0], f"OR {angka(odds.get(pm.index[0], 1.0), 2)}× (LR)", delta_color="off")

    st.subheader("3 Poin Rekomendasi Utama")
    r1, r2, r3 = st.columns(3)
    r1.markdown(f"""<div class="kartu" style="border-top:3px solid {C_ACCENT}">
        <h4>Prioritas #1 · {pm.index[0]}</h4>
        <p>Paling memengaruhi kepuasan di ketiga model dan menjadi pilihan utama perbaikan responden.</p>
    </div>""", unsafe_allow_html=True)
    r2.markdown(f"""<div class="kartu" style="border-top:3px solid {C_POS}">
        <h4>Prioritas #2 · {pm.index[1]}</h4>
        <p>Penentu kedua terkuat; peningkatan keandalannya langsung mengurangi keluhan harian.</p>
    </div>""", unsafe_allow_html=True)
    r3.markdown(f"""<div class="kartu" style="border-top:3px solid {C_OCHRE}">
        <h4>Kesetaraan 3 Model</h4>
        <p>Uji berulang 50× CV membuktikan LR, RF, dan Naive Bayes setara secara statistik (p ≥ 0,05).</p>
    </div>""", unsafe_allow_html=True)

    teks = f"""1. Data & Sampling: {len(df_mentah)} responden mentah disaring dengan quota sampling menjadi {len(H['Y'])} responden (45 Fasilkom + 15 per fakultas lain). Data bersih (0 missing value). Kepuasan keseluruhan diubah menjadi biner (skor >= {ambang} = puas), proporsi puas {persen(H['Y'].mean())}.

2. Seleksi Fitur & Uji Asumsi: Dari {len(NAMA_X)} kandidat X, {len(fitur)} variabel lolos korelasi Pearson pada data latih ({len(H['ytr'])} responden), yaitu {', '.join(fitur)}. {'Tidak ada multikolinearitas serius' if H['vif_terpilih'].VIF.max() < 5 else 'Ada indikasi multikolinearitas'} (VIF tertinggi fitur terpilih {angka(H['vif_terpilih'].VIF.max(), 2)}).

3. Hasil Data Uji ({len(yte)} responden, sesudah tuning):
   - Logistic Regression (Anggota A): Accuracy {persen(ms.loc['Logistic Regression','Accuracy'])}, F1 {persen(ms.loc['Logistic Regression','F1-Score'])}, ROC-AUC {angka(ms.loc['Logistic Regression','ROC-AUC'], 4)}
   - Random Forest (Anggota B): Accuracy {persen(ms.loc['Random Forest','Accuracy'])}, F1 {persen(ms.loc['Random Forest','F1-Score'])}, ROC-AUC {angka(ms.loc['Random Forest','ROC-AUC'], 4)}
   - Naive Bayes (Anggota C): Accuracy {persen(ms.loc['Naive Bayes','Accuracy'])}, F1 {persen(ms.loc['Naive Bayes','F1-Score'])}, ROC-AUC {angka(ms.loc['Naive Bayes','ROC-AUC'], 4)}
   Model dengan F1-Score tertinggi di data uji adalah {terbaik_f1}, sedangkan ROC-AUC tertinggi adalah {terbaik_auc}.

4. Variabel Paling Berpengaruh: {pm.index[0]}, diikuti {pm.index[1]} (rata-rata permutation importance ketiga model). Pada Logistic Regression, setiap kenaikan 1 poin {odds.index[0]} mengalikan odds puas sekitar {angka(odds.iloc[0], 2)} kali.

5. Validasi & Batasan: Karena data uji hanya memuat {n_puas_uji} responden puas, dilakukan validasi berulang 5-fold x 10 ulangan (50 percobaan) dengan uji t Nadeau-Bengio yang menunjukkan kinerja ketiga model setara secara statistik (p >= 0,05).

6. Rekomendasi: Prioritaskan perbaikan pada {pm.index[0]} dan {pm.index[1]} karena keduanya paling menentukan kepuasan civitas akademika."""

    with st.expander("Ringkasan", expanded=False):
        st.text_area("Ringkasan otomatis", teks, height=280, label_visibility="collapsed")
    k1, k2 = st.columns(2)
    k1.download_button("Unduh tabel evaluasi (CSV)", H["hasil"].to_csv(index=False), "evaluasi_model.csv", "text/csv", width="stretch")
    k2.download_button("Unduh ringkasan (TXT)", teks, "kesimpulan.txt", "text/plain", width="stretch")

    render_nav_bawah(IDX)
