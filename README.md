# Hypertension Prediction & Interpretation Website (XAI - Streamlit)

Aplikasi web interaktif berbasis **Streamlit** untuk mendemonstrasikan prediksi risiko hipertensi menggunakan model ensemble **LightGBM** (`best_lgbm_model.pkl`) dan interpretasi keputusan berbasis **SHAP (`TreeExplainer`)**, dilengkapi pencatatan riwayat uji coba ke **SQLite** (`riwayat_pasien.db`) serta autentikasi admin langsung di kode (tanpa `st.secrets`).

## Fitur Utama
- **Tab 1 — New Patient Prediction:**
  - Input nama pasien (opsional, *default* `Anonymous Patient`) dan 12 fitur medis/demografis (`Gender`, `Usia`, `Status Perokok`, `Rokok Per Hari`, `BPMeds`, `Diabetes`, `Kolesterol`, `Systolic BP`, `Diastolic BP`, `BMI`, `Detak Jantung`, `glukosa`).
  - Klasifikasi risiko (`AT RISK` / `NO RISK`) beserta probabilitas (`%`).
  - Penyimpanan otomatis ke tabel `riwayat` pada SQLite (`riwayat_pasien.db`).
  - Analisis **XAI (SHAP)** berupa 3 faktor paling dominan, narasi penjelasan bahasa awam (faktor pemicu, pelindung, dan catatan peringatan), serta grafik **SHAP Waterfall Plot**.
- **Tab 2 — Examination History (Protected Database):**
  - Halaman riwayat yang dilindungi login admin berbasis `st.session_state['auth_status']` dan pengecekan password langsung di `app.py`.
  - Fitur *logout* (`Close Access`), tampilan tabel riwayat terbaru (`ORDER BY id DESC`), serta unduh data dalam format CSV (`hypertension_history_database.csv`).
- **Antarmuka:** Layout `wide` dengan tema kustom CSS latar belakang `#0A1931` dan aksen `#4A90E2`.

## Struktur Proyek
```text
.
├── app.py                  # Aplikasi utama Streamlit (termasuk init SQLite, CSS, prediksi, SHAP, & login tab 2)
├── best_lgbm_model.pkl     # Model LightGBM terlatih (cek ukuran file / Git LFS sebelum push)
├── riwayat_pasien.db       # Database SQLite lokal (dibuat otomatis saat app.py dijalankan)
└── requirements.txt        # Dependensi Python
