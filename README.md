# Prediksi & Interpretasi Risiko Hipertensi (XAI - Streamlit)

Aplikasi web interaktif berbasis **Streamlit** untuk mendemonstrasikan prediksi risiko hipertensi menggunakan model **LightGBM** serta interpretasi keputusan berbasis **SHAP (Shapley Additive Explanations)**, dilengkapi pencatatan riwayat pemeriksaan lokal menggunakan **SQLite**.

## Fitur Utama
- **Prediksi Risiko Pasien (Tab 1):** Input 12 fitur medis/demografis (`Gender`, `Usia`, `Status Perokok`, `Rokok Per Hari`, `BPMeds`, `Diabetes`, `Kolesterol`, `Systolic BP`, `Diastolic BP`, `BMI`, `Detak Jantung`, `glukosa`) untuk menghasilkan kelas prediksi dan probabilitas.
- **Analisis XAI & Waterfall Plot:** Menampilkan 3 faktor paling dominan (meningkatkan/menurunkan risiko), narasi penjelasan bahasa awam, serta grafik SHAP waterfall.
- **Riwayat Pemeriksaan Terproteksi (Tab 2):** Menyimpan hasil uji coba ke SQLite (`riwayat_pasien.db`), dilengkapi akses admin dan ekspor CSV.

## Struktur Proyek
```text
.
├── app.py                  # Aplikasi utama Streamlit
├── best_lgbm_model.pkl     # Model LightGBM terlatih (cek ukuran file / Git LFS)
├── requirements.txt        # Dependensi Python
├── .gitignore
└── .streamlit/
    └── secrets.toml.example
