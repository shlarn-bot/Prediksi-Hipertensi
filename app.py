import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import sqlite3
from datetime import datetime

# Configure page layout for a professional look
st.set_page_config(page_title="Hypertension Detection & XAI Demo", layout="wide", page_icon="🩺")

# ==============================================================================
# 🔐 INITIALIZE SECURITY SESSION (SESSION STATE)
# ==============================================================================
if 'auth_status' not in st.session_state:
    st.session_state['auth_status'] = False

# ==============================================================================
# 🗄️ SQLITE DATABASE SETUP
# ==============================================================================
def init_db():
    conn = sqlite3.connect('riwayat_pasien.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS riwayat (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waktu TEXT,
            nama_pasien TEXT,
            usia INTEGER,
            gender INTEGER,
            status_perokok INTEGER,
            rokok_per_hari REAL,
            systolic_bp REAL,
            diastolic_bp REAL,
            bmi REAL,
            detak_jantung REAL,
            kolesterol REAL,
            glukosa REAL,
            bp_meds REAL,
            diabetes INTEGER,
            hasil_prediksi TEXT,
            probabilitas REAL
        )
    ''')
    conn.commit()
    conn.close()

def simpan_riwayat(nama_pasien, data, hasil_prediksi, probabilitas):
    conn = sqlite3.connect('riwayat_pasien.db')
    c = conn.cursor()
    waktu_sekarang = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    c.execute('''
        INSERT INTO riwayat (
            waktu, nama_pasien, usia, gender, status_perokok, rokok_per_hari,
            systolic_bp, diastolic_bp, bmi, detak_jantung,
            kolesterol, glukosa, bp_meds, diabetes, hasil_prediksi, probabilitas
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        waktu_sekarang, nama_pasien, int(data['Usia'][0]), int(data['Gender'][0]), 
        int(data['Status Perokok'][0]), float(data['Rokok Per Hari'][0]),
        float(data['Systolic BP'][0]), float(data['Diastolic BP'][0]), 
        float(data['BMI'][0]), float(data['Detak Jantung'][0]),
        float(data['Kolesterol'][0]), float(data['glukosa'][0]), 
        float(data['BPMeds'][0]), int(data['Diabetes'][0]),
        hasil_prediksi, float(probabilitas)
    ))
    conn.commit()
    conn.close()

def load_riwayat():
    conn = sqlite3.connect('riwayat_pasien.db')
    df = pd.read_sql_query("SELECT * FROM riwayat ORDER BY id DESC", conn)
    conn.close()
    return df

init_db()

# ==============================================================================
# 🎨 CUSTOM CSS SECTION
# ==============================================================================
custom_css = """
<style>
    .stApp { background-color: #0A1931; }
    header[data-testid="stHeader"] { background-color: transparent !important; }
    html, body, p, h1, h2, h3, h4, h5, h6, label, span { color: #FFFFFF !important; }
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
        background-color: #4A90E2 !important; border: 1px solid #FFFFFF !important; border-radius: 6px;
    }
    input { color: #FFFFFF !important; }
    div[data-testid="stButton"] button {
        background-color: #4A90E2 !important; color: #FFFFFF !important; 
        border: 2px solid #FFFFFF !important; font-weight: bold !important; border-radius: 8px;
    }
    div[data-testid="stButton"] button:hover {
        background-color: #2C3E50 !important; border: 2px solid #4A90E2 !important;
    }
    div[data-testid="stExpander"] * { color: #000000 !important; }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# ==============================================================================
# 🩺 LOAD MODEL & EXPLAINER
# ==============================================================================
@st.cache_resource
def load_model_and_explainer():
    model = joblib.load('best_lgbm_model.pkl')
    explainer = shap.TreeExplainer(model)
    return model, explainer

model, explainer = load_model_and_explainer()

# ==============================================================================
# 🩺 NAVIGATION STRUCTURE (TABS)
# ==============================================================================
st.title("🩺 Hypertension Prediction & Interpretation Website (XAI)")

tab1, tab2 = st.tabs(["🔍 New Patient Prediction", "🔒 Examination History (Protected Database)"])

# ------------------------------------------------------------------------------
# TAB 1: NEW PATIENT PREDICTION FORM
# ------------------------------------------------------------------------------
with tab1:
    st.write("Enter patient identity and 12 medical data points to view risk prediction and Explainable AI (SHAP) analysis.")
    
    nama_pasien = st.text_input("👤 Full Name", placeholder="Example: John Doe", key="nama_pasien")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Demographics & Lifestyle")
        usia = st.number_input("Age", min_value=1, max_value=120, value=45, key="usia")
        gender = st.selectbox("Gender (0=Female, 1=Male)", options=[0, 1], key="gender")
        status_perokok = st.selectbox("Smoker Status (0=Non-smoker, 1=Smoker)", options=[0, 1], key="status_perokok")
        rokok_per_hari = st.number_input("Cigarettes Per Day", min_value=0, max_value=100, value=0, key="rokok_per_hari")

    with col2:
        st.subheader("Physical Examination")
        systolic_bp = st.number_input("Systolic BP", min_value=80, max_value=250, value=120, key="systolic_bp")
        diastolic_bp = st.number_input("Diastolic BP", min_value=50, max_value=150, value=80, key="diastolic_bp")
        bmi = st.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=50.0, value=25.0, key="bmi")
        detak_jantung = st.number_input("Heart Rate (BPM)", min_value=40, max_value=200, value=75, key="detak_jantung")

    with col3:
        st.subheader("Medical History & Lab")
        kolesterol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200, key="kolesterol")
        glukosa = st.number_input("Glucose", min_value=50, max_value=400, value=90, key="glukosa")
        bp_meds = st.selectbox("Blood Pressure Medication (BPMeds) (0=No, 1=Yes)", options=[0, 1], key="bp_meds")
        diabetes = st.selectbox("Diabetes History (0=No, 1=Yes)", options=[0, 1], key="diabetes")

    st.markdown("---")

    if st.button("🔍 Predict & SHAP Analysis", use_container_width=True):
        nama_simpan = nama_pasien.strip() if nama_pasien.strip() != "" else "Anonymous Patient"

        input_data = pd.DataFrame({
            'Gender': [gender], 'Usia': [usia], 'Status Perokok': [status_perokok],
            'Rokok Per Hari': [rokok_per_hari], 'BPMeds': [bp_meds], 'Diabetes': [diabetes],
            'Kolesterol': [kolesterol], 'Systolic BP': [systolic_bp], 'Diastolic BP': [diastolic_bp],
            'BMI': [bmi], 'Detak Jantung': [detak_jantung], 'glukosa': [glukosa]
        })

        try:
            prediksi = model.predict(input_data)
            probabilitas = model.predict_proba(input_data)[0][1] * 100
            status_hasil = "AT RISK" if prediksi[0] == 1 else "NO RISK"

            simpan_riwayat(nama_simpan, input_data, status_hasil, probabilitas)
            st.toast(f"✅ Data for '{nama_simpan}' successfully saved to the database!", icon="🎉")

            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                st.subheader("📊 1. Classification Results")
                if prediksi[0] == 1:
                    st.error(f"⚠️ **PATIENT AT RISK OF HYPERTENSION**")
                    st.write(f"Patient Name: **{nama_simpan}**")
                    st.write(f"Model Confidence Level: **{probabilitas:.2f}%**")
                    st.write("According to the entered data, the model classifies this patient into the high-risk group.")
                else:
                    st.success(f"✅ **PATIENT NOT AT RISK OF HYPERTENSION**")
                    st.write(f"Patient Name: **{nama_simpan}**")
                    st.write(f"Model Confidence Level: **{probabilitas:.2f}%**")
                    st.write("According to the entered data, the patient's risk is classified as low/safe.")

            shap_values = explainer(input_data)
            feature_names = input_data.columns
            shap_contributions = shap_values[0].values
            
            df_shap = pd.DataFrame({
                'Feature': feature_names, 'SHAP Value': shap_contributions, 'Original Value': input_data.iloc[0].values
            })
            df_shap['Abs_SHAP'] = df_shap['SHAP Value'].abs()
            top_factors = df_shap.sort_values(by='Abs_SHAP', ascending=False).head(3)

            with res_col2:
                st.subheader("💡 2. Decision Analysis (XAI)")
                st.write("According to the **Shapley Additive Explanations (SHAP)** values, here are the 3 most dominant factors:")
                for index, row in top_factors.iterrows():
                    dampak = "🔴 **Increases** risk." if row['SHAP Value'] > 0 else "🟢 **Decreases** risk."
                    st.write(f"- **{row['Feature']}** (Value: {row['Original Value']}): {dampak}")

            # ========================================================================
            # LAYPERSON EXPLANATION FOR WATERFALL PLOT
            # ========================================================================
            st.markdown("---")
            st.subheader("📈 3. SHAP Visualization (Waterfall Plot) & Medical Explanation")
            
            faktor_naik = df_shap[df_shap['SHAP Value'] > 0].sort_values(by='SHAP Value', ascending=False)
            faktor_turun = df_shap[df_shap['SHAP Value'] < 0].sort_values(by='SHAP Value', ascending=True)

            if prediksi[0] == 1: 
                narasi = f"**According to the analysis of your body feature interactions (graph below), the system concludes you are AT RISK OF HYPERTENSION.**\n\n"
                if not faktor_naik.empty:
                    top_naik = faktor_naik.iloc[0]
                    narasi += f"🔴 **Main Trigger Factor:** Your **{top_naik['Feature']}** is at **{top_naik['Original Value']}**. This condition most strongly pulls your health score towards high risk. "
                    if len(faktor_naik) > 1:
                        top_naik2 = faktor_naik.iloc[1]
                        narasi += f"Additionally, your **{top_naik2['Feature']}** ({top_naik2['Original Value']}) also worsens the condition. "
                if not faktor_turun.empty:
                    top_turun = faktor_turun.iloc[0]
                    narasi += f"\n\n🟢 **The Good Side:** Even though your **{top_turun['Feature']}** is actually quite good (at {top_turun['Original Value']}), unfortunately, the main trigger factors above are much more dominant, so you are still advised to consult a doctor immediately."
                
                st.error(narasi)

            else:
                narasi = f"**According to the analysis of your body feature interactions (graph below), the system concludes you are SAFE (NOT AT RISK).**\n\n"
                if not faktor_turun.empty:
                    top_turun = faktor_turun.iloc[0]
                    narasi += f"🟢 **Main Protective Factor:** Your condition is well maintained mainly because your **{top_turun['Feature']}** is controlled at **{top_turun['Original Value']}**. This greatly helps pull your health score far from the danger zone. "
                    if len(faktor_turun) > 1:
                        top_turun2 = faktor_turun.iloc[1]
                        narasi += f"Your **{top_turun2['Feature']}** factor ({top_turun2['Original Value']}) also plays an important role in keeping you healthy. "
                if not faktor_naik.empty:
                    top_naik = faktor_naik.iloc[0]
                    narasi += f"\n\n🔴 **Warning Note:** You still need to be careful because your **{top_naik['Feature']}** is at {top_naik['Original Value']} which tries to trigger risk, but overall your other body conditions still manage to neutralize that danger."
                
                st.success(narasi)

            fig, ax = plt.subplots(figsize=(8, 4))
            shap.plots.waterfall(shap_values[0], show=False) 
            st.pyplot(fig)
            plt.clf() 

        except Exception as e:
            st.error(f"A technical error occurred. Error detail: {e}")

# ------------------------------------------------------------------------------
# TAB 2: EXAMINATION HISTORY WITH LOGIN SYSTEM
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("🔒 Restricted Access: Medical History Database")
    
    if not st.session_state['auth_status']:
        st.warning("⚠️ This page contains confidential patient medical records. Please enter the authorization password to access the database.")
        
        col_pass1, col_pass2 = st.columns([1, 2])
        with col_pass1:
            password_input = st.text_input("Enter Admin Password", type="password", key="pass_input")
            
            if st.button("🔓 Open Database", use_container_width=True):
                if password_input == "adminmedis123":
                    st.session_state['auth_status'] = True
                    st.success("Access granted! Forwarding to database...")
                    st.rerun()
                else:
                    st.error("❌ Incorrect password! You do not have access permission.")
                    
    else:
        col_info, col_logout = st.columns([4, 1])
        with col_info:
            st.success("🟢 Status: Logged in as **Authorized Medical Admin**.")
        with col_logout:
            if st.button("🔒 Close Access (Logout)", use_container_width=True):
                st.session_state['auth_status'] = False
                st.rerun()
                
        st.markdown("---")
        st.write("Below is the prediction history of all patients saved in the SQLite system:")
        
        df_riwayat = load_riwayat()
        
        if not df_riwayat.empty:
            st.dataframe(df_riwayat, use_container_width=True)
            
            csv = df_riwayat.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download All Data as CSV",
                data=csv,
                file_name="hypertension_history_database.csv",
                mime="text/csv",
            )
        else:
            st.info("No examination history data saved in the database yet.")