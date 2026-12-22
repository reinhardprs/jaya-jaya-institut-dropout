import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Jaya Jaya Institut - Early Dropout Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model", "model.joblib")
META_PATH = os.path.join(APP_DIR, "model", "model_metadata.json")
DATA_PATH = os.path.join(APP_DIR, "data.csv")

COURSE_MAP = {
    33: "33 - Biofuel Production Technologies",
    171: "171 - Animation and Multimedia Design",
    8014: "8014 - Social Service (evening attendance)",
    9003: "9003 - Agronomy",
    9070: "9070 - Communication Design",
    9085: "9085 - Veterinary Nursing",
    9119: "9119 - Informatics Engineering",
    9130: "9130 - Equinculture",
    9147: "9147 - Management",
    9238: "9238 - Social Service",
    9254: "9254 - Tourism",
    9500: "9500 - Nursing",
    9556: "9556 - Oral Hygiene",
    9670: "9670 - Advertising and Marketing Management",
    9773: "9773 - Journalism and Communication",
    9853: "9853 - Basic Education",
    9991: "9991 - Management (evening attendance)",
}

MARITAL_MAP = {
    1: "1 - Single",
    2: "2 - Married",
    3: "3 - Widower",
    4: "4 - Divorced",
    5: "5 - Facto union",
    6: "6 - Legally separated",
}

APPLICATION_MODE_MAP = {
    1: "1 - 1st phase, general contingent",
    2: "2 - Ordinance No. 612/93",
    5: "5 - 1st phase, special contingent (Azores)",
    7: "7 - Holders of other higher courses",
    10: "10 - Ordinance No. 854-B/99",
    15: "15 - International student (bachelor)",
    16: "16 - 1st phase, special contingent (Madeira)",
    17: "17 - 2nd phase, general contingent",
    18: "18 - 3rd phase, general contingent",
    26: "26 - Ordinance No. 533-A/99, item b2",
    27: "27 - Ordinance No. 533-A/99, item b3",
    39: "39 - Over 23 years old",
    42: "42 - Transfer",
    43: "43 - Change of course",
    44: "44 - Technological specialization diploma",
    51: "51 - Change of institution/course",
    53: "53 - Short cycle diploma holders",
    57: "57 - Change of institution/course (International)",
}

PREVIOUS_QUAL_MAP = {
    1: "1 - Secondary education",
    2: "2 - Higher education - bachelor's",
    3: "3 - Higher education - degree",
    4: "4 - Higher education - master's",
    5: "5 - Higher education - doctorate",
    6: "6 - Frequency of higher education",
    9: "9 - 12th year (not completed)",
    10: "10 - 11th year (not completed)",
    12: "12 - Other - 11th year",
    14: "14 - 10th year",
    15: "15 - 10th year (not completed)",
    19: "19 - Basic education 3rd cycle",
    38: "38 - Basic education 2nd cycle",
    39: "39 - Technological specialization course",
    40: "40 - Higher education - degree (1st cycle)",
    42: "42 - Professional higher technical course",
    43: "43 - Higher education - master (2nd cycle)",
}

NATIONALITY_MAP = {
    1: "1 - Portuguese",
    2: "2 - German",
    6: "6 - Spanish",
    11: "11 - Italian",
    13: "13 - Dutch",
    14: "14 - English",
    17: "17 - Lithuanian",
    21: "21 - Angolan",
    22: "22 - Cape Verdean",
    24: "24 - Guinean",
    25: "25 - Mozambican",
    26: "26 - Santomean",
    32: "32 - Turkish",
    41: "41 - Brazilian",
    62: "62 - Romanian",
    100: "100 - Moldova",
    101: "101 - Mexican",
    103: "103 - Ukrainian",
    105: "105 - Russian",
    108: "108 - Cuban",
    109: "109 - Colombian",
}

YES_NO = {0: "Tidak", 1: "Ya"}
GENDER_MAP = {0: "Perempuan", 1: "Laki-laki"}
ATTENDANCE_MAP = {0: "Malam (evening)", 1: "Siang (daytime)"}

DEFAULT_PROFILE = {
    "Marital_status": 1,
    "Application_mode": 17,
    "Application_order": 1,
    "Course": 9254,
    "Daytime_evening_attendance": 1,
    "Previous_qualification": 1,
    "Previous_qualification_grade": 133.0,
    "Nacionality": 1,
    "Mothers_qualification": 1,
    "Fathers_qualification": 1,
    "Mothers_occupation": 9,
    "Fathers_occupation": 9,
    "Admission_grade": 126.0,
    "Displaced": 0,
    "Educational_special_needs": 0,
    "Debtor": 0,
    "Tuition_fees_up_to_date": 1,
    "Gender": 1,
    "Scholarship_holder": 0,
    "Age_at_enrollment": 19,
    "International": 0,
    "Curricular_units_1st_sem_credited": 0,
    "Curricular_units_1st_sem_enrolled": 6,
    "Curricular_units_1st_sem_evaluations": 6,
    "Curricular_units_1st_sem_approved": 5,
    "Curricular_units_1st_sem_grade": 12.0,
    "Curricular_units_1st_sem_without_evaluations": 0,
    "Curricular_units_2nd_sem_credited": 0,
    "Curricular_units_2nd_sem_enrolled": 6,
    "Curricular_units_2nd_sem_evaluations": 6,
    "Curricular_units_2nd_sem_approved": 5,
    "Curricular_units_2nd_sem_grade": 12.0,
    "Curricular_units_2nd_sem_without_evaluations": 0,
    "Unemployment_rate": 10.8,
    "Inflation_rate": 1.4,
    "GDP": 1.74,
}

HIGH_RISK_PROFILE = {
    **DEFAULT_PROFILE,
    "Marital_status": 1,
    "Application_mode": 39,
    "Application_order": 5,
    "Course": 9119,
    "Daytime_evening_attendance": 0,
    "Previous_qualification": 19,
    "Previous_qualification_grade": 105.0,
    "Nacionality": 1,
    "Mothers_qualification": 19,
    "Fathers_qualification": 19,
    "Mothers_occupation": 5,
    "Fathers_occupation": 5,
    "Admission_grade": 100.0,
    "Displaced": 1,
    "Debtor": 1,
    "Tuition_fees_up_to_date": 0,
    "Gender": 1,
    "Scholarship_holder": 0,
    "Age_at_enrollment": 30,
    "Curricular_units_1st_sem_credited": 0,
    "Curricular_units_1st_sem_enrolled": 7,
    "Curricular_units_1st_sem_evaluations": 2,
    "Curricular_units_1st_sem_approved": 0,
    "Curricular_units_1st_sem_grade": 0.0,
    "Curricular_units_1st_sem_without_evaluations": 4,
    "Curricular_units_2nd_sem_credited": 0,
    "Curricular_units_2nd_sem_enrolled": 7,
    "Curricular_units_2nd_sem_evaluations": 1,
    "Curricular_units_2nd_sem_approved": 0,
    "Curricular_units_2nd_sem_grade": 0.0,
    "Curricular_units_2nd_sem_without_evaluations": 5,
}

LOW_RISK_PROFILE = {
    **DEFAULT_PROFILE,
    "Application_mode": 1,
    "Application_order": 1,
    "Course": 9500,
    "Daytime_evening_attendance": 1,
    "Previous_qualification": 1,
    "Previous_qualification_grade": 165.0,
    "Mothers_qualification": 40,
    "Fathers_qualification": 40,
    "Admission_grade": 165.0,
    "Debtor": 0,
    "Tuition_fees_up_to_date": 1,
    "Gender": 0,
    "Scholarship_holder": 1,
    "Age_at_enrollment": 18,
    "Curricular_units_1st_sem_enrolled": 6,
    "Curricular_units_1st_sem_evaluations": 6,
    "Curricular_units_1st_sem_approved": 6,
    "Curricular_units_1st_sem_grade": 15.0,
    "Curricular_units_2nd_sem_enrolled": 6,
    "Curricular_units_2nd_sem_evaluations": 6,
    "Curricular_units_2nd_sem_approved": 6,
    "Curricular_units_2nd_sem_grade": 15.0,
}


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH, sep=";")
    return None


def fmt(mapping):
    return lambda v: mapping.get(v, f"Kode {v}")


def apply_preset(profile):
    for key, value in profile.items():
        st.session_state[key] = value


def init_state(meta):
    dataset = load_dataset()
    if "initialized" in st.session_state:
        return
    for col in meta["feature_columns"]:
        if col in DEFAULT_PROFILE:
            st.session_state[col] = DEFAULT_PROFILE[col]
        elif dataset is not None and col in dataset.columns:
            if pd.api.types.is_numeric_dtype(dataset[col]):
                series = dataset[col].dropna()
                st.session_state[col] = int(series.median()) if col in meta["categorical_columns"] else float(series.median())
            else:
                st.session_state[col] = dataset[col].mode().iloc[0]
        else:
            st.session_state[col] = 0
    st.session_state["initialized"] = True


def select_categorical(col, label, options, mapping=None, help_text=None):
    values = list(options)
    if st.session_state.get(col) not in values and len(values) > 0:
        st.session_state[col] = values[0]
    return st.selectbox(
        label,
        options=values,
        key=col,
        format_func=fmt(mapping) if mapping else (lambda v: f"Kode {v}"),
        help=help_text,
    )


def num_input(col, label, min_value, max_value, step=1, help_text=None, fmt_str=None):
    is_float = isinstance(st.session_state.get(col, 0), float) or step < 1
    if is_float:
        return st.number_input(label, min_value=float(min_value), max_value=float(max_value),
                               step=float(step), key=col, help=help_text, format=fmt_str or "%.2f")
    return st.number_input(label, min_value=int(min_value), max_value=int(max_value),
                           step=int(step), key=col, help=help_text)


def render_prediction():
    model, meta = load_model()
    dataset = load_dataset()
    init_state(meta)

    unique_values = {}
    for col in meta["feature_columns"]:
        if dataset is not None and col in dataset.columns:
            unique_values[col] = sorted(dataset[col].dropna().unique().tolist())
        else:
            unique_values[col] = [DEFAULT_PROFILE.get(col, 0)]

    with st.sidebar:
        st.markdown("### Jaya Jaya Institut")
        st.caption("Early Dropout Detection System")
        st.divider()
        st.markdown("**Profil Cepat**")
        st.button("Muat Profil Risiko Tinggi", use_container_width=True,
                  on_click=apply_preset, args=(HIGH_RISK_PROFILE,))
        st.button("Muat Profil Risiko Rendah", use_container_width=True,
                  on_click=apply_preset, args=(LOW_RISK_PROFILE,))
        st.button("Muat Profil Default", use_container_width=True,
                  on_click=apply_preset, args=(DEFAULT_PROFILE,))
        st.divider()
        st.markdown("**Model Terpilih**")
        st.write(meta["model_name"])
        st.caption(f"Threshold: {meta['threshold']:.3f}")
        st.caption(f"ROC-AUC test: {meta['test_metrics']['ROC-AUC']:.4f}")
        st.caption(f"F1-Score test: {meta['test_metrics']['F1-Score']:.4f}")

    st.markdown(
        """
        <style>
        .main-title {font-size: 2.1rem; font-weight: 700; color: #1F3B57; margin-bottom: 0.2rem;}
        .subtitle {font-size: 1rem; color: #5A6B7B; margin-bottom: 1.2rem;}
        .result-card {padding: 1.2rem 1.4rem; border-radius: 12px; background: #F7F9FC; border: 1px solid #DCE4EC;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="main-title">Sistem Deteksi Dini Mahasiswa Berpotensi Dropout</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Jaya Jaya Institut — masukkan data mahasiswa untuk memperoleh estimasi probabilitas dropout dan rekomendasi tindak lanjut.</div>', unsafe_allow_html=True)

    tab_single, tab_batch, tab_insight = st.tabs(["Prediksi Individu", "Prediksi Massal (CSV)", "Insight & Performa Model"])

    with tab_single:
        with st.form("single_prediction_form"):
            st.markdown("#### A. Informasi Pendaftaran & Akademik")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                select_categorical("Course", "Program Studi", unique_values["Course"], COURSE_MAP)
                select_categorical("Application_mode", "Jalur Pendaftaran", unique_values["Application_mode"], APPLICATION_MODE_MAP)
                num_input("Application_order", "Urutan Pilihan (0-9)", 0, 9, 1)
            with c2:
                select_categorical("Daytime_evening_attendance", "Waktu Kuliah", [0, 1], ATTENDANCE_MAP)
                select_categorical("Previous_qualification", "Pendidikan Sebelumnya", unique_values["Previous_qualification"], PREVIOUS_QUAL_MAP)
                num_input("Age_at_enrollment", "Usia saat Mendaftar", 17, 70, 1)
            with c3:
                num_input("Previous_qualification_grade", "Nilai Pendidikan Sebelumnya", 0.0, 200.0, 0.1)
                num_input("Admission_grade", "Nilai Masuk (Admission Grade)", 0.0, 200.0, 0.1)
                select_categorical("Gender", "Jenis Kelamin", [0, 1], GENDER_MAP)
            with c4:
                select_categorical("Marital_status", "Status Pernikahan", unique_values["Marital_status"], MARITAL_MAP)
                select_categorical("Nacionality", "Kewarganegaraan", unique_values["Nacionality"], NATIONALITY_MAP)
                select_categorical("Displaced", "Mahasiswa Rantau (Displaced)", [0, 1], YES_NO)

            c5, c6 = st.columns(2)
            with c5:
                select_categorical("Educational_special_needs", "Kebutuhan Khusus", [0, 1], YES_NO)
            with c6:
                select_categorical("International", "Mahasiswa Internasional", [0, 1], YES_NO)

            st.divider()
            st.markdown("#### B. Kondisi Finansial & Latar Belakang Keluarga")
            f1, f2, f3 = st.columns(3)
            with f1:
                select_categorical("Tuition_fees_up_to_date", "UKT Lunas", [0, 1], YES_NO,
                                   "1 = pembayaran UKT lancar, 0 = belum lunas")
                select_categorical("Debtor", "Memiliki Tunggakan", [0, 1], YES_NO)
                select_categorical("Scholarship_holder", "Penerima Beasiswa", [0, 1], YES_NO)
            with f2:
                select_categorical("Mothers_qualification", "Pendidikan Ibu", unique_values["Mothers_qualification"], PREVIOUS_QUAL_MAP)
                select_categorical("Fathers_qualification", "Pendidikan Ayah", unique_values["Fathers_qualification"], PREVIOUS_QUAL_MAP)
            with f3:
                select_categorical("Mothers_occupation", "Pekerjaan Ibu (kode)", unique_values["Mothers_occupation"])
                select_categorical("Fathers_occupation", "Pekerjaan Ayah (kode)", unique_values["Fathers_occupation"])

            st.divider()
            st.markdown("#### C. Performa Semester 1")
            s1 = st.columns(6)
            with s1[0]:
                num_input("Curricular_units_1st_sem_credited", "SKS Diakui", 0, 30, 1)
            with s1[1]:
                num_input("Curricular_units_1st_sem_enrolled", "Mata Kuliah Diambil", 0, 30, 1)
            with s1[2]:
                num_input("Curricular_units_1st_sem_evaluations", "Jumlah Evaluasi", 0, 60, 1)
            with s1[3]:
                num_input("Curricular_units_1st_sem_approved", "Lulus", 0, 30, 1)
            with s1[4]:
                num_input("Curricular_units_1st_sem_grade", "Rata-rata Nilai", 0.0, 20.0, 0.1)
            with s1[5]:
                num_input("Curricular_units_1st_sem_without_evaluations", "Tanpa Evaluasi", 0, 30, 1)

            st.markdown("#### D. Performa Semester 2")
            s2 = st.columns(6)
            with s2[0]:
                num_input("Curricular_units_2nd_sem_credited", "SKS Diakui", 0, 30, 1)
            with s2[1]:
                num_input("Curricular_units_2nd_sem_enrolled", "Mata Kuliah Diambil", 0, 30, 1)
            with s2[2]:
                num_input("Curricular_units_2nd_sem_evaluations", "Jumlah Evaluasi", 0, 60, 1)
            with s2[3]:
                num_input("Curricular_units_2nd_sem_approved", "Lulus", 0, 30, 1)
            with s2[4]:
                num_input("Curricular_units_2nd_sem_grade", "Rata-rata Nilai", 0.0, 20.0, 0.1)
            with s2[5]:
                num_input("Curricular_units_2nd_sem_without_evaluations", "Tanpa Evaluasi", 0, 30, 1)

            st.divider()
            st.markdown("#### E. Indikator Ekonomi Makro")
            e1, e2, e3 = st.columns(3)
            with e1:
                num_input("Unemployment_rate", "Tingkat Pengangguran (%)", 0.0, 30.0, 0.1)
            with e2:
                num_input("Inflation_rate", "Inflasi (%)", -5.0, 20.0, 0.1)
            with e3:
                num_input("GDP", "GDP", -10.0, 10.0, 0.01, fmt_str="%.2f")

            submitted = st.form_submit_button("Prediksi Risiko Dropout", type="primary", use_container_width=True)

        if submitted:
            row = pd.DataFrame([{col: st.session_state.get(col, DEFAULT_PROFILE.get(col, 0)) for col in meta["feature_columns"]}])
            proba = float(model.predict_proba(row)[0, 1])
            pred = int(proba >= meta["threshold"])
            st.session_state["last_prediction"] = {"proba": proba, "pred": pred, "row": row.iloc[0].to_dict()}

        result = st.session_state.get("last_prediction")
        if result:
            proba = result["proba"]
            pred = result["pred"]
            row = result["row"]
            threshold = meta["threshold"]
            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Probabilitas Dropout", f"{proba * 100:.1f}%")
            r2.metric("Status Prediksi", "Berpotensi Dropout" if pred == 1 else "Tidak Berpotensi Dropout")
            r3.metric("Threshold Keputusan", f"{threshold * 100:.1f}%")
            if pred == 1:
                st.error(f"Mahasiswa ini diprediksi **berpotensi Dropout** dengan probabilitas {proba * 100:.1f}%. Disarankan masuk prioritas bimbingan khusus.")
            else:
                st.success(f"Mahasiswa ini diprediksi **tidak berpotensi Dropout** dengan probabilitas dropout {proba * 100:.1f}%. Tetap lakukan monitoring berkala.")

            st.progress(min(max(proba, 0.0), 1.0))
            st.markdown("#### Faktor Risiko yang Terdeteksi dari Input")
            factors = []
            if int(row.get("Tuition_fees_up_to_date", 1)) == 0:
                factors.append("UKT belum lunas — risiko dropout sangat tinggi (86,6% pada data historis).")
            if int(row.get("Debtor", 0)) == 1:
                factors.append("Memiliki tunggakan pembayaran.")
            if int(row.get("Scholarship_holder", 0)) == 0:
                factors.append("Tidak menerima beasiswa.")
            if int(row.get("Curricular_units_2nd_sem_approved", 0)) <= 2:
                factors.append(f"Jumlah mata kuliah lulus semester 2 rendah ({int(row.get('Curricular_units_2nd_sem_approved', 0))}).")
            if int(row.get("Curricular_units_1st_sem_approved", 0)) <= 2:
                factors.append(f"Jumlah mata kuliah lulus semester 1 rendah ({int(row.get('Curricular_units_1st_sem_approved', 0))}).")
            if float(row.get("Curricular_units_2nd_sem_grade", 0)) < 10:
                factors.append(f"Rata-rata nilai semester 2 rendah ({float(row.get('Curricular_units_2nd_sem_grade', 0)):.1f}).")
            if int(row.get("Age_at_enrollment", 18)) >= 25:
                factors.append(f"Usia saat mendaftar lebih dewasa ({int(row.get('Age_at_enrollment', 0))} tahun).")
            if factors:
                for item in factors:
                    st.write(f"- {item}")
            else:
                st.write("- Tidak ada faktor risiko utama yang menonjol dari input. Pertahankan performa akademik dan status pembayaran.")

            if pred == 1:
                st.info("Rekomendasi: jadwalkan pertemuan dengan academic advisor, tawarkan skema pembayaran/cicilan UKT atau bantuan beasiswa, dan susun rencana perbaikan akademik pada semester berikutnya.")

    with tab_batch:
        st.markdown("#### Prediksi Massal")
        st.write("Unggah file CSV dengan kolom yang sama seperti dataset (tanpa kolom `Status`). Pemisah `;` atau `,` didukung.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            try:
                raw = uploaded.getvalue().decode("utf-8", errors="ignore")
                sep = ";" if raw.splitlines()[0].count(";") > raw.splitlines()[0].count(",") else ","
                batch_df = pd.read_csv(uploaded, sep=sep)
                missing = [c for c in meta["feature_columns"] if c not in batch_df.columns]
                if missing:
                    st.error(f"Kolom berikut tidak ditemukan: {', '.join(missing)}")
                else:
                    X_batch = batch_df[meta["feature_columns"]].copy()
                    probs = model.predict_proba(X_batch)[:, 1]
                    out = batch_df.copy()
                    out["Probabilitas_Dropout"] = np.round(probs, 4)
                    out["Prediksi"] = np.where(probs >= meta["threshold"], "Dropout", "Not Dropout")
                    st.success(f"Berhasil memprediksi {len(out)} baris.")
                    m1, m2 = st.columns(2)
                    m1.metric("Jumlah Diprediksi Dropout", int((probs >= meta["threshold"]).sum()))
                    m2.metric("Rata-rata Probabilitas", f"{probs.mean() * 100:.1f}%")
                    show_cols = [c for c in ["Probabilitas_Dropout", "Prediksi"] if c in out.columns]
                    st.dataframe(out[show_cols + meta["feature_columns"]].head(50), use_container_width=True)
                    st.download_button(
                        "Unduh Hasil Prediksi (CSV)",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_dropout.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            except Exception as exc:
                st.error(f"Gagal memproses file: {exc}")

    with tab_insight:
        st.markdown("#### Ringkasan Performa Model")
        m = meta["test_metrics"]
        mc = st.columns(5)
        mc[0].metric("Accuracy", f"{m['Accuracy']:.2%}")
        mc[1].metric("Precision", f"{m['Precision']:.2%}")
        mc[2].metric("Recall", f"{m['Recall']:.2%}")
        mc[3].metric("F1-Score", f"{m['F1-Score']:.2%}")
        mc[4].metric("ROC-AUC", f"{m['ROC-AUC']:.2%}")
        st.caption(f"Model: {meta['model_name']} | Threshold optimal: {meta['threshold']:.3f} | Target: {meta['target']}")

        dataset = load_dataset()
        if dataset is not None and "Status" in dataset.columns:
            st.divider()
            st.markdown("#### Pola Data Historis")
            col_a, col_b = st.columns(2)
            with col_a:
                fig, ax = plt.subplots(figsize=(6, 4))
                order = ["Dropout", "Enrolled", "Graduate"]
                sns.countplot(data=dataset, x="Status", order=order, hue="Status", ax=ax,
                              palette={"Dropout": "#E45756", "Enrolled": "#F2CF5B", "Graduate": "#54A24B"},
                              legend=False)
                ax.set_title("Distribusi Status Mahasiswa")
                ax.set_xlabel("Status")
                ax.set_ylabel("Jumlah")
                st.pyplot(fig)
                plt.close(fig)
            with col_b:
                fig, ax = plt.subplots(figsize=(6, 4))
                rates = dataset.groupby("Tuition_fees_up_to_date")["Status"].apply(lambda s: (s == "Dropout").mean() * 100)
                ax.bar(["Belum Lunas", "Lunas"], [rates.get(0, 0), rates.get(1, 0)], color=["#E45756", "#54A24B"])
                ax.set_title("Tingkat Dropout vs Status UKT")
                ax.set_ylabel("Tingkat Dropout (%)")
                ax.set_ylim(0, 100)
                for i, v in enumerate([rates.get(0, 0), rates.get(1, 0)]):
                    ax.text(i, v + 1, f"{v:.1f}%", ha="center")
                st.pyplot(fig)
                plt.close(fig)

            st.markdown("#### Temuan Utama")
            st.write("- Mahasiswa dengan UKT belum lunas memiliki tingkat dropout 86,6% dibanding 24,7% yang lunas.")
            st.write("- Mahasiswa dengan tunggakan memiliki tingkat dropout 62,0% dibanding 28,3% tanpa tunggakan.")
            st.write("- Penerima beasiswa memiliki tingkat dropout 12,2% dibanding 38,7% non-penerima.")
            st.write("- Jumlah mata kuliah lulus dan nilai rata-rata semester 1-2 merupakan prediktor terkuat penurunan risiko dropout.")


if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
    st.error("Model tidak ditemukan. Jalankan notebook.ipynb terlebih dahulu untuk menghasilkan model/model.joblib dan model/model_metadata.json.")
else:
    render_prediction()
