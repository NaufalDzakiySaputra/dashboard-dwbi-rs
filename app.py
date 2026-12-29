"""Dashboard BI Rumah Sakit - Tugas Besar DWBI (studi kasus Kesehatan).

Sumber data (hasil ekspor Data Warehouse MySQL), dibaca dari folder DWBI di Google Drive:
  - kpi_kunjungan.csv  : 1 baris per janji temu (200 baris), untuk KPI OLAP (P3, P4, C1, C4)
  - fitur_no_show.csv  : fitur pra-kunjungan, untuk model Decision Tree (KPI P1)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, plot_tree

_DRIVE = "/content/drive/MyDrive/TUBES DWBI"
# Urutan: variabel DWBI_DIR, folder Drive (Colab), lalu folder tempat app.py berada (hosting)
DATA_DIR = os.environ.get("DWBI_DIR") or (
    _DRIVE if os.path.isdir(_DRIVE) else os.path.dirname(os.path.abspath(__file__)))
KEDALAMAN_RESMI = 3          # angka resmi laporan memakai max_depth = 3
SEMUA = "Semua cabang"
NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
              "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

# Target KPI (sumber: referensi_cabang_dummy_v2.json, dinyatakan sebagai pecahan)
T_P1, T_P3, T_C1, T_C4 = 0.20, 0.70, 0.50, 0.80
TOLERANSI_P4 = 0.20          # beban kerja seimbang bila tiap cabang dalam +-20% rata-rata

st.set_page_config(page_title="Dashboard BI Rumah Sakit", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def muat_data():
    kpi = pd.read_csv(os.path.join(DATA_DIR, "kpi_kunjungan.csv"))
    fitur = pd.read_csv(os.path.join(DATA_DIR, "fitur_no_show.csv"))
    return kpi, fitur


@st.cache_data
def latih_model(kedalaman):
    """Latih Decision Tree pada seluruh data berlabel (Scheduled tidak ikut dilatih)."""
    _, df = muat_data()
    latih = df[df["status_janji"] != "Scheduled"]
    jadwal = df[df["status_janji"] == "Scheduled"].copy()
    kolom_buang = ["appointment_id", "status_janji", "flag_no_show"]
    fitur = [c for c in df.columns if c not in kolom_buang]
    x_semua = pd.get_dummies(df[fitur], dtype=int)
    x, y = x_semua.loc[latih.index], latih["flag_no_show"]
    model = DecisionTreeClassifier(max_depth=kedalaman, random_state=42).fit(x, y)
    jadwal["skor_risiko"] = model.predict_proba(x_semua.loc[jadwal.index])[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    prob = cross_val_predict(DecisionTreeClassifier(max_depth=kedalaman, random_state=42),
                             x, y, cv=cv, method="predict_proba")[:, 1]
    pred = (prob >= 0.5).astype(int)
    nol = np.zeros(len(y), dtype=int)
    evaluasi = pd.DataFrame([
        {"Model": f"Decision Tree (max_depth={kedalaman})",
         "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
         "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
         "ROC-AUC": roc_auc_score(y, prob)},
        {"Model": "Baseline (selalu tebak bukan no-show)",
         "Accuracy": accuracy_score(y, nol), "Precision": 0.0, "Recall": 0.0, "F1": 0.0,
         "ROC-AUC": 0.5},
    ]).round(3)
    return model, list(x.columns), jadwal, evaluasi, len(latih), int(y.sum())


# ------------------------------------------------------------------ KPI
def hitung_p3(d):
    selesai = (d["status_janji"] == "Completed").sum()
    penyebut = d["status_janji"].isin(["Completed", "No-show", "Cancelled"]).sum()
    return selesai / penyebut if penyebut else np.nan


def hitung_c1_c4(d):
    selesai = d[d["status_janji"] == "Completed"].groupby("patient_id").size()
    aktif = d["patient_id"].nunique()
    c1 = (selesai >= 2).sum() / len(selesai) if len(selesai) else np.nan
    c4 = len(selesai) / aktif if aktif else np.nan
    return c1, c4


def hitung_p4(d):
    """Rata-rata pasien unik per dokter untuk tiap cabang."""
    g = d.groupby("hospital_branch")
    return (g["patient_id"].nunique() / g["doctor_id"].nunique()).round(2)


def status(ok):
    return "✅ Tercapai" if ok else "❌ Belum tercapai"


def persen(x):
    return "-" if pd.isna(x) else f"{x:.1%}"


# ------------------------------------------------------------------ muat
try:
    kpi_all, fitur_all = muat_data()
except FileNotFoundError as e:
    st.error(f"File data tidak ditemukan di {DATA_DIR}. Pastikan kpi_kunjungan.csv dan "
             f"fitur_no_show.csv ada di folder itu.\n\n{e}")
    st.stop()

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Filter dan pengaturan")
daftar_cabang = sorted(kpi_all["hospital_branch"].unique())
pilih = st.sidebar.selectbox("Cabang", [SEMUA] + daftar_cabang)
kedalaman = st.sidebar.slider("Kedalaman pohon (max_depth)", 2, 5, KEDALAMAN_RESMI)
st.sidebar.caption("Slider hanya memengaruhi KPI P1 (model prediksi). KPI lain murni OLAP "
                   "dari Data Warehouse.")
st.sidebar.caption("Catatan: C1 dan C4 per cabang dihitung dari janji di cabang itu saja, jadi "
                   "bisa lebih rendah dari angka keseluruhan karena pasien bisa berobat di beberapa cabang.")
if kedalaman != KEDALAMAN_RESMI:
    st.sidebar.warning(f"Angka resmi laporan memakai kedalaman {KEDALAMAN_RESMI}. "
                       "Nilai P1 di bawah akan berbeda.")
else:
    st.sidebar.success(f"Kedalaman {KEDALAMAN_RESMI} = angka resmi laporan.")

model, nama_fitur, jadwal, evaluasi, n_latih, n_noshow = latih_model(kedalaman)

kpi = kpi_all if pilih == SEMUA else kpi_all[kpi_all["hospital_branch"] == pilih]
jad = jadwal if pilih == SEMUA else jadwal[jadwal["hospital_branch"] == pilih]

# ------------------------------------------------------------------ nilai KPI
p1 = jad["skor_risiko"].mean() if len(jad) else np.nan
p1_aktual = fitur_all["flag_no_show"].mean() if pilih == SEMUA else \
    fitur_all.loc[fitur_all["hospital_branch"] == pilih, "flag_no_show"].mean()
p3 = hitung_p3(kpi)
c1, c4 = hitung_c1_c4(kpi)
p4_semua = hitung_p4(kpi_all)                 # keseimbangan selalu dinilai antar cabang
rata_p4 = p4_semua.mean()
p4_seimbang = ((p4_semua - rata_p4).abs() / rata_p4 <= TOLERANSI_P4)
p4_nilai = p4_semua.mean() if pilih == SEMUA else p4_semua[pilih]
p4_ok = bool(p4_seimbang.all()) if pilih == SEMUA else bool(p4_seimbang[pilih])

# ------------------------------------------------------------------ header
st.title("Dashboard BI Rumah Sakit")
st.caption(f"Data Warehouse Kesehatan | periode 2023 | cakupan: {pilih} | "
           f"{len(kpi)} janji temu")

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.metric("P1 Risiko no-show", persen(p1), f"target ≤ {T_P1:.0%}", delta_color="off")
    st.write(status(p1 <= T_P1) if not pd.isna(p1) else "-")
    st.caption(f"Prediksi untuk {len(jad)} janji Scheduled. Aktual: {persen(p1_aktual)}")
with k2:
    st.metric("P3 Penyelesaian", persen(p3), f"target ≥ {T_P3:.0%}", delta_color="off")
    st.write(status(p3 >= T_P3))
    st.caption("Completed / (Completed + No-show + Cancelled)")
with k3:
    st.metric("P4 Beban dokter", f"{p4_nilai:.2f}", "pasien per dokter", delta_color="off")
    st.write(status(p4_ok))
    st.caption("Seimbang bila tiap cabang dalam ±20% rata-rata")
with k4:
    st.metric("C1 Kunjungan ulang", persen(c1), f"target ≥ {T_C1:.0%}", delta_color="off")
    st.write(status(c1 >= T_C1))
    st.caption("Pasien Completed ≥2x / pasien Completed ≥1x")
with k5:
    st.metric("C4 Pasien terlayani", persen(c4), f"target ≥ {T_C4:.0%}", delta_color="off")
    st.write(status(c4 >= T_C4))
    st.caption("Pasien Completed ≥1x / pasien aktif")

tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan per cabang", "P1: prediksi no-show",
                                  "Tren bulanan", "Rekomendasi"])

# ------------------------------------------------------------------ tab 1
with tab1:
    baris = []
    for cb in daftar_cabang:
        d = kpi_all[kpi_all["hospital_branch"] == cb]
        j = jadwal[jadwal["hospital_branch"] == cb]
        c1_cb, c4_cb = hitung_c1_c4(d)
        baris.append({"Cabang": cb, "Janji": len(d), "P1 risiko no-show": j["skor_risiko"].mean(),
                      "P3 penyelesaian": hitung_p3(d), "P4 pasien/dokter": p4_semua[cb],
                      "C1 kunjungan ulang": c1_cb, "C4 pasien terlayani": c4_cb})
    ringkas = pd.DataFrame(baris).set_index("Cabang")
    tampil = ringkas.copy()
    for kol in ["P1 risiko no-show", "P3 penyelesaian", "C1 kunjungan ulang", "C4 pasien terlayani"]:
        tampil[kol] = tampil[kol].map(persen)
    tampil["P4 pasien/dokter"] = tampil["P4 pasien/dokter"].map(lambda v: f"{v:.2f}")
    st.dataframe(tampil, width="stretch")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Status janji temu")
        st.bar_chart(pd.crosstab(kpi["hospital_branch"], kpi["status_janji"]))
    with kanan:
        st.subheader("P4: pasien per dokter")
        st.bar_chart(p4_semua)
        st.caption(f"Rata-rata antar cabang {rata_p4:.2f}. Batas seimbang: "
                   f"{rata_p4 * (1 - TOLERANSI_P4):.2f} sampai {rata_p4 * (1 + TOLERANSI_P4):.2f}.")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.write(f"Model: Decision Tree, dilatih pada **{n_latih}** janji berlabel "
             f"({n_noshow} no-show = {n_noshow / n_latih:.1%}). Janji berstatus Scheduled "
             "tidak dipakai melatih, tetapi diberi skor risiko. Hanya fitur yang diketahui "
             "sebelum kunjungan yang dipakai (tanpa biaya dan pembayaran).")
    st.subheader("Evaluasi (5-fold cross-validation)")
    st.dataframe(evaluasi.set_index("Model"), width="stretch")
    st.info("Model belum lebih baik dari baseline. Data bersifat sintetis sehingga hubungan antara "
            "fitur dan no-show lemah. Karena itu skor dipakai sebagai gambaran alur prediksi, "
            "bukan untuk menunjuk pasien tertentu.")

    kiri, kanan = st.columns([3, 2])
    with kiri:
        st.subheader("Pohon keputusan")
        fig, ax = plt.subplots(figsize=(14, 6))
        plot_tree(model, feature_names=nama_fitur, class_names=["Bukan no-show", "No-show"],
                  filled=True, rounded=True, fontsize=7, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
    with kanan:
        st.subheader("Fitur terpenting")
        penting = pd.Series(model.feature_importances_, index=nama_fitur)
        penting = penting[penting > 0].sort_values(ascending=False).head(8)
        st.bar_chart(penting)

    st.subheader("Skor risiko per cabang (janji Scheduled)")
    per_cabang = jadwal.groupby("hospital_branch")["skor_risiko"].agg(["count", "mean"])
    per_cabang.columns = ["Jumlah janji", "Rata-rata skor"]
    st.bar_chart(per_cabang["Rata-rata skor"])
    st.subheader("Janji Scheduled dengan skor tertinggi")
    top = jad.sort_values("skor_risiko", ascending=False).head(10)
    st.dataframe(top[["appointment_id", "hospital_branch", "spesialisasi", "nama_hari",
                      "skor_risiko"]].assign(skor_risiko=lambda t: t["skor_risiko"].round(3))
                 .reset_index(drop=True), width="stretch")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("Tren bulanan (OLAP: slice per bulan)")
    b = kpi.copy()
    b["bulan"] = b["bulan"].astype(int)
    bulanan = b.groupby("bulan").apply(lambda g: pd.Series({
        "Penyelesaian (P3)": hitung_p3(g),
        "No-show aktual": (g["status_janji"] == "No-show").mean()}), include_groups=False)
    bulanan.index = [NAMA_BULAN[i - 1] for i in bulanan.index]
    st.line_chart(bulanan)
    st.caption("Jumlah janji per bulan kecil (sekitar 17), sehingga grafik naik-turun. "
               "Baca sebagai pola kasar saja.")
    st.subheader("Janji per bulan")
    st.bar_chart(pd.crosstab(b["bulan"].map(lambda i: NAMA_BULAN[i - 1]), b["status_janji"])
                 .reindex(NAMA_BULAN).dropna(how="all"))

# ------------------------------------------------------------------ tab 4
with tab4:
    st.subheader(f"Rekomendasi eksekutif ({pilih})")
    rek = []
    if p1 > T_P1:
        rek.append(f"**P1 (risiko no-show {persen(p1)}, target ≤ {T_P1:.0%}):** kirim pengingat "
                   "janji ke semua pasien. Model belum cukup kuat untuk memilih pasien berisiko, "
                   "jadi pengingat umum lebih aman.")
    if p3 < T_P3:
        rek.append(f"**P3 (penyelesaian {persen(p3)}, target ≥ {T_P3:.0%}):** sebagian besar janji "
                   "berakhir No-show atau Cancelled. Terapkan konfirmasi sehari sebelum jadwal "
                   "dan slot pengganti untuk pembatalan.")
    if not p4_ok:
        rek.append("**P4 (beban dokter):** ada cabang di luar ±20% rata-rata. Atur ulang "
                   "penjadwalan atau jumlah dokter antar cabang.")
    else:
        rek.append("**P4 (beban dokter):** seimbang antar cabang. Pertahankan pola penjadwalan.")
    if c1 < T_C1:
        rek.append(f"**C1 (kunjungan ulang {persen(c1)}, target ≥ {T_C1:.0%}):** dorong kontrol "
                   "lanjutan, misalnya jadwal kontrol dibuat langsung sebelum pasien pulang.")
    if c4 < T_C4:
        rek.append(f"**C4 (pasien terlayani {persen(c4)}, target ≥ {T_C4:.0%}):** ada pasien "
                   "terdaftar yang belum pernah menyelesaikan kunjungan. Hubungi mereka.")
    if pilih == SEMUA:
        tertinggi = pd.Series({cb: (kpi_all.loc[kpi_all['hospital_branch'] == cb, 'status_janji']
                                    == 'No-show').mean() for cb in daftar_cabang}).idxmax()
        rek.append(f"**Prioritas cabang:** {tertinggi} memiliki tingkat no-show aktual tertinggi.")
    rek.append("**Kualitas data:** janji No-show dan Cancelled masih memiliki tagihan. "
               "Perbaiki pencatatan agar penagihan hanya untuk kunjungan yang selesai.")
    for r in rek:
        st.markdown(f"- {r}")
