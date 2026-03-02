import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Tes Lengkap", layout="wide")
st.title("📊 Dashboard Analisis Hasil Tes 50 Siswa - 20 Soal")
st.markdown("Analisis Butir Soal dan Kemampuan Siswa (Classical Test Theory)")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("data_simulasi_50_siswa_20_soal.xlsx")
data = df.apply(pd.to_numeric, errors="coerce")

# Pastikan nama soal jelas
data.columns = [f"Soal {i+1}" for i in range(data.shape[1])]

df["Total_Skor"] = data.sum(axis=1)

st.divider()

# ==========================================================
# 1️⃣ DISTRIBUSI JAWABAN BENAR PER SOAL
# ==========================================================
st.header("1️⃣ Distribusi Jawaban Benar per Soal")

st.subheader("Tabel Respons Siswa")
st.dataframe(data)

jumlah_benar = data.sum()

st.subheader("Grafik Jumlah Jawaban Benar")

fig1, ax1 = plt.subplots(figsize=(14,5))
bars1 = ax1.bar(range(len(jumlah_benar)), jumlah_benar.values)

ax1.set_title("Jumlah Siswa Menjawab Benar per Soal")
ax1.set_xlabel("Nomor Soal")
ax1.set_ylabel("Jumlah Benar")
ax1.set_xticks(range(len(jumlah_benar)))
ax1.set_xticklabels(jumlah_benar.index, rotation=45)

for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, height + 0.5,
             f"{int(height)}", ha='center', fontsize=8)

ax1.grid(axis='y', alpha=0.3)
st.pyplot(fig1)

st.divider()

# ==========================================================
# 2️⃣ STATISTIK SKOR TOTAL
# ==========================================================
st.header("2️⃣ Statistik Skor Total")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rata-rata", f"{df['Total_Skor'].mean():.2f}")
col2.metric("Standar Deviasi", f"{df['Total_Skor'].std():.2f}")
col3.metric("Skor Maksimum", int(df['Total_Skor'].max()))
col4.metric("Skor Minimum", int(df['Total_Skor'].min()))

fig2, ax2 = plt.subplots(figsize=(8,5))
ax2.hist(df["Total_Skor"], bins=10, edgecolor="black")
ax2.set_title("Distribusi Skor Total")
ax2.set_xlabel("Total Skor")
ax2.set_ylabel("Frekuensi")
ax2.grid(alpha=0.3)
st.pyplot(fig2)

st.divider()

# ==========================================================
# 3️⃣ DAYA PEMBEDA
# ==========================================================
st.header("3️⃣ Analisis Daya Pembeda (Metode 27%)")

sorted_df = df.sort_values("Total_Skor", ascending=False)
n = int(0.27 * len(df))

upper = sorted_df.head(n)
lower = sorted_df.tail(n)

D = upper.iloc[:, :20].mean() - lower.iloc[:, :20].mean()
D.index = data.columns

st.subheader("Tabel Daya Pembeda")
st.dataframe(pd.DataFrame({
    "Soal": D.index,
    "Daya Pembeda (D)": D.values
}))

st.subheader("Grafik Daya Pembeda")

fig3, ax3 = plt.subplots(figsize=(14,5))
bars3 = ax3.bar(range(len(D)), D.values)

ax3.set_title("Indeks Daya Pembeda Tiap Soal")
ax3.set_xlabel("Nomor Soal")
ax3.set_ylabel("Daya Pembeda (D)")
ax3.set_xticks(range(len(D)))
ax3.set_xticklabels(D.index, rotation=45)

ax3.axhline(0.30, linestyle="--")
ax3.axhline(0.20, linestyle="--")

for bar in bars3:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, height + 0.02,
             f"{height:.2f}", ha='center', fontsize=8)

ax3.grid(axis='y', alpha=0.3)
st.pyplot(fig3)

st.divider()

# ==========================================================
# 4️⃣ RELIABILITAS KR-20
# ==========================================================
st.header("4️⃣ Reliabilitas Tes (KR-20)")

k = data.shape[1]
var_total = df["Total_Skor"].var()
p = data.mean()
q = 1 - p

kr20 = (k / (k - 1)) * (1 - (np.sum(p*q) / var_total))

st.metric("Koefisien KR-20", f"{kr20:.3f}")

st.divider()

# ==========================================================
# 5️⃣ KORELASI ANTAR SOAL
# ==========================================================
st.header("5️⃣ Korelasi Antar Soal")

corr = data.corr()
st.dataframe(corr)

fig5, ax5 = plt.subplots(figsize=(8,7))
im = ax5.imshow(corr, vmin=-1, vmax=1)
plt.colorbar(im)

ax5.set_xticks(range(len(corr.columns)))
ax5.set_yticks(range(len(corr.columns)))
ax5.set_xticklabels(corr.columns, rotation=90)
ax5.set_yticklabels(corr.columns)
ax5.set_title("Heatmap Korelasi Pearson")

st.pyplot(fig5)

st.divider()

# ==========================================================
# 6️⃣ SEGMENTASI SISWA
# ==========================================================
st.header("6️⃣ Segmentasi Kemampuan Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(X_scaled)

df["Cluster"] = cluster
cluster_mean = df.groupby("Cluster")["Total_Skor"].mean().sort_values(ascending=False)

st.subheader("Rata-rata Skor per Cluster")
st.dataframe(cluster_mean)

fig6, ax6 = plt.subplots(figsize=(6,4))
bars6 = ax6.bar(range(len(cluster_mean)), cluster_mean.values)

ax6.set_title("Rata-rata Skor per Cluster")
ax6.set_xlabel("Cluster")
ax6.set_ylabel("Rata-rata Skor")
ax6.set_xticks(range(len(cluster_mean)))
ax6.set_xticklabels(cluster_mean.index)

for bar in bars6:
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2, height + 0.5,
             f"{height:.2f}", ha='center')

st.pyplot(fig6)

st.success("Dashboard Analisis Lengkap Siap Digunakan 🎓")