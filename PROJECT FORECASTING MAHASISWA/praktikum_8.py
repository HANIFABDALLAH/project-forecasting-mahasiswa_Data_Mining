
# ============================================================
# PROJECT DATA MINING
# FORECASTING AKADEMIK MAHASISWA
# METODE RANDOM FOREST
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score


print("=" * 65)
print("SISTEM FORECASTING AKADEMIK MAHASISWA")
print("=" * 65)


# ============================================================
# 1. MEMBACA DATASET
# ============================================================

df = pd.read_csv("data_mahasiswa.csv")
df_forecast = pd.read_csv("forecasting_mahasiswa.csv")

print("\nDATA TRAINING:", len(df), "mahasiswa")
print("DATA FORECASTING:", len(df_forecast), "mahasiswa")


# ============================================================
# 2. PREPROCESSING DATA
# ============================================================

target = [
    "ipk",
    "lama_studi_semester",
    "lulus_tepat_waktu"
]

X = df.drop(columns=["nim"] + target)

X_forecast = df_forecast.drop(columns=["nim"])

# Encoding kategori
X = pd.get_dummies(X, drop_first=True)

X_forecast = pd.get_dummies(
    X_forecast,
    drop_first=True
)

# Menyamakan kolom
X_forecast = X_forecast.reindex(
    columns=X.columns,
    fill_value=0
)

# Mengisi data kosong berdasarkan median training
median = X.median()

X = X.fillna(median)
X_forecast = X_forecast.fillna(median)

# Target prediksi
y_ipk = df["ipk"]
y_lama = df["lama_studi_semester"]
y_lulus = df["lulus_tepat_waktu"].astype(int)

print("\nPREPROCESSING BERHASIL!")


# ============================================================
# 3. MEMBAGI DATA TRAINING DAN TESTING
# ============================================================

X_train, X_test, y_ipk_train, y_ipk_test = train_test_split(
    X, y_ipk, test_size=0.2, random_state=42
)

y_lama_train = y_lama.loc[X_train.index]
y_lama_test = y_lama.loc[X_test.index]

y_lulus_train = y_lulus.loc[X_train.index]
y_lulus_test = y_lulus.loc[X_test.index]

print("\nDATA TRAINING:", len(X_train))
print("DATA TESTING :", len(X_test))


# ============================================================
# 4. TRAINING MODEL RANDOM FOREST
# ============================================================

model_ipk = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model_lama = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model_lulus = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model_ipk.fit(X_train, y_ipk_train)
model_lama.fit(X_train, y_lama_train)
model_lulus.fit(X_train, y_lulus_train)

print("\nTRAINING MODEL BERHASIL!")


# ============================================================
# 5. EVALUASI MODEL
# ============================================================

pred_ipk_test = model_ipk.predict(X_test)
pred_lama_test = model_lama.predict(X_test)
pred_lulus_test = model_lulus.predict(X_test)

rmse_ipk = np.sqrt(
    mean_squared_error(y_ipk_test, pred_ipk_test)
)

rmse_lama = np.sqrt(
    mean_squared_error(y_lama_test, pred_lama_test)
)

akurasi = accuracy_score(
    y_lulus_test, pred_lulus_test
)

print("\nHASIL EVALUASI MODEL")
print("-" * 65)

print(f"RMSE IPK        : {rmse_ipk:.4f}")
print(f"RMSE LAMA STUDI : {rmse_lama:.4f}")
print(f"AKURASI LULUS   : {akurasi * 100:.2f}%")


# ============================================================
# 6. MELAKUKAN FORECASTING
# ============================================================

pred_ipk = model_ipk.predict(X_forecast)

pred_lama = model_lama.predict(X_forecast)

pred_lulus = model_lulus.predict(X_forecast)

# Mengambil probabilitas lulus tepat waktu
probabilitas = model_lulus.predict_proba(X_forecast)

if 1 in model_lulus.classes_:
    indeks = list(model_lulus.classes_).index(1)
    peluang_lulus = probabilitas[:, indeks] * 100
else:
    peluang_lulus = np.zeros(len(df_forecast))

print("\nFORECASTING BERHASIL!")


# ============================================================
# 7. MEMBUAT HASIL PREDIKSI
# ============================================================

hasil = pd.DataFrame({

    "nim": df_forecast["nim"],

    "prodi": df_forecast["prodi"],

    "semester": df_forecast["semester"],

    "prediksi_ipk": np.round(pred_ipk, 2),

    "prediksi_lama_studi": np.round(pred_lama, 1),

    "peluang_lulus_tepat_waktu": np.round(
        peluang_lulus, 2
    ),

    "prediksi_lulus_tepat_waktu": pred_lulus

})


# ============================================================
# 8. MENAMPILKAN HASIL
# ============================================================

print("\n" + "=" * 90)
print("HASIL FORECASTING MAHASISWA")
print("=" * 90)

print(hasil.to_string(index=False))


# ============================================================
# 9. MENYIMPAN HASIL KE CSV
# ============================================================

hasil.to_csv(
    "hasil_forecasting_mahasiswa.csv",
    index=False
)

print("\nHASIL BERHASIL DISIMPAN!")
print("Nama file: hasil_forecasting_mahasiswa.csv")

print("\nPROGRAM FORECASTING SELESAI!")
print("=" * 65)
