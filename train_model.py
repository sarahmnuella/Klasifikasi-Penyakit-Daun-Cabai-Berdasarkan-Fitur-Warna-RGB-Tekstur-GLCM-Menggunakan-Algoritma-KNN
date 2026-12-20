# -*- coding: utf-8 -*-
"""Bangun model KNN (RGB + GLCM) dari dataset lokal lalu simpan artefaknya.

Jalankan sekali di terminal VS Code:
    python train_model.py

Keluaran:
    artifacts/model.pkl            -> bobot/data latih, parameter normalisasi, metrik
    data/fitur_daun_cabai.csv      -> tabel 500 baris x 7 fitur
"""
import os
import time
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import pipeline as P


def kumpulkan_data():
    baris = []
    for split in P.SPLITS:
        for ci, cls in enumerate(P.CLASSES):
            folder = os.path.join(P.DATA_DIR, split, cls)
            for nama in sorted(os.listdir(folder)):
                if nama.lower().endswith((".jpg", ".jpeg", ".png")):
                    baris.append({
                        "split": split,
                        "kelas": cls,
                        "label": ci,
                        "path": os.path.join(folder, nama),
                        "rel": os.path.join(split, cls, nama),
                    })
    return pd.DataFrame(baris)


def main():
    mulai = time.time()
    df = kumpulkan_data()
    print(f"Dataset : {len(df)} citra | {df['kelas'].nunique()} kelas")

    fitur = np.array([P.ekstraksi_fitur(p) for p in df["path"]], dtype=np.float64)
    for j, nama in enumerate(P.NAMA_FITUR):
        df[nama] = fitur[:, j]
    print(f"Ekstraksi fitur selesai dalam {time.time() - mulai:.1f} detik")

    df.drop(columns=["path", "rel"]).to_csv(P.CSV_PATH, index=False)
    print("Tabel fitur disimpan ke:", P.CSV_PATH)

    X = df[P.NAMA_FITUR].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=int)
    split = df["split"].to_numpy()

    X_train, y_train = X[split == "train"], y[split == "train"]
    X_val, y_val = X[split == "val"], y[split == "val"]
    X_test, y_test = X[split == "test"], y[split == "test"]

    min_train = X_train.min(axis=0)
    max_train = X_train.max(axis=0)
    rentang = np.where(max_train - min_train == 0, 1.0, max_train - min_train)

    def norm(A):
        return P.normalisasi_minmax(A, min_train, rentang)

    Z_train, Z_val, Z_test = norm(X_train), norm(X_val), norm(X_test)

    # --- pemilihan k berdasarkan data validasi ---
    daftar_k = [1, 3, 5, 7, 9, 11, 13, 15]
    baris_k = []
    for k in daftar_k:
        baris_k.append({
            "k": k,
            "Latih": accuracy_score(y_train, P.knn_prediksi(Z_train, y_train, Z_train, k)),
            "Validasi": accuracy_score(y_val, P.knn_prediksi(Z_train, y_train, Z_val, k)),
            "Uji": accuracy_score(y_test, P.knn_prediksi(Z_train, y_train, Z_test, k)),
        })
    df_k = pd.DataFrame(baris_k)
    k_final = int(df_k.loc[df_k["Validasi"].idxmax(), "k"])

    # --- evaluasi akhir ---
    y_pred = P.knn_prediksi(Z_train, y_train, Z_test, k=k_final)
    acc_train = accuracy_score(y_train, P.knn_prediksi(Z_train, y_train, Z_train, k=k_final))
    acc_val = accuracy_score(y_val, P.knn_prediksi(Z_train, y_train, Z_val, k=k_final))
    acc_test = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=range(len(P.CLASSES)))
    presisi, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=range(len(P.CLASSES)), zero_division=0
    )
    df_eval = pd.DataFrame({
        "Kelas": P.CLASSES,
        "Presisi": presisi,
        "Recall": recall,
        "F1": f1,
        "Support": support.astype(int),
    })

    # --- statistik fitur per kelas (data latih) ---
    stat_kelas = (
        df[df["split"] == "train"].groupby("kelas")[P.NAMA_FITUR].mean().reindex(P.CLASSES)
    )
    distribusi = pd.crosstab(df["kelas"], df["split"]).reindex(P.CLASSES)[P.SPLITS]

    model = {
        "dibuat": time.strftime("%Y-%m-%d %H:%M:%S"),
        "classes": P.CLASSES,
        "fitur": P.NAMA_FITUR,
        "k_final": k_final,
        "min_train": min_train,
        "max_train": max_train,
        "rentang": rentang,
        "Z_train": Z_train,
        "y_train": y_train,
        "train_paths": df.loc[split == "train", "rel"].tolist(),
        "paths": df["rel"].tolist(),
        "kelas": df["kelas"].tolist(),
        "split": df["split"].tolist(),
        "X_all": X,
        "df_fitur": df.drop(columns=["path", "rel"]),
        "k_table": df_k,
        "metrics": {
            "acc_train": float(acc_train),
            "acc_val": float(acc_val),
            "acc_test": float(acc_test),
            "macro_precision": float(presisi.mean()),
            "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()),
            "confusion_matrix": cm.tolist(),
            "per_kelas": df_eval.to_dict(orient="records"),
        },
        "stat_kelas": stat_kelas,
        "distribusi": distribusi,
        "jumlah": {"total": int(len(df)), "train": int((split == "train").sum()),
                   "val": int((split == "val").sum()), "test": int((split == "test").sum())},
    }

    os.makedirs(os.path.dirname(P.ARTIFACT_PATH), exist_ok=True)
    with open(P.ARTIFACT_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"k terbaik (validasi) : {k_final}")
    print(f"Akurasi latih        : {acc_train * 100:.2f}%")
    print(f"Akurasi validasi     : {acc_val * 100:.2f}%")
    print(f"Akurasi uji          : {acc_test * 100:.2f}%")
    print(f"F1-score makro       : {f1.mean() * 100:.2f}%")
    print("Artefak disimpan ke  :", P.ARTIFACT_PATH)
    print(f"Total waktu          : {time.time() - mulai:.1f} detik")


if __name__ == "__main__":
    main()
