# -*- coding: utf-8 -*-
"""Pipeline klasifikasi penyakit daun cabai.

Fungsi ekstraksi fitur di bawah ini identik dengan notebook
`Klasifikasi_Penyakit_Daun_Cabai_RGB_GLCM_KNN.ipynb` (Langkah 4-14):
cropping 100x100 -> RGB ternormalisasi -> grayscale -> GLCM 4 sudut ->
7 fitur -> normalisasi min-max -> KNN Euclidean manual.
"""
import os
import pickle

import numpy as np
from PIL import Image

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data", "chili-plant-disease")
ARTIFACT_PATH = os.path.join(APP_DIR, "artifacts", "model.pkl")
CSV_PATH = os.path.join(APP_DIR, "data", "fitur_daun_cabai.csv")

CLASSES = ["healthy", "leaf curl", "leaf spot", "whitefly", "yellowish"]
SPLITS = ["train", "val", "test"]
UKURAN_CITRA = 100
SUDUT_GLCM = [0, 45, 90, 135]
JARAK_GLCM = 1
LEVEL_GLCM = 256
NAMA_FITUR = ["R_norm", "G_norm", "B_norm", "Energi", "Kontras", "Homogenitas", "Korelasi"]

LABEL_ID = {
    "healthy": "Daun Sehat",
    "leaf curl": "Daun Keriting",
    "leaf spot": "Bercak Daun",
    "whitefly": "Serangan Kutu Putih",
    "yellowish": "Daun Menguning",
}
DESKRIPSI = {
    "healthy": "Daun hijau segar tanpa gejala kerusakan yang terlihat.",
    "leaf curl": "Daun mengeriting atau menggulung, umumnya karena infeksi virus.",
    "leaf spot": "Muncul bercak-bercak gelap atau kecoklatan pada permukaan daun.",
    "whitefly": "Ditemukan kutu putih pada daun; daun tampak kusam dan lemah.",
    "yellowish": "Daun menguning akibat kekurangan nutrisi atau serangan hama.",
}
WARNA_KELAS = {
    "healthy": "#1F6E4E",
    "leaf curl": "#2563EB",
    "leaf spot": "#92400E",
    "whitefly": "#6D28D9",
    "yellowish": "#B7791F",
}

# ---------------------------------------------------------------------------
# Ekstraksi fitur (sama dengan notebook)
# ---------------------------------------------------------------------------
def buka_rgb(path):
    return Image.open(path).convert("RGB")


def detail_cropping(im, ukuran=UKURAN_CITRA):
    """Kembalikan (im_asli, im_crop, im_resize, info) untuk ditampilkan di UI."""
    w, h = im.size
    s = min(w, h)
    kiri, atas = (w - s) // 2, (h - s) // 2
    im_crop = im.crop((kiri, atas, kiri + s, atas + s))
    im_resize = im_crop.resize((ukuran, ukuran), Image.LANCZOS)
    info = {"lebar": w, "tinggi": h, "sisi": s, "kiri": kiri, "atas": atas}
    return im, im_crop, im_resize, info


def cropping_100x100(path, ukuran=UKURAN_CITRA):
    im = buka_rgb(path)
    w, h = im.size
    s = min(w, h)
    kiri, atas = (w - s) // 2, (h - s) // 2
    im = im.crop((kiri, atas, kiri + s, atas + s)).resize((ukuran, ukuran), Image.LANCZOS)
    return np.asarray(im, dtype=np.float64)


def array_ke_citra(im, ukuran=UKURAN_CITRA):
    """Sama dengan cropping_100x100 tetapi dari objek PIL (untuk unggahan)."""
    w, h = im.size
    s = min(w, h)
    kiri, atas = (w - s) // 2, (h - s) // 2
    im2 = im.crop((kiri, atas, kiri + s, atas + s)).resize((ukuran, ukuran), Image.LANCZOS)
    return np.asarray(im2, dtype=np.float64)


def ekstraksi_warna_rgb(citra):
    R, G, B = citra[..., 0], citra[..., 1], citra[..., 2]
    total = R + G + B
    total = np.where(total == 0, 1.0, total)
    r_norm = np.mean(R / total)
    g_norm = np.mean(G / total)
    b_norm = np.mean(B / total)
    return np.array([r_norm, g_norm, b_norm])


def konversi_grayscale(citra):
    gray = (citra[..., 0] + citra[..., 1] + citra[..., 2]) / 3.0
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def matriks_glcm(gray, sudut, jarak=JARAK_GLCM, level=LEVEL_GLCM):
    h, w = gray.shape
    rad = np.deg2rad(sudut)
    dr = int(round(np.sin(rad))) * jarak
    dc = int(round(np.cos(rad))) * jarak
    a = gray[max(0, -dr): h - max(0, dr), max(0, -dc): w - max(0, dc)].ravel()
    b = gray[max(0, dr): h - max(0, -dr), max(0, dc): w - max(0, -dc)].ravel()
    P = np.zeros((level, level), dtype=np.float64)
    np.add.at(P, (a, b), 1)
    return P / P.sum()


def fitur_glcm_dari_matriks(P):
    level = P.shape[0]
    i, j = np.meshgrid(np.arange(level), np.arange(level), indexing="ij")
    energi = np.sum(P ** 2)
    kontras = np.sum(((i - j) ** 2) * P)
    homogenitas = np.sum(P / (1.0 + np.abs(i - j)))
    mr = np.sum(i * P)
    mc = np.sum(j * P)
    sr = np.sqrt(np.sum(((i - mr) ** 2) * P))
    sc = np.sqrt(np.sum(((j - mc) ** 2) * P))
    if sr > 0 and sc > 0:
        korelasi = np.sum((i - mr) * (j - mc) * P) / (sr * sc)
    else:
        korelasi = 0.0
    return np.array([energi, kontras, homogenitas, korelasi])


def ekstraksi_tekstur_glcm(gray, sudut=SUDUT_GLCM, jarak=JARAK_GLCM, level=LEVEL_GLCM):
    fitur = np.array(
        [fitur_glcm_dari_matriks(matriks_glcm(gray, s, jarak, level)) for s in sudut]
    )
    return fitur.mean(axis=0)


def fitur_glcm_per_sudut(gray):
    return np.array(
        [fitur_glcm_dari_matriks(matriks_glcm(gray, s)) for s in SUDUT_GLCM]
    )


def ekstraksi_fitur(path):
    citra = cropping_100x100(path)
    warna = ekstraksi_warna_rgb(citra)
    gray = konversi_grayscale(citra)
    tekstur = ekstraksi_tekstur_glcm(gray)
    return np.concatenate([warna, tekstur])


def ekstraksi_fitur_lengkap(im):
    """Dari PIL.Image RGB -> dict berisi semua artefak antara untuk UI."""
    im_asli, im_crop, im_resize, info = detail_cropping(im)
    citra = np.asarray(im_resize, dtype=np.float64)
    warna = ekstraksi_warna_rgb(citra)
    gray = konversi_grayscale(citra)
    per_sudut = fitur_glcm_per_sudut(gray)
    tekstur = per_sudut.mean(axis=0)
    fitur = np.concatenate([warna, tekstur])
    return {
        "im_asli": im_asli,
        "im_crop": im_crop,
        "im_resize": im_resize,
        "gray": gray,
        "info": info,
        "per_sudut": per_sudut,
        "fitur": fitur,
    }


# ---------------------------------------------------------------------------
# Normalisasi & KNN (sama dengan notebook)
# ---------------------------------------------------------------------------
def normalisasi_minmax(X, min_train, rentang):
    return (X - min_train) / rentang


def jarak_euclidean(Z_train, Z_uji):
    return np.sqrt(np.sum((Z_uji[:, None, :] - Z_train[None, :, :]) ** 2, axis=2))


def knn_prediksi(Z_train, y_train, Z_uji, k=1):
    jarak = jarak_euclidean(Z_train, Z_uji)
    prediksi = []
    for baris in jarak:
        urutan = np.argsort(baris, kind="stable")
        tetangga = urutan[:k]
        label_tetangga = y_train[tetangga]
        nilai, jumlah = np.unique(label_tetangga, return_counts=True)
        calon = nilai[jumlah == jumlah.max()]
        if len(calon) > 1:
            for idx in tetangga:
                if y_train[idx] in calon:
                    prediksi.append(y_train[idx])
                    break
        else:
            prediksi.append(calon[0])
    return np.array(prediksi)


def prediksi_detail(model, fitur, k=None):
    """Prediksi satu vektor fitur + info tetangga untuk ditampilkan di UI."""
    k = int(k or model["k_final"])
    Z_train = model["Z_train"]
    y_train = model["y_train"]
    fitur = np.asarray(fitur, dtype=np.float64).reshape(1, -1)
    z = normalisasi_minmax(fitur, model["min_train"], model["rentang"])
    jarak = jarak_euclidean(Z_train, z)[0]
    urutan = np.argsort(jarak, kind="stable")
    tetangga = urutan[:k]
    label_tetangga = y_train[tetangga]
    nilai, jumlah = np.unique(label_tetangga, return_counts=True)
    calon = nilai[jumlah == jumlah.max()]
    if len(calon) > 1:
        for idx in tetangga:
            if y_train[idx] in calon:
                pred = int(y_train[idx])
                break
    else:
        pred = int(calon[0])
    # komposisi 5 tetangga terdekat (untuk visualisasi ambiguitas)
    lima = urutan[:5]
    komposisi = {}
    for idx in lima:
        c = CLASSES[int(y_train[idx])]
        komposisi[c] = komposisi.get(c, 0) + 1
    daftar = []
    for peringkat, idx in enumerate(urutan[:max(k, 5)], start=1):
        daftar.append({
            "peringkat": peringkat,
            "path": os.path.join(DATA_DIR, model["train_paths"][idx]),
            "kelas": CLASSES[int(y_train[idx])],
            "jarak": float(jarak[idx]),
            "dipakai": peringkat <= k,
        })
    return {
        "pred_idx": pred,
        "pred": CLASSES[pred],
        "z": z[0],
        "jarak_terdekat": float(jarak[urutan[0]]),
        "tetangga": daftar,
        "komposisi_lima": komposisi,
        "k": k,
    }


def muat_model(path=ARTIFACT_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def daftar_contoh(model, split="test"):
    """Daftar path citra contoh (default: data uji) untuk dipilih di UI."""
    out = []
    for rel, kelas in zip(model["paths"], model["kelas"]):
        sp = rel.replace("\\", "/").split("/")[0]
        if sp == split:
            out.append({"path": os.path.join(DATA_DIR, rel), "kelas": kelas, "rel": rel})
    return out
