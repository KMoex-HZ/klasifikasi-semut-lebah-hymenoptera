"""
Klasifikasi Semut vs Lebah (Hymenoptera)
Perbandingan 3 skenario fitur: HSV (warna), LBP (tekstur), dan gabungan.
Model: Random Forest.

Cara jalanin (dari folder tugas_hymenoptera, venv aktif):
    python klasifikasi_hymenoptera.py
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =====================================================
# BLOK 1: PENGATURAN
# =====================================================
DATA_DIR = "hymenoptera_data"      # folder dataset (isinya train/ dan val/)
UKURAN = (128, 128)                # semua gambar diseragamkan jadi 128x128
KELAS = ["ants", "bees"]           # ants = 0, bees = 1
BIN_WARNA = 16                     # jumlah "keranjang" histogram per channel HSV
LBP_P, LBP_R = 8, 1                # LBP: 8 tetangga, radius 1 piksel


# =====================================================
# BLOK 2: LOAD GAMBAR + RESIZE
# =====================================================
def load_gambar(split):
    """Baca semua gambar dari train/ atau val/, resize, dan ambil labelnya dari nama folder."""
    daftar_gambar, daftar_label = [], []
    for label, nama_kelas in enumerate(KELAS):
        folder = os.path.join(DATA_DIR, split, nama_kelas)
        for nama_file in sorted(os.listdir(folder)):
            if not nama_file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = cv2.imread(os.path.join(folder, nama_file))  # hasilnya format BGR
            if img is None:
                continue
            img = cv2.resize(img, UKURAN)                      # samakan ukuran
            img = cv2.GaussianBlur(img, (3, 3), 0)             # blur tipis buat kurangi noise
            daftar_gambar.append(img)
            daftar_label.append(label)
    return daftar_gambar, np.array(daftar_label)


# =====================================================
# BLOK 3: EKSTRAKSI FITUR WARNA (HSV)
# =====================================================
def fitur_hsv(img):
    """Ubah ke HSV, hitung histogram tiap channel (H, S, V), lalu normalisasi."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hasil = []
    for channel, batas in zip(range(3), [180, 256, 256]):  # di OpenCV, H maksimal 180
        hist = cv2.calcHist([hsv], [channel], None, [BIN_WARNA], [0, batas])
        hist = hist.flatten() / hist.sum()                 # normalisasi: jumlah = 1
        hasil.extend(hist)
    return np.array(hasil)                                 # panjang = 16 x 3 = 48 angka


# =====================================================
# BLOK 4: EKSTRAKSI FITUR TEKSTUR (LBP)
# =====================================================
def fitur_lbp(img):
    """Ubah ke grayscale, hitung LBP tiap piksel, lalu ambil histogramnya."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    jumlah_bin = LBP_P + 2                                 # metode "uniform" menghasilkan 10 kode
    hist, _ = np.histogram(lbp.ravel(), bins=jumlah_bin, range=(0, jumlah_bin))
    return hist / hist.sum()                               # panjang = 10 angka


# =====================================================
# BLOK 5: BANGUN MATRIKS FITUR (1 gambar = 1 baris angka)
# =====================================================
def bangun_fitur(daftar_gambar, mode):
    baris = []
    for img in daftar_gambar:
        if mode == "HSV":
            baris.append(fitur_hsv(img))
        elif mode == "LBP":
            baris.append(fitur_lbp(img))
        else:  # "Gabungan": sambung vektor warna + vektor tekstur
            baris.append(np.concatenate([fitur_hsv(img), fitur_lbp(img)]))
    return np.array(baris)


# =====================================================
# BLOK 6: LATIH + EVALUASI
# =====================================================
def jalankan_skenario(mode, img_train, y_train, img_val, y_val):
    X_train = bangun_fitur(img_train, mode)
    X_val = bangun_fitur(img_val, mode)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)                            # model belajar dari data train
    y_pred = model.predict(X_val)                          # model nebak data val

    acc = accuracy_score(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred)
    print(f"\n===== Skenario: {mode} (jumlah fitur: {X_train.shape[1]}) =====")
    print(f"Accuracy : {acc * 100:.2f}%")
    print("Confusion matrix:\n", cm)
    print(classification_report(y_val, y_pred, target_names=KELAS))
    return acc, cm


def simpan_confusion_matrix(cm, mode, acc):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(KELAS)
    ax.set_yticks([0, 1]); ax.set_yticklabels(KELAS)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title(f"{mode} (acc {acc * 100:.1f}%)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    nama = f"confusion_matrix_{mode}.png"
    plt.savefig(nama, dpi=150)
    plt.close()
    print(f"Gambar disimpan: {nama}")


# =====================================================
# BLOK 7: PROGRAM UTAMA
# =====================================================
if __name__ == "__main__":
    print("Memuat gambar...")
    img_train, y_train = load_gambar("train")
    img_val, y_val = load_gambar("val")
    print(f"Data train: {len(img_train)} gambar | Data val: {len(img_val)} gambar")

    hasil = {}
    for mode in ["HSV", "LBP", "Gabungan"]:
        acc, cm = jalankan_skenario(mode, img_train, y_train, img_val, y_val)
        simpan_confusion_matrix(cm, mode, acc)
        hasil[mode] = acc

    print("\n===== RINGKASAN PERBANDINGAN =====")
    print(f"{'Skenario':<12}{'Accuracy':>10}")
    for mode, acc in hasil.items():
        print(f"{mode:<12}{acc * 100:>9.2f}%")