# Klasifikasi Semut vs Lebah (Hymenoptera)

Tugas Besar Kecerdasan Audio Visual. Membandingkan fitur warna (HSV),
tekstur (LBP), dan gabungan keduanya dengan Random Forest.

## Hasil
| Skenario | Accuracy |
|---|---|
| HSV | 67,97% |
| LBP | 73,20% |
| Gabungan | 71,24% |

Penjelasan lengkap ada di `Panduan_Laporan_Klasifikasi_Semut_vs_Lebah.docx`.

## Cara menjalankan (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
curl -L -o hymenoptera_data.zip https://download.pytorch.org/tutorial/hymenoptera_data.zip
tar -xf hymenoptera_data.zip
python klasifikasi_hymenoptera.py
```

## Anggota
- Khairunnisa Maharani
- ihsan
- qois
- tarisya
- anggi
