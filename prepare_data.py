"""Menyiapkan data agar bisa diunggah ke GitHub.

Batas GitHub: file > 100 MiB DITOLAK (di atas 50 MiB muncul peringatan).
Skrip ini membuat dua file dari sales_data_cleaned.csv:
  1) sales_data_cleaned.csv.gz  -> versi terkompres dari data LENGKAP (isinya identik, biasanya 3-5x lebih kecil)
  2) sales_sample.csv.gz        -> contoh acak ~30.000 baris, kecil, supaya siapa pun bisa langsung mencoba dashboard

Cara pakai (di folder yang sama dengan sales_data_cleaned.csv):
    python prepare_data.py
"""
import gzip
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent  # folder tempat skrip ini berada
SRC = ROOT / "sales_data_cleaned.csv"  # file data asli
FULL_GZ = ROOT / "sales_data_cleaned.csv.gz"  # hasil kompres data lengkap
SAMPLE_GZ = ROOT / "sales_sample.csv.gz"  # contoh data kecil
SAMPLE_ROWS = 30_000  # jumlah baris contoh (angka 30_000 = 30000; garis bawah hanya pemanis agar mudah dibaca)
LIMIT_MB = 95  # di atas ini hampir pasti ditolak GitHub (batas 100 MiB)


def mb(path):
    """Ukuran file dalam megabyte."""
    return path.stat().st_size / 1e6


def main():
    if not SRC.is_file():
        raise SystemExit("sales_data_cleaned.csv tidak ditemukan di folder ini.")
    print(f"File asli          : {mb(SRC):8.1f} MB")

    # 1) Kompres data lengkap. Isi file disalin apa adanya (byte demi byte), hanya dibungkus gzip,
    #    jadi tidak ada angka yang berubah. 'with ... as' menutup file otomatis setelah selesai.
    with open(SRC, "rb") as fin, gzip.open(FULL_GZ, "wb", compresslevel=9) as fout:
        shutil.copyfileobj(fin, fout)
    print(f"Data lengkap (.gz) : {mb(FULL_GZ):8.1f} MB  -> {FULL_GZ.name}")
    if mb(FULL_GZ) > LIMIT_MB:
        print("  ! Masih terlalu besar untuk GitHub biasa. Gunakan Git LFS atau GitHub Releases (lihat README.md).")
    elif mb(FULL_GZ) > 50:
        print("  ! Di atas 50 MB: GitHub memberi peringatan tetapi masih menerima.")
    else:
        print("  OK: muat di GitHub biasa tanpa fitur tambahan.")

    # 2) Contoh data. random_state=42 membuat hasil acak yang SAMA setiap skrip dijalankan.
    df = pd.read_csv(SRC, sep=";", low_memory=False)
    sample = df.sample(n=min(SAMPLE_ROWS, len(df)), random_state=42)
    if "order_date" in sample.columns:
        sample = sample.sort_values("order_date")  # urut tanggal agar rapi
    sample.to_csv(SAMPLE_GZ, sep=";", index=False, compression="gzip")  # compression='gzip' = tulis langsung sebagai .gz
    print(f"Contoh data (.gz)  : {mb(SAMPLE_GZ):8.1f} MB  -> {SAMPLE_GZ.name} ({len(sample):,} baris)")


if __name__ == "__main__":
    main()