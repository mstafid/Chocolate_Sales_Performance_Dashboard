"""Dashboard Chocolate Sales - server lokal.

Cara pakai: letakkan file ini, dashboard.html, dan sales_data_cleaned.csv di satu folder,
lalu jalankan `python dashboard_server.py` dan buka http://127.0.0.1:8000

Alur: browser meminta /api/dashboard?filter... -> build() menghitung angka dari CSV -> dikirim sebagai JSON
-> dashboard.html menggambar grafiknya.
"""

import gzip
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

# Path(__file__) = lokasi file ini; .resolve().parent = foldernya.
# CSV dan dashboard.html dicari di folder yang sama dengan file ini.
ROOT = Path(__file__).resolve().parent
# Server mencari file data di folder project dengan urutan ini (yang pertama ditemukan dipakai):
#   1) CSV lengkap  2) CSV terkompres (.gz; pandas membacanya otomatis)  3) contoh data kecil untuk demo di GitHub.
DATA_CANDIDATES = ["sales_data_cleaned.csv", "sales_data_cleaned.csv.gz", "sales_sample.csv.gz"]


def find_data_file():
    """Kembalikan path file data pertama yang ada di folder project, atau None bila tidak ada satu pun."""
    for name in DATA_CANDIDATES:
        if (ROOT / name).is_file():
            return ROOT / name
    return None


DATA_FILE = find_data_file()
HOST, PORT = "127.0.0.1", 8000
# Nomor versi server. Dikirim ke browser; jika dashboard.html mendapat versi lebih kecil dari yang dibutuhkan,
# halaman menampilkan banner 'server masih versi lama' (mencegah file lama & baru tercampur).
SERVER_VERSION = 6

# Kolom CSV yang DIBACA. Kolom lain diabaikan supaya hemat memori (penting untuk 900 ribu baris).
# Tanda {...} = set: kumpulan tanpa urutan, pencarian 'x in WANT' sangat cepat.
WANT = {
    "order_date",
    "order_id",
    "customer_id",
    "revenue",
    "profit",
    "quantity",
    "category",
    "brand",
    "store_name",
    "city",
    "country",
    "store_type",
    "loyalty_member",
    "age",
    "discount",
    "year",
}
# Kolom wajib. Jika ada yang hilang, server berhenti dengan pesan yang jelas.
REQUIRED = ["order_date", "revenue", "profit", "quantity"]
# Kolom angka -> dipaksa bertipe numerik (pd.to_numeric).
NUM = ["revenue", "profit", "quantity", "discount", "age"]
# Kolom teks -> disimpan bertipe 'category' (lebih hemat memori, groupby lebih cepat).
TEXT = ["category", "brand", "store_name", "city", "country", "store_type"]
# Kolom yang menjadi filter (dropdown) di dashboard.
SLICERS = ["category", "city", "store_type", "brand"]
# Nama alternatif kolom -> nama standar (kamus/dict: kunci -> nilai).
ALIAS = {
    "loyalty": "loyalty_member",
    "loyalty_members": "loyalty_member",
}
# Batas kelompok usia: [0,18) [18,25) [25,35) [35,45) [45,55) [55,65) [65,200).
AGE_BINS = [0, 18, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
# Isi kolom loyalty_member (huruf kecil) yang dianggap 'member'.
LOYAL_YES = {"yes", "y", "true", "1", "1.0", "member", "loyalty", "ya"}

# Server melayani beberapa request sekaligus (thread). Lock mencegah dua thread
# membaca CSV bersamaan; yang kedua menunggu yang pertama selesai.
_lock = threading.Lock()
# Variabel global (cache): DataFrame hasil baca CSV, diisi sekali saja.
_data = None
# Info ringkas data: rentang tanggal, jumlah baris dibuang, teks diagnostik.
_meta = {}
# Cache hasil per kombinasi filter agar klik filter yang sama tidak menghitung ulang.
_cache = {}


def norm(c):
    """Samakan nama kolom: huruf kecil, spasi/simbol jadi '_'. Contoh: 'Store Type' -> 'store_type'."""
    # re.sub(pola, pengganti, teks). Pola \W+ = satu atau lebih karakter yang bukan huruf/angka/_.
    n = re.sub(r"\W+", "_", str(c).strip().lower()).strip("_")
    return ALIAS.get(n, n)


def load():
    """Membaca CSV SEKALI lalu menyimpannya di memori (_data).
    Langkah: deteksi pemisah -> cek kolom wajib -> baca kolom yang perlu -> bersihkan tipe data -> catat diagnostik.
    """
    # 'global' = fungsi ini boleh mengubah variabel _data yang ada di luar fungsi.
    global _data
    # 'with' = kunci dipegang selama blok ini dan otomatis dilepas setelahnya.
    with _lock:
        # Sudah pernah dibaca? Langsung pakai, tidak perlu membaca ulang.
        if _data is not None:
            return _data
        # File .gz harus dibuka dengan gzip.open (mode 'rt' = baca sebagai teks); file biasa dengan open.
        opener = gzip.open if DATA_FILE.suffix == ".gz" else open
        with opener(DATA_FILE, "rt", encoding="utf-8-sig") as fh:
            head = fh.readline()
        # Tebak pemisah kolom dari baris header: titik koma (;) atau koma (,).
        sep = ";" if head.count(";") >= head.count(",") else ","
        # Baca HANYA header (nrows=0) untuk memeriksa nama kolom tanpa memuat 900 ribu baris dulu.
        found = [norm(c) for c in pd.read_csv(DATA_FILE, sep=sep, nrows=0, encoding="utf-8-sig").columns]
        # List comprehension: ambil kolom wajib yang tidak ada di CSV.
        missing = [c for c in REQUIRED if c not in found]
        if missing:
            raise ValueError(f"Kolom wajib tidak ada: {missing}. Kolom di CSV: {found}")
        # Baca data penuh. usecols=lambda ... hanya memuat kolom di WANT.
        # lambda = fungsi mini tanpa nama: 'lambda c: norm(c) in WANT' bernilai True/False untuk tiap kolom.
        df = pd.read_csv(DATA_FILE, sep=sep, encoding="utf-8-sig", low_memory=False, usecols=lambda c: norm(c) in WANT)
        # Rapikan nama kolom hasil bacaan.
        df.columns = [norm(c) for c in df.columns]
        # Buang kolom bernama ganda. '~' = kebalikan (NOT).
        df = df.loc[:, ~df.columns.duplicated()]

        # Ubah teks tanggal -> tipe datetime. errors='coerce': yang gagal diubah jadi NaT (kosong), bukan error.
        dt = pd.to_datetime(df["order_date"], errors="coerce")
        # Jika >50% gagal, kemungkinan formatnya hari-dulu (31/12/2024): coba lagi dengan dayfirst=True.
        if dt.isna().mean() > 0.5:  # coba format hari-dulu (31/12/2024)
            alt = pd.to_datetime(df["order_date"], errors="coerce", dayfirst=True)
            if alt.isna().sum() < dt.isna().sum():
                dt = alt
        df["order_date"] = dt
        # Catat jumlah baris awal untuk menghitung berapa baris yang dibuang.
        n0 = len(df)
        # dropna = buang baris yang tanggalnya kosong. .copy() = salinan baru agar aman diubah.
        df = df.dropna(subset=["order_date"]).copy()
        # Paksa kolom angka bertipe numerik; teks yang tidak valid menjadi NaN.
        for c in NUM:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        # Baris tanpa revenue/profit tidak bisa dihitung, jadi dibuang.
        df = df.dropna(subset=["revenue", "profit"])
        df["quantity"] = df["quantity"].fillna(0)
        # Kolom teks: isi yang kosong, rapikan spasi (.str.strip), lalu ubah ke 'category'.
        for c in TEXT:
            if c in df:
                df[c] = df[c].fillna("(kosong)").astype(str).str.strip().astype("category")
        # Kolom bantu 'YYYY-MM' (mis. 2024-03) untuk grafik tren bulanan.
        df["month"] = df["order_date"].dt.strftime("%Y-%m")
        # --- Diagnostik: ringkasan data yang dicetak di terminal saat server dinyalakan ---
        yrs = df.groupby(df["order_date"].dt.year)["revenue"].agg(["sum", "size"])
        diag = [
            "Revenue per tahun (dari order_date): "
            + ", ".join(f"{y}: ${r['sum']:,.0f} ({int(r['size']):,} baris)" for y, r in yrs.iterrows())
        ]
        if "year" in df.columns:
            yc = pd.to_numeric(df["year"], errors="coerce")
            diag.append(
                f"Baris dengan kolom year berbeda dari tahun order_date: {int((yc != df['order_date'].dt.year).sum()):,}"
            )
            ys_ = df.groupby(yc)["revenue"].sum()
            diag.append(
                "Revenue per tahun (dari kolom year): "
                + ", ".join(f"{int(y)}: ${v:,.0f}" for y, v in ys_.items() if pd.notna(y))
            )
        if "order_id" in df.columns:
            diag.append(
                f"Total baris: {len(df):,} | order_id unik: {df['order_id'].nunique():,} | order_id duplikat: {int(df['order_id'].duplicated().sum()):,}"
            )
        # Simpan info ringkas agar bisa dipakai fungsi build().
        _meta.update(
            diag=diag,
            found=found,
            available=[c for c in WANT if c in df.columns],
            dropped=n0 - len(df),
            date_min=df["order_date"].min().strftime("%Y-%m-%d"),
            date_max=df["order_date"].max().strftime("%Y-%m-%d"),
        )
        # Simpan ke cache global.
        _data = df
    return _data


def clean(o):
    """Ubah NaN/inf menjadi None (null di JSON) karena JSON tidak mengenal NaN.
    Berjalan rekursif: masuk ke dalam dict dan list.
    """
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def pct(a, b):
    """Persentase perubahan dari b ke a. Mengembalikan None bila b = 0 (menghindari pembagian nol)."""
    return (a - b) / abs(b) * 100 if b else None


def make_insights(t, cats, loy, stores, stypes, ages, cities, disc, corr, monthly):
    """Membuat daftar temuan & rekomendasi berdasarkan hasil build().
    Tiap blok 'if' = satu aturan; aturan hanya muncul bila datanya memenuhi syarat. Maksimal 7 insight.
    """
    out = []

    # Fungsi kecil di dalam fungsi: menambah satu insight (type: good/warn/info) ke daftar 'out'.
    def add(kind, title, text):
        out.append({"type": kind, "title": title, "text": text})

    # by_year = {'2023': {'01': revenue_jan, ...}, '2024': {...}} -> dipakai membandingkan tahun.
    by_year = {}
    for m in monthly:
        by_year.setdefault(m["label"][:4], {})[m["label"][5:7]] = m["revenue"]
    ys = sorted(by_year)
    if len(ys) >= 2:
        y0, y1 = ys[-2], ys[-1]
        # Bandingkan hanya bulan yang ADA di kedua tahun (adil jika salah satu tahun belum penuh).
        common = sorted(set(by_year[y0]) & set(by_year[y1]))
        if common:
            # Jumlahkan revenue bulan-bulan yang sama di masing-masing tahun.
            v0, v1 = (sum(by_year[y][mm] for mm in common) for y in (y0, y1))
            g = pct(v1, v0)
            if g is not None:
                add(
                    "good" if g >= 0 else "warn",
                    f"Revenue {y1} {'rose' if g >= 0 else 'fell'} {abs(g):.1f}% vs {y0}",
                    f"${v1:,.0f} vs ${v0:,.0f} (same {len(common)} months, follows the active slicers). "
                    "Check the trend chart to see which months drove or dragged the change.",
                )
    # Aturan kategori: ada yang rugi? atau satu kategori mendominasi profit?
    if cats:
        neg = [c["label"] for c in cats if c["profit"] < 0]
        tp = sum(c["profit"] for c in cats if c["profit"] > 0)
        if neg:
            add(
                "warn",
                f"{len(neg)} {'category is' if len(neg) == 1 else 'categories are'} loss-making",
                ", ".join(neg[:3]) + ": review pricing, discounts and product costs.",
            )
        elif tp and cats[0]["profit"] / tp >= 0.4:
            add(
                "info",
                f"{cats[0]['label']} accounts for {cats[0]['profit'] / tp * 100:.0f}% of profit",
                "Protect stock and quality for this category while pushing other categories through bundling.",
            )
    # Aturan loyalty: bandingkan revenue per pelanggan member vs non-member.
    if len(loy) == 2 and all(g.get("customers") for g in loy):
        a, b = (g["revenue"] / g["customers"] for g in loy)
        d = pct(a, b)
        if d is not None and abs(d) < 3:
            add(
                "info",
                "Loyalty members spend about the same as non-members",
                "The loyalty program is not yet changing buying behavior; consider more attractive benefits.",
            )
        elif d is not None:
            add(
                "good" if d > 0 else "warn",
                f"Loyalty members spend {abs(d):.0f}% {'more' if d > 0 else 'less'} per customer",
                (
                    "Expand member sign-ups and promote the benefits at checkout."
                    if d > 0
                    else "Review the loyalty benefits; they are not yet driving higher spending."
                ),
            )
    # Aturan toko: ada toko rugi? jika tidak, sebut toko terbaik.
    if stores:
        neg = t.get("loss_stores", 0)
        if neg:
            add(
                "warn",
                f"{neg} {'store has' if neg == 1 else 'stores have'} negative profit",
                "Audit operating costs, pricing and discounts at these stores.",
            )
        else:
            add(
                "info",
                f"Top store: {stores[0]['label']}",
                "Study its sales and stocking practices and replicate them in other stores.",
            )
    # Aturan tipe toko: satu tipe >= 50% revenue = terlalu terkonsentrasi.
    if stypes and stypes[0]["share"] >= 50:
        add(
            "info",
            f"{stypes[0]['label']} stores generate {stypes[0]['share']:.0f}% of revenue",
            "Consider expanding or promoting the other store types.",
        )
    # Aturan usia: kelompok dengan revenue terbesar. max(..., key=lambda) = cari nilai terbesar menurut 'revenue'.
    if ages:
        top = max(ages, key=lambda a: a["revenue"])
        if top["revenue"] > 0:
            add(
                "info",
                f"Age group {top['label']} contributes the most revenue",
                "Target campaigns and product variants at this group, and explore the smaller age groups.",
            )
    # Aturan kota: satu kota >= 30% revenue = ketergantungan tinggi.
    if cities and cities[0].get("share", 0) >= 30:
        add(
            "warn",
            f"{cities[0]['label']} accounts for {cities[0]['share']:.0f}% of revenue",
            "Dependence on a single city is high; consider growing in other cities.",
        )
    # Aturan diskon: arah korelasi diskon-profit dan level diskon paling menguntungkan.
    if disc and corr is not None:
        best = max(disc, key=lambda p: p["avg"])
        if corr <= -0.2:
            add(
                "warn",
                f"Discounts are hurting profit (correlation {corr:.2f})",
                f"Average profit per order is highest at a {best['label']} discount. Limit discounts above that level.",
            )
        elif corr >= 0.2:
            add(
                "good",
                f"Discounts correlate positively with profit ({corr:.2f})",
                "Discounts seem to drive volume; keep watching margin per product.",
            )
        else:
            add(
                "info",
                f"Discounts show no strong link to profit ({corr:.2f})",
                f"Average profit per order peaks at a {best['label']} discount; test the most efficient discount cap.",
            )
    return out[:7]


def build(f):
    """Menghitung SEMUA angka dashboard untuk satu kombinasi filter f, lalu mengembalikannya sebagai dict (dikirim sebagai JSON).
    Urutan: filter data -> KPI -> tiap grafik -> insight -> gabung jadi payload.
    """
    # Kunci cache = kombinasi filter. tuple bisa dijadikan kunci dict (list tidak bisa),
    # jadi daftar pilihan slicer diubah dulu menjadi tuple yang terurut.
    key = tuple(sorted((k, tuple(sorted(v)) if isinstance(v, list) else v) for k, v in f.items()))
    if key in _cache:
        return _cache[key]
    # Data penuh dari memori (dibaca sekali).
    df = load()
    # d = data setelah difilter. Filter di bawah membuat salinan baru; df asli tidak berubah.
    d = df
    if f["date_from"]:
        d = d[d["order_date"] >= f["date_from"]]
    if f["date_to"]:
        d = d[d["order_date"] < pd.Timestamp(f["date_to"]) + pd.Timedelta(days=1)]
    # Terapkan tiap slicer (pilihan ganda): .isin(daftar) = baris yang nilainya SALAH SATU dari pilihan.
    # Daftar kosong = slicer tidak dipakai (semua data).
    for c in SLICERS:
        if c in d and f[c]:
            d = d[d[c].isin(f[c])]

    # has('city') -> True bila kolom 'city' ada. Dipakai agar CSV tanpa kolom tertentu tidak error.
    has = lambda c: c in d.columns
    # --- KPI ---  .sum() menjumlah kolom; len(d) = jumlah baris; float() mengubah tipe numpy jadi angka biasa.
    rev, prof, n = float(d["revenue"].sum()), float(d["profit"].sum()), len(d)
    # Order dihitung UNIK (nunique) jika ada order_id; kalau tidak, jumlah baris.
    orders = int(d["order_id"].nunique()) if has("order_id") else n
    # t = 6 angka KPI untuk kartu di atas dashboard.
    t = {
        "revenue": rev,
        "profit": prof,
        "orders": orders,
        "quantity": int(d["quantity"].sum()),
        "profit_margin": prof / rev * 100 if rev else 0,
        "average_order_value": rev / orders if orders else 0,
    }

    # --- Grafik 1: tren bulanan ---  groupby('month') = kelompokkan per bulan;
    # agg(revenue=('revenue','sum')) = hitung SUM revenue dan profit di tiap kelompok.
    mg = d.groupby("month").agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
    # List comprehension: ubah tiap baris hasil (iterrows) jadi dict. round(x, 2) = 2 desimal.
    monthly = [
        {"label": i, "revenue": round(float(r.revenue), 2), "profit": round(float(r.profit), 2)}
        for i, r in mg.iterrows()
    ]

    # --- Grafik 2: profit per kategori ---  observed=True = hanya kategori yang benar-benar muncul.
    cats = None
    if has("category"):
        s = d.groupby("category", observed=True)["profit"].sum().sort_values(ascending=False)
        cats = [{"label": str(i), "profit": round(float(v), 2)} for i, v in s.items()]

    # --- Grafik 3: loyalty vs non-loyalty ---
    loy = None
    if has("loyalty_member"):
        # np.where(kondisi, A, B): jika kondisi benar -> A, selain itu -> B. .isin(...) = nilainya ada di daftar LOYAL_YES?
        grp = np.where(
            d["loyalty_member"].astype(str).str.strip().str.lower().isin(LOYAL_YES),
            "Loyalty Member",
            "Non-Loyalty",
        )
        # reindex = paksa dua kelompok selalu ada & berurutan; fillna(0) = isi 0 bila salah satu kosong.
        g = (
            d.groupby(grp)
            .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
            .reindex(["Loyalty Member", "Non-Loyalty"])
            .fillna(0)
        )
        # nunique() = jumlah pelanggan unik (customer_id) di tiap kelompok.
        cu = d.groupby(grp)["customer_id"].nunique() if has("customer_id") else None
        loy = [
            {
                "label": i,
                "revenue": round(float(r.revenue), 2),
                "profit": round(float(r.profit), 2),
                "customers": int(cu.get(i, 0)) if cu is not None else None,
            }
            for i, r in g.iterrows()
        ]

    # --- Grafik 4: toko berdasarkan profit (10 teratas, ditumpuk per kategori) ---
    stores, store_keys = None, []
    if has("store_name"):
        s = d.groupby("store_name", observed=True)["profit"].sum()
        t["loss_stores"] = int((s < 0).sum())
        t["store_count"] = len(s)
        # nlargest(10) = 10 nilai terbesar.
        top = s.nlargest(10)
        stores = [{"label": str(i), "profit": round(float(v), 2)} for i, v in top.items()]
        if has("category"):  # tumpuk profit per kategori produk
            # Tabel pivot: baris = toko, kolom = kategori. unstack(fill_value=0) memutar kategori jadi kolom (kosong = 0).
            pv = (
                d[d["store_name"].isin(top.index)]
                .groupby(["store_name", "category"], observed=True)["profit"]
                .sum()
                .unstack(fill_value=0)
            )
            store_keys = [str(k) for k in pv.sum().sort_values(ascending=False).index]
            for row in stores:
                r = pv.loc[row["label"]] if row["label"] in pv.index else None
                row["parts"] = [
                    round(float(r[k]), 2) if r is not None else 0 for k in pv.sum().sort_values(ascending=False).index
                ]

    # --- Grafik 5: revenue per kota ---  agg(**agg) = kamus 'agg' dibongkar jadi argumen (** = unpacking).
    cities = None
    if has("city"):
        agg = {"revenue": ("revenue", "sum")}
        if has("country"):
            agg["country"] = ("country", "first")
        g = d.groupby("city", observed=True).agg(**agg).sort_values("revenue", ascending=False).head(80)
        tot = float(d["revenue"].sum()) or 1
        cities = [
            {
                "label": str(name),
                "country": str(r["country"]) if "country" in g else None,
                "revenue": round(float(r.revenue), 2),
                "share": round(float(r.revenue) / tot * 100, 2),
            }
            for name, r in g.iterrows()
        ]

    # --- Grafik 6: revenue per kelompok usia ---
    ages = None
    if has("age"):
        a = d.dropna(subset=["age"])
        # pd.cut(nilai, batas, labels) = masukkan tiap usia ke kelompoknya; right=False = batas kiri ikut kelompok.
        s = a.groupby(pd.cut(a["age"], AGE_BINS, labels=AGE_LABELS, right=False), observed=False)["revenue"].sum()
        ages = [{"label": str(i), "revenue": round(float(v), 2)} for i, v in s.items()]

    # --- Grafik 7: revenue per tipe toko (donut) ---
    stypes = None
    if has("store_type"):
        s = d.groupby("store_type", observed=True)["revenue"].sum().sort_values(ascending=False)
        tot = float(s.sum()) or 1
        stypes = [
            {"label": str(i), "revenue": round(float(v), 2), "share": round(float(v) / tot * 100, 2)}
            for i, v in s.items()
        ]

    # --- Grafik 8: diskon vs profit (batang total profit + garis rata-rata profit) ---
    disc, corr = None, None
    if has("discount"):
        dd = d.dropna(subset=["discount"])
        if len(dd):
            xs = dd["discount"]
            # Jika diskon berupa pecahan (0.1) ubah ke persen (10). round(4) menghindari selisih desimal.
            pc = (xs * (100 if xs.max() <= 1 else 1)).round(4)
            # Level diskon sedikit -> pakai nilai aslinya; banyak -> kelompokkan per rentang.
            if pc.nunique() <= 25:  # level diskon tidak terlalu banyak: tampilkan tiap level apa adanya
                # f'{v:g}%' = format ringkas (10.0 -> '10') + tanda %.
                stage = pc.map(lambda v: f"{v:g}%")
            else:  # level banyak: kelompokkan per rentang
                stage = pd.cut(pc, [-1, 0, 10, 20, 30, 1e9], labels=["0%", "0-10%", "10-20%", "20-30%", ">30%"]).astype(
                    str
                )
            # size = jumlah baris (transaksi); mean = rata-rata profit per transaksi.
            g = dd.groupby(stage.values).agg(
                profit=("profit", "sum"),
                revenue=("revenue", "sum"),
                orders=("profit", "size"),
                avg=("profit", "mean"),
            )
            disc = [
                {
                    "label": str(i),
                    "profit": round(float(r.profit), 2),
                    "revenue": round(float(r.revenue), 2),
                    "orders": int(r.orders),
                    "avg": round(float(r.avg), 2),
                    "margin": round(float(r.profit / r.revenue * 100), 2) if r.revenue else 0,
                }
                for i, r in g.iterrows()
            ]
            # Urutkan dari diskon terkecil ke terbesar (menjadi sumbu X grafik batang + garis).
            # Label rentang (mis. '0-10%') diurutkan lewat band_order; nilai asli (mis. '10%') diurutkan menurut angkanya.
            band_order = {"0%": 0, "0-10%": 1, "10-20%": 2, "20-30%": 3, ">30%": 4}
            disc.sort(
                key=lambda r: band_order[r["label"]] if r["label"] in band_order else float(r["label"].rstrip("%"))
            )
            # corr = korelasi Pearson diskon vs profit (-1 s.d. 1). pd.isna(c) -> None bila tidak bisa dihitung.
            c = xs.corr(dd["profit"])
            corr = None if pd.isna(c) else round(float(c), 3)

    # Pilihan dropdown diambil dari data PENUH (df), bukan data terfilter, agar pilihan tidak ikut menyempit.
    def opts(c):
        return sorted(df[c].cat.categories.tolist()) if c in df else None

    # payload = seluruh data yang dikirim ke browser dalam bentuk JSON.
    payload = {
        "totals": t,
        "monthly": monthly,
        "categories": cats,
        "loyalty": loy,
        "stores": stores,
        "store_keys": store_keys,
        "cities": cities,
        "ages": ages,
        "store_types": stypes,
        "discount": disc,
        "discount_corr": corr,
        "insights": make_insights(
            t,
            cats or [],
            loy or [],
            stores or [],
            stypes or [],
            ages or [],
            cities or [],
            disc,
            corr,
            monthly,
        ),
        "options": {c: opts(c) for c in SLICERS},
        "meta": {
            "date_min": _meta["date_min"],
            "date_max": _meta["date_max"],
            "dropped": _meta["dropped"],
            "server_version": SERVER_VERSION,
            "is_sample": "sample" in DATA_FILE.name,
        },
    }
    # Bersihkan NaN agar JSON valid.
    payload = clean(payload)
    if len(_cache) >= 64:  # batasi cache agar memori tidak membengkak
        _cache.pop(next(iter(_cache)))
    _cache[key] = payload
    return payload


class Handler(BaseHTTPRequestHandler):
    """Menangani permintaan dari browser: '/' -> halaman HTML, '/api/dashboard' -> data JSON."""

    def do_GET(self):
        """Dipanggil otomatis tiap browser mengirim permintaan GET."""
        # urlparse memecah alamat: .path = '/api/dashboard', .query = 'category=Dark&city=Paris'.
        req = urlparse(self.path)
        if req.path == "/api/dashboard":
            # parse_qs: ubah query string jadi dict, mis. {'category': ['Dark']}.
            q = parse_qs(req.query)
            # Tanggal: satu nilai (elemen pertama). Slicer: SEMUA nilai yang dikirim, mis. ?category=Dark&category=Milk.
            # Nilai kosong atau 'all' diabaikan (artinya tanpa filter).
            f = {k: q.get(k, [""])[0] for k in ("date_from", "date_to")}
            f.update({k: [v for v in q.get(k, []) if v and v.lower() != "all"] for k in SLICERS})
            try:
                # try/except: bila ada error di perhitungan, kirim pesan error ke browser (tampil di banner) alih-alih server mati.
                self.send_json(200, build(f))
            except Exception as e:
                self.send_json(500, {"error": f"{type(e).__name__}: {e}"})
        elif req.path in ("/", "/index.html"):
            try:
                self.send_bytes(200, (ROOT / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            except OSError as e:
                self.send_json(500, {"error": str(e)})
        else:
            self.send_error(404)

    def send_bytes(self, status, content, ctype):
        """Kirim respons HTTP: kode status, header (jenis isi, panjang, tanpa cache), lalu isinya."""
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, payload):
        """Ubah dict Python -> teks JSON -> bytes UTF-8, lalu kirim. ensure_ascii=False = huruf non-ASCII tetap utuh."""
        self.send_bytes(
            status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8"
        )

    def log_message(self, fmt, *args):
        """Cetak satu baris log per permintaan di terminal."""
        print("%s - %s" % (self.address_string(), fmt % args))


def main():
    """Titik awal program: cek file, baca data, nyalakan server."""
    if DATA_FILE is None:
        raise FileNotFoundError(
            "File data tidak ditemukan. Letakkan sales_data_cleaned.csv (atau .csv.gz / sales_sample.csv.gz) "
            "di folder yang sama dengan dashboard_server.py. Lihat README.md."
        )
    print(f"File data: {DATA_FILE.name}" + ("  [CONTOH DATA - bukan data lengkap]" if "sample" in DATA_FILE.name else ""))
    print("Membaca CSV... (data besar bisa butuh beberapa detik)")
    load()
    print(f"Baris dibuang karena tanggal/angka tidak valid: {_meta['dropped']}")
    for line in _meta["diag"]:
        print("[cek data]", line)
    print("Kolom opsional tidak ditemukan:", sorted(WANT - set(_meta["available"])))
    # ThreadingHTTPServer = tiap permintaan dilayani thread sendiri, jadi beberapa filter bisa diproses bersamaan.
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Server versi {SERVER_VERSION} (slicer pilihan ganda, insight bahasa Inggris)")
    print(f"Dashboard tersedia di http://{HOST}:{PORT}  (Ctrl+C untuk berhenti)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dashboard dihentikan.")
    # finally selalu dijalankan (juga saat Ctrl+C): tutup server dengan bersih.
    finally:
        server.server_close()


# Hanya jalan bila file dijalankan langsung (python dashboard_server.py), tidak saat di-import.
if __name__ == "__main__":
    main()
