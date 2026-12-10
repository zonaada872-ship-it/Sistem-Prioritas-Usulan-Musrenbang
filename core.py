
"""Modul pengolahan dan K-Means Sistem Prioritas Usulan Musrenbang."""

import io
import re
import numpy as np
import pandas as pd

from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score


LABEL_URUT = [
    "Prioritas Tinggi",
    "Prioritas Sedang",
    "Prioritas Rendah"
]

KATEGORI_BIDANG = [
    "Infrastruktur",
    "Sosial",
    "Ekonomi"
]

N_INIT_DEFAULT = 10
RANDOM_STATE_DEFAULT = 42
ALPHA = 0.05

BOBOT_FREKUENSI = 0.6
BOBOT_ANGGARAN = 0.4


# ============================================================
# 1. 16 JENIS KEGIATAN SESUAI TABEL 4.9 SKRIPSI
# ============================================================

KATA_JENIS_KEGIATAN = {

    "Drainase & saluran air": [
        "drainase", "saluran air", "saluran buang",
        "gorong", "selokan", "pintu air",
        "sumur resapan", "normalisasi tabek"
    ],

    "Jalan, trotoar & jembatan": [
        "trotoar", "jembatan", "pedestrian",
        "pengaspalan", "paving", "speed bump",
        "jalan lingkungan", "jalan"
    ],

    "Karang taruna, seni & budaya": [
        "karang taruna", "tambua", "tambuo",
        "talempong", "tansa", "randai", "randal",
        "silek", "silat", "seni", "budaya",
        "mural", "alat musik", "baju tradisional",
        "perlengkapan kesenian"
    ],

    "PKK & lembaga kemasyarakatan": [
        "pkk", "lpm", "dasawisma", "bkmt",
        "lembaga kemasyarakatan", "bundo kanduang",
        "plang merek rt", "plang merk rt",
        "stempel rt", "container box"
    ],

    "CCTV & keamanan": [
        "cctv", "keamanan", "pos kamling",
        "pos ronda", "siskamling"
    ],

    "Posyandu, kesehatan & stunting": [
        "posyandu", "posbindu", "kesehatan",
        "stunting", "puskesmas"
    ],

    "Keagamaan & jenazah": [
        "keagamaan", "masjid", "mushalla",
        "mushola", "jenazah", "pemakaman",
        "qori", "mtq", "mdta"
    ],

    "Pelatihan UMKM & keterampilan": [
        "umkm", "ukm", "keterampilan",
        "kewirausahaan", "pelatihan",
        "tata boga", "menjahit"
    ],

    "Dam & dinding penahan tebing": [
        "dinding penahan", "penahan tebing",
        "talud", "dam", "ngarai"
    ],

    "Pendidikan & PAUD": [
        "pendidikan", "paud", "sekolah",
        "sdn", "sd ", "taman kanak",
        "rumah tahfiz", "pengeboran sumur di sd",
        "pagar pengaman di lantai"
    ],

    "Air bersih, lingkungan & mitigasi": [
        "air bersih", "pdam", "pipa air",
        "sumur bor", "lingkungan", "sampah",
        "mitigasi", "sanitasi", "penghijauan"
    ],

    "Pertanian, irigasi & peternakan": [
        "jalan usaha tani", "jut", "pertanian",
        "irigasi", "peternakan", "ternak",
        "pupuk", "budidaya", "anggrek",
        "kelompok tani", "gapoktan"
    ],

    "Sarana kantor & gedung": [
        "sarana kantor", "kantor", "gedung",
        "bangunan", "balai warga",
        "gedung serba guna", "gapura"
    ],

    "Olahraga & pemuda": [
        "olahraga", "pemuda",
        "lapangan olahraga", "generasi muda"
    ],

    "Pariwisata": [
        "pariwisata", "wisata", "pokdarwis"
    ],

    "Bantuan sosial": [
        "bantuan sosial", "bansos", "sembako"
    ]
}


# Kata kunci ekonomi untuk klasifikasi bidang Non-Fisik.
KATA_EKONOMI = [
    "umkm", "ukm", "usaha", "pertanian",
    "peternakan", "pariwisata", "wisata",
    "perdagangan", "kewirausahaan",
    "jalan usaha tani", "irigasi",
    "kelompok tani", "gapoktan",
    "budidaya", "pelatihan keterampilan"
]


# ============================================================
# 2. UTILITAS
# ============================================================

def normalisasi_teks(x):

    if x is None or pd.isna(x):
        return ""

    x = str(x).lower().replace("\n", " ")

    x = re.sub(
        r"[^a-z0-9\s]",
        " ",
        x
    )

    return re.sub(r"\s+", " ", x).strip()


def ke_angka(x):

    if x is None or pd.isna(x):
        return np.nan

    if isinstance(
        x,
        (int, float, np.integer, np.floating)
    ):
        return float(x)

    s = (
        str(x)
        .strip()
        .lower()
        .replace("rp", "")
        .replace(" ", "")
    )

    if s in ("", "-", "nan", "none"):
        return np.nan

    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")

    elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")

    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")

    elif "," in s:
        s = s.replace(",", ".")

    try:
        return float(s)
    except ValueError:
        return np.nan


def minmax(s):

    s = pd.Series(s, dtype=float)

    if s.empty:
        return s

    if s.isna().any():
        raise ValueError(
            "Masih terdapat nilai kosong pada fitur numerik."
        )

    lo, hi = s.min(), s.max()

    if hi == lo:
        return pd.Series(0.0, index=s.index)

    return (s - lo) / (hi - lo)


# ============================================================
# 3. KLASIFIKASI JENIS KEGIATAN
# ============================================================

def tetapkan_jenis_kegiatan(uraian):
    """
    Mengelompokkan jenis kegiatan berdasarkan kata kunci
    pada uraian usulan, sesuai metode skripsi.
    """

    teks = normalisasi_teks(uraian)

    for kategori, kata_kunci in KATA_JENIS_KEGIATAN.items():

        for kata in sorted(
            kata_kunci,
            key=len,
            reverse=True
        ):

            pola = (
                r"(?<![a-z0-9])"
                + re.escape(normalisasi_teks(kata))
                + r"(?![a-z0-9])"
            )

            if re.search(pola, teks):
                return kategori

    return "Belum terklasifikasi"


# ============================================================
# 4. KLASIFIKASI JENIS BIDANG
# ============================================================

def tetapkan_jenis_bidang(df):

    hasil = []
    perlu_review = []

    for r in df.itertuples(index=False):

        bidang = normalisasi_teks(
            getattr(r, "Bidang", "")
        )

        uraian = normalisasi_teks(
            getattr(r, "Uraian", "")
        )

        skpd = normalisasi_teks(
            getattr(r, "SKPD", "")
        )

        asal = normalisasi_teks(
            getattr(r, "JenisBidangAsal", "")
        )

        # Bidang Fisik otomatis Infrastruktur.
        if (
            "infrastruktur" in asal
            or (
                "fisik" in bidang
                and "non" not in bidang
            )
        ):

            hasil.append("Infrastruktur")
            perlu_review.append(False)
            continue

        if "sosial" in asal:

            hasil.append("Sosial")
            perlu_review.append(False)
            continue

        if "ekonomi" in asal:

            hasil.append("Ekonomi")
            perlu_review.append(False)
            continue

        teks = f"{uraian} {skpd}"

        cocok = any(
            re.search(
                r"(?<![a-z0-9])"
                + re.escape(k)
                + r"(?![a-z0-9])",
                teks
            )
            for k in KATA_EKONOMI
        )

        # SKPD ekonomi sebagai petunjuk tambahan.
        cocok = cocok or any(
            k in skpd
            for k in [
                "dpp",
                "dispar",
                "disperindag",
                "diskop",
                "koperasi",
                "dinas pertanian",
                "dinas pariwisata",
                "perdagangan"
            ]
        )

        if "non fisik" in bidang or "nonfisik" in bidang:

            hasil.append(
                "Ekonomi" if cocok else "Sosial"
            )

            # Tetap perlu verifikasi staf perencana.
            perlu_review.append(True)

        else:

            hasil.append("Belum terklasifikasi")
            perlu_review.append(True)

    return (
        pd.Series(hasil, index=df.index),
        pd.Series(perlu_review, index=df.index)
    )


# ============================================================
# 5. STANDARISASI DATA
# ============================================================

def standarkan(
    df,
    m=None,
    tahun_default=None,
    pakai_sheet=False,
    kec_map=None
):

    d = df.copy().reset_index(drop=True)

    aliases = {

        "Kelurahan": [
            "Kelurahan", "kelurahan"
        ],

        "Kecamatan": [
            "Kecamatan", "kecamatan"
        ],

        "Bidang": [
            "Bidang", "bidang"
        ],

        "SKPD": [
            "SKPD", "SKPD Pelaksana"
        ],

        "SubKegiatan": [
            "SubKegiatan", "Sub Kegiatan"
        ],

        "Uraian": [
            "Uraian", "Usulan Kegiatan Prioritas"
        ],

        "Lokasi": [
            "Lokasi"
        ],

        "Pagu": [
            "Pagu", "Estimasi Pagu"
        ],

        "Verifikasi": [
            "Verifikasi", "Anggaran (Rp)"
        ],

        "Rasionalisasi": [
            "Rasionalisasi"
        ],

        "Indikator": [
            "Indikator"
        ],

        "Catatan": [
            "Catatan"
        ],

        "Tahun": [
            "Tahun"
        ]
    }

    out = pd.DataFrame(index=d.index)

    for target, choices in aliases.items():

        col = next(
            (c for c in choices if c in d.columns),
            None
        )

        out[target] = (
            d[col] if col else np.nan
        )

    if (
        out["Kelurahan"].isna().all()
        and pakai_sheet
        and "_Sheet" in d
    ):

        out["Kelurahan"] = d["_Sheet"]

    kolom_teks = [
        "Kelurahan",
        "Kecamatan",
        "Bidang",
        "SKPD",
        "SubKegiatan",
        "Uraian",
        "Lokasi",
        "Rasionalisasi",
        "Indikator",
        "Catatan"
    ]

    for c in kolom_teks:

        out[c] = out[c].map(
            lambda x: (
                re.sub(r"\s+", " ", str(x)).strip()
                if pd.notna(x) and str(x).strip()
                else np.nan
            )
        )

    out["Pagu"] = out["Pagu"].map(ke_angka)
    out["Verifikasi"] = out["Verifikasi"].map(ke_angka)

    out["Tahun"] = (
        pd.to_numeric(
            out["Tahun"],
            errors="coerce"
        )
        .fillna(tahun_default or 2025)
        .astype(int)
    )

    if kec_map:

        out["Kecamatan"] = out["Kecamatan"].fillna(
            out["Kelurahan"].map(kec_map)
        )

    out["Kelurahan"] = out["Kelurahan"].str.title()

    out["JenisBidang"], out["PerluVerifikasiBidang"] = (
        tetapkan_jenis_bidang(out)
    )

    out["JenisKegiatan"] = (
        out["Uraian"].map(tetapkan_jenis_kegiatan)
    )

    out["StatusVerifikasi"] = np.nan

    return out


# ============================================================
# 6. PRA-PEMROSESAN DATA
# ============================================================

def praproses(
    utama,
    pendukung=None,
    tahun_utama=None,
    metode_pencilan="log",
    n_baris_dihapus_awal=0
):

    d = utama.copy()

    if tahun_utama is not None:

        d = d[
            d["Tahun"] == int(tahun_utama)
        ].copy()

    d = d.reset_index(drop=True)

    if d.empty:

        raise ValueError(
            f"Tidak ada data untuk tahun {tahun_utama}."
        )

    log = []

    def catat(tahap, awal, akhir, keterangan):

        log.append({
            "Tahap": tahap,
            "Jumlah Data Sebelum": awal,
            "Jumlah Data Sesudah": akhir,
            "Keterangan": keterangan
        })

    catat(
        "Data awal",
        len(d) + n_baris_dihapus_awal,
        len(d),
        f"{n_baris_dihapus_awal} baris dibuang saat pembacaan"
    )

    # Pembersihan atribut kategorikal.
    awal = len(d)

    d = d.dropna(
        subset=["Kelurahan", "JenisBidang"]
    ).copy()

    d = d[
        d["JenisBidang"].isin(KATEGORI_BIDANG)
    ].copy()

    catat(
        "Pembersihan atribut kategorikal",
        awal,
        len(d),
        "Kelurahan atau jenis bidang kosong/tidak dikenal"
    )

    # Estimasi Pagu -> Verifikasi SKPD -> Median.
    pagu = d["Pagu"].where(d["Pagu"] > 0)
    verif = d["Verifikasi"].where(
        d["Verifikasi"] > 0
    )

    anggaran = pagu.fillna(verif)

    n_verif = int(
        (pagu.isna() & verif.notna()).sum()
    )

    median = (
        float(anggaran.dropna().median())
        if anggaran.notna().any()
        else 0.0
    )

    n_median = int(anggaran.isna().sum())

    d["Anggaran"] = (
        anggaran.fillna(median).astype(float)
    )

    catat(
        "Penggunaan anggaran verifikasi",
        len(d),
        len(d),
        f"{n_verif} usulan memakai anggaran verifikasi"
    )

    catat(
        "Pengisian median",
        len(d),
        len(d),
        f"{n_median} usulan memakai median"
    )

    # Penghapusan duplikat identik.
    awal = len(d)

    d = d.drop_duplicates(
        subset=[
            "Kelurahan",
            "Bidang",
            "SKPD",
            "SubKegiatan",
            "Uraian",
            "Anggaran"
        ]
    ).reset_index(drop=True)

    catat(
        "Penghapusan duplikat identik",
        awal,
        len(d),
        "Duplikat persis dihapus"
    )

    if len(d) < 3:

        raise ValueError(
            "Data bersih kurang dari 3 baris; "
            "K-Means 3 klaster tidak dapat dijalankan."
        )

    # Frekuensi = jumlah kelurahan berbeda
    # yang mengusulkan jenis kegiatan sama.
    frek = (
        d.groupby("JenisKegiatan")["Kelurahan"]
        .nunique()
    )

    d["Frekuensi"] = (
        d["JenisKegiatan"]
        .map(frek)
        .astype(float)
    )

    d.loc[
        d["JenisKegiatan"] == "Belum terklasifikasi",
        "Frekuensi"
    ] = 1.0

    # Intensitas lokasi = jumlah usulan per kelurahan.
    d["Lokasi"] = (
        d.groupby("Kelurahan")["Kelurahan"]
        .transform("size")
        .astype(float)
    )

    # Pemeriksaan pencilan IQR.
    q1, q3 = d["Anggaran"].quantile([0.25, 0.75])

    iqr = q3 - q1

    bawah = q1 - 1.5 * iqr
    atas = q3 + 1.5 * iqr

    n_out = int(
        (
            (d["Anggaran"] < bawah)
            | (d["Anggaran"] > atas)
        ).sum()
    )

    # Transformasi anggaran.
    if metode_pencilan == "log":

        d["Anggaran_olah"] = np.log10(
            d["Anggaran"].clip(lower=1)
        )

    elif metode_pencilan == "cap":

        d["Anggaran_olah"] = d["Anggaran"].clip(
            lower=max(0, bawah),
            upper=atas
        )

    else:

        d["Anggaran_olah"] = d["Anggaran"]

    # Enam variabel masukan K-Means.
    X = pd.DataFrame(index=d.index)

    X["Anggaran_norm"] = minmax(
        d["Anggaran_olah"]
    )

    # One-hot encoding jenis bidang.
    for k in KATEGORI_BIDANG:

        X[k] = (
            d["JenisBidang"] == k
        ).astype(float)

    X["Lokasi_norm"] = minmax(d["Lokasi"])
    X["Frekuensi_norm"] = minmax(d["Frekuensi"])

    catat(
        "Data akhir clustering",
        len(d),
        len(d),
        "Enam variabel: anggaran, 3 dummy jenis bidang, intensitas lokasi, frekuensi"
    )

    kolom = [
        "Kelurahan",
        "Kecamatan",
        "Bidang",
        "Lokasi",
        "SKPD",
        "SubKegiatan",
        "Indikator",
        "Uraian",
        "JenisBidang",
        "JenisKegiatan",
        "PerluVerifikasiBidang",
        "Pagu",
        "Verifikasi",
        "Anggaran",
        "Frekuensi",
        "Anggaran_olah",
        "Catatan"
    ]

    for c in kolom:

        if c not in d.columns:
            d[c] = np.nan

    info = {
        "n_pencilan": n_out,
        "q1": q1,
        "q3": q3,
        "batas_bawah": bawah,
        "batas_atas": atas,
        "median_anggaran": median,
        "n_verifikasi": n_verif,
        "n_median": n_median,
        "n_belum_jenis_kegiatan": int(
            (
                d["JenisKegiatan"]
                == "Belum terklasifikasi"
            ).sum()
        ),
        "n_review_bidang": int(
            d["PerluVerifikasiBidang"].sum()
        )
    }

    return {
        "data": d[kolom].reset_index(drop=True),
        "X": X.reset_index(drop=True),
        "log": pd.DataFrame(log),
        "info": info
    }


# ============================================================
# 7. STATISTIK DESKRIPTIF
# ============================================================

def karakteristik(data):

    statistik = pd.DataFrame([

        {
            "Atribut": "Nilai Anggaran",
            "Rata-rata": data.Anggaran.mean(),
            "Median": data.Anggaran.median(),
            "Minimum": data.Anggaran.min(),
            "Maksimum": data.Anggaran.max(),
            "Simpangan Baku": data.Anggaran.std()
        },

        {
            "Atribut": "Frekuensi Pengulangan",
            "Rata-rata": data.Frekuensi.mean(),
            "Median": data.Frekuensi.median(),
            "Minimum": data.Frekuensi.min(),
            "Maksimum": data.Frekuensi.max(),
            "Simpangan Baku": data.Frekuensi.std()
        }
    ])

    bidang = (
        data.JenisBidang
        .value_counts()
        .reindex(KATEGORI_BIDANG, fill_value=0)
        .rename_axis("Jenis Bidang")
        .reset_index(name="Jumlah Usulan")
    )

    bidang["Persentase (%)"] = (
        bidang["Jumlah Usulan"]
        / max(1, bidang["Jumlah Usulan"].sum())
        * 100
    )

    kegiatan = (
        data.groupby("JenisKegiatan", dropna=False)
        .agg(
            Usulan=("Uraian", "size"),
            Kelurahan=("Kelurahan", "nunique"),
            TotalAnggaran=("Anggaran", "sum")
        )
        .reset_index()
        .sort_values("Usulan", ascending=False)
    )

    kec = (
        data.groupby("Kecamatan", dropna=False)
        .agg(
            **{
                "Jumlah Kelurahan": ("Kelurahan", "nunique"),
                "Jumlah Usulan": ("Kelurahan", "size")
            }
        )
        .reset_index()
    )

    kel = (
        data.groupby("Kelurahan")
        .size()
        .rename("Jumlah Usulan")
        .reset_index()
    )

    return {
        "statistik": statistik,
        "bidang": bidang,
        "kegiatan": kegiatan,
        "kecamatan": kec,
        "kelurahan": kel
    }


# ============================================================
# 8. EVALUASI JUMLAH KLASTER
# ============================================================

def evaluasi_k(
    X,
    k_min=2,
    k_max=10,
    n_init=10,
    random_state=42
):

    rows = []

    for k in range(
        k_min,
        min(k_max, len(X) - 1) + 1
    ):

        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=n_init,
            random_state=random_state,
            max_iter=300
        )

        labels = model.fit_predict(X)

        if len(np.unique(labels)) < 2:
            continue

        rows.append({

            "k": k,

            "WCSS": model.inertia_,

            "Silhouette Score": silhouette_score(
                X,
                labels
            ),

            "DBI": davies_bouldin_score(
                X,
                labels
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# 9. K-MEANS
# ============================================================

def jalankan_kmeans(
    X,
    k=3,
    n_init=10,
    random_state=42
):

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        random_state=random_state,
        max_iter=300
    )

    return model, model.fit_predict(X)


# ============================================================
# 10. SKOR DAN LABEL PRIORITAS
# ============================================================

def beri_label(
    data,
    X,
    labels,
    w1=0.6,
    w2=0.4
):

    d = data.copy()

    d["Klaster"] = np.asarray(labels) + 1

    frek = (
        d.groupby("Klaster")["Frekuensi"]
        .mean()
    )

    anggaran = (
        d.groupby("Klaster")["Anggaran"]
        .mean()
    )

    frek_norm = minmax(frek)

    anggaran_norm = 1 - minmax(anggaran)

    skor = (
        w1 * frek_norm
        + w2 * anggaran_norm
    )

    urut = list(
        skor.sort_values(ascending=False).index
    )

    if len(urut) != 3:

        raise ValueError(
            "Model harus menghasilkan tepat 3 klaster."
        )

    label_map = {
        urut[0]: LABEL_URUT[0],
        urut[1]: LABEL_URUT[1],
        urut[2]: LABEL_URUT[2]
    }

    d["Skor Prioritas"] = d.Klaster.map(skor)

    d["Label Prioritas"] = (
        d.Klaster.map(label_map)
    )

    rows = []

    for rank, k in enumerate(urut, 1):

        s = d[d.Klaster == k]

        rows.append({

            "Klaster": int(k),

            "Jumlah Usulan": len(s),

            "Rata-rata Anggaran (Rp)": (
                s.Anggaran.mean()
            ),

            "Rata-rata Frekuensi": (
                s.Frekuensi.mean()
            ),

            "Infrastruktur (%)": (
                (s.JenisBidang == "Infrastruktur").mean()
                * 100
            ),

            "Sosial (%)": (
                (s.JenisBidang == "Sosial").mean()
                * 100
            ),

            "Ekonomi (%)": (
                (s.JenisBidang == "Ekonomi").mean()
                * 100
            ),

            "Skor Prioritas": skor[k],

            "Peringkat": rank,

            "Label Prioritas": label_map[k]
        })

    return (
        d,
        pd.DataFrame(rows),
        {
            "bobot_frekuensi": w1,
            "bobot_anggaran": w2
        }
    )


# ============================================================
# 11. PCA
# ============================================================

def koordinat_pca(X):

    p = PCA(n_components=2)

    xy = p.fit_transform(X)

    koordinat = pd.DataFrame(
        xy,
        columns=["PC1", "PC2"],
        index=X.index
    )

    return koordinat, p.explained_variance_ratio_


# ============================================================
# 12. HIPOTESIS 1
# ============================================================

def uji_h1(
    tabel_k,
    k=3,
    ambang=0.5
):

    b = tabel_k[tabel_k.k == k]

    if b.empty:

        return {
            "tersedia": False,
            "keputusan": "Tidak dapat diuji"
        }

    r = b.iloc[0]

    db_lain = tabel_k[
        tabel_k.k != k
    ].DBI

    sil = float(r["Silhouette Score"])
    dbi = float(r.DBI)

    ok = (
        sil > ambang
        and (
            db_lain.empty
            or dbi < db_lain.min()
        )
    )

    return {
        "tersedia": True,
        "k": k,
        "silhouette": sil,
        "dbi": dbi,
        "keputusan": (
            "Didukung" if ok else "Tidak didukung"
        )
    }


# ============================================================
# 13. HIPOTESIS 2
# ============================================================

def uji_h2(d, alpha=0.05):

    rows = []
    normalitas = []
    posthoc = {}

    labels = [
        x for x in LABEL_URUT
        if x in d["Label Prioritas"].unique()
    ]

    for nama, col in [
        ("Nilai anggaran", "Anggaran"),
        ("Frekuensi pengulangan", "Frekuensi")
    ]:

        groups = [
            d.loc[
                d["Label Prioritas"] == label,
                col
            ].dropna().astype(float).values
            for label in labels
        ]

        normal = True

        for lab, v in zip(labels, groups):

            if len(v) >= 3 and len(np.unique(v)) > 1:

                w, p = stats.shapiro(v[:5000])

            else:

                w, p = np.nan, np.nan

            normalitas.append({

                "Atribut": nama,

                "Klaster": lab,

                "W": w,

                "p-value": p,

                "Keterangan": (
                    "Normal"
                    if pd.notna(p) and p > alpha
                    else "Tidak normal"
                )
            })

            if pd.isna(p) or p <= alpha:
                normal = False

        if (
            len(groups) >= 2
            and all(len(g) > 0 for g in groups)
        ):

            test = (
                stats.f_oneway(*groups)
                if normal
                else stats.kruskal(*groups)
            )

            rows.append({

                "Atribut": nama,

                "Uji": (
                    "ANOVA"
                    if normal
                    else "Kruskal-Wallis"
                ),

                "Statistik": float(test.statistic),

                "p-value": float(test.pvalue),

                "Keputusan": (
                    "Signifikan"
                    if test.pvalue < alpha
                    else "Tidak signifikan"
                )
            })

            if test.pvalue < alpha and len(labels) > 2:

                pairs = []

                m = len(labels) * (len(labels) - 1) // 2

                for i in range(len(labels)):

                    for j in range(i + 1, len(labels)):

                        _, p = stats.mannwhitneyu(
                            groups[i],
                            groups[j],
                            alternative="two-sided"
                        )

                        pairs.append({

                            "Pasangan": (
                                f"{labels[i]} vs {labels[j]}"
                            ),

                            "p Bonferroni": min(
                                float(p) * m,
                                1
                            )
                        })

                posthoc[nama] = pd.DataFrame(pairs)

    # Uji komposisi jenis bidang.
    ct = pd.crosstab(
        d["Label Prioritas"],
        d["JenisBidang"]
    ).reindex(
        index=labels,
        columns=KATEGORI_BIDANG,
        fill_value=0
    )

    t = ct.loc[:, ct.sum(axis=0) > 0]

    if t.shape[0] >= 2 and t.shape[1] >= 2:

        chi = stats.chi2_contingency(t)

        rows.append({

            "Atribut": "Komposisi jenis bidang",

            "Uji": "Chi-square",

            "Statistik": float(chi.statistic),

            "p-value": float(chi.pvalue),

            "Keputusan": (
                "Signifikan"
                if chi.pvalue < alpha
                else "Tidak signifikan"
            )
        })

    tab = pd.DataFrame(rows)

    n = (
        int((tab.Keputusan == "Signifikan").sum())
        if not tab.empty
        else 0
    )

    keputusan = (
        "Didukung"
        if n == len(tab) and len(tab) == 3
        else "Didukung sebagian"
        if n
        else "Tidak didukung"
    )

    return {

        "normalitas": pd.DataFrame(normalitas),

        "uji": tab,

        "posthoc": posthoc,

        "kontingensi": ct,

        "keputusan": keputusan
    }


# ============================================================
# 14. REKAP HIPOTESIS
# ============================================================

def rekap_hipotesis(
    h1=None,
    h2=None,
    h3=None
):

    rows = []

    if h1 and h1.get("tersedia"):

        rows.append({

            "Hipotesis": "H1",

            "Hasil": (
                f"Silhouette={h1['silhouette']:.4f}; "
                f"DBI={h1['dbi']:.4f}"
            ),

            "Keputusan": h1["keputusan"]
        })

    if h2:

        rows.append({

            "Hipotesis": "H2",

            "Hasil": h2["uji"].to_string(index=False),

            "Keputusan": h2["keputusan"]
        })

    if h3:

        rows.append({

            "Hipotesis": "H3",

            "Hasil": (
                "Data realisasi terpisah tidak tersedia."
            ),

            "Keputusan": "Tidak diuji"
        })

    return pd.DataFrame(rows)


# ============================================================
# 15. TABEL LAPORAN
# ============================================================

def tabel_laporan(hasil):

    d = hasil.sort_values(
        ["Skor Prioritas", "Frekuensi"],
        ascending=[False, False]
    ).copy()

    d.insert(
        0,
        "No",
        range(1, len(d) + 1)
    )

    return d


# ============================================================
# 16. EKSPOR LAPORAN EXCEL
# ============================================================

def buat_laporan_excel(
    hasil,
    tabel_klaster,
    tabel_k,
    rek,
    parameter,
    karakter=None
):

    buf = io.BytesIO()

    with pd.ExcelWriter(
        buf,
        engine="xlsxwriter"
    ) as writer:

        tabel_laporan(hasil).to_excel(
            writer,
            sheet_name="Laporan Prioritas",
            index=False
        )

        tabel_klaster.to_excel(
            writer,
            sheet_name="Ringkasan Klaster",
            index=False
        )

        tabel_k.to_excel(
            writer,
            sheet_name="Evaluasi k",
            index=False
        )

        rek.to_excel(
            writer,
            sheet_name="Uji Hipotesis",
            index=False
        )

        if karakter:

            for nama, df in karakter.items():

                df.to_excel(
                    writer,
                    sheet_name=str(nama)[:31],
                    index=False
                )

        pd.DataFrame(
            list(parameter.items()),
            columns=["Parameter", "Nilai"]
        ).to_excel(
            writer,
            sheet_name="Parameter",
            index=False
        )

        for ws in writer.sheets.values():

            ws.freeze_panes(1, 0)
            ws.set_column(0, 25, 22)

    return buf.getvalue()
