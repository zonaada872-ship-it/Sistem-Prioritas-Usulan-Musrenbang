
"""Aplikasi Sistem Prioritas Usulan Musrenbang Kota Bukittinggi."""

import io
import re
import difflib
import base64
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import core


# ============================================================
# 1. KONFIGURASI
# ============================================================

st.set_page_config(
    page_title="Sistem Prioritas Musrenbang Bukittinggi",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

LOGO = next(
    (
        p for p in [
            BASE_DIR / "Logo-Kota-Bukittinggi.png",
            BASE_DIR / "Logo-Kota-Bukittinggi.jpg",
            BASE_DIR / "Logo-Kota-Bukittinggi.jpeg",
            BASE_DIR / "Logo-Kota-Bukittinggi.webp"
        ]
        if p.exists()
    ),
    None
)

WARNA = {
    "Prioritas Tinggi": "#1E7B4F",
    "Prioritas Sedang": "#D39A1F",
    "Prioritas Rendah": "#B3414B"
}

INK = "#1F1A1D"
MAROON = "#6B1A2E"


# ============================================================
# 2. DESAIN WEBSITE PREMIUM
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    color-scheme: light;
    --maroon: #681B32;
    --maroon-dark: #3F1021;
    --maroon-deep: #2D0B18;
    --maroon-soft: #F7EDF0;
    --gold: #C99A3A;
    --gold-soft: #F8F0DC;
    --ink: #282329;
    --muted: #77717A;
    --line: #EAE3E6;
    --bg: #F7F6F7;
    --card: #FFFFFF;
    --good: #23845C;
    --warn: #B78320;
    --bad: #B94B59;
}

html, body, .stApp,
.stApp p, .stApp li, .stApp label, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp button, .stApp input, .stApp textarea {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--ink);
}

.stApp p,
.stApp li,
.stApp label,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"] p {
    color: var(--ink);
    line-height: 1.7;
}

.block-container {
    max-width: 1460px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: rgba(247,246,247,.88);
}

#MainMenu, footer {
    visibility: hidden;
}

h1, h2, h3, h4 {
    color: var(--maroon) !important;
    font-weight: 800 !important;
    letter-spacing: -.035em;
}

h3 {
    font-size: 1.22rem !important;
    margin-top: 1.5rem !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}

a {
    color: var(--maroon);
}

hr {
    border-color: var(--line) !important;
    margin: 1.5rem 0 !important;
}

*:focus-visible {
    outline: 3px solid var(--gold) !important;
    outline-offset: 2px;
}


/* ============================================================
   SIDEBAR
============================================================ */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        165deg,
        #35101D 0%,
        #501326 48%,
        #6B1C35 100%
    );
    border-right: 1px solid rgba(201,154,58,.75);
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #FFF9FA !important;
}

section[data-testid="stSidebar"] h3 {
    color: #E9C77F !important;
    font-size: .88rem !important;
    letter-spacing: .08em;
    text-transform: uppercase;
    margin-top: .6rem !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #DCCBD1 !important;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.16) !important;
}

section[data-testid="stSidebar"] img {
    border-radius: 18px;
    padding: 7px;
    background: #fff;
    box-shadow: 0 10px 28px rgba(0,0,0,.18);
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] {
    padding: 10px 13px;
    border-radius: 11px;
    border: 1px solid transparent;
    width: 100%;
    transition: background .18s ease, border-color .18s ease;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
    display: none;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
    background: rgba(255,255,255,.09);
    border-color: rgba(255,255,255,.12);
}

section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
    background: linear-gradient(
        100deg,
        rgba(225,190,113,.22),
        rgba(255,255,255,.08)
    );
    border-color: rgba(225,190,113,.52);
    box-shadow: inset 3px 0 #D5AC59;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] p {
    font-weight: 600;
    font-size: .94rem;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p {
    font-weight: 800;
}


/* ============================================================
   TOMBOL
============================================================ */

.stButton > button,
.stDownloadButton > button,
[data-testid="stFileUploaderDropzone"] button {
    background: #fff;
    color: var(--maroon) !important;
    border: 1px solid #D9C8CE;
    border-radius: 11px;
    font-weight: 700;
    min-height: 44px;
    padding: .55rem 1rem;
    box-shadow: 0 3px 10px rgba(58,18,32,.04);
    transition: all .18s ease;
}

.stButton > button *,
.stDownloadButton > button *,
[data-testid="stFileUploaderDropzone"] button * {
    color: inherit !important;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button {
    background: linear-gradient(105deg, #5A142A, #812944);
    color: #fff !important;
    border-color: #681B32;
    box-shadow: 0 5px 14px rgba(104,27,50,.16);
}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFileUploaderDropzone"] button:hover {
    transform: translateY(-1px);
    background: var(--gold);
    border-color: var(--gold);
    color: var(--maroon-dark) !important;
}


/* ============================================================
   KARTU METRIK
============================================================ */

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #FFFFFF 0%, #FFFCFD 100%);
    padding: 19px 20px;
    border-radius: 16px;
    border: 1px solid var(--line);
    border-top: 3px solid var(--gold);
    box-shadow: 0 7px 22px rgba(56,25,37,.045);
    min-height: 112px;
}

div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
    color: var(--muted) !important;
    font-weight: 600;
    font-size: .88rem;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    color: var(--maroon) !important;
    font-weight: 800;
    letter-spacing: -.04em;
}


/* ============================================================
   ALERT DAN STATUS
============================================================ */

div[data-testid="stAlert"] {
    background: #fff;
    border: 1px solid var(--line);
    border-left: 4px solid var(--gold);
    border-radius: 12px;
    box-shadow: 0 4px 14px rgba(56,25,37,.035);
}

div[data-testid="stAlert"] *,
div[data-testid="stAlert"] p {
    color: var(--ink) !important;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    border-left-color: var(--good);
    background: #F0F8F3;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    border-left-color: var(--warn);
    background: #FCF7E9;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    border-left-color: var(--bad);
    background: #FCF0F1;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    border-left-color: var(--maroon);
    background: var(--maroon-soft);
}


/* ============================================================
   FORM, UPLOAD, TABEL, EXPANDER
============================================================ */

div[data-baseweb="select"] > div,
div[data-baseweb="input"],
div[data-baseweb="base-input"],
[data-testid="stNumberInput"] input,
.stTextInput input,
.stTextArea textarea {
    background: #fff !important;
    color: var(--ink) !important;
    border-color: #DDD2D7 !important;
    border-radius: 10px;
}

div[data-baseweb="select"] *,
[data-testid="stNumberInput"] input {
    color: var(--ink) !important;
}

ul[role="listbox"],
div[data-baseweb="popover"] ul {
    background: #fff !important;
}

ul[role="listbox"] li,
ul[role="listbox"] li * {
    color: var(--ink) !important;
}

ul[role="listbox"] li:hover {
    background: var(--maroon-soft) !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #FFFCFD;
    border: 1.5px dashed #B98B99;
    border-radius: 15px;
    padding: 1.2rem;
}

[data-testid="stFileUploaderDropzone"] div,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {
    color: var(--ink);
}

[data-testid="stExpander"] {
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 13px;
    box-shadow: 0 3px 12px rgba(56,25,37,.025);
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
    color: var(--maroon) !important;
    font-weight: 700;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 13px;
    overflow: hidden;
    background: #fff;
}

[data-testid="stPlotlyChart"] {
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 10px;
    box-shadow: 0 6px 20px rgba(56,25,37,.035);
}


/* ============================================================
   HERO DAN KOMPONEN VISUAL
============================================================ */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        115deg,
        #35101D 0%,
        #641A32 56%,
        #8B304C 100%
    );
    border: 1px solid rgba(255,255,255,.12);
    border-bottom: 4px solid var(--gold);
    padding: 34px 36px;
    border-radius: 20px;
    margin: 4px 0 25px;
    box-shadow: 0 13px 30px rgba(75,18,39,.13);
}

.hero:after {
    content: '';
    position: absolute;
    width: 250px;
    height: 250px;
    border: 1px solid rgba(255,255,255,.10);
    border-radius: 50%;
    right: -65px;
    top: -105px;
    box-shadow:
        0 0 0 25px rgba(255,255,255,.025),
        0 0 0 55px rgba(255,255,255,.02);
}

.hero, .hero * {
    color: #fff !important;
    position: relative;
    z-index: 1;
}

.hero h2 {
    font-size: 1.78rem !important;
    line-height: 1.28;
    margin: 0 0 11px !important;
    max-width: 790px;
}

.hero p {
    font-size: .98rem;
    max-width: 700px;
    margin: 0;
    color: #F2E5E9 !important;
}

.page-title {
    color: var(--maroon) !important;
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    margin: 0 0 5px !important;
    padding: 0 !important;
    letter-spacing: -.04em;
}

.page-sub {
    color: var(--muted);
    margin: 0 0 9px;
    max-width: 800px;
}

.brand-name {
    color: var(--maroon) !important;
    font-size: 1.48rem !important;
    font-weight: 800 !important;
    line-height: 1.25;
    margin: 0 !important;
    letter-spacing: -.04em;
}

.brand-org {
    color: #9A702A !important;
    font-weight: 700;
    margin: 4px 0 0 !important;
    font-size: .94rem;
}

.brand-desc {
    color: var(--muted) !important;
    font-size: .88rem;
    margin: 3px 0 0 !important;
}

.gold-line {
    height: 3px;
    width: 66px;
    border-radius: 9px;
    background: linear-gradient(90deg, var(--gold), #E8D19A);
    margin: 15px 0 23px;
}

.step {
    display: flex;
    gap: 13px;
    align-items: flex-start;
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 17px 17px;
    height: 100%;
    box-shadow: 0 5px 16px rgba(56,25,37,.035);
    transition: transform .18s ease, box-shadow .18s ease;
}

.step:hover {
    transform: translateY(-2px);
    box-shadow: 0 9px 22px rgba(56,25,37,.07);
}

.step-no {
    flex: 0 0 35px;
    height: 35px;
    border-radius: 11px;
    background: var(--maroon-soft);
    color: var(--maroon);
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
}

.step.done {
    border-color: rgba(35,132,92,.45);
    background: #F7FBF8;
}

.step.done .step-no {
    background: var(--good);
    color: #fff;
    border-radius: 50%;
}

.step-t {
    color: var(--ink);
    font-weight: 800;
    margin-bottom: 3px;
    font-size: .92rem;
}

.step-d {
    color: var(--muted);
    font-size: .84rem;
    line-height: 1.55;
}

.footer-note {
    text-align: center;
    color: var(--muted);
    font-size: .82rem;
    line-height: 1.8;
    padding: 8px 0 2px;
}

.footer-note b {
    color: var(--maroon);
}


/* ============================================================
   HEADER PREMIUM
============================================================ */

.top-header {
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    gap: 27px;
    min-height: 180px;
    padding: 30px 36px;
    margin: 0 0 25px 0;
    background:
        radial-gradient(
            circle at 94% 12%,
            rgba(225,184,103,.22),
            transparent 29%
        ),
        linear-gradient(
            120deg,
            #310D1B 0%,
            #57152B 48%,
            #842B48 100%
        );
    border: 1px solid rgba(255,255,255,.13);
    border-bottom: 5px solid #D5AA56;
    border-radius: 22px;
    box-shadow: 0 14px 32px rgba(55,12,29,.17);
}

.top-header::before {
    content: "";
    position: absolute;
    width: 255px;
    height: 255px;
    right: -75px;
    top: -110px;
    border: 1px solid rgba(255,255,255,.13);
    border-radius: 50%;
    box-shadow:
        0 0 0 24px rgba(255,255,255,.025),
        0 0 0 52px rgba(255,255,255,.02),
        0 0 0 80px rgba(255,255,255,.015);
    pointer-events: none;
}

.top-header::after {
    content: "";
    position: absolute;
    width: 130px;
    height: 130px;
    right: 23%;
    bottom: -100px;
    border-radius: 50%;
    background: rgba(218,178,100,.09);
    pointer-events: none;
}

.header-logo {
    position: relative;
    z-index: 2;
    flex: 0 0 104px;
    width: 104px;
    height: 104px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 9px;
    background: #FFFFFF;
    border: 3px solid rgba(224,190,124,.9);
    border-radius: 19px;
    box-shadow: 0 9px 24px rgba(0,0,0,.22);
}

.header-logo img {
    width: 100%;
    height: 100%;
    object-fit: contain;
}

.header-content {
    position: relative;
    z-index: 2;
    flex: 1;
    min-width: 0;
}

.header-label {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    margin-bottom: 10px;
    background: rgba(255,255,255,.11);
    border: 1px solid rgba(231,198,135,.42);
    border-radius: 30px;
    color: #F0D69E !important;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.header-title {
    color: #FFFFFF !important;
    font-size: 1.78rem;
    line-height: 1.3;
    font-weight: 800;
    letter-spacing: -.7px;
    margin: 0 0 6px;
}

.header-org {
    color: #E6C17D !important;
    font-size: .98rem;
    font-weight: 700;
    margin: 0 0 6px;
}

.header-description {
    color: #E7D9DE !important;
    font-size: .86rem;
    line-height: 1.6;
    margin: 0;
}

.header-divider {
    width: 55px;
    height: 3px;
    background: #D8AD5C;
    border-radius: 10px;
    margin-top: 14px;
}


/* ============================================================
   RESPONSIVE
============================================================ */

@media (max-width: 768px) {
    .block-container {
        padding: 1.1rem 1rem 2rem;
    }

    .hero {
        padding: 25px 21px;
        border-radius: 16px;
    }

    .hero h2 {
        font-size: 1.4rem !important;
    }

    .page-title {
        font-size: 1.5rem !important;
    }

    .step {
        padding: 14px;
    }

    .top-header {
        min-height: 145px;
        padding: 22px 18px;
        gap: 15px;
    }

    .header-logo {
        flex-basis: 72px;
        width: 72px;
        height: 72px;
        padding: 6px;
        border-radius: 14px;
    }

    .header-title {
        font-size: 1.18rem;
    }

    .header-org {
        font-size: .8rem;
    }

    .header-description {
        font-size: .73rem;
    }

    .header-label {
        font-size: 8px;
        letter-spacing: .8px;
    }
}

/* =================================
   TEMA EMAS TOMBOL UPLOAD
================================= */

[data-testid="stFileUploader"] button {
    background: #E2B84F !important;
    color: #68172D !important;
    border: 1px solid #C49A38 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"] button svg {
    color: #68172D !important;
    fill: #68172D !important;
}

[data-testid="stFileUploader"] button:hover {
    background: #F5D98B !important;
}


/* MENGUBAH IKON DOKUMEN UPLOAD MENJADI EMAS */

[data-testid="stFileUploaderFile"] svg {
    color: #D9AE4D !important;
    fill: #D9AE4D !important;
    stroke: #D9AE4D !important;
}

[data-testid="stFileUploaderFile"] svg path {
    fill: #D9AE4D !important;
    stroke: #D9AE4D !important;
}

[data-testid="stFileUploaderFile"] > div:first-child {
    background-color: #FFF0C2 !important;
    border-radius: 8px !important;
}



/* IKON FILE UPLOAD - TEMA EMAS MARUN */

/* Kotak ikon dokumen */
[data-testid="stFileUploaderFile"] > div:first-child {
    background-color: #F5D98B !important;
    border: 1px solid #D9AE4D !important;
    border-radius: 9px !important;
}

/* Ikon dokumen */
[data-testid="stFileUploaderFile"] svg {
    color: #68172D !important;
    fill: #D9AE4D !important;
    stroke: #68172D !important;
}

/* Nama file */
[data-testid="stFleUploaderFile"] {
    color: #68172D !important;
}

/* Tombol hapus */
[data-testid="stFileUploaderFile"] button {
    background-color: #D9AE4D !important;
    color: #68172D !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 2b. BANTUAN TAMPILAN
# ============================================================

def judul_halaman(judul, keterangan=""):

    st.markdown(
        f'<h1 class="page-title">{judul}</h1>'
        + (
            f'<p class="page-sub">{keterangan}</p>'
            if keterangan else ""
        ),
        unsafe_allow_html=True
    )


def gaya(fig):
    """Samakan gaya grafik Plotly: latar terang, teks gelap."""

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Plus Jakarta Sans, Segoe UI, sans-serif",
            color=INK,
            size=13
        ),
        title=dict(
            font=dict(size=16, color="#4A0F1E")
        ),
        margin=dict(l=12, r=12, t=56, b=12),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=INK)
        )
    )

    fig.update_xaxes(
        gridcolor="#ECE6E8",
        linecolor="#CFC6CA",
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="#ECE6E8",
        linecolor="#CFC6CA",
        zeroline=False
    )

    return fig


def donat(counts, judul):

    fig = px.pie(
        names=counts.index,
        values=counts.values,
        hole=0.55,
        color=counts.index,
        color_discrete_map=WARNA,
        title=judul
    )

    fig.update_traces(
        marker=dict(line=dict(color="#FFFFFF", width=3)),
        textposition="outside",
        textinfo="percent+label",
        textfont=dict(color=INK, size=13)
    )

    fig.update_layout(showlegend=False)

    return gaya(fig)


def langkah(no, judul, ket, selesai):

    kelas = "step done" if selesai else "step"

    tanda = "✓" if selesai else str(no)

    return (
        f'<div class="{kelas}">'
        f'<div class="step-no">{tanda}</div>'
        f'<div><div class="step-t">{judul}</div>'
        f'<div class="step-d">{ket}</div></div>'
        f'</div>'
    )


# ============================================================
# 3b. LOGIN
# ============================================================

import hmac
import time
import html as html_lib


def cek_login(username, password):
    """Satu password untuk semua akun. Kembalikan data user jika benar."""

    username = username.strip().lower()

    daftar_akun = [a.lower() for a in st.secrets["login"]["akun"]]
    password_benar = st.secrets["login"]["password"]

    akun_valid = username in daftar_akun

    password_valid = hmac.compare_digest(
        password.encode(),
        password_benar.encode()
    )

    if akun_valid and password_valid:

        return {
            "username": username,
            "nama": username.title()
        }

    return None


def halaman_login():
    """Tampilkan form login. Aplikasi berhenti di sini jika belum login."""

    kontainer = st.empty()
    data_user = None

    with kontainer.container():

        # Sembunyikan sidebar pada halaman login
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"] { display: none; }
            .login-card {
                background: #fff;
                border: 1px solid #EAE3E6;
                border-top: 5px solid #C99A3A;
                border-radius: 20px;
                padding: 30px 32px 10px;
                box-shadow: 0 13px 30px rgba(75,18,39,.10);
                text-align: center;
                margin-bottom: 12px;
            }
            .login-card h2 {
                color: #681B32 !important;
                font-size: 1.5rem !important;
                margin: 10px 0 4px !important;
            }
            .login-card p {
                color: #77717A;
                font-size: .9rem;
                margin: 0 0 8px;
            }
            </style>
            """,
            unsafe_allow_html=True
        )

        _, tengah, _ = st.columns([1, 1.2, 1])

        with tengah:

            st.write("")
            st.write("")

            if LOGO:
                _, lg, _ = st.columns([1, 1, 1])
                lg.image(str(LOGO), width=110)

            st.markdown(
                """
                <div class="login-card">
                    <h2>Sistem Prioritas Musrenbang</h2>
                    <p>Bappelitbangda Kota Bukittinggi</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            with st.form("form_login"):

                username = st.text_input("Username")

                password = st.text_input(
                    "Password",
                    type="password"
                )

                masuk = st.form_submit_button(
                    "Masuk",
                    type="primary",
                    use_container_width=True
                )

            if masuk:

                data_user = cek_login(username, password)

                if not data_user:

                    st.error("Username atau password salah.")

    # Login berhasil: kosongkan halaman login, lalu tampilkan sambutan
    if data_user:

        st.session_state.logged_in = True
        st.session_state.user = data_user

        kontainer.empty()

        halaman_sambutan()


def halaman_sambutan():
    """Halaman selamat datang beberapa detik setelah login berhasil."""

    nama = html_lib.escape(
        st.session_state.get("user", {}).get("nama", "")
    )

    logo_html = '<div style="font-size:3rem">🏛️</div>'

    if LOGO:

        b64 = base64.b64encode(LOGO.read_bytes()).decode("utf-8")

        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp"
        }.get(LOGO.suffix.lower(), "image/png")

        logo_html = (
            f'<img src="data:{mime};base64,{b64}" '
            'alt="Logo Kota Bukittinggi">'
        )

    css = """
    <style>
    section[data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .stApp {
        background: linear-gradient(
            125deg, #2D0B18, #57152B, #842B48, #4A1126, #2D0B18
        );
        background-size: 300% 300%;
        animation: swGeser 14s ease infinite;
    }

    @keyframes swGeser {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .stApp::before,
    .stApp::after {
        content: "";
        position: fixed;
        border-radius: 50%;
        pointer-events: none;
        filter: blur(8px);
        z-index: 0;
    }

    .stApp::before {
        width: 420px;
        height: 420px;
        left: -120px;
        top: -140px;
        background: radial-gradient(circle,
            rgba(225,184,103,.34), transparent 68%);
    }

    .stApp::after {
        width: 520px;
        height: 520px;
        right: -160px;
        bottom: -200px;
        background: radial-gradient(circle,
            rgba(225,184,103,.22), transparent 68%);
    }

    .block-container {
        position: relative;
        z-index: 1;
        max-width: 760px;
        padding-top: 14vh;
    }

    .sw-wrap {
        text-align: center;
        animation: swMuncul .9s ease both;
    }

    @keyframes swMuncul {
        from { opacity: 0; transform: translateY(24px) scale(.97); }
        to   { opacity: 1; transform: translateY(0) scale(1); }
    }

    .sw-logo {
        width: 112px;
        height: 112px;
        margin: 0 auto 26px;
        padding: 10px;
        background: #fff;
        border: 3px solid rgba(224,190,124,.95);
        border-radius: 26px;
        box-shadow:
            0 0 0 10px rgba(225,184,103,.14),
            0 14px 34px rgba(0,0,0,.32);
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .sw-logo img {
        width: 100%;
        height: 100%;
        object-fit: contain;
    }

    .sw-badge {
        display: inline-block;
        padding: 6px 15px;
        margin-bottom: 16px;
        background: rgba(255,255,255,.10);
        border: 1px solid rgba(231,198,135,.45);
        border-radius: 30px;
        color: #F0D69E !important;
        font-size: 10.5px;
        font-weight: 800;
        letter-spacing: 1.6px;
    }

    .sw-judul {
        color: #FFFFFF !important;
        font-size: 2.7rem;
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -1.2px;
        margin-bottom: 8px;
    }

    .sw-nama {
        background: linear-gradient(90deg, #F5D98B, #D9AE4D, #F8E7B5);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        color: transparent;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -.8px;
        margin-bottom: 14px;
    }

    .sw-sistem {
        color: #E7D9DE !important;
        font-size: 1rem;
        line-height: 1.7;
        margin-bottom: 4px;
    }

    .sw-org {
        color: #E6C17D !important;
        font-size: .95rem;
        font-weight: 700;
        margin-bottom: 34px;
    }

    .sw-trek {
        width: 280px;
        height: 7px;
        margin: 0 auto 12px;
        background: rgba(255,255,255,.16);
        border-radius: 20px;
        overflow: hidden;
    }

    .sw-isi {
        height: 100%;
        border-radius: 20px;
        background: linear-gradient(90deg, #E2B84F, #F8E7B5);
        transform-origin: left;
        animation: swIsi 3.3s cubic-bezier(.4,.1,.3,1) both;
    }

    @keyframes swIsi {
        from { transform: scaleX(0); }
        to   { transform: scaleX(1); }
    }

    .sw-muat {
        color: #D9C3CB !important;
        font-size: .86rem;
        letter-spacing: .4px;
    }

    @media (max-width: 768px) {
        .sw-judul { font-size: 2rem; }
        .sw-nama  { font-size: 1.6rem; }
        .sw-trek  { width: 220px; }
    }
    </style>
    """

    konten = f"""
    <div class="sw-wrap">
        <div class="sw-logo">{logo_html}</div>
        <div class="sw-badge">✦ PEMERINTAH KOTA BUKITTINGGI</div>
        <div class="sw-judul">Selamat Datang,</div>
        <div class="sw-nama">{nama}</div>
        <div class="sw-sistem">Sistem Prioritas Usulan Musrenbang</div>
        <div class="sw-org">Bappelitbangda Kota Bukittinggi</div>
        <div class="sw-trek"><div class="sw-isi"></div></div>
        <div class="sw-muat">Menyiapkan dashboard...</div>
    </div>
    """

    st.markdown(css + konten, unsafe_allow_html=True)

    time.sleep(3.5)

    st.rerun()


if not st.session_state.get("logged_in", False):

    halaman_login()
    st.stop()

# ============================================================
# 4. UTILITAS PEMBACA EXCEL
# ============================================================

def norm(x):

    return re.sub(
        r"\s+",
        " ",
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(x).lower()
        )
    ).strip()


def txt(x):

    if pd.isna(x):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(x).replace("\n", " ")
    ).strip()


# ============================================================
# 5. DETEKSI TAHUN
# ============================================================

def tahun_file(excel):

    for sheet in excel.sheet_names:

        if norm(sheet) == "rekap":
            continue

        if norm(sheet).startswith("kec"):
            continue

        d = pd.read_excel(
            excel,
            sheet_name=sheet,
            header=None,
            nrows=6
        )

        for row in d.fillna("").values.tolist():

            m = re.search(
                r"\b(20\d{2})\b",
                " ".join(map(str, row))
            )

            if m:
                return int(m.group(1))

    return 2025


# ============================================================
# 6. PEMETAAN KELURAHAN DAN KECAMATAN
# ============================================================

def peta_kelurahan_kecamatan(excel):

    hasil = {}

    try:

        d = pd.read_excel(
            excel,
            sheet_name="REKAP",
            header=None,
            dtype=object
        )

    except Exception:

        return hasil

    kode = {
        "ABTB": "Aur Birugo Tigo Baleh",
        "MKS": "Mandiangin Koto Selayan",
        "GGP": "Guguk Panjang"
    }

    kec = None

    for _, row in d.iterrows():

        vals = [
            txt(x)
            for x in row.tolist()
        ]

        gab = " ".join(
            x for x in vals if x
        )

        m = re.search(
            r"kecamatan\s+([a-z ]+)",
            norm(gab)
        )

        if m:

            token = m.group(1).strip().upper()

            kec = kode.get(
                token,
                token.title()
            )

            continue

        nama = (
            vals[2]
            if len(vals) > 2 and vals[2]
            else (
                vals[1]
                if len(vals) > 1
                else ""
            )
        )

        if (
            kec
            and nama
            and not re.fullmatch(r"\d+", nama)
        ):

            if (
                "kecamatan" not in norm(nama)
                and norm(nama) != "uraian"
                and not norm(nama).startswith("sub total")
                and norm(nama) != "total"
            ):

                hasil[norm(nama)] = kec

    return hasil


# ============================================================
# 7. MEMBACA SHEET KELURAHAN
# ============================================================

def baca_sheet_kelurahan(
    excel,
    sheet,
    kec_map,
    tahun
):

    raw = pd.read_excel(
        excel,
        sheet_name=sheet,
        header=None,
        dtype=object
    )

    if raw.empty:
        return pd.DataFrame()

    # Mendeteksi baris header.
    header_idx = None

    for i in range(min(15, len(raw))):

        bar = " ".join(
            norm(v)
            for v in raw.iloc[i].tolist()
            if pd.notna(v)
        )

        if (
            "usulan kegiatan prioritas" in bar
            and "uraian" in bar
        ):

            header_idx = i
            break

    if header_idx is None:
        return pd.DataFrame()

    sub_idx = min(
        header_idx + 1,
        len(raw) - 1
    )

    h1 = raw.iloc[header_idx].tolist()
    h2 = raw.iloc[sub_idx].tolist()

    combined = []

    for a, b in zip(h1, h2):

        combined.append(
            norm(f"{txt(a)} {txt(b)}")
        )

    top = [
        norm(x)
        for x in h1
    ]

    def find_top(phrase):

        return next(
            (
                i for i, x in enumerate(top)
                if phrase in x
            ),
            None
        )

    def find_any(phrase):

        return next(
            (
                i for i, x in enumerate(combined)
                if phrase in x
            ),
            None
        )

    idx_usulan = find_top(
        "usulan kegiatan prioritas"
    )

    if idx_usulan is None:

        idx_usulan = find_any(
            "usulan kegiatan prioritas"
        )

    if idx_usulan is None:
        return pd.DataFrame()

    idx_lokasi = find_any("lokasi")
    idx_kel = find_any("kelurahan")
    idx_kec = find_any("kecamatan")

    idx_pagu = find_any("estimasi pagu")

    if idx_pagu is None:
        idx_pagu = find_any("pagu")

    idx_skpd = find_top("skpd pelaksana")

    if idx_skpd is None:
        idx_skpd = find_any("skpd pelaksana")

    idx_sub = find_any("sub kegiatan")
    idx_ind = find_any("indikator")
    idx_ang = find_any("anggaran")
    idx_ras = find_any("rasionalisasi")
    idx_cat = find_any("catatan")

    # Nama kelurahan berasal dari judul sheet.
    kel = sheet.strip()

    for _, row in raw.head(6).iterrows():

        for v in row.tolist():

            m = re.search(
                r"kelurahan\s*:?\s*(.+)",
                txt(v),
                flags=re.I
            )

            if m:

                kel = m.group(1).strip()
                break

    # Peta Kecamatan dari sheet REKAP.
    kec = kec_map.get(norm(kel), "")

    if not kec and kec_map:

        kandidat = difflib.get_close_matches(
            norm(kel),
            list(kec_map.keys()),
            n=1,
            cutoff=0.78
        )

        if kandidat:
            kec = kec_map[kandidat[0]]

    records = []

    bidang = ""

    for ridx in range(
        sub_idx + 1,
        len(raw)
    ):

        row = raw.iloc[ridx].tolist()

        vals = [
            txt(v)
            for v in row
        ]

        gab = " ".join(
            v for v in vals if v
        )

        low = norm(gab)

        if not gab:
            continue

        # Membaca kelompok bidang.
        if "bidang fisik" in low:

            bidang = "Fisik"
            continue

        if (
            "bidang non fisik" in low
            or "bidang nonfisik" in low
        ):

            bidang = "Non-Fisik"
            continue

        if not bidang:
            continue

        if low.startswith(
            ("jumlah", "sub jumlah", "subtotal", "total")
        ):
            continue

        def get(i):

            if (
                i is not None
                and i < len(vals)
                and vals[i]
            ):

                return vals[i]

            return None

        usulan = get(idx_usulan)

        if not usulan:
            continue

        if norm(usulan) in {
            "no",
            "bidang fisik",
            "bidang non fisik"
        }:

            continue

        if norm(usulan).startswith(
            ("jumlah ", "sub jumlah", "total ")
        ):

            continue

        # Nama kelurahan dari sheet lebih konsisten.
        kel_row = kel

        kec_row = kec or get(idx_kec)

        kec_alias = {
            "abtb": "Aur Birugo Tigo Baleh",
            "mks": "Mandiangin Koto Selayan",
            "ggp": "Guguk Panjang"
        }

        if kec_row and norm(kec_row) in kec_alias:

            kec_row = kec_alias[norm(kec_row)]

        records.append({

            "Kelurahan": kel_row,

            "Kecamatan": kec_row,

            "Bidang": bidang,

            "Uraian": usulan,

            "Lokasi": get(idx_lokasi),

            "SKPD": get(idx_skpd),

            "SubKegiatan": get(idx_sub),

            "Indikator": get(idx_ind),

            "Pagu": get(idx_pagu),

            "Verifikasi": get(idx_ang),

            "Rasionalisasi": get(idx_ras),

            "Catatan": get(idx_cat),

            "Tahun": tahun,

            "_Sheet": sheet
        })

    return pd.DataFrame(records)


# ============================================================
# 8. MEMBACA FILE EXCEL / CSV OTOMATIS
# ============================================================

def baca_upload(file):

    nama = file.name.lower()

    blob = file.getvalue()

    if nama.endswith(".csv"):

        d = pd.read_csv(
            io.BytesIO(blob),
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )

        aliases = {

            "Kelurahan": "kelurahan",
            "Kecamatan": "kecamatan",
            "Bidang": "bidang",
            "Uraian": "usulan kegiatan prioritas",
            "Pagu": "estimasi pagu",
            "Verifikasi": "anggaran",
            "SKPD": "skpd pelaksana",
            "SubKegiatan": "sub kegiatan"
        }

        cols = {
            norm(c): c
            for c in d.columns
        }

        out = pd.DataFrame()

        for target, alias in aliases.items():

            c = next(
                (
                    v for k, v in cols.items()
                    if alias in k
                ),
                None
            )

            out[target] = (
                d[c] if c else np.nan
            )

        out["Tahun"] = 2025

    else:

        excel = pd.ExcelFile(
            io.BytesIO(blob)
        )

        tahun = tahun_file(excel)

        kec_map = peta_kelurahan_kecamatan(
            excel
        )

        # Hanya membaca sheet kelurahan.
        sheets = [
            s for s in excel.sheet_names
            if norm(s) != "rekap"
            and not norm(s).startswith("kec")
        ]

        frames = []

        for sheet in sheets:

            frame = baca_sheet_kelurahan(
                excel,
                sheet,
                kec_map,
                tahun
            )

            if not frame.empty:
                frames.append(frame)

        if not frames:

            raise ValueError(
                "Tidak ditemukan tabel usulan pada sheet kelurahan. "
                "Periksa struktur file Excel."
            )

        out = pd.concat(
            frames,
            ignore_index=True
        )

    # Menghasilkan JenisBidang dan JenisKegiatan.
    out = core.standarkan(
        out,
        tahun_default=2025
    )

    out = out[
        out["Uraian"].notna()
        & (out["Uraian"].astype(str).str.strip() != "")
    ].reset_index(drop=True)

    if out.empty:

        raise ValueError(
            "Tidak ada usulan yang berhasil dibaca."
        )

    return out


# ============================================================
# 9. PROSES ANALISIS
# ============================================================

def jalankan_analisis(df, tahun):

    pre = core.praproses(
        df,
        tahun_utama=tahun,
        metode_pencilan="log"
    )

    data = pre["data"]
    X = pre["X"]

    if len(data) < 3:

        raise ValueError(
            "Data bersih kurang dari 3 usulan."
        )

    tabel_k = core.evaluasi_k(
        X,
        k_min=2,
        k_max=min(10, len(X) - 1),
        n_init=10,
        random_state=42
    )

    if (
        tabel_k.empty
        or 3 not in tabel_k.k.values
    ):

        raise ValueError(
            "Tidak dapat mengevaluasi K=3. "
            "Periksa variasi data."
        )

    model, labels = core.jalankan_kmeans(
        X,
        3,
        n_init=10,
        random_state=42
    )

    hasil, profil, parameter = core.beri_label(
        data,
        X,
        labels,
        w1=0.6,
        w2=0.4
    )

    h1 = core.uji_h1(
        tabel_k,
        k=3
    )

    h2 = core.uji_h2(hasil)

    koordinat, varians = core.koordinat_pca(X)

    hasil = hasil.join(koordinat)

    karakteristik = core.karakteristik(data)

    return {
        "year": tahun,
        "data": hasil,
        "X": X,
        "preprocess": pre,
        "characteristics": karakteristik,
        "table_k": tabel_k,
        "model": model,
        "profile": profil,
        "parameters": parameter,
        "h1": h1,
        "h2": h2,
        "h3": None,
        "pca_variance": varians
    }


# ============================================================
# 10. SIDEBAR
# ============================================================

with st.sidebar:

    if LOGO:

        st.image(
            str(LOGO),
            width=120
        )

    else:

        st.markdown("# 🏛️")

    st.markdown(
        "<h2 style='margin:6px 0 0 0;font-size:1.5rem'>"
        "Musrenbang"
        "</h2>"
        "<p style='margin:0;font-weight:700;color:#F3D590 !important'>"
        "Kota Bukittinggi</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Menu")

    menu = st.radio(
        "Navigasi",
        [
            "Dashboard",
            "Data Usulan",
            "Analisis K-Means",
            "Hasil Clustering",
            "Laporan"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Bappelitbangda")

    st.caption(
        "Badan Perencanaan Pembangunan, "
        "Penelitian dan Pengembangan Daerah "
        "Kota Bukittinggi"
    )
    
# ============================================================
# 11. HEADER PREMIUM - FIX
# ============================================================

logo_html = '<span style="font-size:3rem">🏛️</span>'

if LOGO:
    with open(LOGO, "rb") as f:
        logo_base64 = base64.b64encode(f.read()).decode("utf-8")

    ekstensi = LOGO.suffix.lower()

    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp"
    }.get(ekstensi, "image/png")

    logo_html = (
        f'<img src="data:{mime};base64,{logo_base64}" '
        'alt="Logo Kota Bukittinggi">'
    )

header_html = f"""
<div class="top-header">
<div class="header-logo">
{logo_html}
</div>
<div class="header-content">
<div class="header-label">
✦ PEMERINTAH KOTA BUKITTINGGI
</div>
<div class="header-title">
Sistem Prioritas Usulan Musrenbang
</div>
<div class="header-org">
Bappelitbangda Kota Bukittinggi
</div>
<p class="header-description">
Sistem pengelompokan dan penentuan prioritas usulan
pembangunan menggunakan algoritma K-Means Clustering.
</p>
<div class="header-divider"></div>
</div>
</div>
"""

st.markdown(
    header_html,
    unsafe_allow_html=True
)


# ============================================================
# 12. DATA GLOBAL
# ============================================================

raw = st.session_state.get("raw_data")

bundle = st.session_state.get("result")

hasil = (
    bundle["data"]
    if bundle is not None
    else None
)

# ============================================================
# 13. DASHBOARD
# ============================================================


if menu == "Dashboard":

    st.html(
    """
        <div style="
            background: linear-gradient(135deg, #F5D98B, #D9AE4D, #F8E7B5);
            padding: 38px 36px;
            border-radius: 20px;
            border: 1px solid #C49A38;
            border-bottom: 5px solid #9A7020;
            box-shadow: 0 8px 22px rgba(90, 50, 20, 0.12);
            margin-bottom: 24px;
        ">
            <div style="
                color: #68172D;
                font-size: 12px;
                font-weight: 800;
                letter-spacing: 2px;
                margin-bottom: 14px;
            ">
                ✦ SISTEM PRIORITAS PEMBANGUNAN
            </div>

            <h2 style="
                color: #68172D !important;
                font-size: 29px;
                font-weight: 800;
                line-height: 1.35;
                margin: 0 0 15px 0;
            ">
                Kelompokkan Usulan Musrenbang
                Menurut Tingkat Prioritasnya
            </h2>

            <p style="
                color: #70263A !important;
                font-size: 16px;
                line-height: 1.8;
                margin: 0;
                max-width: 750px;
            ">
                Unggah rekap usulan kelurahan, jalankan K-Means
                dengan tiga klaster, lalu lihat usulan yang
                perlu didahulukan.
            </p>

            <div style="
                width: 65px;
                height: 4px;
                background: #781C35;
                border-radius: 10px;
                margin-top: 22px;
            "></div>
        </div>
            """
)

    s1, s2, s3 = st.columns(3)

    s1.markdown(
        langkah(
            1,
            "Unggah data usulan",
            "Buka menu Data Usulan, pilih file Excel Bappelitbangda.",
            raw is not None
        ),
        unsafe_allow_html=True
    )

    s2.markdown(
        langkah(
            2,
            "Jalankan analisis",
            "Buka menu Analisis K-Means, lalu tekan Jalankan analisis.",
            hasil is not None
        ),
        unsafe_allow_html=True
    )

    s3.markdown(
        langkah(
            3,
            "Tinjau hasil dan laporan",
            "Lihat sebaran klaster di Hasil Clustering, unduh di Laporan.",
            hasil is not None
        ),
        unsafe_allow_html=True
    )

    st.write("")

    a, b, c = st.columns(3)

    a.metric(
        "Total data usulan",
        len(raw) if raw is not None else 0
    )

    b.metric(
        "Data hasil analisis",
        len(hasil) if hasil is not None else 0
    )

    c.metric(
        "Metode penelitian",
        "K-Means"
    )

    if hasil is None:

        st.info(
            "Belum ada hasil. Unggah data melalui menu "
            "Data Usulan untuk memulai."
        )

    else:

        counts = (
            hasil["Label Prioritas"]
            .value_counts()
            .reindex(
                core.LABEL_URUT,
                fill_value=0
            )
        )

        st.plotly_chart(
            donat(counts, "Distribusi prioritas usulan"),
            use_container_width=True
        )


# ============================================================
# 14. DATA USULAN
# ============================================================

elif menu == "Data Usulan":

    judul_halaman(
        "Data Usulan Musrenbang",
        "Unggah file Excel asli Bappelitbangda. "
        "Sheet dan kolom dibaca otomatis."
    )

    uploaded = st.file_uploader(
        "Pilih file Excel atau CSV",
        type=["xlsx", "xls", "csv"],
        key="upload_musrenbang"
    )

    if uploaded is not None:

        if st.button(
            "Baca dan simpan data otomatis",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Membaca semua sheet kelurahan "
                    "dan mengklasifikasikan data..."
                ):

                    df = baca_upload(uploaded)

                st.session_state.raw_data = df

                st.session_state.source_name = uploaded.name

                st.session_state.result = None

                st.session_state.analysis_error = None

                st.success(
                    f"Berhasil membaca {len(df):,} usulan."
                )

            except Exception as e:

                st.error(
                    f"Gagal membaca file: {e}"
                )

    raw = st.session_state.raw_data

    if raw is not None:

        st.divider()

        st.subheader(
            "Pratinjau data"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Jumlah usulan",
            len(raw)
        )

        b.metric(
            "Jumlah kelurahan",
            raw.Kelurahan.nunique()
        )

        c.metric(
            "Tahun dari file",
            int(raw.Tahun.mode().iloc[0])
        )

        tahun = int(raw.Tahun.mode().iloc[0])

        if tahun != 2026:

            st.warning(
                f"File yang diunggah terbaca sebagai tahun {tahun}, "
                "sedangkan skripsi Anda membahas RKPD 2026. "
                "Jangan mengubah tahun hanya agar cocok. "
                "Pastikan sumber data tahun 2026 sebelum "
                "menyatakan hasil sebagai hasil RKPD 2026."
            )

        kolom_tampil = [
            "Kelurahan",
            "Kecamatan",
            "Bidang",
            "JenisBidang",
            "JenisKegiatan",
            "Uraian",
            "Lokasi",
            "SKPD",
            "SubKegiatan",
            "Pagu",
            "Verifikasi",
            "Tahun"
        ]

        st.dataframe(
            raw[kolom_tampil],
            use_container_width=True,
            hide_index=True,
            height=480
        )

        belum = (
            raw.JenisKegiatan
            == "Belum terklasifikasi"
        ).sum()

        review = (
            raw.PerluVerifikasiBidang.sum()
        )

        a, b = st.columns(2)

        a.metric(
            "Jenis kegiatan belum terpetakan",
            int(belum)
        )

        b.metric(
            "Bidang non-fisik perlu verifikasi",
            int(review)
        )

        if belum:

            st.warning(
                "Sebagian uraian belum cocok dengan 16 "
                "kata kunci jenis kegiatan. Periksa daftar ini "
                "sebelum menggunakan frekuensi sebagai hasil final."
            )

        with st.expander(
            "Lihat usulan yang belum terpetakan"
        ):

            st.dataframe(
                raw.loc[
                    raw.JenisKegiatan == "Belum terklasifikasi",
                    [
                        "Kelurahan",
                        "Bidang",
                        "Uraian",
                        "SKPD",
                        "SubKegiatan"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        with st.expander(
            "Lihat daftar 16 kategori jenis kegiatan"
        ):

            st.write(
                list(
                    core.KATA_JENIS_KEGIATAN.keys()
                )
            )

        st.download_button(
            "Unduh data hasil klasifikasi (CSV)",
            raw.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "Data_Musrenbang_Terklasifikasi.csv",
            "text/csv",
            use_container_width=True
        )

        if st.button(
            "Hapus data",
            use_container_width=True
        ):

            st.session_state.raw_data = None

            st.session_state.source_name = None

            st.session_state.result = None

            st.rerun()


# ============================================================
# 15. ANALISIS K-MEANS
# ============================================================

elif menu == "Analisis K-Means":

    judul_halaman(
        "Analisis K-Means Clustering",
        "Prapemrosesan, evaluasi jumlah klaster, dan pengujian hipotesis."
    )

    if raw is None:

        st.warning(
            "Unggah data terlebih dahulu pada menu Data Usulan."
        )

    else:

        tahun_default = int(
            raw.Tahun.mode().iloc[0]
        )

        st.success(
            f"Data tersedia: {len(raw)} usulan; "
            f"tahun sumber {tahun_default}."
        )

        tahun = st.number_input(
            "Tahun RKPD yang dianalisis",
            min_value=2000,
            max_value=2100,
            value=tahun_default,
            step=1
        )

        a, b, c = st.columns(3)

        a.metric(
            "Bobot frekuensi",
            "0,6"
        )

        b.metric(
            "Bobot anggaran",
            "0,4"
        )

        c.metric(
            "Target klaster",
            "3"
        )

        st.info(
            "Transformasi log10 anggaran | "
            "Min-Max | One-hot encoding jenis bidang | "
            "K-Means++ | n_init=10 | random_state=42"
        )

        if st.button(
            "Jalankan analisis",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Menjalankan prapemrosesan dan K-Means..."
                ):

                    st.session_state.result = (
                        jalankan_analisis(
                            raw,
                            int(tahun)
                        )
                    )

                st.session_state.analysis_error = None

                st.success(
                    "Analisis selesai."
                )

            except Exception as e:

                st.session_state.analysis_error = str(e)

                st.error(
                    f"Analisis gagal: {e}"
                )

        if st.session_state.analysis_error:

            st.error(
                st.session_state.analysis_error
            )

        bundle_analisis = st.session_state.result

        if bundle_analisis is not None:

            b = bundle_analisis

            st.divider()

            st.subheader(
                "Log prapemrosesan"
            )

            st.dataframe(
                b["preprocess"]["log"],
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "Peringatan dan pemeriksaan data"
            )

            st.write(
                b["preprocess"]["info"]
            )

            st.subheader(
                "Statistik deskriptif"
            )

            st.dataframe(
                b["characteristics"]["statistik"],
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "Distribusi jenis bidang"
            )

            st.dataframe(
                b["characteristics"]["bidang"],
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "Frekuensi jenis kegiatan"
            )

            st.dataframe(
                b["characteristics"]["kegiatan"],
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "Evaluasi jumlah klaster"
            )

            st.dataframe(
                b["table_k"],
                use_container_width=True,
                hide_index=True
            )

            x, y = st.columns(2)

            with x:

                fig = px.line(
                    b["table_k"],
                    x="k",
                    y="WCSS",
                    markers=True,
                    title="Elbow Method"
                )

                fig.update_traces(
                    line=dict(color=MAROON, width=3),
                    marker=dict(size=9, color=MAROON)
                )

                st.plotly_chart(
                    gaya(fig),
                    use_container_width=True
                )

            with y:

                fig = go.Figure()

                fig.add_scatter(
                    x=b["table_k"].k,
                    y=b["table_k"]["Silhouette Score"],
                    mode="lines+markers",
                    name="Silhouette",
                    line=dict(color="#1E7B4F", width=3),
                    marker=dict(size=9)
                )

                fig.add_scatter(
                    x=b["table_k"].k,
                    y=b["table_k"].DBI,
                    mode="lines+markers",
                    name="DBI",
                    line=dict(color="#C9962E", width=3),
                    marker=dict(size=9)
                )

                fig.update_layout(
                    title="Silhouette Score dan DBI"
                )

                st.plotly_chart(
                    gaya(fig),
                    use_container_width=True
                )

            st.info(
                "K-Means dijalankan dengan K=3 sesuai "
                "rancangan penelitian. Tabel evaluasi K "
                "digunakan untuk menilai kualitas pemisahan klaster."
            )

            st.subheader(
                "Pengujian hipotesis"
            )

            st.write(
                "H1:",
                b["h1"]["keputusan"]
            )

            st.write(
                "H2:",
                b["h2"]["keputusan"]
            )

            st.dataframe(
                b["h2"]["uji"],
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "H3 tidak dihitung karena file yang tersedia "
                "tidak memuat dataset realisasi terpisah. "
                "Anggaran verifikasi SKPD bukan bukti realisasi."
            )


# ============================================================
# 16. HASIL CLUSTERING
# ============================================================

elif menu == "Hasil Clustering":

    judul_halaman(
        "Hasil Clustering",
        "Sebaran usulan menurut tingkat prioritas. "
        "Gunakan filter untuk melihat per kecamatan atau kelurahan."
    )

    if hasil is None:

        st.warning(
            "Jalankan analisis terlebih dahulu."
        )

    else:

        counts = (
            hasil["Label Prioritas"]
            .value_counts()
            .reindex(
                core.LABEL_URUT,
                fill_value=0
            )
        )

        a, b, c = st.columns(3)

        a.metric(
            "Prioritas tinggi",
            int(counts.iloc[0])
        )

        b.metric(
            "Prioritas sedang",
            int(counts.iloc[1])
        )

        c.metric(
            "Prioritas rendah",
            int(counts.iloc[2])
        )

        f1, f2, f3 = st.columns(3)

        filtered = hasil.copy()

        kec = f1.selectbox(
            "Kecamatan",
            ["Semua"]
            + sorted(
                filtered.Kecamatan.dropna().unique().tolist()
            )
        )

        if kec != "Semua":

            filtered = filtered[
                filtered.Kecamatan == kec
            ]

        kel = f2.selectbox(
            "Kelurahan",
            ["Semua"]
            + sorted(
                filtered.Kelurahan.dropna().unique().tolist()
            )
        )

        if kel != "Semua":

            filtered = filtered[
                filtered.Kelurahan == kel
            ]

        prior = f3.selectbox(
            "Prioritas",
            ["Semua"] + core.LABEL_URUT
        )

        if prior != "Semua":

            filtered = filtered[
                filtered["Label Prioritas"] == prior
            ]

        x, y = st.columns(2)

        with x:

            fig = px.scatter(
                filtered,
                x="PC1",
                y="PC2",
                color="Label Prioritas",
                hover_data=[
                    "Kelurahan",
                    "JenisBidang",
                    "JenisKegiatan",
                    "Anggaran",
                    "Frekuensi"
                ],
                color_discrete_map=WARNA,
                title="Sebaran klaster (PCA)"
            )

            fig.update_traces(
                marker=dict(
                    size=10,
                    opacity=0.85,
                    line=dict(color="#FFFFFF", width=1)
                )
            )

            st.plotly_chart(
                gaya(fig),
                use_container_width=True
            )

        with y:

            st.plotly_chart(
                donat(counts, "Distribusi prioritas"),
                use_container_width=True
            )

        st.subheader(
            "Profil klaster"
        )

        st.dataframe(
            bundle["profile"],
            use_container_width=True,
            hide_index=True
        )

        st.subheader(
            "Detail hasil clustering"
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            height=450,
            hide_index=True
        )

        st.download_button(
            "Unduh hasil clustering (CSV)",
            filtered.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "Hasil_Clustering_Musrenbang.csv",
            "text/csv",
            use_container_width=True
        )


# ============================================================
# 17. LAPORAN
# ============================================================

elif menu == "Laporan":

    judul_halaman(
        "Laporan Prioritas Usulan",
        "Tabel ringkasan dan laporan Excel yang siap diunduh."
    )

    if bundle is None:

        st.warning(
            "Jalankan analisis terlebih dahulu."
        )

    else:

        st.dataframe(
            core.tabel_laporan(hasil),
            use_container_width=True,
            height=400,
            hide_index=True
        )

        rek = core.rekap_hipotesis(
            bundle["h1"],
            bundle["h2"],
            None
        )

        parameter = {

            "Sumber data": st.session_state.source_name,

            "Tahun RKPD": bundle["year"],

            "Metode": "K-Means++",

            "Jumlah klaster": 3,

            "Bobot frekuensi": 0.6,

            "Bobot anggaran": 0.4,

            "Transformasi anggaran": "log10",

            "Normalisasi": "Min-Max",

            "One-hot": "Infrastruktur, Sosial, Ekonomi",

            "n_init": 10,

            "random_state": 42
        }

        try:

            laporan = core.buat_laporan_excel(
                hasil,
                bundle["profile"],
                bundle["table_k"],
                rek,
                parameter,
                bundle["characteristics"]
            )

            st.download_button(
                "Unduh laporan Excel",
                laporan,
                "Laporan_Prioritas_Musrenbang.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Gagal membuat laporan: {e}"
            )


# ============================================================
# 18. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <p class="footer-note">
    <b>Sistem Prioritas Usulan Musrenbang</b><br>
    Bappelitbangda Kota Bukittinggi<br>
    © 2026 Kota Bukittinggi
    </p>
    """,
    unsafe_allow_html=True
)
