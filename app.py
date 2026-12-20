# -*- coding: utf-8 -*-
"""Aplikasi Streamlit interaktif: Klasifikasi Penyakit Daun Cabai.

Jalankan di terminal VS Code (dari folder streamlit-daun-cabai):
    streamlit run app.py
"""
import base64
import io
import os
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import pipeline as P

# ============================================================================
# KONFIGURASI HALAMAN & TEMA
# ============================================================================
st.set_page_config(
    page_title="Deteksi Penyakit Daun Cabai",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#1F6E4E"
DARK = "#124B36"
MID = "#4C9C7A"
LIGHT = "#E9F3EE"
LIGHT2 = "#F0F7F3"
TEXT = "#1A2420"
MUTED = "#4A5A54"
FAINT = "#8B9C96"
BORDER = "#D6E0DB"
AMBER = "#B7791F"
BLUE = "#2563EB"
VIOLET = "#6D28D9"
BROWN = "#92400E"
PLOT_COLORS = {"healthy": PRIMARY, "leaf curl": BLUE, "leaf spot": BROWN,
               "whitefly": VIOLET, "yellowish": AMBER}
NAMA_PENDEK = {"healthy": "Sehat", "leaf curl": "Keriting", "leaf spot": "Bercak",
               "whitefly": "Kutu Putih", "yellowish": "Menguning"}


def gelap(hex_color, faktor=0.78):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (int(max(0, min(255, c * faktor))) for c in (r, g, b))
    return "#%02X%02X%02X" % (r, g, b)


def logo_b64():
    p = os.path.join(P.APP_DIR, "assets", "logo_utm.png")
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


CSS = """
<style>
:root{
  --primary:#1F6E4E; --dark:#124B36; --mid:#4C9C7A; --light:#E9F3EE; --light2:#F0F7F3;
  --text:#1A2420; --muted:#4A5A54; --faint:#8B9C96; --border:#D6E0DB; --border2:#E5EBE8;
  --bg:#F4F8F6; --amber:#B7791F;
}
html, body, .stApp, .stApp *{font-family:'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', sans-serif;}
.stApp{background:var(--bg);}
span[data-testid="stIconMaterial"]{font-family:'Material Symbols Rounded' !important;}
code, pre, kbd, samp{font-family:'Cascadia Code', Consolas, 'Courier New', monospace !important;}
header[data-testid="stHeader"]{background:transparent;height:2.2rem;}
[data-testid="stDecoration"], [data-testid="stToolbar"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"]{display:none !important;}
#MainMenu, footer{visibility:hidden;}
.block-container{padding-top:1.0rem;padding-bottom:3rem;max-width:1320px;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{background:#FFFFFF;border-right:1px solid var(--border2);}
section[data-testid="stSidebar"] > div:first-child{padding-top:1.1rem;}
section[data-testid="stSidebar"] .stRadio > label{display:none;}
section[data-testid="stSidebar"] div[data-testid="stRadioGroup"]{gap:.3rem;flex-direction:column;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]{width:100%;margin:0;padding:.58rem .78rem;border-radius:12px;border:1px solid transparent;background:transparent;cursor:pointer;transition:all .15s;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child{display:none;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p{font-size:.94rem;font-weight:500;color:var(--muted);}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover{background:var(--light2);}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]{background:var(--light);border-color:#CFE3D8;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p{color:var(--dark);font-weight:700;}

/* ---------- radio pil (mode / sumber) ---------- */
main[data-testid="stMain"] div[data-testid="stRadioGroup"]{gap:.5rem;flex-wrap:wrap;}
main[data-testid="stMain"] label[data-testid="stRadioOption"]{background:#FFFFFF;border:1px solid var(--border);border-radius:999px;padding:.34rem .98rem;margin:0;cursor:pointer;transition:all .15s;}
main[data-testid="stMain"] label[data-testid="stRadioOption"] > div > div:first-child{display:none;}
main[data-testid="stMain"] label[data-testid="stRadioOption"] p{font-size:.9rem;color:var(--muted);font-weight:600;}
main[data-testid="stMain"] label[data-testid="stRadioOption"]:hover{border-color:var(--mid);}
main[data-testid="stMain"] label[data-testid="stRadioOption"][data-selected="true"]{background:var(--primary);border-color:var(--primary);box-shadow:0 4px 12px rgba(31,110,78,.25);}
main[data-testid="stMain"] label[data-testid="stRadioOption"][data-selected="true"] p{color:#FFFFFF;}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;display:flex;align-items:center;gap:22px;
  background:linear-gradient(135deg,#0F4432 0%,#1F6E4E 55%,#2F8C64 100%);
  border-radius:22px;padding:26px 30px;color:#fff;box-shadow:0 14px 34px rgba(18,75,54,.22);}
.hero::after{content:"";position:absolute;right:-70px;top:-80px;width:280px;height:280px;border-radius:50%;background:rgba(255,255,255,.07);}
.hero::before{content:"";position:absolute;right:90px;bottom:-110px;width:220px;height:220px;border-radius:50%;background:rgba(255,255,255,.05);}
.hero .logo{width:78px;height:78px;background:#fff;border-radius:20px;padding:9px;box-shadow:0 8px 18px rgba(0,0,0,.18);flex:0 0 auto;}
.hero .kicker{font-size:.7rem;letter-spacing:.14em;text-transform:uppercase;color:#BFE3D2;font-weight:700;}
.hero h1{margin:.18rem 0 .22rem 0;font-size:2.0rem;font-weight:800;color:#fff;line-height:1.12;letter-spacing:-.01em;}
.hero p.sub{margin:0;color:#DCEFE5;font-size:.96rem;max-width:760px;line-height:1.45;}
.hero .chips{display:flex;gap:.42rem;flex-wrap:wrap;margin-top:.8rem;}
.chip{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.24);color:#fff;padding:.2rem .68rem;border-radius:999px;font-size:.76rem;font-weight:600;}
.chip b{color:#FFE08A;font-weight:700;}

/* ---------- judul seksi ---------- */
.sec{margin:1.25rem 0 .55rem 0;}
.sec h3{margin:0;font-size:1.16rem;color:var(--dark);font-weight:800;display:flex;align-items:center;gap:.55rem;}
.sec h3::before{content:"";width:6px;height:20px;border-radius:4px;background:var(--primary);display:inline-block;}
.sec p{margin:.2rem 0 0 1.15rem;color:var(--muted);font-size:.9rem;}

/* ---------- kartu KPI ---------- */
.kpi{background:#fff;border:1px solid var(--border2);border-radius:16px;padding:14px 16px;height:100%;
  box-shadow:0 3px 12px rgba(18,75,54,.05);}
.kpi .lab{font-size:.72rem;text-transform:uppercase;letter-spacing:.07em;color:var(--faint);font-weight:700;}
.kpi .val{font-size:1.6rem;font-weight:800;color:var(--dark);line-height:1.2;margin-top:.12rem;}
.kpi .sub{font-size:.8rem;color:var(--muted);}
.kpi.accent{border-left:4px solid var(--primary);}

/* ---------- kartu hasil prediksi ---------- */
.pred{border-radius:20px;padding:20px 22px;color:#fff;position:relative;overflow:hidden;
  box-shadow:0 12px 28px rgba(0,0,0,.13);}
.pred::after{content:"";position:absolute;right:-50px;bottom:-60px;width:200px;height:200px;border-radius:50%;background:rgba(255,255,255,.08);}
.pred .kick{font-size:.7rem;letter-spacing:.13em;text-transform:uppercase;opacity:.9;font-weight:700;}
.pred .name{font-size:1.9rem;font-weight:800;line-height:1.12;margin:.28rem 0 .1rem 0;}
.pred .raw{font-size:.82rem;opacity:.92;}
.pred .desc{margin:.55rem 0 0 0;font-size:.9rem;opacity:.95;line-height:1.45;max-width:600px;}
.pred .badge{position:absolute;top:16px;right:16px;background:rgba(255,255,255,.22);border:1px solid rgba(255,255,255,.4);
  padding:.2rem .68rem;border-radius:999px;font-size:.74rem;font-weight:700;letter-spacing:.02em;}
.pred .votes{margin-top:.9rem;display:flex;flex-direction:column;gap:.36rem;position:relative;z-index:1;}
.pred .vrow{display:flex;align-items:center;gap:.6rem;font-size:.8rem;}
.pred .vl{width:140px;font-weight:600;opacity:.95;}
.pred .track{flex:1;height:7px;border-radius:99px;background:rgba(255,255,255,.22);overflow:hidden;}
.pred .fill{height:100%;border-radius:99px;background:#fff;}
.pred .vv{width:36px;text-align:right;font-weight:700;}

/* ---------- kotak catatan ---------- */
.note{background:var(--light);border:1px solid #D3E7DC;border-radius:14px;padding:11px 15px;color:#1F3A2E;font-size:.86rem;line-height:1.5;}
.note b{color:var(--dark);}
.note.warn{background:#FDF6E7;border-color:#F0E0B8;color:#5A4212;}
.note.warn b{color:#7A5510;}

/* ---------- langkah pengolahan ---------- */
.step-t{font-size:.74rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--primary);margin-bottom:.15rem;}
.step-t span{display:inline-block;background:var(--light);border-radius:6px;padding:0 .38rem;margin-right:.3rem;}
.cap{font-size:.78rem;color:var(--faint);margin-top:.3rem;line-height:1.35;}
.cap b{color:var(--muted);}

/* ---------- tabel HTML ---------- */
table.tbl{width:100%;border-collapse:collapse;font-size:.85rem;}
table.tbl th{font-size:.72rem;text-transform:uppercase;letter-spacing:.05em;color:var(--faint);font-weight:700;
  text-align:left;padding:.45rem .55rem;border-bottom:2px solid var(--border);}
table.tbl td{padding:.48rem .55rem;border-bottom:1px solid var(--border2);color:var(--text);}
table.tbl td.num, table.tbl th.num{text-align:right;font-variant-numeric:tabular-nums;}
table.tbl tr:last-child td{border-bottom:none;}
table.tbl td.hl{font-weight:700;color:var(--dark);}
table.tbl tr.total td{font-weight:700;background:var(--light2);}
.tbl-wrap{background:#fff;border:1px solid var(--border2);border-radius:16px;padding:8px 10px 4px 10px;}

/* ---------- tetangga ---------- */
.nb{font-size:.78rem;line-height:1.35;margin-top:.25rem;}
.nb b{display:block;color:var(--dark);font-size:.82rem;}
.nb span{color:var(--faint);}
.nb .dipakai{display:inline-block;background:var(--light);color:var(--primary);border-radius:6px;padding:0 .32rem;font-weight:700;font-size:.68rem;margin-top:.15rem;}

/* ---------- flow / metode ---------- */
.flow{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;}
.stage{background:#fff;border:1px solid var(--border2);border-radius:16px;padding:12px 12px 10px 12px;box-shadow:0 3px 12px rgba(18,75,54,.04);display:flex;flex-direction:column;}
.stage-h{display:flex;align-items:center;gap:.5rem;font-size:.78rem;font-weight:800;text-transform:uppercase;letter-spacing:.07em;color:var(--dark);margin-bottom:.55rem;}
.stage-h i{font-style:normal;width:22px;height:22px;border-radius:7px;background:var(--primary);color:#fff;display:inline-flex;align-items:center;justify-content:center;font-size:.72rem;}
.fstep{background:var(--light2);border-left:3px solid var(--mid);border-radius:9px;padding:.45rem .6rem;margin-bottom:.42rem;font-size:.82rem;font-weight:700;color:var(--text);line-height:1.3;}
.fstep:last-child{margin-bottom:0;}
.fstep em{display:block;font-style:normal;font-weight:500;color:var(--muted);font-size:.74rem;margin-top:.1rem;}
.fstep b{color:var(--primary);margin-right:.25rem;}
.fstep.last{background:var(--light);border-left-color:var(--primary);}

.fx{background:#fff;border:1px solid var(--border2);border-radius:14px;padding:11px 14px;height:100%;}
.fx .t{font-size:.74rem;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--primary);}
.fx .f{font-size:.95rem;color:var(--dark);font-weight:600;margin-top:.25rem;letter-spacing:.01em;line-height:1.35;}
.fx .d{font-size:.8rem;color:var(--muted);margin-top:.2rem;}

/* ---------- gambar kotak seragam ---------- */
div[class*="st-key-kotak"] img{aspect-ratio:1/1 !important;object-fit:cover !important;border-radius:14px;border:1px solid var(--border2);}
div[class*="st-key-kotak"]{overflow:hidden;}

/* ---------- widget streamlit ---------- */
section[data-testid="stFileUploaderDropzone"]{background:#FFFFFF;border:1.5px dashed #B9D3C5;border-radius:16px;padding:16px 18px;transition:all .15s;}
section[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--primary);background:var(--light2);}
[data-testid="stFileUploaderDropzoneInstructions"] span{color:var(--faint);font-size:.8rem;}
div[data-testid="stFileUploader"]{background:transparent;}
.stTabs [data-baseweb="tab-list"]{gap:.35rem;border-bottom:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{border-radius:10px 10px 0 0;padding:.45rem 1rem;font-weight:600;color:var(--muted);}
.stTabs [aria-selected="true"]{color:var(--dark);}
.stButton>button{border-radius:12px;font-weight:600;}
.stDownloadButton>button{border-radius:12px;font-weight:600;}

/* ---------- sidebar ---------- */
.sb-brand{display:flex;align-items:center;gap:.65rem;padding:0 .25rem;}
.sb-brand img{width:44px;height:44px;border-radius:12px;border:1px solid var(--border2);padding:4px;background:#fff;}
.sb-brand .t{font-weight:800;color:var(--dark);font-size:1rem;line-height:1.15;}
.sb-brand .s{font-size:.74rem;color:var(--faint);}
.sb-card{background:var(--light2);border:1px solid var(--border2);border-radius:14px;padding:11px 13px;margin-top:.2rem;}
.sb-card .h{font-size:.7rem;text-transform:uppercase;letter-spacing:.08em;color:var(--faint);font-weight:700;margin-bottom:.35rem;}
.sb-card .row{display:flex;justify-content:space-between;font-size:.82rem;color:var(--muted);padding:.16rem 0;}
.sb-card .row b{color:var(--dark);}
.sb-foot{font-size:.72rem;color:var(--faint);line-height:1.5;padding:0 .25rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ============================================================================
# MODEL & DATA
# ============================================================================
@st.cache_resource(show_spinner=False)
def muat_model():
    return P.muat_model()


def format_fitur(nama, v):
    if nama == "Energi":
        return f"{v:.6f}"
    if nama == "Kontras":
        return f"{v:.2f}"
    return f"{v:.4f}"


def style_fig(fig, height=330, legend=True, legend_top=False, mb=10):
    leg = (dict(orientation="h", yanchor="bottom", y=1.03, x=1, xanchor="right", font=dict(size=12))
           if legend_top else
           dict(orientation="h", yanchor="bottom", y=-0.26, x=0, font=dict(size=12)))
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Segoe UI, sans-serif", size=12.5, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=34 if legend_top else 20, b=mb),
        showlegend=legend,
        legend=leg,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDER, font=dict(family="Segoe UI", color=TEXT)),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#EDF2EF", zeroline=False, linecolor=BORDER, tickfont=dict(color=MUTED))
    return fig


def potong_persegi(im, ukuran=240):
    w, h = im.size
    s = min(w, h)
    kiri, atas = (w - s) // 2, (h - s) // 2
    return im.crop((kiri, atas, kiri + s, atas + s)).resize((ukuran, ukuran), Image.LANCZOS)


def gambar_kotak(src, key, ukuran=240):
    """Tampilkan gambar sebagai kotak persegi seragam (crop tengah)."""
    im = src if isinstance(src, Image.Image) else Image.open(src)
    im = potong_persegi(im.convert("RGB"), ukuran)
    with st.container(key=key):
        st.image(im, width="stretch")


def sec(title, desc=""):
    html = f'<div class="sec"><h3>{title}</h3>'
    if desc:
        html += f"<p>{desc}</p>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def kpi_row(items, accent_first=False):
    cols = st.columns(len(items))
    for i, (lab, val, sub) in enumerate(items):
        cls = "kpi accent" if (accent_first and i == 0) else "kpi"
        with cols[i]:
            st.markdown(
                f'<div class="{cls}"><div class="lab">{lab}</div><div class="val">{val}</div>'
                f'<div class="sub">{sub}</div></div>',
                unsafe_allow_html=True,
            )


# ============================================================================
# HERO & SIDEBAR
# ============================================================================
def render_hero():
    b64 = logo_b64()
    logo = f'<img class="logo" src="data:image/png;base64,{b64}" alt="Logo UTM"/>' if b64 else ""
    st.markdown(
        f"""
        <div class="hero">
          {logo}
          <div>
            <div class="kicker">Proyek Pengolahan Citra Digital · Universitas Trunojoyo Madura</div>
            <h1>Deteksi Penyakit Daun Cabai</h1>
            <p class="sub">Klasifikasi otomatis memakai fitur warna RGB ternormalisasi, tekstur GLCM empat sudut,
            dan algoritma K-Nearest Neighbor &mdash; dijalankan langsung di peramban Anda.</p>
            <div class="chips">
              <span class="chip"><b>500</b> citra latih+uji</span>
              <span class="chip"><b>5</b> kelas penyakit</span>
              <span class="chip"><b>7</b> fitur per citra</span>
              <span class="chip"><b>k = 1</b> tetangga terdekat</span>
              <span class="chip">RGB + GLCM</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


NAV = ["Klasifikasi", "Performa Model", "Jelajah Dataset", "Cara Kerja"]
NAV_ICON = {"Klasifikasi": "🔍", "Performa Model": "📊", "Jelajah Dataset": "📁", "Cara Kerja": "📖"}


def render_sidebar(model):
    with st.sidebar:
        b64 = logo_b64()
        logo = f'<img src="data:image/png;base64,{b64}"/>' if b64 else ""
        st.markdown(
            f'<div class="sb-brand">{logo}<div><div class="t">Daun Cabai KNN</div>'
            f'<div class="s">Pengolahan Citra Digital</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
        page = st.radio("Navigasi", NAV, key="nav", label_visibility="collapsed",
                        format_func=lambda x: f"{NAV_ICON[x]}   {x}")
        st.markdown("<hr style='border:none;border-top:1px solid #E5EBE8;margin:.9rem 0 .8rem 0'/>",
                    unsafe_allow_html=True)
        m = model["metrics"]
        st.markdown(
            f"""
            <div class="sb-card">
              <div class="h">Model aktif</div>
              <div class="row"><span>Algoritma</span><b>KNN (manual)</b></div>
              <div class="row"><span>Nilai k</span><b>{model['k_final']}</b></div>
              <div class="row"><span>Fitur</span><b>3 warna + 4 tekstur</b></div>
              <div class="row"><span>Data latih</span><b>{model['Z_train'].shape[0]} vektor</b></div>
              <div class="row"><span>Akurasi uji</span><b>{m['acc_test'] * 100:.2f}%</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:.7rem'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="sb-foot">Sarah Manuella Lumban Gaol · 230441100072<br/>'
            "Berlanda Gultom · 230441100076<br/>Fakultas Teknik · 2026</div>",
            unsafe_allow_html=True,
        )
    return page


# ============================================================================
# KOMPONEN: PREDIKSI SATU CITRA
# ============================================================================
def kartu_prediksi(res, aktual=None):
    pred = res["pred"]
    warna = P.WARNA_KELAS[pred]
    badge = ""
    kelas_card = "pred"
    if aktual is not None:
        if aktual == pred:
            badge = '<div class="badge">✓ Prediksi benar</div>'
        else:
            badge = '<div class="badge">✗ Prediksi belum tepat</div>'
    komposisi = res["komposisi_lima"]
    baris = ""
    for cls in P.CLASSES:
        jml = komposisi.get(cls, 0)
        pct = jml / 5 * 100
        baris += (
            f'<div class="vrow"><div class="vl">{P.LABEL_ID[cls]}</div>'
            f'<div class="track"><div class="fill" style="width:{pct:.0f}%"></div></div>'
            f'<div class="vv">{jml}/5</div></div>'
        )
    if aktual is not None and aktual != pred:
        kelas_card = "pred"
        extra = f'<div class="raw" style="margin-top:.35rem">Kelas aktual: <b>{P.LABEL_ID[aktual]}</b> ({aktual})</div>'
    else:
        extra = ""
    st.markdown(
        f"""
        <div class="{kelas_card}" style="background:linear-gradient(135deg,{warna} 0%,{gelap(warna, 0.72)} 100%)">
          {badge}
          <div class="kick">Hasil klasifikasi</div>
          <div class="name">{P.LABEL_ID[pred]}</div>
          <div class="raw">kelas model: <b>{pred}</b> &nbsp;·&nbsp; jarak tetangga terdekat: <b>{res['jarak_terdekat']:.4f}</b></div>
          {extra}
          <p class="desc">{P.DESKRIPSI[pred]}</p>
          <div class="votes">
            <div class="kick" style="margin-bottom:.1rem">Komposisi 5 tetangga terdekat</div>
            {baris}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel_tetangga(res):
    st.markdown(
        '<div class="step-t"><span>5</span>Tetangga terdekat di data latih</div>',
        unsafe_allow_html=True,
    )
    tetangga = res["tetangga"][:5]
    cols = st.columns(5)
    for col, t in zip(cols, tetangga):
        with col:
            gambar_kotak(t["path"], f"kotak_nb_{t['peringkat']}")
            pakai = '<span class="dipakai">dipakai (k=1)</span>' if t["dipakai"] else ""
            st.markdown(
                f'<div class="nb"><b>{P.LABEL_ID[t["kelas"]]}</b>'
                f'<span>jarak {t["jarak"]:.4f}</span>{pakai}</div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        '<div class="cap" style="margin-top:.45rem">Model memilih kelas dari tetangga dengan jarak Euclidean terkecil '
        "pada ruang 7 fitur ternormalisasi. Bila 5 tetangga teratas berasal dari beberapa kelas, citra tersebut "
        "berada di daerah yang sulit dibedakan oleh model.</div>",
        unsafe_allow_html=True,
    )


def tabel_fitur(res, model):
    pred = res["pred"]
    z = res["z"]
    rows = ""
    for i, nama in enumerate(P.NAMA_FITUR):
        raw = res["fitur"][i] if "fitur" in res else None
        rows += (
            f"<tr><td class='hl'>{nama}</td><td class='num'>{format_fitur(nama, raw)}</td>"
            f"<td class='num'>{z[i]:.3f}</td>"
            f"<td class='num'>{format_fitur(nama, model['stat_kelas'].loc[pred, nama])}</td></tr>"
        )
    st.markdown(
        f"""
        <div class="tbl-wrap"><table class="tbl">
          <tr><th>Fitur</th><th class="num">Nilai asli</th><th class="num">Ternormalisasi (z)</th>
              <th class="num">Rata-rata kelas prediksi</th></tr>
          {rows}
        </table></div>
        """,
        unsafe_allow_html=True,
    )


def tabel_glcm(per_sudut):
    rows = ""
    for s, v in zip(P.SUDUT_GLCM, per_sudut):
        rows += (
            f"<tr><td class='hl'>{s}°</td><td class='num'>{v[0]:.6f}</td><td class='num'>{v[1]:.4f}</td>"
            f"<td class='num'>{v[2]:.4f}</td><td class='num'>{v[3]:.4f}</td></tr>"
        )
    avg = per_sudut.mean(axis=0)
    rows += (
        f"<tr class='total'><td>Rata-rata</td><td class='num'>{avg[0]:.6f}</td><td class='num'>{avg[1]:.4f}</td>"
        f"<td class='num'>{avg[2]:.4f}</td><td class='num'>{avg[3]:.4f}</td></tr>"
    )
    st.markdown(
        f"""
        <div class="tbl-wrap"><table class="tbl">
          <tr><th>Sudut GLCM (d = 1)</th><th class="num">Energi</th><th class="num">Kontras</th>
              <th class="num">Homogenitas</th><th class="num">Korelasi</th></tr>
          {rows}
        </table></div>
        """,
        unsafe_allow_html=True,
    )


def chart_fitur_norm(res):
    z = res["z"]
    fig = go.Figure(go.Bar(
        x=z, y=P.NAMA_FITUR, orientation="h",
        marker=dict(color=PRIMARY, line=dict(width=0)),
        text=[f"{v:.2f}" for v in z], textposition="outside",
        textfont=dict(color=MUTED, size=11),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 1.15], title=dict(text="nilai ternormalisasi (0–1)", font=dict(size=11, color=FAINT)),
                     showgrid=True, gridcolor="#EDF2EF")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(bargap=0.35)
    style_fig(fig, height=280, legend=False)
    fig.update_layout(margin=dict(l=10, r=20, t=8, b=10))
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# ============================================================================
# HALAMAN 1 · KLASIFIKASI
# ============================================================================
def _tab_satu_citra(model):
    sumber = st.radio("Sumber citra", ["Unggah citra sendiri", "Contoh dari data uji"],
                      horizontal=True, key="sumber", label_visibility="collapsed")

    citra = None
    aktual = None
    nama_sumber = ""
    if sumber == "Unggah citra sendiri":
        kiri, kanan = st.columns([1.15, 1])
        with kiri:
            unggah = st.file_uploader(
                "Unggah citra daun cabai (JPG/PNG)",
                type=["jpg", "jpeg", "png"], key="unggah_satu",
                help="Gunakan citra satu daun dengan pencahayaan cukup. Ukuran berapa pun akan di-crop menjadi 100×100.",
            )
        with kanan:
            st.markdown(
                """
                <div class="note">
                  <b>Tips agar hasil maksimal</b><br/>
                  • Ambil foto daun dari jarak dekat dengan pencahayaan merata.<br/>
                  • Hindari bayangan berat dan latar yang terlalu ramai.<br/>
                  • Citra akan dipotong persegi dari bagian tengah lalu diperkecil ke 100×100 piksel.
                </div>
                """,
                unsafe_allow_html=True,
            )
        if unggah is not None:
            try:
                citra = Image.open(io.BytesIO(unggah.getvalue())).convert("RGB")
                nama_sumber = unggah.name
            except Exception:
                st.error("Berkas tidak dapat dibaca sebagai gambar. Pastikan format JPG atau PNG.")
    else:
        contoh = [r for r in model["paths"] if r.replace("\\", "/").split("/")[0] == "test"]
        if "pilih_contoh" not in st.session_state or st.session_state["pilih_contoh"] not in contoh:
            st.session_state["pilih_contoh"] = contoh[0]

        def _acak():
            st.session_state["pilih_contoh"] = random.choice(contoh)

        kiri, kanan = st.columns([1.15, 1])
        with kiri:
            pilihan = st.selectbox(
                "Pilih citra dari data uji (50 citra, 10 per kelas)",
                contoh,
                format_func=lambda r: f"{P.LABEL_ID[r.replace(chr(92), '/').split('/')[1]]}  ·  {os.path.basename(r)}",
                key="pilih_contoh",
            )
            st.button("🎲  Ambil contoh acak", on_click=_acak, type="secondary")
        with kanan:
            st.markdown(
                """
                <div class="note">
                  <b>Tentang data uji</b><br/>
                  Data uji berisi 50 citra (10 per kelas) yang tidak pernah dipakai saat pelatihan maupun
                  pemilihan nilai k. Karena itu kelas aktualnya dapat ditampilkan untuk membandingkan
                  prediksi model dengan kenyataan.
                </div>
                """,
                unsafe_allow_html=True,
            )
        rel = pilihan
        citra = P.buka_rgb(os.path.join(P.DATA_DIR, rel))
        kelas_rel = rel.replace("\\", "/").split("/")[1]
        aktual = kelas_rel
        nama_sumber = os.path.basename(rel)

    if citra is None:
        st.markdown(
            '<div class="note" style="margin-top:.8rem">Belum ada citra yang dipilih. '
            "Unggah berkas di atas atau pindah ke tab <b>Contoh dari data uji</b>.</div>",
            unsafe_allow_html=True,
        )
        return

    with st.spinner("Mengekstrak fitur RGB dan GLCM..."):
        info = P.ekstraksi_fitur_lengkap(citra)
        res = P.prediksi_detail(model, info["fitur"])
        res["fitur"] = info["fitur"]

    # ---------- langkah pengolahan ----------
    sec("Langkah pengolahan citra", f"Citra sumber: {nama_sumber}")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="step-t"><span>1</span>Citra asli</div>', unsafe_allow_html=True)
        st.image(info["im_asli"], width="stretch")
        st.markdown(f'<div class="cap"><b>{info["info"]["lebar"]}×{info["info"]["tinggi"]} piksel</b> · RGB</div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="step-t"><span>2</span>Center crop</div>', unsafe_allow_html=True)
        st.image(info["im_crop"], width="stretch")
        st.markdown(f'<div class="cap"><b>{info["info"]["sisi"]}×{info["info"]["sisi"]} piksel</b> · potong dari tengah</div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="step-t"><span>3</span>Resize 100×100</div>', unsafe_allow_html=True)
        st.image(info["im_resize"], width="stretch")
        st.markdown('<div class="cap"><b>10.000 piksel</b> · masukan RGB dan grayscale</div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="step-t"><span>4</span>Grayscale</div>', unsafe_allow_html=True)
        st.image(Image.fromarray(info["gray"]).convert("RGB"), width="stretch")
        st.markdown('<div class="cap"><b>Average (R+G+B)/3</b> · masukan GLCM</div>', unsafe_allow_html=True)

    # ---------- hasil ----------
    sec("Hasil klasifikasi", "Prediksi KNN (k = 1) beserta tetangga terdekat yang menjadi dasar keputusan.")
    kiri, kanan = st.columns([1.05, 1])
    with kiri:
        kartu_prediksi(res, aktual=aktual)
    with kanan:
        panel_tetangga(res)

    # ---------- fitur ----------
    sec("Fitur yang diekstrak", "Tujuh fitur per citra: 3 fitur warna (Langkah 5) dan 4 fitur tekstur GLCM (Langkah 7).")
    kiri, kanan = st.columns([1.1, 1])
    with kiri:
        tabel_fitur(res, model)
    with kanan:
        chart_fitur_norm(res)
        st.markdown(
            '<div class="cap">Setelah normalisasi min-max, ketujuh fitur berada pada rentang 0–1 sehingga fitur '
            "Kontras yang bernilai ratusan tidak mendominasi jarak Euclidean.</div>",
            unsafe_allow_html=True,
        )

    sec("Tekstur GLCM per sudut", "Empat ciri dihitung pada sudut 0°, 45°, 90°, dan 135° dengan jarak d = 1, lalu dirata-ratakan.")
    kiri, kanan = st.columns([1.1, 1])
    with kiri:
        tabel_glcm(info["per_sudut"])
    with kanan:
        st.markdown(
            """
            <div class="note">
              <b>Membaca tabel</b><br/>
              Energi tinggi berarti tekstur seragam; Kontras tinggi berarti banyak perbedaan intensitas tajam
              antar piksel bertetangga; Homogenitas tinggi berarti tekstur lembut; Korelasi mendekati 1 berarti
              intensitas piksel bertetangga saling berkaitan kuat.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="note warn" style="margin-top:1rem"><b>Catatan penting.</b> Model ini dilatih dari 400 citra '
        f"(80 per kelas) dan mencapai akurasi <b>{model['metrics']['acc_test'] * 100:.2f}%</b> pada 50 citra uji. "
        "Hasil prediksi sebaiknya dipakai sebagai pendamping pengamatan, bukan satu-satunya dasar diagnosis.</div>",
        unsafe_allow_html=True,
    )



def _tab_banyak_citra(model):
    unggah_banyak = st.file_uploader(
        "Unggah beberapa citra sekaligus (JPG/PNG)",
        type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="unggah_banyak",
    )
    if not unggah_banyak:
        st.markdown(
            """
            <div class="note">
              <b>Klasifikasi banyak citra.</b> Seret beberapa berkas foto daun cabai ke kotak di atas.
              Setiap citra diproses dengan pipeline yang sama (cropping 100×100 → 7 fitur → normalisasi → KNN),
              lalu hasilnya ditampilkan dalam tabel yang dapat diunduh sebagai CSV.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    baris = []
    preview = []
    with st.spinner(f"Memproses {len(unggah_banyak)} citra..."):
        for f in unggah_banyak:
            try:
                im = Image.open(io.BytesIO(f.getvalue())).convert("RGB")
            except Exception:
                baris.append({"Berkas": f.name, "Prediksi": "Tidak terbaca", "Kelas model": "-",
                              "Jarak terdekat": np.nan, "Komposisi 5 tetangga": "-"})
                continue
            info = P.ekstraksi_fitur_lengkap(im)
            res = P.prediksi_detail(model, info["fitur"])
            komp = ", ".join(f"{NAMA_PENDEK[k]} {v}" for k, v in sorted(res["komposisi_lima"].items(), key=lambda x: -x[1]))
            baris.append({
                "Berkas": f.name,
                "Prediksi": P.LABEL_ID[res["pred"]],
                "Kelas model": res["pred"],
                "Jarak terdekat": round(res["jarak_terdekat"], 4),
                "Komposisi 5 tetangga": komp,
            })
            preview.append((im, res["pred"]))

    df_hasil = pd.DataFrame(baris)
    ok = df_hasil[df_hasil["Kelas model"] != "-"]

    kpi_row([
        ("Total citra", str(len(df_hasil)), "diproses"),
        ("Kelas terbanyak", P.LABEL_ID[ok["Kelas model"].value_counts().idxmax()] if len(ok) else "-",
         f"{int(ok['Kelas model'].value_counts().max()) if len(ok) else 0} citra"),
        ("Rata-rata jarak", f"{ok['Jarak terdekat'].mean():.4f}" if len(ok) else "-", "ke tetangga terdekat"),
        ("Kelas terdeteksi", f"{ok['Kelas model'].nunique() if len(ok) else 0}/5", "jenis penyakit"),
    ], accent_first=True)

    sec("Ringkasan prediksi", "Sebaran kelas hasil klasifikasi pada citra yang diunggah.")
    st.dataframe(
        df_hasil, hide_index=True, width="stretch",
        column_config={
            "Berkas": st.column_config.TextColumn("Berkas", width="medium"),
            "Prediksi": st.column_config.TextColumn("Prediksi", width="small"),
            "Kelas model": st.column_config.TextColumn("Kelas", width="small"),
            "Jarak terdekat": st.column_config.NumberColumn("Jarak", format="%.4f", width="small"),
            "Komposisi 5 tetangga": st.column_config.TextColumn("Komposisi 5 tetangga", width="large"),
        },
    )
    st.download_button(
        "⬇️  Unduh hasil sebagai CSV",
        data=df_hasil.to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_klasifikasi_daun_cabai.csv",
        mime="text/csv",
    )
    kiri, kanan = st.columns([1.15, 1])
    with kiri:
        if len(ok):
            hitung = ok["Prediksi"].value_counts().reindex([P.LABEL_ID[c] for c in P.CLASSES]).fillna(0)
            warna_map = {P.LABEL_ID[c]: PLOT_COLORS[c] for c in P.CLASSES}
            fig = go.Figure(go.Bar(
                x=hitung.values, y=hitung.index, orientation="h",
                marker=dict(color=[warna_map[k] for k in hitung.index]),
                text=[int(v) for v in hitung.values], textposition="outside",
                hovertemplate="%{y}: %{x} citra<extra></extra>",
            ))
            fig.update_xaxes(showgrid=True, gridcolor="#EDF2EF", dtick=1,
                             title=dict(text="jumlah citra", font=dict(size=12, color=FAINT)))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(bargap=0.4)
            style_fig(fig, height=270, legend=False)
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    with kanan:
        st.markdown(
            """
            <div class="note">
              <b>Cara membaca hasil.</b> Kolom <b>Jarak</b> adalah jarak Euclidean terkecil ke vektor latih
              pada ruang 7 fitur ternormalisasi; makin kecil berarti citra makin mirip data latih.
              Kolom <b>Komposisi 5 tetangga</b> menunjukkan sebaran kelas dari lima tetangga terdekat:
              bila terdiri dari satu kelas saja, model cenderung yakin; bila bercampur, citra berada
              di daerah yang sulit dibedakan. Untuk melihat rincian satu citra, gunakan tab
              <b>Klasifikasi satu citra</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    sec("Pratinjau citra", "Menampilkan maksimal 12 citra pertama beserta hasil prediksinya.")
    tampil = preview[:12]
    ncol = 6
    for mulai in range(0, len(tampil), ncol):
        cols = st.columns(ncol)
        for j, (col, (im, pred)) in enumerate(zip(cols, tampil[mulai:mulai + ncol])):
            with col:
                gambar_kotak(im, f"kotak_batch_{mulai + j}")
                st.markdown(
                    f'<div class="nb"><b style="color:{P.WARNA_KELAS[pred]}">{P.LABEL_ID[pred]}</b>'
                    f'<span style="font-size:.7rem;color:{FAINT}">{pred}</span></div>',
                    unsafe_allow_html=True,
                )




def halaman_klasifikasi(model):
    render_hero()
    sec("Klasifikasi Citra", "Unggah foto daun cabai atau pilih contoh dari data uji untuk melihat seluruh proses pengolahan citra.")
    tab1, tab2 = st.tabs(["🔍  Klasifikasi satu citra", "🗂️  Klasifikasi banyak citra"])
    with tab1:
        _tab_satu_citra(model)
    with tab2:
        _tab_banyak_citra(model)


# ============================================================================
# HALAMAN 2 · PERFORMA MODEL
# ============================================================================
def halaman_performa(model):
    m = model["metrics"]
    kpi_row([
        ("Akurasi latih", f"{m['acc_train'] * 100:.2f}%", "400 citra latih"),
        ("Akurasi validasi", f"{m['acc_val'] * 100:.2f}%", "50 citra validasi"),
        ("Akurasi uji", f"{m['acc_test'] * 100:.2f}%", "50 citra uji"),
        ("F1-score makro", f"{m['macro_f1'] * 100:.2f}%", "rata-rata 5 kelas"),
        ("Nilai k", str(model["k_final"]), "dipilih dari validasi"),
    ], accent_first=True)

    sec("Pemilihan nilai k", "Akurasi KNN untuk k = 1 sampai 15. Nilai k terbaik dipilih dari data validasi, bukan dari data uji.")
    dfk = model["k_table"]
    fig = go.Figure()
    for kolom, warna, dash, simbol in [("Latih", "#8B9C96", "dot", "circle"),
                                       ("Validasi", PRIMARY, "solid", "circle"),
                                       ("Uji", "#B7791F", "dash", "circle")]:
        fig.add_trace(go.Scatter(
            x=dfk["k"], y=dfk[kolom] * 100, mode="lines+markers", name=kolom,
            line=dict(color=warna, width=3 if kolom == "Validasi" else 2.2, dash=dash),
            marker=dict(size=8, color=warna, line=dict(color="#fff", width=1.5)),
            hovertemplate="k = %{x}<br>akurasi " + kolom.lower() + ": %{y:.1f}%<extra></extra>",
        ))
    fig.add_vline(x=model["k_final"], line=dict(color=PRIMARY, width=1.2, dash="dash"))
    fig.add_annotation(x=model["k_final"], y=100, text=f"k terbaik = {model['k_final']}", showarrow=False,
                       yshift=8, font=dict(size=11.5, color=PRIMARY, family="Segoe UI"))
    fig.update_xaxes(tickvals=dfk["k"].tolist(), title=dict(text="nilai k", font=dict(size=12, color=FAINT)), showgrid=False)
    fig.update_yaxes(range=[30, 105], title=dict(text="akurasi (%)", font=dict(size=12, color=FAINT)))
    style_fig(fig, height=360, legend_top=True)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})

    sec("Confusion matrix data uji", "Baris = kelas aktual, kolom = kelas prediksi. Diagonal adalah prediksi benar (total 24 dari 50 citra).")
    cm = np.array(m["confusion_matrix"])
    kiri, kanan = st.columns([1.05, 1])
    with kiri:
        teks = [[str(v) for v in row] for row in cm]
        fig = go.Figure(go.Heatmap(
            z=cm, x=P.CLASSES, y=P.CLASSES, text=teks, texttemplate="%{text}",
            colorscale=[[0, "#F0F7F3"], [0.45, "#A9D3BF"], [1, PRIMARY]],
            showscale=False, xgap=5, ygap=5,
            hovertemplate="Aktual %{y}<br>Prediksi %{x}<br>%{z} citra<extra></extra>",
            textfont=dict(size=14, family="Segoe UI"),
        ))
        fig.update_xaxes(title=dict(text="kelas prediksi", font=dict(size=12, color=FAINT)), side="bottom")
        fig.update_yaxes(title=dict(text="kelas aktual", font=dict(size=12, color=FAINT)), autorange="reversed")
        style_fig(fig, height=420, legend=False)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    with kanan:
        sec("Metrik per kelas", "Presisi = ketepatan prediksi; recall = kemampuan menemukan kelas; F1 = keseimbangan keduanya.")
        pk = pd.DataFrame(m["per_kelas"])
        fig = go.Figure()
        for kolom, warna in [("Presisi", PRIMARY), ("Recall", MID), ("F1", "#B7791F")]:
            fig.add_trace(go.Bar(
                x=pk["Kelas"], y=pk[kolom] * 100, name=kolom,
                marker=dict(color=warna, line=dict(width=0)),
                hovertemplate="%{x}<br>" + kolom + ": %{y:.1f}%<extra></extra>",
            ))
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        fig.update_yaxes(range=[0, 100], ticksuffix="%")
        style_fig(fig, height=300)
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        rows = ""
        for _, r in pk.iterrows():
            rows += (
                f"<tr><td class='hl'>{P.LABEL_ID[r['Kelas']]}</td><td class='num'>{r['Presisi'] * 100:.2f}%</td>"
                f"<td class='num'>{r['Recall'] * 100:.2f}%</td><td class='num'>{r['F1'] * 100:.2f}%</td>"
                f"<td class='num'>{int(r['Support'])}</td></tr>"
            )
        rows += (
            f"<tr class='total'><td>Makro</td><td class='num'>{m['macro_precision'] * 100:.2f}%</td>"
            f"<td class='num'>{m['macro_recall'] * 100:.2f}%</td><td class='num'>{m['macro_f1'] * 100:.2f}%</td>"
            f"<td class='num'>{int(pk['Support'].sum())}</td></tr>"
        )
        st.markdown(
            f"""
            <div class="tbl-wrap"><table class="tbl">
              <tr><th>Kelas</th><th class="num">Presisi</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Data uji</th></tr>
              {rows}
            </table></div>
            """,
            unsafe_allow_html=True,
        )

    sec("Perbandingan dengan jurnal acuan", "Alur yang sama (RGB + GLCM + KNN, k = 1) diterapkan pada objek dan jumlah kelas yang berbeda.")
    st.markdown(
        f"""
        <div class="tbl-wrap"><table class="tbl">
          <tr><th>Aspek</th><th>Jurnal referensi (Astiningrum dkk., 2020)</th><th>Proyek ini</th></tr>
          <tr><td class="hl">Objek</td><td>Daun tomat</td><td>Daun cabai</td></tr>
          <tr><td class="hl">Jumlah kelas</td><td>3 kelas</td><td>5 kelas</td></tr>
          <tr><td class="hl">Jumlah data</td><td>750 citra (600 latih / 150 uji)</td><td>500 citra (400 latih / 50 validasi / 50 uji)</td></tr>
          <tr><td class="hl">Fitur</td><td>RGB ternormalisasi + GLCM (7 fitur)</td><td>RGB ternormalisasi + GLCM (7 fitur)</td></tr>
          <tr><td class="hl">k terbaik</td><td>k = 1</td><td>k = {model["k_final"]}</td></tr>
          <tr class="total"><td>Akurasi uji</td><td>92,89%</td><td>{m['acc_test'] * 100:.2f}%</td></tr>
        </table></div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="note" style="margin-top:.9rem"><b>Mengapa berbeda?</b> Jumlah kelas lebih banyak dengan gejala yang mirip '
        "(daun menguning vs daun keriting), data latih per kelas lebih sedikit (80 vs 200 citra), latar citra belum tersegmentasi, "
        "dan fitur global (rata-rata RGB + GLCM) belum menangkap bentuk bercak atau keriting daun secara lokal.</div>",
        unsafe_allow_html=True,
    )


# ============================================================================
# HALAMAN 3 · JELAJAH DATASET
# ============================================================================
def halaman_dataset(model):
    j = model["jumlah"]
    kpi_row([
        ("Total citra", str(j["total"]), "JPG RGB"),
        ("Kelas", "5", "healthy · leaf curl · leaf spot · whitefly · yellowish"),
        ("Data latih / validasi / uji", f"{j['train']} / {j['val']} / {j['test']}", "80 / 10 / 10 per kelas"),
        ("Fitur", "7", "3 warna + 4 tekstur"),
    ], accent_first=True)

    sec("Sebaran data per kelas", "Setiap kelas memiliki 100 citra yang dibagi 80 latih, 10 validasi, dan 10 uji.")
    kiri, kanan = st.columns([1.05, 1])
    with kiri:
        dist = model["distribusi"]
        fig = go.Figure()
        for split, warna in [("train", PRIMARY), ("val", MID), ("test", "#B7791F")]:
            fig.add_trace(go.Bar(
                y=[P.LABEL_ID[c] for c in dist.index], x=dist[split], orientation="h", name=split.capitalize(),
                marker=dict(color=warna), hovertemplate="%{y}<br>" + split + ": %{x} citra<extra></extra>",
            ))
        fig.update_layout(barmode="stack", bargap=0.35)
        fig.update_xaxes(showgrid=True, gridcolor="#EDF2EF", title=dict(text="jumlah citra", font=dict(size=12, color=FAINT)))
        fig.update_yaxes(autorange="reversed")
        style_fig(fig, height=300, legend_top=True, mb=30)
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    with kanan:
        st.markdown(
            """
            <div class="note">
              <b>Chili Plant Disease.</b> Dataset berisi 500 citra daun cabai berformat JPG RGB dalam lima kelas.
              Terdapat 139 ukuran citra yang berbeda, sehingga Langkah 4 (cropping 100×100) wajib dilakukan agar
              jumlah piksel setiap citra sama.<br/><br/>
              <b>Pembagian data.</b> Data latih (400) dipakai membentuk vektor tetangga KNN dan menghitung parameter
              normalisasi min-max; data validasi (50) dipakai memilih nilai k; data uji (50) hanya dipakai sekali
              untuk evaluasi akhir.
            </div>
            """,
            unsafe_allow_html=True,
        )

    sec("Galeri kelas", "Contoh citra dari data latih untuk setiap kelas, beserta rata-rata fitur kelasnya.")
    cols = st.columns(5)
    for gi, (col, cls) in enumerate(zip(cols, P.CLASSES)):
        with col:
            contoh = [r for r, k in zip(model["paths"], model["kelas"]) if k == cls and r.startswith("train")]
            img_path = os.path.join(P.DATA_DIR, contoh[0])
            gambar_kotak(img_path, f"kotak_gal_{gi}")
            stat = model["stat_kelas"].loc[cls]
            st.markdown(
                f"""
                <div style="margin-top:.45rem">
                  <div style="font-size:.95rem;font-weight:800;color:{DARK};line-height:1.25">{P.LABEL_ID[cls]}</div>
                  <div style="font-size:.7rem;color:{FAINT};text-transform:uppercase;letter-spacing:.06em">{cls} · 100 citra</div>
                  <div style="font-size:.8rem;color:{MUTED};line-height:1.4;margin-top:.3rem">{P.DESKRIPSI[cls]}</div>
                  <div style="font-size:.72rem;color:{FAINT};margin-top:.35rem;line-height:1.6">
                    RGB &nbsp;{stat['R_norm']:.3f} · {stat['G_norm']:.3f} · {stat['B_norm']:.3f}<br/>
                    Kontras {stat['Kontras']:.0f} · Homog. {stat['Homogenitas']:.3f}<br/>
                    Korelasi {stat['Korelasi']:.3f}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    sec("Profil fitur tiap kelas", "Rata-rata fitur pada data latih yang dinormalisasi min–max antar kelas untuk memudahkan perbandingan.")
    kiri, tengah, kanan = st.columns([0.3, 1.4, 0.3])
    with tengah:
        stat = model["stat_kelas"][P.NAMA_FITUR]
        norm = (stat - stat.min()) / (stat.max() - stat.min())
        theta = P.NAMA_FITUR + [P.NAMA_FITUR[0]]
        fig = go.Figure()
        for cls in P.CLASSES:
            r = norm.loc[cls].tolist()
            fig.add_trace(go.Scatterpolar(
                r=r + [r[0]], theta=theta, name=P.LABEL_ID[cls], fill="toself", opacity=0.16,
                line=dict(color=PLOT_COLORS[cls], width=2.4),
                hovertemplate="%{theta}: %{r:.2f}<extra>" + P.LABEL_ID[cls] + "</extra>",
            ))
        fig.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 1], tickvals=[0.5, 1], tickfont=dict(size=9, color=FAINT), gridcolor="#E5EBE8"),
                angularaxis=dict(tickfont=dict(size=11.5, color=MUTED), gridcolor="#E5EBE8"),
            ),
            showlegend=True, height=470,
            legend=dict(orientation="h", yanchor="top", y=-0.05, x=0.5, xanchor="center", font=dict(size=11.5)),
            margin=dict(l=70, r=70, t=24, b=92),
            font=dict(family="Segoe UI", color=TEXT),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    rows = ""
    for cls in P.CLASSES:
        s = model["stat_kelas"].loc[cls]
        rows += (
            f"<tr><td class='hl'>{P.LABEL_ID[cls]}</td><td class='num'>{s['R_norm']:.3f}</td>"
            f"<td class='num'>{s['G_norm']:.3f}</td><td class='num'>{s['B_norm']:.3f}</td>"
            f"<td class='num'>{s['Energi']:.6f}</td><td class='num'>{s['Kontras']:.1f}</td>"
            f"<td class='num'>{s['Homogenitas']:.3f}</td><td class='num'>{s['Korelasi']:.3f}</td></tr>"
        )
    st.markdown(
        f"""
        <div class="tbl-wrap"><table class="tbl">
          <tr><th>Kelas</th><th class="num">R_norm</th><th class="num">G_norm</th><th class="num">B_norm</th>
              <th class="num">Energi</th><th class="num">Kontras</th><th class="num">Homogenitas</th><th class="num">Korelasi</th></tr>
          {rows}
        </table></div>
        """,
        unsafe_allow_html=True,
    )

    sec("Sebaran fitur", "Pilih salah satu fitur untuk melihat sebaran nilainya pada tiap kelas di seluruh 500 citra.")
    fitur_pilih = st.selectbox("Fitur", P.NAMA_FITUR, index=0, key="fitur_box", label_visibility="collapsed")
    df_fitur = model["df_fitur"]
    fig = go.Figure()
    for cls in P.CLASSES:
        sub = df_fitur[df_fitur["kelas"] == cls][fitur_pilih]
        fig.add_trace(go.Box(
            y=sub, name=P.LABEL_ID[cls], marker=dict(color=PLOT_COLORS[cls], size=4),
            line=dict(width=1.6), boxpoints="outliers", boxmean=True,
            hovertemplate="%{y:.4f}<extra>" + P.LABEL_ID[cls] + "</extra>",
        ))
    fig.update_layout(showlegend=False)
    style_fig(fig, height=340, legend=False)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# ============================================================================
# HALAMAN 4 · CARA KERJA
# ============================================================================
def halaman_metode(model):
    sec("Alur pengolahan citra", "Empat belas langkah mengikuti jurnal acuan, dijalankan berurutan di dalam aplikasi ini.")
    stages = [
        ("1", "Persiapan data", [
            ("1–3", "Akuisisi &amp; validasi citra", "500 citra JPG · 5 kelas"),
            ("4", "Cropping 100×100", "center crop + resize LANCZOS"),
        ]),
        ("2", "Fitur warna", [
            ("5", "Normalisasi RGB", "R′, G′, B′ → 3 fitur"),
        ]),
        ("3", "Fitur tekstur", [
            ("6", "Konversi grayscale", "(R+G+B)/3 → 10.000 piksel"),
            ("7", "Tekstur GLCM", "4 sudut, d = 1 → 4 fitur"),
        ]),
        ("4", "Klasifikasi", [
            ("8", "Dataset 500×7", "3 warna + 4 tekstur"),
            ("9–10", "Normalisasi min–max", "min &amp; max dari data latih"),
            ("11–14", "KNN &amp; evaluasi", "jarak → urut → k → voting"),
        ]),
    ]
    html = '<div class="flow">'
    for no, judul, steps in stages:
        html += f'<div class="stage"><div class="stage-h"><i>{no}</i>{judul}</div>'
        for i, (kode, nama, sub) in enumerate(steps):
            last = " last" if kode.startswith(("11", "4")) and judul == "Klasifikasi" else ""
            html += f'<div class="fstep{last}"><b>{kode}</b>{nama}<em>{sub}</em></div>'
        html += "</div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    sec("Rumus yang dipakai", "Seluruh perhitungan ditulis manual dengan NumPy, tanpa pustaka ekstraksi fitur siap pakai.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            """
            <div class="fx"><div class="t">Persamaan (1)–(3) · Warna</div>
              <div class="f">R′ = R / (R+G+B)</div>
              <div class="f">G′ = G / (R+G+B)</div>
              <div class="f">B′ = B / (R+G+B)</div>
              <div class="d">Dihitung tiap piksel lalu dirata-ratakan menjadi R_norm, G_norm, B_norm.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="fx"><div class="t">Persamaan (4) · Grayscale</div>
              <div class="f">I = (R + G + B) / 3</div>
              <div class="d">Tiga kanal warna menjadi satu intensitas 0–255 (8-bit) berukuran 100×100.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="fx"><div class="t">Persamaan (5)–(8) · GLCM</div>
              <div class="f">Energi = Σ P(i,j)²</div>
              <div class="f">Kontras = Σ (i−j)² P(i,j)</div>
              <div class="f">Homog. = Σ P(i,j) / (1+|i−j|)</div>
              <div class="f">Korelasi = Σ (i−μi)(j−μj)P / σiσj</div>
              <div class="d">Matriks 256×256 per sudut, d = 1; ciri dirata-ratakan dari 4 sudut.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="fx"><div class="t">Persamaan (9)–(10) · KNN</div>
              <div class="f">d(x,z) = √Σ (xᵢ − zᵢ)²</div>
              <div class="f">x′ = (x − min) / (max − min)</div>
              <div class="d">Jarak Euclidean ke 400 vektor latih, ambil k tetangga, lalu voting mayoritas.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    sec("Parameter model", "Nilai yang dipakai pada pelatihan lokal dan saat aplikasi memprediksi.")
    param = [
        ("Ukuran citra setelah cropping", "100 × 100 piksel"),
        ("Sudut GLCM", "0°, 45°, 90°, 135°"),
        ("Jarak & level GLCM", "d = 1 · 256 level keabuan"),
        ("Jumlah fitur", "7 (3 warna + 4 tekstur)"),
        ("Metrik jarak", "Euclidean"),
        ("Nilai k", f"{model['k_final']} (dipilih dari data validasi)"),
        ("Normalisasi", "min–max, parameter dari 400 data latih"),
        ("Data latih", f"{model['Z_train'].shape[0]} vektor ternormalisasi"),
    ]
    rows = "".join(f"<tr><td class='hl'>{k}</td><td>{v}</td></tr>" for k, v in param)
    kiri, kanan = st.columns([1.1, 1])
    with kiri:
        st.markdown(f'<div class="tbl-wrap"><table class="tbl"><tr><th>Komponen</th><th>Nilai</th></tr>{rows}</table></div>',
                    unsafe_allow_html=True)
    with kanan:
        st.markdown(
            f"""
            <div class="note">
              <b>Dibangun ulang secara lokal.</b> Model pada aplikasi ini dibangun dari notebook Colab
              <i>Klasifikasi_Penyakit_Daun_Cabai_RGB_GLCM_KNN.ipynb</i> dengan fungsi yang sama (berkas <code>pipeline.py</code>),
              lalu dilatih sekali di komputer melalui <code>train_model.py</code>. Artefak tersimpan di
              <code>artifacts/model.pkl</code>.<br/><br/>
              Terakhir dilatih: <b>{model['dibuat']}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="note" style="margin-top:.6rem">
              <b>Struktur folder</b><br/>
              <code>app.py</code> · antarmuka Streamlit<br/>
              <code>pipeline.py</code> · ekstraksi fitur &amp; KNN<br/>
              <code>train_model.py</code> · pelatihan &amp; artefak<br/>
              <code>data/</code> · dataset &amp; tabel fitur<br/>
              <code>artifacts/</code> · model.pkl
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="cap" style="margin-top:.7rem">Untuk membangun ulang model: <code>python train_model.py</code>, '
        "lalu jalankan aplikasi dengan <code>streamlit run app.py</code>.</div>",
        unsafe_allow_html=True,
    )


# ============================================================================
# MAIN
# ============================================================================
def main():
    if not os.path.exists(P.ARTIFACT_PATH):
        st.error("Berkas model belum ada. Jalankan `python train_model.py` terlebih dahulu di folder streamlit-daun-cabai.")
        st.stop()
    model = muat_model()
    page = render_sidebar(model)
    if page == "Klasifikasi":
        halaman_klasifikasi(model)
    elif page == "Performa Model":
        halaman_performa(model)
    elif page == "Jelajah Dataset":
        halaman_dataset(model)
    else:
        halaman_metode(model)


if __name__ == "__main__":
    main()
