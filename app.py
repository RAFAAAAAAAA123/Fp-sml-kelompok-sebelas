import re
from io import BytesIO

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="SEMEL | Legal Case Analyzer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet dan styling sederhana agar aplikasi tetap nyaman di desktop maupun ponsel.
st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px;}
    .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #102a43 0%, #176b87 100%);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin: 0 0 .35rem 0; font-size: 2.15rem;}
    .hero p {color: #e5f3f8; margin: 0; font-size: 1rem;}
    .small-muted {color: #718096; font-size: .86rem;}
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        padding: 14px 16px; border-radius: 12px;
    }
    .disclaimer {
        padding: 12px 15px; border-left: 4px solid #d69e2e;
        background: rgba(214,158,46,.10); border-radius: 7px;
        font-size: .9rem;
    }
</style>
""", unsafe_allow_html=True)

ARTICLE_PATTERN = re.compile(
    r"\b(?:pasal|ps\.?)\s*\d+[a-z]?"
    r"(?:\s+ayat\s*\(?\s*\d+\s*\)?)?"
    r"(?:\s+huruf\s+[a-z])?"
    r"(?:\s+angka\s+\d+[a-z]?)?",
    flags=re.IGNORECASE,
)
LAW_NUMBER_RE = re.compile(
    r"\b(?:uu|undang[\s-]*undang)\s*"
    r"(?:(?:ri|republik\s+indonesia)\s*)?"
    r"(?:(?:nomor|no\.?)\s*)?"
    r"\d+(?:\s*(?:tahun|thn\.?|/)\s*\d{4})?",
    flags=re.IGNORECASE,
)
KUHP_CITATION_RE = re.compile(r"\b(?:kuhp|kuh\s*pidana)\b", flags=re.IGNORECASE)

STOP_WORDS = sorted(set("""
yang dan atau dari untuk dalam pada di ke oleh dengan suatu adalah akan sebagai ini itu
tersebut ayat pasal setiap orang dimaksud sebagaimana dapat pidana dipidana paling lama
banyak tahun nomor bahwa maka jika karena tidak lebih telah ada harus tentang terhadap
sesuai juga atas hal satu undang rujukan berupa menjadi sampai cukup jelas huruf berikut
""".split()))

def scrub_query(text: str) -> str:
    """Meniru pembersihan narasi perkara pada notebook SEMEL."""
    text = str(text or "")
    text = ARTICLE_PATTERN.sub(" [RUJUKAN_PASAL] ", text)
    text = LAW_NUMBER_RE.sub(" [RUJUKAN_UU] ", text)
    text = KUHP_CITATION_RE.sub(" [RUJUKAN_KUHP] ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def prepare_statutes(uploaded_file):
    df = pd.read_csv(uploaded_file, dtype=str, encoding="utf-8-sig").fillna("")
    # Menoleransi variasi kapitalisasi nama kolom.
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = ["article_id", "article_text", "article_label", "law_name"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing) +
            ". CSV harus memiliki article_id, article_text, article_label, law_name."
        )
    for col in required:
        df[col] = df[col].astype(str).str.strip()
    df = df[(df["article_id"] != "") & (df["article_text"] != "")]
    if df.empty:
        raise ValueError("CSV tidak memiliki baris pasal dengan teks yang dapat digunakan.")
    df["text_length"] = df["article_text"].str.len()
    # Selaras dengan notebook: satu teks terpanjang dipilih untuk setiap article_id.
    df = (
        df.sort_values("text_length", ascending=False, kind="stable")
          .drop_duplicates(subset=["article_id"], keep="first")
          .reset_index(drop=True)
    )
    return df

def search_articles(case_text, statutes, top_k=5):
    query = scrub_query(case_text)
    if len(query) < 10:
        raise ValueError("Narasi terlalu pendek setelah proses pembersihan.")
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b[a-z]{3,}\b",
        stop_words=STOP_WORDS,
        norm="l2",
        sublinear_tf=True,
        dtype="float64",
    )
    article_matrix = vectorizer.fit_transform(statutes["article_text"])
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, article_matrix).ravel()
    ranked_idx = scores.argsort()[::-1]
    rows = []
    for idx in ranked_idx:
        if scores[idx] <= 0:
            continue
        row = statutes.iloc[idx]
        rows.append({
            "Peringkat": len(rows) + 1,
            "ID Pasal": row["article_id"],
            "Pasal": row["article_label"],
            "Undang-Undang": row["law_name"],
            "Skor Kemiripan": float(scores[idx]),
            "Teks Ketentuan": row["article_text"],
        })
        if len(rows) >= top_k:
            break
    return query, pd.DataFrame(rows)

def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")

st.markdown("""
<div class="hero">
  <h1>⚖️ SEMEL</h1>
  <p>Smart Exploration of Legal Materials · Analisis dan pencarian kandidat pasal berdasarkan narasi perkara.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Pengaturan")
    st.markdown("Unggah tabel pasal yang menjadi basis pencarian.")
    uploaded = st.file_uploader(
        "Upload statutes.csv",
        type=["csv"],
        help="CSV wajib memuat article_id, article_text, article_label, dan law_name.",
    )
    top_k = st.select_slider("Jumlah kandidat pasal", options=[1, 2, 3, 4, 5], value=5)
    st.divider()
    st.markdown("### Format CSV")
    st.code("article_id\narticle_text\narticle_label\nlaw_name", language="text")
    st.caption("Gunakan file statutes.csv dari pipeline SEMEL.")

st.markdown("### 1. Masukkan kronologi kasus")
case_text = st.text_area(
    "Narasi perkara",
    height=210,
    placeholder=(
        "Tuliskan kronologi atau fakta perkara secara runtut. "
        "Contoh: Seorang pelaku mengambil barang milik orang lain tanpa izin..."
    ),
    label_visibility="collapsed",
    key="case_input",
)
col_a, col_b = st.columns([1, 1])
with col_a:
    analyze = st.button("🔎 Analisis Kasus", type="primary", use_container_width=True)
with col_b:
    clear = st.button("Bersihkan input", use_container_width=True)

if clear:
    st.session_state["case_input"] = ""
    st.rerun()

if analyze:
    if not case_text.strip():
        st.warning("Masukkan narasi kasus terlebih dahulu.")
    elif uploaded is None:
        st.warning("Upload file statutes.csv terlebih dahulu melalui sidebar.")
    else:
        try:
            with st.spinner("Membaca data pasal dan menghitung kemiripan teks..."):
                statutes = prepare_statutes(uploaded)
                query, results = search_articles(case_text, statutes, top_k=top_k)
            st.session_state["last_case"] = case_text
            st.session_state["last_results"] = results
            st.session_state["last_query"] = query
            st.session_state["statute_count"] = len(statutes)
            st.session_state["method"] = "TF-IDF Cosine Similarity"
        except Exception as exc:
            st.error(f"Analisis tidak dapat dijalankan: {exc}")

if "last_results" in st.session_state:
    results = st.session_state["last_results"]
    st.divider()
    st.markdown("### 2. Hasil pencarian kandidat pasal")
    m1, m2, m3 = st.columns(3)
    m1.metric("Pasal dalam basis data", f'{st.session_state["statute_count"]:,}')
    m2.metric("Kandidat ditemukan", len(results))
    m3.metric("Metode pencarian", "TF-IDF")
    st.caption("Metode: TF-IDF + cosine similarity. Peringkat menunjukkan kemiripan teks, bukan kepastian penerapan pasal.")
    if results.empty:
        st.info("Belum ditemukan kandidat dengan skor kemiripan di atas 0. Coba lengkapi kronologi atau periksa basis data pasal.")
    else:
        for _, item in results.iterrows():
            with st.container(border=True):
                left, right = st.columns([5, 1])
                with left:
                    st.markdown(f"**#{int(item['Peringkat'])} · {item['Pasal']}**")
                    st.markdown(f"{item['Undang-Undang']}")
                    st.caption(f"ID: {item['ID Pasal']}")
                with right:
                    st.metric("Skor", f"{item['Skor Kemiripan']:.4f}")
                with st.expander("Lihat teks ketentuan"):
                    st.write(item["Teks Ketentuan"])
        st.download_button(
            "⬇️ Download hasil analisis (CSV)",
            data=to_csv_bytes(results),
            file_name="SEMEL_Hasil_Analisis.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with st.expander("Lihat narasi yang sudah dibersihkan"):
        st.write(st.session_state["last_query"])

st.divider()
st.markdown("""
<div class="disclaimer">
<b>Catatan penggunaan:</b> SEMEL menghasilkan kandidat berdasarkan kemiripan teks terhadap basis data pasal yang diunggah.
Hasil bukan nasihat hukum, bukan penetapan pasal, dan perlu diverifikasi terhadap teks resmi peraturan,
identitas undang-undang, serta fakta lengkap perkara.
</div>
""", unsafe_allow_html=True)
st.markdown('<p class="small-muted">SEMEL · Prototype aplikasi analisis perkara hukum</p>', unsafe_allow_html=True)
