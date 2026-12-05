import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

# =========================================================
# KONFIGURASI APLIKASI
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "statutes.csv"

st.set_page_config(
    page_title="SEMEL | Legal Case Analyzer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1180px;}
    .hero {
        padding: 1.55rem 1.8rem; border-radius: 18px;
        background: linear-gradient(120deg, #102a43 0%, #176b87 100%);
        color: white; margin-bottom: 1.25rem;
    }
    .hero h1 {color: white; margin: 0 0 .35rem 0; font-size: 2.15rem;}
    .hero p {color: #e5f3f8; margin: 0; font-size: 1rem;}
    .small-muted {color: #718096; font-size: .86rem;}
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        padding: 13px 15px; border-radius: 12px;
    }
    .disclaimer {
        padding: 12px 15px; border-left: 4px solid #d69e2e;
        background: rgba(214,158,46,.10); border-radius: 7px;
        font-size: .9rem;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# SCRUBBING: diselaraskan dengan fungsi scrub_query notebook
# =========================================================
ARTICLE_CITATION_RE = re.compile(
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
    r"\d+"
    r"(?:\s*(?:tahun|thn\.?|/)\s*\d{4})?",
    flags=re.IGNORECASE,
)

KUHP_CITATION_RE = re.compile(
    r"\b(?:kuhp|kuh\s*pidana)\b",
    flags=re.IGNORECASE,
)

STOP_WORDS = sorted(set("""
yang dan atau dari untuk dalam pada di ke oleh dengan suatu adalah akan sebagai ini itu tersebut
ayat pasal setiap orang dimaksud sebagaimana dapat pidana dipidana paling lama banyak tahun nomor
bahwa maka jika karena tidak lebih telah ada harus tentang terhadap sesuai juga atas hal satu
undang rujukan pasal kuhp berupa menjadi sampai sebagaimana cukup jelas dari huruf berikut
""".split()))


def scrub_query(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = ARTICLE_CITATION_RE.sub(" [RUJUKAN_PASAL] ", text)
    text = LAW_NUMBER_RE.sub(" [RUJUKAN_UNDANG_UNDANG] ", text)
    text = KUHP_CITATION_RE.sub(" [RUJUKAN_KUHP] ", text)
    return re.sub(r"\s+", " ", text).strip()


# =========================================================
# MEMBACA BASIS DATA STATUTES SECARA OTOMATIS
# =========================================================
@st.cache_data(show_spinner=False)
def load_statutes(path_string: str, modified_time: float) -> pd.DataFrame:
    df = pd.read_csv(path_string, dtype=str, encoding="utf-8-sig").fillna("")
    df.columns = [str(col).strip().lower() for col in df.columns]

    required = ["article_id", "article_label", "law_name", "article_text"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + ". Kolom yang dibutuhkan: article_id, article_label, law_name, article_text."
        )

    # Kolom mapping bersifat opsional pada notebook.
    if "mapped_article_ids" not in df.columns:
        df["mapped_article_ids"] = ""

    for col in required + ["mapped_article_ids"]:
        df[col] = df[col].astype(str).str.strip()

    df = df[df["article_id"].ne("")].copy()
    if df.empty:
        raise ValueError("CSV tidak berisi article_id yang valid.")

    df["text_length"] = df["article_text"].str.len()
    if (df["text_length"] == 0).any():
        raise ValueError("Ada teks pasal kosong. Periksa data/statutes.csv.")

    # Sama seperti notebook: pilih teks terpanjang untuk setiap article_id.
    df = (
        df.sort_values("text_length", ascending=False, kind="stable")
          .drop_duplicates(subset="article_id", keep="first")
          .reset_index(drop=True)
    )
    return df


# =========================================================
# TF-IDF: konfigurasi mengikuti vec_c pada notebook
# =========================================================
@st.cache_resource(show_spinner=False)
def build_tfidf_index(article_texts: tuple):
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b[a-z]{3,}\b",
        stop_words=STOP_WORDS,
        norm="l2",
        sublinear_tf=True,
        dtype="float64",
    )
    article_matrix = vectorizer.fit_transform(list(article_texts))
    return vectorizer, article_matrix


def search_articles(case_text: str, statutes: pd.DataFrame, top_k: int = 5):
    if not isinstance(case_text, str) or len(case_text.strip()) < 30:
        raise ValueError("Masukkan narasi perkara minimal 30 karakter.")

    query = scrub_query(case_text)
    if not query:
        raise ValueError("Narasi kosong setelah proses scrubbing.")

    vectorizer, article_matrix = build_tfidf_index(
        tuple(statutes["article_text"].tolist())
    )
    query_vector = vectorizer.transform([query])

    # Dengan TF-IDF L2-normalized, perkalian matriks menghasilkan cosine similarity.
    scores = (query_vector @ article_matrix.T).toarray().ravel()
    ranked_indices = scores.argsort()[::-1]

    rows = []
    for idx in ranked_indices:
        if scores[idx] <= 0:
            continue

        row = statutes.iloc[idx]
        rows.append({
            "Rank": len(rows) + 1,
            "Article ID": row["article_id"],
            "Pasal": row["article_label"],
            "Undang-Undang": row["law_name"],
            "Metode": "TF-IDF (kemiripan teks)",
            "Graph Score": None,
            "Cosine Similarity": float(scores[idx]),
            "Alasan Ranking": "Kemiripan kosinus narasi dan teks pasal.",
            "Teks Ketentuan": row["article_text"],
            "Bukti Unsur": "",
        })
        if len(rows) >= top_k:
            break

    return query, pd.DataFrame(rows)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="hero">
  <h1>⚖️ SEMEL</h1>
  <p>Smart Exploration of Legal Materials · Pencarian kandidat pasal berdasarkan narasi perkara.</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## Pengaturan")
    st.markdown("### Basis data pasal")

    if DATA_PATH.is_file():
        st.success("statutes.csv ditemukan")
        st.caption("Sumber: data/statutes.csv")
    else:
        st.error("statutes.csv belum ditemukan")
        st.caption("Letakkan file di folder data/statutes.csv pada repository GitHub.")

    top_k = st.select_slider(
        "Jumlah kandidat pasal",
        options=[1, 2, 3, 4, 5],
        value=5,
    )

    st.divider()
    st.markdown("### Metode")
    st.caption("TF-IDF + cosine similarity, mengikuti jalur fallback pada fungsi D6 notebook.")
    st.caption("GraphRAG/Qwen belum diaktifkan pada deployment ini karena memerlukan model, GPU, dan checkpoint.")

# =========================================================
# INPUT PERKARA
# =========================================================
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
    st.session_state.pop("last_results", None)
    st.session_state.pop("last_query", None)
    st.session_state.pop("last_case", None)
    st.session_state["case_input"] = ""
    st.rerun()

if analyze:
    if not case_text.strip():
        st.warning("Masukkan narasi kasus terlebih dahulu.")
    elif not DATA_PATH.is_file():
        st.error(
            "File data/statutes.csv tidak ditemukan. "
            "Pastikan nama folder dan file sama persis di GitHub."
        )
    else:
        try:
            with st.spinner("Membaca basis data pasal dan menghitung kemiripan..."):
                statutes = load_statutes(
                    str(DATA_PATH),
                    DATA_PATH.stat().st_mtime,
                )
                query, results = search_articles(
                    case_text,
                    statutes,
                    top_k=int(top_k),
                )

            st.session_state["last_case"] = case_text
            st.session_state["last_results"] = results
            st.session_state["last_query"] = query
            st.session_state["statute_count"] = len(statutes)
            st.session_state["method"] = (
                results["Metode"].iloc[0] if not results.empty
                else "TF-IDF (kemiripan teks)"
            )
        except Exception as exc:
            st.error(f"Analisis tidak dapat dijalankan: {exc}")

# =========================================================
# HASIL ANALISIS
# =========================================================
if "last_results" in st.session_state:
    results = st.session_state["last_results"]

    st.divider()
    st.markdown("### 2. Hasil pencarian kandidat pasal")

    m1, m2, m3 = st.columns(3)
    m1.metric("Pasal dalam basis data", f'{st.session_state["statute_count"]:,}')
    m2.metric("Kandidat ditemukan", len(results))
    m3.metric("Metode pencarian", "TF-IDF")

    st.caption(
        "Peringkat dihitung dari cosine similarity antara narasi perkara yang telah "
        "dibersihkan dan teks pasal. Skor bukan probabilitas dan bukan ukuran kepastian hukum."
    )

    if results.empty:
        st.info(
            "Belum ditemukan kandidat dengan skor kemiripan di atas 0. "
            "Coba lengkapi kronologi atau periksa teks dalam basis data pasal."
        )
    else:
        for _, item in results.iterrows():
            with st.container(border=True):
                left, right = st.columns([5, 1])
                with left:
                    st.markdown(f"**#{int(item['Rank'])} · {item['Pasal']}**")
                    st.write(item["Undang-Undang"])
                    st.caption(f"Article ID: {item['Article ID']}")
                    st.caption(item["Alasan Ranking"])
                with right:
                    st.metric("Cosine", f"{item['Cosine Similarity']:.4f}")

                with st.expander("Lihat teks ketentuan"):
                    st.write(item["Teks Ketentuan"])

                if item["Bukti Unsur"]:
                    with st.expander("Lihat bukti unsur"):
                        st.write(item["Bukti Unsur"])

        st.download_button(
            "⬇️ Download hasil analisis (CSV)",
            data=csv_bytes(results),
            file_name="SEMEL_Hasil_Analisis.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with st.expander("Lihat narasi setelah scrubbing"):
        st.write(st.session_state["last_query"])

# =========================================================
# CATATAN DAN FOOTER
# =========================================================
st.divider()
st.markdown("""
<div class="disclaimer">
<b>Catatan penggunaan:</b> Versi deployment ini menjalankan jalur TF-IDF sebagai fallback
pada fungsi D6 notebook. Graph Traversal/GraphRAG berbasis Qwen belum dijalankan di aplikasi ini.
Hasil merupakan kandidat untuk ditinjau, bukan penetapan pasal atau nasihat hukum.
Verifikasi kembali teks resmi peraturan, identitas undang-undang, dan seluruh fakta perkara.
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="small-muted">SEMEL · Prototype aplikasi analisis perkara hukum</p>',
    unsafe_allow_html=True,
)
