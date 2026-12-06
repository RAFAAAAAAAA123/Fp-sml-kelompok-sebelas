
import streamlit as st
import requests
import pandas as pd
import os

# =====================================================
# KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="SEMEL | Smart Exploration of Legal Materials",
    page_icon="⚖️",
    layout="wide"
)

API_URL = st.secrets.get(
    "SEMEL_API_URL",
    os.getenv("SEMEL_API_URL", "")
).rstrip("/")

API_KEY = st.secrets.get(
    "SEMEL_API_KEY",
    os.getenv("SEMEL_API_KEY", "")
)

# =====================================================
# STYLE
# =====================================================

st.markdown("""
<style>
    .main-title {
        font-size: 34px;
        font-weight: 750;
        color: #17365D;
        margin-bottom: 0;
    }
    .subtitle {
        color: #64748b;
        font-size: 15px;
        margin-bottom: 25px;
    }
    .result-card {
        padding: 18px;
        border: 1px solid #dbe3ef;
        border-radius: 12px;
        margin-bottom: 12px;
    }
    .rank {
        font-size: 13px;
        color: #64748b;
        font-weight: 600;
    }
    .article-title {
        font-size: 20px;
        font-weight: 700;
        color: #17365D;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">⚖️ SEMEL</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Smart Exploration of Legal Materials — '
    'Eksplorasi ketentuan hukum berdasarkan narasi kasus.'
    '</div>',
    unsafe_allow_html=True
)

# =====================================================
# STATUS BACKEND
# =====================================================

def cek_backend():
    if not API_URL or not API_KEY:
        return False, "Konfigurasi API belum diisi."

    try:
        response = requests.get(
            f"{API_URL}/health",
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        if data.get("status") == "ready":
            return True, data.get("message", "Backend siap.")

        return False, data.get("message", "Backend belum siap.")

    except requests.RequestException as e:
        return False, f"Backend tidak dapat dihubungi: {e}"


backend_ready, backend_message = cek_backend()

if backend_ready:
    st.success(f"Backend aktif — {backend_message}")
else:
    st.warning(f"Backend belum siap — {backend_message}")

# =====================================================
# INPUT KASUS
# =====================================================

st.subheader("Eksplorasi Pasal")

st.write(
    "Masukkan kronologi atau narasi kasus untuk menemukan "
    "maksimal lima ketentuan hukum yang relevan."
)

narasi = st.text_area(
    "Narasi kasus",
    height=180,
    placeholder=(
        "Contoh: Seseorang mengambil barang milik orang lain "
        "tanpa izin pemiliknya..."
    )
)

top_k = st.slider(
    "Jumlah rekomendasi pasal",
    min_value=1,
    max_value=5,
    value=5
)

# =====================================================
# PROSES PENCARIAN
# =====================================================

if st.button(
    "🔍 Cari Pasal Relevan",
    type="primary",
    use_container_width=True
):

    if len(narasi.strip()) < 30:
        st.error("Narasi minimal 30 karakter.")

    elif not API_URL or not API_KEY:
        st.error("Konfigurasi backend belum tersedia.")

    else:
        try:
            with st.spinner(
                "SEMEL sedang menganalisis narasi dan mencari pasal..."
            ):

                response = requests.post(
                    f"{API_URL}/predict",
                    headers={
                        "Authorization": f"Bearer {API_KEY}"
                    },
                    json={
                        "narasi": narasi,
                        "top_k": top_k
                    },
                    timeout=600
                )

                response.raise_for_status()
                data = response.json()

            results = data.get("results", [])

            if not results:
                st.warning(
                    "Tidak ditemukan rekomendasi pasal yang valid."
                )

            else:
                st.success(
                    f"Berhasil menemukan {len(results)} rekomendasi."
                )

                st.info(
                    f"Metode yang digunakan: **{data.get('method', 'Tidak diketahui')}**"
                )

                # =========================================
                # HASIL REKOMENDASI
                # =========================================

                for item in results:

                    with st.container(border=True):

                        st.markdown(
                            f"**Peringkat {item.get('Rank', '-') }**"
                        )

                        st.subheader(
                            str(item.get("Pasal", "Pasal tidak diketahui"))
                        )

                        st.caption(
                            item.get("Undang-Undang", "")
                        )

                        st.write(
                            item.get("Alasan Ranking", "")
                        )

                        with st.expander("Lihat teks ketentuan"):
                            st.write(
                                item.get("Teks Ketentuan", "")
                            )

                        with st.expander("Lihat bukti unsur"):
                            st.write(
                                item.get("Bukti Unsur", "")
                            )

                # =========================================
                # DOWNLOAD HASIL
                # =========================================

                df = pd.DataFrame(results)

                st.download_button(
                    label="⬇️ Download hasil CSV",
                    data=df.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name="hasil_semel.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except requests.Timeout:
            st.error(
                "Proses melebihi batas waktu. "
                "Coba ulangi atau periksa koneksi backend Colab."
            )

        except requests.RequestException as e:
            st.error(f"Terjadi kesalahan API: {e}")

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "SEMEL — Smart Exploration of Legal Materials. "
    "Hasil merupakan rekomendasi eksplorasi ketentuan hukum "
    "untuk ditinjau lebih lanjut, bukan penetapan hukum."
)
