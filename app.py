
import streamlit as st
import requests
import os

st.set_page_config(
    page_title="SEMEL",
    page_icon="⚖️",
    layout="wide"
)

API_URL = st.secrets["SEMEL_API_URL"].rstrip("/")
API_KEY = st.secrets["SEMEL_API_KEY"]

st.title("⚖️ SEMEL")
st.subheader("Smart Exploration of Legal Materials")
st.write(
    "Sistem eksplorasi materi hukum berdasarkan narasi kasus."
)

narasi = st.text_area(
    "Masukkan Narasi Kasus",
    height=220,
    placeholder="Tuliskan kronologi kasus hukum di sini..."
)

top_k = st.slider(
    "Jumlah rekomendasi pasal",
    min_value=1,
    max_value=5,
    value=5
)

if st.button("Cari Pasal", type="primary"):

    if len(narasi.strip()) < 30:
        st.warning("Narasi minimal 30 karakter.")

    else:
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        payload = {
            "narasi": narasi,
            "top_k": top_k
        }

        with st.spinner("Sedang mencari pasal..."):

            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    headers=headers,
                    json=payload,
                    timeout=120
                )

                response.raise_for_status()
                data = response.json()

                if data["status"] == "success":

                    st.success("Pencarian berhasil!")

                    st.caption(
                        f"Metode pencarian: {data['method']}"
                    )

                    results = data.get("results", [])

                    if not results:
                        st.info("Tidak ditemukan hasil.")

                    for i, result in enumerate(results, 1):

                        with st.expander(
                            f"{i}. {result['article_label']} "
                            f"— {result['law_name']} "
                            f"(Skor: {result['skor']})",
                            expanded=(i == 1)
                        ):

                            st.write("**ID Pasal**")
                            st.write(result["article_id"])

                            st.write("**Isi Pasal**")
                            st.write(result["article_text"])

                            st.write("**Skor Pencocokan**")
                            st.progress(
                                min(
                                    max(
                                        float(result["skor"]) / 100,
                                        0
                                    ),
                                    1
                                )
                            )

                            st.write(
                                f"{result['skor']:.2f}/100"
                            )

                            st.write("**Detail Skor**")
                            st.json(result["detail_skor"])

                else:
                    st.error("Pencarian gagal.")

            except requests.exceptions.HTTPError as e:
                st.error(f"HTTP Error: {e}")
                st.code(response.text)

            except requests.exceptions.RequestException as e:
                st.error(f"Koneksi API gagal: {e}")

            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")
