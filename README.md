# SEMEL — Legal Case Analyzer

Aplikasi Streamlit untuk mencari kandidat pasal berdasarkan narasi perkara menggunakan pendekatan TF-IDF dan cosine similarity, mengikuti jalur pencarian teks pada notebook SEMEL.

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru.
2. Upload `app.py`, `requirements.txt`, dan `README.md`.
3. Buka https://share.streamlit.io/ lalu login dengan GitHub.
4. Pilih repository, branch, dan file utama `app.py`.
5. Klik **Deploy**.

## Data yang diperlukan

Di sidebar aplikasi, upload file `statutes.csv`. File tersebut wajib memiliki kolom:

- `article_id`
- `article_text`
- `article_label`
- `law_name`

Aplikasi memilih satu teks terpanjang untuk setiap `article_id`, selaras dengan proses pada notebook. Pastikan CSV berasal dari sumber yang telah diperiksa.

## Batasan versi ini

- Versi ini menjalankan pencarian TF-IDF + cosine similarity pada teks pasal.
- Versi ini belum menjalankan Qwen3-8B, ekstraksi unsur dengan LLM, Graph Traversal, atau GraphRAG.
- Skor kemiripan bukan probabilitas kebenaran hukum dan tidak membuktikan bahwa suatu pasal berlaku untuk perkara.
- Hasil harus diverifikasi oleh pengguna terhadap peraturan resmi dan fakta perkara.
