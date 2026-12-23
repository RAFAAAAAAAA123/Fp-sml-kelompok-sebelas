# SEMEL — Smart Exploration of Legal Materials

Eksplorasi kandidat pasal berdasarkan narasi perkara. `app.py` adalah antarmuka Streamlit yang memanggil API (`/predict`) yang dijalankan dari notebook 01.

## Anggota
- Farros Raditya Ahmad Sifana — 5003241017
- Irfan Maulana — 5003241083
- Rafa Shabiqa Adnin Imtiyaz — 5003241109
- Ahmad Qadavi — 5003241126

## Struktur
```
app.py                  aplikasi Streamlit
src/notebooks/          notebook analisis, API, dan ekstraksi Qwen
configs/                setelan eksperimen
data/statutes.csv       data pasal
results/                hasil eksperimen
paper/                  paper PDF dan source
```

## Menjalankan aplikasi
```bash
pip install -r requirements.txt
streamlit run app.py
```
Isi `.streamlit/secrets.toml` (jangan di-commit):
```toml
SEMEL_API_URL = "https://..."
SEMEL_API_KEY = "..."
```

## Menjalankan notebook
Jalankan di Google Colab (GPU T4) sesuai urutan nomor. Library: `src/requirements-notebooks.txt`.

## Reproduksi tabel dan gambar
[Isi: notebook dan sel untuk tiap tabel/gambar di paper]

## Sumber data
[Isi: sumber, sitasi, dan lisensi statutes.csv dan IndoLaw]

## Seed dan hardware
Seed di notebook 01: 42. Seed tambahan: [isi]. Hardware dan waktu training: [isi].

## Batasan
Skor kemiripan bukan probabilitas kebenaran hukum. Hasil harus diverifikasi ke peraturan resmi.
