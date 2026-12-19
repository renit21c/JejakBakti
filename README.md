# JejakBakti

JejakBakti memetakan kegiatan pengabdian masyarakat di Indonesia dari katalog **11.830 dokumen**. Institusi dapat membandingkan sebaran jurnal dan topik per provinsi untuk merencanakan kegiatan berikutnya.

## Fitur

- Peta interaktif dan peringkat topik dengan filter provinsi, topik, tahun, institusi, dan sumber data.
- Indeks otomatis dari PDF teks atau hasil pindai hingga 10 MB, serta input manual.
- Klasifikasi tujuh topik dengan IndoBERT dan deteksi lokasi hingga kecamatan jika informasi tersedia.
- Koreksi lokasi dan penghapusan jurnal yang ditambahkan pengguna.

Peta menunjukkan jumlah publikasi dengan lokasi yang teridentifikasi. Wilayah berwarna lebih gelap memiliki lebih banyak publikasi. Angka ini tidak mengukur dampak kegiatan secara langsung.

## Menjalankan aplikasi

Versi Python yang disarankan adalah 3.11 atau 3.12.

```bash
git clone https://github.com/renit21c/JejakBakti.git
cd JejakBakti
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Aplikasi tersedia di [localhost:8501](http://localhost:8501). Streamlit menyimpan metadata dan indeks di SQLite. File PDF diproses di memori dan tidak disimpan.

## Model

Katalog dan peta dapat dibuka tanpa mengunduh model. Saat prediksi pertama, aplikasi mengunduh [bobot IndoBERT (498 MB)](https://github.com/renit21c/JejakBakti/releases/download/indobert-v1/model.safetensors) dan memverifikasi SHA-256. Model tersimpan di `models/indobert_web/` dan siap digunakan tanpa pelatihan ulang.

[IndoBERT base p1](https://huggingface.co/indobenchmark/indobert-base-p1) dilatih ulang untuk klasifikasi topik menggunakan 165 contoh beranotasi dan 660 contoh berlabel otomatis. [Hasil validasi](models/indobert_web/cim_web.json) mencatat akurasi **71,88%** dan macro-F1 **0,666** untuk klasifikasi topik.

Batas provinsi bersumber dari [Indonesia Geodata](https://github.com/stoikal/indonesia-geodata) (MIT).
