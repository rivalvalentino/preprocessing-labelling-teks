# Preprocessing & Labelling Teks (Python)

Aplikasi web untuk mengubah data teks mentah menjadi dataset bersih berlabel yang siap
dianalisis, misalnya di aplikasi Analisis Sentimen. Stack: Flask + SQLite (stdlib) +
pandas/openpyxl untuk Excel. Bahasa UI: Indonesia.

## Alur 5 tahap

1. **Data mentah** — unggah CSV/TSV/TXT/JSON/XLSX atau tempel teks
   (`teks | label | tanggal`), pemetaan kolom teks/label/tanggal otomatis,
   sampai 10.000 baris. Dataset tersimpan permanen di SQLite
   (`data/preprocessing.db`, bisa diganti lewat variabel `PREPROCESSING_DB`),
   bisa dibuka lagi dan dihapus.
2. **Preprocessing** bahasa Indonesia, tiap tahap bisa dinyalakan: case folding,
   hapus URL/mention/RT/emoji/angka/tanda baca, hashtag jadi kata, huruf berulang,
   normalisasi slang, tokenizing, stopword removal (negasi dan penguat dipertahankan),
   stemming sederhana gaya Sastrawi, sisihkan duplikat/kosong. Ada pratinjau satu baris
   tahap demi tahap, kamus slang dan stopword tambahan sendiri yang tersimpan, dan
   dampaknya ke seluruh dataset.
3. **Labelling** — otomatis dengan leksikon sentimen Indonesia (skor + negasi) sebagai
   draf, lalu koreksi manual per baris dengan saringan belum berlabel/ragu, pencarian,
   edit teks, daftar label yang bisa diubah (default positif/netral/negatif), progres
   labelling, dan pintasan keyboard 1/2/3. Catatan: labelling AI yang membaca
   sarkasme hanya ada di versi Muse; di sini leksikon, jadi validasi sampelnya manual.
4. **Pemeriksaan** — kesiapan dataset, distribusi label, ketimpangan kelas, kata
   terbanyak dan kata khas tiap label, duplikat, label bertentangan.
5. **Ekspor & laporan** — CSV teks bersih berlabel (siap unggah ke Analisis
   Sentimen), CSV teks asli, CSV audit lengkap, JSON, dan laporan A4 siap cetak.

Data contoh mentah ada di `contoh/Data-Mentah-Contoh.csv` dan bisa dimuat dari tombol
"Coba data contoh".

## Menjalankan lokal

```bash
pip install -r requirements.txt
python app.py
# buka http://127.0.0.1:5000
```

## Deploy hosting Python

`Procfile` (gunicorn) dan `render.yaml` sudah disertakan. Di hosting dengan filesystem
sementara, file SQLite bisa hilang saat instance diganti; arahkan `PREPROCESSING_DB`
ke disk persisten bila tersedia.
