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
3. **Labelling** — otomatis dengan leksikon sentimen Indonesia (skor + negasi) atau
   **AI/LLM pilihanmu sendiri** (lihat Pengaturan AI di bawah) sebagai draf, lalu koreksi
   manual per baris dengan saringan belum berlabel/ragu, pencarian, edit teks, daftar
   label yang bisa diubah (default positif/netral/negatif), progres labelling, dan
   pintasan keyboard 1/2/3. Label otomatis tetap usulan, validasi sampelnya manual.
4. **Pemeriksaan** — kesiapan dataset, distribusi label, ketimpangan kelas, kata
   terbanyak dan kata khas tiap label, duplikat, label bertentangan.
5. **Ekspor & laporan** — CSV teks bersih berlabel (siap unggah ke Analisis
   Sentimen), CSV teks asli, CSV audit lengkap, JSON, dan laporan A4 siap cetak.

Data contoh mentah ada di `contoh/Data-Mentah-Contoh.csv` dan bisa dimuat dari tombol
"Coba data contoh".

## Pengaturan AI / LLM

Tombol **Labeli dengan AI** di tahap Labelling mengirim teks per batch ke endpoint
chat completions yang kompatibel OpenAI (`POST {base_url}/chat/completions`) dari
penyedia pilihanmu, lalu menyimpan label, keyakinan, alasan singkat, dan sumber
`ai:<model>`. Buka panel **Pengaturan AI** di aplikasi, pilih preset penyedia
(base URL terisi otomatis dan bisa diedit), isi nama model dan API key, lalu
**Tes Koneksi** sebelum melabeli.

| Penyedia | Base URL | Contoh model | API key |
| --- | --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` | dari platform.openai.com |
| OpenRouter | `https://openrouter.ai/api/v1` | `openai/gpt-4o-mini` | dari openrouter.ai |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` | dari console.groq.com |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-2.0-flash` | dari Google AI Studio |
| Ollama (lokal) | `http://localhost:11434/v1` | `llama3.1` | tidak perlu |
| Kustom | endpoint kompatibel OpenAI lain | sesuai penyedia | sesuai penyedia |

Nama model di atas hanya contoh awal preset; sesuaikan dengan model yang tersedia
di akunmu. Suhu dan ukuran batch juga bisa diatur.

**Keamanan key.** API key tersimpan lokal di SQLite (`data/preprocessing.db`) atau
file `.env` lokal; keduanya masuk `.gitignore` dan tidak ikut terpush ke GitHub.
Di UI key hanya ditampilkan ter-mask. Alternatifnya, atur variabel lingkungan
`LLM_API_KEY`, `LLM_BASE_URL`, dan `LLM_MODEL` (lihat `.env.example`); variabel
lingkungan mengalahkan pengaturan tersimpan.

**Biaya dan data.** Teks dataset yang dilabeli AI dikirim ke penyedia yang kamu
pilih, dan biaya API-nya ditanggungmu sesuai tarif penyedia itu. Jangan kirim data
sensitif ke penyedia yang tidak kamu percayai; untuk data yang tidak boleh keluar
komputer, pakai Ollama lokal atau labelling leksikon/manual.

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
