"""Preprocessing & Labelling Teks — Flask + SQLite.

Alur 5 tahap: data mentah -> preprocessing Indonesia -> labelling
(leksikon + AI/LLM via API kompatibel OpenAI + manual) -> pemeriksaan
-> ekspor & laporan A4. Dataset tersimpan permanen di SQLite.
API key LLM tersimpan lokal (SQLite/.env, keduanya di .gitignore)
atau lewat variabel lingkungan LLM_API_KEY/LLM_BASE_URL/LLM_MODEL.
"""
import csv
import io
import json
import os
import re
import sqlite3
import collections
import time
import urllib.error
import urllib.request
from datetime import datetime

from flask import Flask, jsonify, render_template, request, Response, abort

BASE = os.path.dirname(os.path.abspath(__file__))

def _load_dotenv():
    """Baca .env lokal sederhana (tanpa menimpa variabel lingkungan asli)."""
    path = os.path.join(BASE, ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except OSError:
        pass

_load_dotenv()
DB_PATH = os.environ.get("PREPROCESSING_DB", os.path.join(BASE, "data", "preprocessing.db"))
MAX_ROWS = 10000
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

# ---------------------------------------------------------------- kamus
SLANG = {
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "krn": "karena", "tp": "tapi",
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak", "tdk": "tidak",
    "kalo": "kalau", "udah": "sudah", "udh": "sudah", "blm": "belum", "bgt": "banget",
    "aja": "saja", "jg": "juga", "sm": "sama", "dr": "dari", "dl": "dulu",
    "skrg": "sekarang", "kmrn": "kemarin", "bs": "bisa", "hrs": "harus",
    "org": "orang", "tmn": "teman", "bnyk": "banyak", "dpt": "dapat",
    "mantul": "mantap", "gercep": "cepat", "lemot": "lambat", "zonk": "buruk",
    "nyesel": "menyesal", "kapok": "menyesal", "recommended": "direkomendasikan",
    "worth": "sepadan", "banget": "sangat", "bener": "benar", "emang": "memang",
    "gimana": "bagaimana", "kenapa": "mengapa", "sampe": "sampai", "ampe": "sampai",
    "trs": "terus", "abis": "habis", "ksh": "kasih", "tau": "tahu", "liat": "lihat",
    "beliin": "belikan", "pake": "pakai", "make": "memakai", "order": "pesan",
    "seller": "penjual", "buyer": "pembeli", "admin": "admin", "cs": "layanan",
    "ongkir": "ongkos kirim", "cod": "bayar di tempat", "ready": "tersedia",
    "restock": "stok ulang", "sold": "terjual", "promo": "promosi",
}
STOPWORDS = set("""yang dan di ke dari ini itu untuk dengan ada saya aku kami kita anda dia mereka
ia pun lah kah nya adalah ialah merupakan sebagai pada dalam oleh akan telah sudah juga atau
tapi namun karena jadi kalau maka agar supaya saat ketika setelah sebelum antara tentang seperti
lebih kurang para tersebut hanya saja masih bisa dapat harus ingin mau perlu setiap semua beberapa
lain sama sendiri secara terhadap bagi lewat melalui sejak hingga sampai tanpa atas bawah depan
belakang samping kiri kanan mana apa siapa kapan mengapa bagaimana berapa apakah adakah itulah
inilah demikian begitu begini tersebutlah pun juga lagi sedang tengah pernah selalu sering kadang
mungkin tentu pasti tentu saja ya yah nah loh dong deh sih kok kan tuh nih""".split())
KEEP = {"tidak", "bukan", "jangan", "belum", "kurang", "sangat", "banget", "sekali",
        "terlalu", "paling", "amat", "sungguh", "benar", "betul", "cukup", "agak"}
POS = set("""bagus baik mantap puas senang suka cinta hebat keren cepat ramah membantu solutif
nyaman enak lezat segar bersih rapi sopan jujur aman terpercaya berkualitas memuaskan bahagia
gembira syukur terima kasih recommended direkomendasikan sepadan murah hemat untung berhasil
sukses lancar mudah praktis awet kuat tahan indah cantik wangi halus lembut cerah sehat segar
responsif sigap profesional peduli perhatian teliti cermat rajin disiplin konsisten stabil
meningkat naik tumbuh berkembang maju unggul terbaik istimewa spesial favorit andalan juara
bangga kagum terkesan menyenangkan menggembirakan membahagiakan menenangkan melegakan""".split())
NEG = set("""buruk jelek kecewa menyesal lambat lemot error rusak gagal mahal rugi marah kesal
benci jijik kotor bau busuk kasar sombong cuek lamban macet bocor pecah retak patah sobek
hilang telat terlambat antre ribet sulit susah payah lelah capek sakit parah bahaya berisiko
menipu bohong curang palsu zonk sampah payah parah menyebalkan menjengkelkan memalukan
mengecewakan menyakitkan merugikan membahayakan mengkhawatirkan menakutkan membosankan
hambar basi tengik apek pengap sesak bising berisik gelap suram kusam pudar luntur karat""".split())
NEGATION = {"tidak", "bukan", "jangan", "belum", "kurang", "tanpa", "tak", "nggak", "gak"}
INTENSIFIER = {"sangat", "banget", "sekali", "terlalu", "amat", "paling", "sungguh"}

DEFAULT_SETTINGS = {
    "case_folding": True, "hapus_url": True, "hapus_mention": True, "hapus_rt": True,
    "hapus_emoji": True, "hapus_angka": True, "hapus_tanda_baca": True,
    "hashtag_jadi_kata": True, "huruf_berulang": True, "normalisasi_slang": True,
    "tokenizing": True, "stopword": True, "stemming": True,
    "sisihkan_duplikat": True, "sisihkan_kosong": True,
}
DEFAULT_LABELS = ["positif", "netral", "negatif"]

# ---------------------------------------------------------------- db
def db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS datasets(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, source TEXT,
        labels TEXT, settings TEXT, slang_extra TEXT, stopword_extra TEXT,
        created_at TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS rows(
        id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER,
        teks_asli TEXT, teks_bersih TEXT, label TEXT, label_sumber TEXT,
        skor REAL, tanggal TEXT, status TEXT)""")
    cols = {r[1] for r in con.execute("PRAGMA table_info(rows)")}
    if "keyakinan" not in cols:
        con.execute("ALTER TABLE rows ADD COLUMN keyakinan REAL")
    if "alasan" not in cols:
        con.execute("ALTER TABLE rows ADD COLUMN alasan TEXT")
    con.execute("""CREATE TABLE IF NOT EXISTS llm_settings(
        id INTEGER PRIMARY KEY CHECK(id=1), provider TEXT, base_url TEXT,
        model TEXT, api_key TEXT, temperature REAL, batch_size INTEGER)""")
    return con

def get_dataset(con, did):
    d = con.execute("SELECT * FROM datasets WHERE id=?", (did,)).fetchone()
    if not d:
        abort(404, "Dataset tidak ditemukan")
    return d

def dataset_rows(con, did):
    return con.execute("SELECT * FROM rows WHERE dataset_id=? ORDER BY id", (did,)).fetchall()

# ---------------------------------------------------------------- preprocessing
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
STEM_EXCEPTIONS = {"aplikasi", "sepatu", "tangan", "kecewa", "kemarin", "sekarang",
                   "sendiri", "selalu", "semua", "seperti", "ketika", "kepada"}
def stem(w):
    if len(w) <= 4 or w in STEM_EXCEPTIONS:
        return w
    for suf in ("nya", "lah", "kah", "pun", "ku", "mu"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]; break
    for suf in ("kan", "an", "i"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[:-len(suf)]; break
    for pre, rep in (("meng", ""), ("meny", "s"), ("men", ""), ("mem", ""),
                     ("peng", ""), ("peny", "s"), ("pen", ""), ("pem", ""),
                     ("ber", ""), ("ter", ""), ("per", ""), ("di", ""), ("pe", "")):
        if w.startswith(pre) and len(w) - len(pre) >= 3 and not (
                pre == "pe" and w[len(pre):len(pre) + 1] not in "lrwy"):
            rest = w[len(pre):]
            if pre in ("meng", "peng") and rest[:1] in "aiueo":
                rest = "k" + rest
            if pre in ("mem", "pem") and rest[:1] in "aiueo":
                rest = "p" + rest
            w = rep + rest; break
    return w

def preprocess_steps(text, settings, slang_extra=None, stopword_extra=None):
    """Kembalikan daftar (nama tahap, hasil) + teks bersih akhir."""
    slang = dict(SLANG); slang.update(slang_extra or {})
    stops = set(STOPWORDS) | set(stopword_extra or [])
    steps = [("Teks asli", text or "")]
    t = text or ""
    if settings.get("case_folding"):
        t = t.lower(); steps.append(("Case folding", t))
    if settings.get("hapus_rt"):
        t = re.sub(r"^\s*rt\s+@\w+\s*:\s*", " ", t, flags=re.I)
        steps.append(("Hapus RT", t.strip()))
    if settings.get("hapus_url"):
        t = re.sub(r"https?://\S+|www\.\S+", " ", t); steps.append(("Hapus URL", t.strip()))
    if settings.get("hapus_mention"):
        t = re.sub(r"@\w+", " ", t); steps.append(("Hapus mention", t.strip()))
    if settings.get("hashtag_jadi_kata"):
        t = re.sub(r"#(\w+)", r"\1", t); steps.append(("Hashtag jadi kata", t.strip()))
    if settings.get("hapus_emoji"):
        t = EMOJI.sub(" ", t); steps.append(("Hapus emoji", t.strip()))
    if settings.get("huruf_berulang"):
        t = re.sub(r"(.)\1{2,}", r"\1", t); steps.append(("Huruf berulang", t.strip()))
    if settings.get("hapus_angka"):
        t = re.sub(r"\d+", " ", t); steps.append(("Hapus angka", t.strip()))
    if settings.get("hapus_tanda_baca"):
        t = re.sub(r"[^a-zA-Z\s]", " ", t); steps.append(("Hapus tanda baca", t.strip()))
    tokens = t.split()
    if settings.get("tokenizing"):
        steps.append(("Tokenizing", " | ".join(tokens)))
    if settings.get("normalisasi_slang"):
        tokens = [slang.get(w, w) for w in tokens]
        tokens = " ".join(tokens).split()
        steps.append(("Normalisasi slang", " ".join(tokens)))
    if settings.get("stopword"):
        tokens = [w for w in tokens if w in KEEP or w not in stops]
        steps.append(("Stopword removal", " ".join(tokens)))
    if settings.get("stemming"):
        tokens = [stem(w) for w in tokens]
        steps.append(("Stemming", " ".join(tokens)))
    clean = " ".join(tokens)
    steps.append(("Teks bersih", clean))
    return steps, clean

def lexicon_label(text):
    tokens = (text or "").lower().split()
    score, hits = 0.0, []
    for i, w in enumerate(tokens):
        base = 1 if w in POS else -1 if w in NEG else 0
        if not base:
            continue
        prev = tokens[i - 1] if i else ""
        prev2 = tokens[i - 2] if i >= 2 else ""
        neg = prev in NEGATION or (prev in INTENSIFIER and prev2 in NEGATION)
        window = tokens[max(0, i - 2):i]
        inten = 1.5 if any(x in INTENSIFIER for x in window + tokens[i + 1:i + 2]) else 1.0
        val = base * inten * (-1 if neg else 1)
        score += val
        hits.append({"kata": w, "nilai": val, "negasi": neg})
    label = "positif" if score > 0.5 else "negatif" if score < -0.5 else "netral"
    conf = min(0.95, 0.45 + abs(score) * 0.15) if score else 0.4
    return label, round(score, 2), round(conf, 3), hits

# ---------------------------------------------------------------- parsing
def parse_table(filename, raw):
    ext = os.path.splitext(filename or "")[1].lower()
    if ext in (".xlsx", ".xls"):
        import pandas as pd
        df = pd.read_excel(io.BytesIO(raw), dtype=str).fillna("")
        return list(df.columns), df.astype(str).values.tolist()
    text = raw.decode("utf-8-sig", errors="replace")
    if ext == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("data") or list(data.values())
        cols = []
        for r in data:
            if isinstance(r, dict):
                for k in r:
                    if k not in cols:
                        cols.append(k)
        return cols, [[str(r.get(c, "")) if isinstance(r, dict) else str(r) for c in cols] for r in data]
    if ext == ".txt":
        lines = [l for l in text.splitlines() if l.strip()]
        if lines and "|" in lines[0]:
            return ["teks", "label", "tanggal"], [
                (l.split("|") + ["", "", ""])[:3] for l in lines]
        return ["teks"], [[l] for l in lines]
    delim = "\t" if ext == ".tsv" else (";" if text[:2000].count(";") > text[:2000].count(",") else ",")
    rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    if not rows:
        return [], []
    return [c.strip() for c in rows[0]], rows[1:]

def guess_columns(cols):
    low = [c.lower() for c in cols]
    def find(words, default=None):
        for i, c in enumerate(low):
            parts = re.split(r"[^a-z]+", c)
            if any(w in parts or c == w for w in words):
                return cols[i]
        for i, c in enumerate(low):
            if any(len(w) > 4 and w in c for w in words):
                return cols[i]
        return default
    teks = find(["teks", "text", "komentar", "ulasan", "review", "tweet", "isi", "konten"], cols[0] if cols else None)
    label = find(["label", "sentimen", "sentiment", "kelas", "class"])
    tanggal = find(["tanggal", "date", "waktu", "time", "created"])
    return {"teks": teks, "label": label, "tanggal": tanggal}

def create_dataset(name, source, records):
    """records: list dict teks/label/tanggal"""
    if len(records) > MAX_ROWS:
        abort(400, f"Maksimal {MAX_ROWS} baris per dataset (diterima {len(records)})")
    con = db()
    cur = con.execute(
        "INSERT INTO datasets(name,source,labels,settings,slang_extra,stopword_extra,created_at)"
        " VALUES(?,?,?,?,?,?,?)",
        (name, source, json.dumps(DEFAULT_LABELS), json.dumps(DEFAULT_SETTINGS),
         "{}", "[]", datetime.now().isoformat(timespec="seconds")))
    did = cur.lastrowid
    for r in records:
        teks = str(r.get("teks") or "").strip()
        label = str(r.get("label") or "").strip().lower() or None
        _, clean = preprocess_steps(teks, DEFAULT_SETTINGS)
        con.execute("INSERT INTO rows(dataset_id,teks_asli,teks_bersih,label,label_sumber,skor,tanggal,status)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (did, teks, clean, label, "bawaan" if label else None, None,
                     str(r.get("tanggal") or "") or None, "aktif"))
    con.commit(); con.close()
    apply_status(did)
    return did

def apply_status(did):
    con = db(); d = get_dataset(con, did)
    settings = json.loads(d["settings"])
    rows = dataset_rows(con, did)
    seen = set()
    for r in rows:
        status = "aktif"
        if settings.get("sisihkan_kosong") and not (r["teks_bersih"] or "").strip():
            status = "kosong"
        elif settings.get("sisihkan_duplikat"):
            key = (r["teks_bersih"] or "").strip().lower()
            if key in seen:
                status = "duplikat"
            seen.add(key)
        con.execute("UPDATE rows SET status=? WHERE id=?", (status, r["id"]))
    con.commit(); con.close()

def reprocess(did):
    con = db(); d = get_dataset(con, did)
    settings = json.loads(d["settings"])
    slang = json.loads(d["slang_extra"] or "{}")
    stops = json.loads(d["stopword_extra"] or "[]")
    for r in dataset_rows(con, did):
        _, clean = preprocess_steps(r["teks_asli"], settings, slang, stops)
        con.execute("UPDATE rows SET teks_bersih=? WHERE id=?", (clean, r["id"]))
    con.commit(); con.close()
    apply_status(did)

def summary(did):
    con = db(); d = get_dataset(con, did); rows = dataset_rows(con, did); con.close()
    aktif = [r for r in rows if r["status"] == "aktif"]
    dist = collections.Counter(r["label"] for r in aktif if r["label"])
    return {
        "id": d["id"], "name": d["name"], "source": d["source"],
        "labels": json.loads(d["labels"]), "settings": json.loads(d["settings"]),
        "slang_extra": json.loads(d["slang_extra"] or "{}"),
        "stopword_extra": json.loads(d["stopword_extra"] or "[]"),
        "total": len(rows), "aktif": len(aktif),
        "duplikat": sum(1 for r in rows if r["status"] == "duplikat"),
        "kosong": sum(1 for r in rows if r["status"] == "kosong"),
        "berlabel": sum(1 for r in aktif if r["label"]),
        "distribusi": dict(dist),
    }

# ---------------------------------------------------------------- AI / LLM
LLM_PRESETS = {
    "openai": {"nama": "OpenAI", "base_url": "https://api.openai.com/v1",
               "model": "gpt-4o-mini"},
    "openrouter": {"nama": "OpenRouter", "base_url": "https://openrouter.ai/api/v1",
                   "model": "openai/gpt-4o-mini"},
    "groq": {"nama": "Groq", "base_url": "https://api.groq.com/openai/v1",
             "model": "llama-3.3-70b-versatile"},
    "gemini": {"nama": "Gemini (endpoint kompatibel OpenAI)",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "gemini-2.0-flash"},
    "ollama": {"nama": "Ollama (lokal)", "base_url": "http://localhost:11434/v1",
               "model": "llama3.1"},
    "kustom": {"nama": "Kustom", "base_url": "", "model": ""},
}
LLM_DEFAULTS = {"provider": "openai", "base_url": LLM_PRESETS["openai"]["base_url"],
                "model": LLM_PRESETS["openai"]["model"], "api_key": "",
                "temperature": 0.0, "batch_size": 20}

class LLMError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status

def llm_settings():
    """Pengaturan efektif: tersimpan di SQLite, ditimpa variabel lingkungan."""
    con = db()
    row = con.execute("SELECT * FROM llm_settings WHERE id=1").fetchone()
    con.close()
    s = dict(LLM_DEFAULTS)
    if row:
        s.update({k: row[k] for k in s if row[k] is not None})
    env = {}
    for field, var in (("api_key", "LLM_API_KEY"), ("base_url", "LLM_BASE_URL"),
                       ("model", "LLM_MODEL")):
        if os.environ.get(var):
            s[field] = os.environ[var]
            env[field] = var
    s["env_override"] = env
    s["base_url"] = (s["base_url"] or "").rstrip("/")
    return s

def mask_key(key):
    if not key:
        return ""
    return "••••••••" + key[-4:] if len(key) > 4 else "••••"

def llm_public_settings():
    s = llm_settings()
    return {"provider": s["provider"], "base_url": s["base_url"], "model": s["model"],
            "temperature": s["temperature"], "batch_size": s["batch_size"],
            "api_key_set": bool(s["api_key"]), "api_key_masked": mask_key(s["api_key"]),
            "env_override": s["env_override"], "presets": LLM_PRESETS}

def _provider_error(status, raw):
    msg = ""
    try:
        data = json.loads(raw)
        err = data.get("error") or {}
        msg = err.get("message") if isinstance(err, dict) else str(err)
        msg = msg or data.get("message") or ""
    except (ValueError, AttributeError):
        msg = (raw or "").strip()[:300]
    if status == 401:
        return f"API key ditolak penyedia (401). Periksa key dan hak akses model. Pesan penyedia: {msg}"
    if status == 403:
        return f"Akses ditolak penyedia (403). Periksa key/model. Pesan penyedia: {msg}"
    if status == 404:
        return f"Endpoint atau model tidak ditemukan (404). Periksa base URL dan nama model. Pesan penyedia: {msg}"
    if status == 429:
        return f"Batas laju/kuota penyedia tercapai (429). Tunggu sebentar atau periksa kuota. Pesan penyedia: {msg}"
    if status and status >= 500:
        return f"Server penyedia bermasalah ({status}). Coba lagi nanti. Pesan penyedia: {msg}"
    return f"Penyedia mengembalikan error {status}: {msg}"

def call_llm(messages, settings=None, max_tokens=None, timeout=60):
    """POST {base_url}/chat/completions (kompatibel OpenAI) via urllib."""
    s = settings or llm_settings()
    if not s["base_url"]:
        raise LLMError("Base URL AI belum diisi. Buka panel Pengaturan AI.")
    if not s["model"]:
        raise LLMError("Nama model AI belum diisi. Buka panel Pengaturan AI.")
    payload = {"model": s["model"], "messages": messages,
               "temperature": float(s["temperature"] or 0)}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    body = json.dumps(payload).encode("utf-8")
    last = None
    for attempt in range(3):
        req = urllib.request.Request(
            s["base_url"] + "/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     **({"Authorization": "Bearer " + s["api_key"]} if s["api_key"] else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            return content or ""
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            last = LLMError(_provider_error(e.code, raw), e.code)
            if e.code != 429 and e.code < 500:
                raise last
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = LLMError(f"Tidak bisa menghubungi penyedia AI di {s['base_url']}: {e}. "
                            "Periksa base URL dan koneksi internet (untuk Ollama, pastikan server lokal berjalan).")
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"Respons penyedia AI tidak dikenali: {e}")
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    raise last

def parse_llm_items(content):
    """Parse JSON array dari balasan LLM secara toleran."""
    text = (content or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.M).strip()
    data = None
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("["), text.rfind("]")
        if start >= 0 and end > start:
            data = json.loads(text[start:end + 1])
    if isinstance(data, dict):
        for key in ("hasil", "data", "items", "labels", "results"):
            if isinstance(data.get(key), list):
                data = data[key]; break
    if not isinstance(data, list):
        raise ValueError("balasan AI bukan JSON array")
    return data

# ---------------------------------------------------------------- routes
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/health")
def health():
    return jsonify(ok=True, app="preprocessing-labelling-teks")

@app.route("/api/datasets")
def list_datasets():
    con = db()
    ids = [r["id"] for r in con.execute("SELECT id FROM datasets ORDER BY id DESC")]
    con.close()
    return jsonify([summary(i) for i in ids])

@app.route("/api/dataset/<int:did>")
def get_one(did):
    con = db(); rows = dataset_rows(con, did); con.close()
    out = summary(did)
    out["rows"] = [dict(r) for r in rows]
    return jsonify(out)

@app.route("/api/dataset/<int:did>", methods=["DELETE"])
def delete_dataset(did):
    con = db(); get_dataset(con, did)
    con.execute("DELETE FROM rows WHERE dataset_id=?", (did,))
    con.execute("DELETE FROM datasets WHERE id=?", (did,))
    con.commit(); con.close()
    return jsonify(ok=True)

@app.route("/api/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f:
        abort(400, "File tidak ada")
    cols, data = parse_table(f.filename, f.read())
    if not cols:
        abort(400, "File kosong atau format tidak dikenali")
    guess = guess_columns(cols)
    mapping = {k: request.form.get(k) or v for k, v in guess.items()}
    idx = {c: i for i, c in enumerate(cols)}
    records = []
    for r in data:
        if not any(str(c).strip() for c in r):
            continue
        records.append({
            "teks": r[idx[mapping["teks"]]] if mapping["teks"] in idx else "",
            "label": r[idx[mapping["label"]]] if mapping.get("label") in idx else "",
            "tanggal": r[idx[mapping["tanggal"]]] if mapping.get("tanggal") in idx else "",
        })
    did = create_dataset(request.form.get("name") or f.filename, f.filename, records)
    out = summary(did); out["kolom"] = cols; out["pemetaan"] = mapping
    return jsonify(out)

@app.route("/api/paste", methods=["POST"])
def paste():
    body = request.get_json(force=True)
    lines = [l for l in (body.get("text") or "").splitlines() if l.strip()]
    records = []
    for l in lines:
        parts = [p.strip() for p in l.split("|")]
        records.append({"teks": parts[0],
                        "label": parts[1] if len(parts) > 1 else "",
                        "tanggal": parts[2] if len(parts) > 2 else ""})
    did = create_dataset(body.get("name") or "Tempel teks", "tempel", records)
    return jsonify(summary(did))

@app.route("/api/contoh", methods=["POST"])
def contoh():
    path = os.path.join(BASE, "contoh", "Data-Mentah-Contoh.csv")
    with open(path, "rb") as fh:
        cols, data = parse_table("Data-Mentah-Contoh.csv", fh.read())
    guess = guess_columns(cols); idx = {c: i for i, c in enumerate(cols)}
    records = [{"teks": r[idx[guess["teks"]]],
                "label": r[idx[guess["label"]]] if guess.get("label") in idx else "",
                "tanggal": r[idx[guess["tanggal"]]] if guess.get("tanggal") in idx else ""}
               for r in data if any(str(c).strip() for c in r)]
    did = create_dataset("Data Mentah Contoh", "contoh", records)
    return jsonify(summary(did))

@app.route("/api/dataset/<int:did>/settings", methods=["POST"])
def save_settings(did):
    body = request.get_json(force=True)
    con = db(); d = get_dataset(con, did)
    settings = {**DEFAULT_SETTINGS, **(body.get("settings") or {})}
    labels = body.get("labels") or json.loads(d["labels"])
    con.execute("UPDATE datasets SET settings=?, labels=?, slang_extra=?, stopword_extra=? WHERE id=?",
                (json.dumps(settings), json.dumps(labels),
                 json.dumps(body.get("slang_extra") or {}),
                 json.dumps(body.get("stopword_extra") or []), did))
    con.commit(); con.close()
    reprocess(did)
    return jsonify(summary(did))

@app.route("/api/preview", methods=["POST"])
def preview():
    body = request.get_json(force=True)
    settings = {**DEFAULT_SETTINGS, **(body.get("settings") or {})}
    steps, clean = preprocess_steps(body.get("text") or "", settings,
                                    body.get("slang_extra"), body.get("stopword_extra"))
    return jsonify(steps=[{"tahap": a, "hasil": b} for a, b in steps], bersih=clean)

@app.route("/api/dataset/<int:did>/label-otomatis", methods=["POST"])
def label_otomatis(did):
    body = request.get_json(silent=True) or {}
    hanya_kosong = body.get("hanya_kosong", True)
    con = db(); get_dataset(con, did); n = 0
    for r in dataset_rows(con, did):
        if r["status"] != "aktif":
            continue
        if hanya_kosong and r["label"] and r["label_sumber"] == "manual":
            continue
        label, skor, conf, _ = lexicon_label(r["teks_bersih"] or r["teks_asli"])
        con.execute("UPDATE rows SET label=?, label_sumber='leksikon', skor=? WHERE id=?",
                    (label, skor, r["id"])); n += 1
    con.commit(); con.close()
    out = summary(did); out["dilabeli"] = n
    return jsonify(out)

@app.route("/api/llm/settings", methods=["GET", "POST"])
def llm_settings_route():
    if request.method == "GET":
        return jsonify(llm_public_settings())
    body = request.get_json(force=True)
    provider = body.get("provider") or "kustom"
    if provider not in LLM_PRESETS:
        abort(400, "Penyedia tidak dikenal")
    base_url = (body.get("base_url") or "").strip().rstrip("/")
    if base_url and not re.match(r"^https?://", base_url):
        abort(400, "Base URL harus diawali http:// atau https://")
    try:
        temperature = float(body.get("temperature", 0))
        batch_size = int(body.get("batch_size", 20))
    except (TypeError, ValueError):
        abort(400, "Suhu dan ukuran batch harus berupa angka")
    if not 0 <= temperature <= 2:
        abort(400, "Suhu harus antara 0 dan 2")
    if not 1 <= batch_size <= 100:
        abort(400, "Ukuran batch harus antara 1 dan 100")
    con = db()
    row = con.execute("SELECT api_key FROM llm_settings WHERE id=1").fetchone()
    api_key = (row["api_key"] if row else "") or ""
    if body.get("hapus_api_key"):
        api_key = ""
    elif (body.get("api_key") or "").strip():
        api_key = body["api_key"].strip()
    con.execute("INSERT INTO llm_settings(id,provider,base_url,model,api_key,temperature,batch_size)"
                " VALUES(1,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET provider=excluded.provider,"
                " base_url=excluded.base_url, model=excluded.model, api_key=excluded.api_key,"
                " temperature=excluded.temperature, batch_size=excluded.batch_size",
                (provider, base_url, (body.get("model") or "").strip(),
                 api_key, temperature, batch_size))
    con.commit(); con.close()
    return jsonify(llm_public_settings())

@app.route("/api/llm/test", methods=["POST"])
def llm_test():
    s = llm_settings()
    started = time.time()
    try:
        reply = call_llm([{"role": "user", "content": "Balas hanya dengan kata: OK"}],
                         settings={**s, "temperature": 0}, max_tokens=16, timeout=30)
    except LLMError as e:
        return jsonify(ok=False, error=str(e), status=e.status, model=s["model"])
    return jsonify(ok=True, model=s["model"], base_url=s["base_url"],
                   balasan=reply.strip()[:100],
                   durasi_ms=int((time.time() - started) * 1000))

@app.route("/api/dataset/<int:did>/label-ai", methods=["POST"])
def label_ai(did):
    """Labeli satu batch; UI memanggil berulang sampai selesai (progres per batch)."""
    body = request.get_json(silent=True) or {}
    mode = body.get("mode") if body.get("mode") in ("belum", "semua") else "belum"
    exclude = {int(x) for x in (body.get("exclude_ids") or []) if str(x).isdigit()}
    after_id = int(body.get("after_id") or 0)
    s = llm_settings()
    batch_size = max(1, min(100, int(s["batch_size"] or 20)))
    con = db(); d = get_dataset(con, did)
    labels = json.loads(d["labels"])
    aktif = [r for r in dataset_rows(con, did) if r["status"] == "aktif"]
    if mode == "semua":
        target = aktif
        batch = [r for r in aktif if r["id"] > after_id][:batch_size]
    else:
        target = [r for r in aktif if not r["label"]]
        batch = [r for r in target if r["id"] not in exclude][:batch_size]
    if not batch:
        con.close()
        return jsonify(ok=True, selesai=True, dilabeli=0, gagal=[],
                       total_target=len(target), sisa=0, next_after_id=after_id)
    items = [{"id": r["id"], "teks": r["teks_asli"]} for r in batch]
    prompt = (
        "Kamu adalah anotator label teks bahasa Indonesia. Beri label untuk setiap teks "
        f"berikut. Label yang boleh dipakai hanya: {', '.join(labels)}. "
        "Perhatikan slang, negasi, dan sarkasme. Balas HANYA JSON array tanpa teks lain, "
        'dengan format [{"id": <id>, "label": "<label>", "keyakinan": <0 sampai 1>, '
        '"alasan_singkat": "<maks 12 kata>"}] untuk semua id yang diberikan.\n\n'
        + json.dumps(items, ensure_ascii=False))
    try:
        content = call_llm(
            [{"role": "system", "content": "Kamu anotator data yang teliti dan hanya membalas JSON valid."},
             {"role": "user", "content": prompt}], settings=s)
        parsed = parse_llm_items(content)
    except LLMError as e:
        con.close()
        return jsonify(ok=False, selesai=True, error=str(e), status=e.status, dilabeli=0,
                       gagal=[{"id": r["id"], "error": str(e)} for r in batch],
                       total_target=len(target), sisa=len(target), next_after_id=after_id)
    except ValueError as e:
        gagal = [{"id": r["id"], "error": f"Format balasan AI tidak valid: {e}"} for r in batch]
        con.close()
        return jsonify(ok=True, selesai=False, dilabeli=0, gagal=gagal,
                       total_target=len(target),
                       sisa=max(0, len(target) - len(exclude) - len(batch)),
                       next_after_id=max(r["id"] for r in batch))
    by_id = {}
    for item in parsed:
        if isinstance(item, dict) and str(item.get("id", "")).isdigit():
            by_id[int(item["id"])] = item
    label_set = {l.lower(): l for l in labels}
    dilabeli, gagal = 0, []
    for r in batch:
        item = by_id.get(r["id"])
        if not item:
            gagal.append({"id": r["id"], "error": "AI tidak mengembalikan label untuk baris ini"})
            continue
        label = label_set.get(str(item.get("label") or "").strip().lower())
        if not label:
            gagal.append({"id": r["id"],
                          "error": f"Label AI '{item.get('label')}' tidak ada di daftar label"})
            continue
        try:
            conf = float(item.get("keyakinan"))
            if 1 < conf <= 100:
                conf /= 100
            conf = max(0.0, min(1.0, conf))
        except (TypeError, ValueError):
            conf = None
        alasan = str(item.get("alasan_singkat") or item.get("alasan") or "")[:300] or None
        con.execute("UPDATE rows SET label=?, label_sumber=?, skor=?, keyakinan=?, alasan=? WHERE id=?",
                    (label, f"ai:{s['model']}"[:120], conf, conf, alasan, r["id"]))
        dilabeli += 1
    con.commit(); con.close()
    next_after = max(r["id"] for r in batch)
    if mode == "semua":
        sisa = sum(1 for r in aktif if r["id"] > next_after)
    else:
        sisa = max(0, len(target) - len(exclude) - dilabeli - len(gagal))
    return jsonify(ok=True, selesai=sisa == 0, dilabeli=dilabeli, gagal=gagal,
                   total_target=len(target), sisa=sisa, next_after_id=next_after,
                   model=s["model"])

@app.route("/api/row/<int:rid>", methods=["POST"])
def update_row(rid):
    body = request.get_json(force=True)
    con = db()
    r = con.execute("SELECT * FROM rows WHERE id=?", (rid,)).fetchone()
    if not r:
        abort(404, "Baris tidak ditemukan")
    teks = body.get("teks_asli", r["teks_asli"])
    label = body.get("label", r["label"]) or None
    d = get_dataset(con, r["dataset_id"])
    _, clean = preprocess_steps(teks, json.loads(d["settings"]),
                                json.loads(d["slang_extra"] or "{}"),
                                json.loads(d["stopword_extra"] or "[]"))
    con.execute("UPDATE rows SET teks_asli=?, teks_bersih=?, label=?, label_sumber=? WHERE id=?",
                (teks, clean, label, "manual" if label else None, rid))
    con.commit(); con.close()
    apply_status(r["dataset_id"])
    return jsonify(ok=True)

@app.route("/api/dataset/<int:did>/pemeriksaan")
def pemeriksaan(did):
    con = db(); d = get_dataset(con, did); rows = dataset_rows(con, did); con.close()
    aktif = [r for r in rows if r["status"] == "aktif"]
    dist = collections.Counter(r["label"] for r in aktif if r["label"])
    total_label = sum(dist.values())
    kata_per_label, semua = {}, collections.Counter()
    for r in aktif:
        toks = (r["teks_bersih"] or "").split()
        semua.update(toks)
        if r["label"]:
            kata_per_label.setdefault(r["label"], collections.Counter()).update(toks)
    khas = {}
    for lab, cnt in kata_per_label.items():
        lain = collections.Counter()
        for l2, c2 in kata_per_label.items():
            if l2 != lab:
                lain.update(c2)
        khas[lab] = sorted(((w, c - lain.get(w, 0)) for w, c in cnt.items()),
                           key=lambda x: -x[1])[:10]
    teks_label = collections.defaultdict(set)
    for r in aktif:
        if r["label"]:
            teks_label[(r["teks_bersih"] or "").lower()].add(r["label"])
    bertentangan = sum(1 for v in teks_label.values() if len(v) > 1)
    ragu = [dict(r) for r in aktif if r["label_sumber"] == "leksikon"
            and r["skor"] is not None and abs(r["skor"]) <= 0.5]
    ketimpangan = (max(dist.values()) / min(dist.values())) if len(dist) > 1 and min(dist.values()) else None
    siap = bool(aktif) and total_label == len(aktif) and len(dist) >= 2
    return jsonify(
        total=len(rows), aktif=len(aktif),
        duplikat=sum(1 for r in rows if r["status"] == "duplikat"),
        kosong=sum(1 for r in rows if r["status"] == "kosong"),
        berlabel=total_label, belum=len(aktif) - total_label,
        distribusi=dict(dist), ketimpangan=round(ketimpangan, 2) if ketimpangan else None,
        kata_terbanyak=semua.most_common(20),
        kata_per_label={k: v.most_common(10) for k, v in kata_per_label.items()},
        kata_khas=khas, bertentangan=bertentangan, ragu=len(ragu), siap=siap,
        labels=json.loads(d["labels"]))

def csv_response(filename, header, data):
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(header); w.writerows(data)
    return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})

@app.route("/api/dataset/<int:did>/export/<jenis>")
def export(did, jenis):
    con = db(); get_dataset(con, did); rows = dataset_rows(con, did); con.close()
    aktif = [r for r in rows if r["status"] == "aktif"]
    if jenis == "bersih":
        return csv_response("dataset-bersih-berlabel.csv", ["teks", "label", "tanggal"],
                            [[r["teks_bersih"], r["label"] or "", r["tanggal"] or ""] for r in aktif])
    if jenis == "asli":
        return csv_response("dataset-teks-asli.csv", ["teks", "label", "tanggal"],
                            [[r["teks_asli"], r["label"] or "", r["tanggal"] or ""] for r in aktif])
    if jenis == "audit":
        return csv_response("dataset-audit.csv",
                            ["teks_asli", "teks_bersih", "label", "sumber_label", "skor",
                             "keyakinan", "alasan", "tanggal", "status"],
                            [[r["teks_asli"], r["teks_bersih"], r["label"] or "",
                              r["label_sumber"] or "", r["skor"] if r["skor"] is not None else "",
                              r["keyakinan"] if r["keyakinan"] is not None else "",
                              r["alasan"] or "", r["tanggal"] or "", r["status"]] for r in rows])
    if jenis == "json":
        payload = [{"teks": r["teks_bersih"], "teks_asli": r["teks_asli"],
                    "label": r["label"], "tanggal": r["tanggal"]} for r in aktif]
        return Response(json.dumps(payload, ensure_ascii=False, indent=2),
                        mimetype="application/json",
                        headers={"Content-Disposition": 'attachment; filename="dataset-bersih.json"'})
    abort(404, "Jenis ekspor tidak dikenal")

@app.route("/api/dataset/<int:did>/laporan")
def laporan(did):
    import html as h
    s = summary(did)
    with app.test_request_context():
        p = pemeriksaan(did).get_json()
    dist_rows = "".join(
        f"<tr><td>{h.escape(k)}</td><td>{v}</td><td>{v/max(p['berlabel'],1)*100:.1f}%</td></tr>"
        for k, v in sorted(p["distribusi"].items(), key=lambda x: -x[1]))
    kata = ", ".join(f"{h.escape(w)} ({c})" for w, c in p["kata_terbanyak"][:15])
    khas = "".join(f"<tr><td>{h.escape(lab)}</td><td>{h.escape(', '.join(w for w,_ in ws[:8]))}</td></tr>"
                   for lab, ws in p["kata_khas"].items())
    body = f"""<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>Laporan Preprocessing &amp; Labelling</title><style>
@page{{size:A4;margin:18mm}}body{{font-family:system-ui,sans-serif;color:#123}}
h1{{color:#0f766e}}table{{border-collapse:collapse;width:100%;margin:10px 0}}
th,td{{border:1px solid #dde7e5;padding:6px 8px;text-align:left}}th{{background:#0f766e;color:#fff}}
@media print{{button{{display:none}}}}</style></head><body>
<h1>Laporan Preprocessing &amp; Labelling Teks</h1>
<p>Dataset: <b>{h.escape(s['name'])}</b> &middot; {datetime.now():%d-%m-%Y %H:%M}</p>
<button onclick="window.print()">Cetak / Simpan PDF</button>
<h2>Ringkasan</h2><table>
<tr><th>Indikator</th><th>Nilai</th></tr>
<tr><td>Total baris</td><td>{p['total']}</td></tr>
<tr><td>Baris aktif</td><td>{p['aktif']}</td></tr>
<tr><td>Duplikat tersisih</td><td>{p['duplikat']}</td></tr>
<tr><td>Kosong tersisih</td><td>{p['kosong']}</td></tr>
<tr><td>Berlabel</td><td>{p['berlabel']} dari {p['aktif']}</td></tr>
<tr><td>Ketimpangan kelas</td><td>{p['ketimpangan'] or '-'}</td></tr>
<tr><td>Siap analisis</td><td>{'Ya' if p['siap'] else 'Belum'}</td></tr></table>
<h2>Distribusi Label</h2><table><tr><th>Label</th><th>Jumlah</th><th>Porsi</th></tr>{dist_rows}</table>
<h2>Kata Terbanyak</h2><p>{kata}</p>
<h2>Kata Khas per Label</h2><table><tr><th>Label</th><th>Kata khas</th></tr>{khas}</table>
<p><small>Label otomatis leksikon adalah usulan anotasi; validasi sampelnya secara manual.
Labelling AI yang membaca sarkasme hanya tersedia di versi Muse.</small></p>
</body></html>"""
    return Response(body, mimetype="text/html")

@app.errorhandler(400)
@app.errorhandler(404)
def handle_err(e):
    return jsonify(error=str(e.description if hasattr(e, "description") else e)), e.code

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
