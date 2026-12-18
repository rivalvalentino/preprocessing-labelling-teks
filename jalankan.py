"""Peluncur lokal Windows: buka browser lalu jalankan aplikasi di PC sendiri."""

import os
import threading
import webbrowser

os.environ.setdefault("HOST", "127.0.0.1")
os.environ.setdefault("PORT", "5057")

URL = f"http://127.0.0.1:{os.environ['PORT']}"

if __name__ == "__main__":
    print(f"Preprocessing & Labelling Teks berjalan di {URL}")
    print("Jangan tutup jendela ini selama aplikasi dipakai.")
    print("Tutup jendela ini atau tekan Ctrl+C untuk berhenti.")
    threading.Timer(1.5, webbrowser.open, args=(URL,)).start()

    from app import app

    app.run(host=os.environ["HOST"], port=int(os.environ["PORT"]))
