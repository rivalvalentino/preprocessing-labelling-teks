@echo off
chcp 65001 >nul
title Preprocessing ^& Labelling Teks
cd /d "%~dp0"

set "PYCMD="
py -3 --version >nul 2>&1 && set "PYCMD=py -3"
if not defined PYCMD (
  python --version >nul 2>&1 && set "PYCMD=python"
)
if not defined PYCMD (
  echo Python belum ditemukan di PC ini.
  echo Pasang Python 3.10 atau lebih baru dari https://www.python.org/downloads/
  echo Saat memasang, centang pilihan "Add python.exe to PATH".
  echo Setelah itu klik dua kali file ini lagi.
  echo.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Menyiapkan aplikasi untuk pertama kali, mohon tunggu...
  %PYCMD% -m venv .venv
  if errorlevel 1 (
    echo Gagal membuat folder .venv.
    pause
    exit /b 1
  )
)

".venv\Scripts\python.exe" -c "import flask, pandas, openpyxl" >nul 2>&1
if errorlevel 1 (
  echo Memasang komponen aplikasi, butuh internet...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Gagal memasang komponen. Periksa koneksi internet lalu coba lagi.
    pause
    exit /b 1
  )
)

echo Membuka Preprocessing ^& Labelling Teks di browser...
".venv\Scripts\python.exe" jalankan.py
echo.
echo Aplikasi berhenti.
pause
