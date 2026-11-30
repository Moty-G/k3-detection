# Sistem Deteksi Keselamatan Kerja (K3) Konstruksi

Aplikasi web berbasis **Streamlit** dan **Ultralytics YOLO** untuk mendeteksi kelengkapan Alat Pelindung Diri (**APD**) pekerja konstruksi pada **gambar** maupun **video**. Sistem mengevaluasi setiap pekerja menjadi status **Aman** atau **Tidak Aman** berdasarkan penggunaan **helm** dan **rompi keselamatan**, dilengkapi pelacakan ID pekerja, konfirmasi temporal, cooldown, serta bukti tangkapan layar pelanggaran.

---

## Fitur Utama

- **Deteksi Gambar & Video:** Mendukung unggahan gambar (`jpg`, `jpeg`, `png`) dan video (`mp4`, `avi`, `mov`) hingga `100 MB`.
- **Aturan APD Fleksibel:** Pilihan aturan APD wajib sesuai zona kerja — **Helm & rompi**, **Helm saja**, atau **Rompi saja**.
- **Pelacakan & Filter Temporal (Video):** Melacak setiap pekerja dengan ID unik, memverifikasi durasi ketidakpatuhan sebelum mencatat pelanggaran (*konfirmasi temporal*), serta menerapkan *cooldown* agar pekerja yang sama tidak dicatat berulang kali dalam jeda singkat.
- **Laporan & Bukti Pelanggaran:** Menampilkan ringkasan metrik (total frame, jumlah pekerja, aman, tidak aman, total pelanggaran), tabel riwayat pelanggaran, galeri bukti gambar, serta tombol unduh hasil deteksi (`.png` / `.mp4` H.264).
- **Pengaturan Lanjutan:** Konfigurasi *confidence minimum*, durasi konfirmasi, *cooldown*, dan mode kecepatan pemrosesan video langsung dari sidebar.

---

## Prasyarat

- **Python 3.11** (direkomendasikan; teruji pada Python 3.11.7).
- **pip** dan **Git**.
- **File model YOLO (`.pt`)** yang memiliki kelas `person`, `helmet`, dan `safety-vest`.

> **Penting:** Folder `models/*.pt` diabaikan oleh `.gitignore` sehingga file model **tidak ikut tersimpan di repositori Git**. Pastikan Anda menyiapkan file model secara manual sebelum menjalankan aplikasi.

---

## Cara Setup & Menjalankan (Lokal)

### 1. Clone Repositori
```bash
git clone https://github.com/Moty-G/k3-detection.git
cd k3-detection
```

### 2. Buat & Aktifkan Virtual Environment (`venv`)
```bash
python -m venv venv
```

Aktifkan sesuai terminal/OS yang digunakan:

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
  > Jika muncul error *"running scripts is disabled on this system"*, jalankan perintah berikut sekali untuk sesi terminal saat ini lalu ulangi aktivasi di atas:
  > ```powershell
  > Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  > ```
- **Windows (Command Prompt / CMD):**
  ```cmd
  venv\Scripts\activate.bat
  ```
- **Linux / macOS / Git Bash:**
  ```bash
  source venv/bin/activate
  ```

### 3. Instal Dependensi
```bash
pip install -r requirements.txt
```

### 4. Siapkan File Model
Buat folder `models/` (jika belum ada) lalu letakkan file model deteksi di:
```text
models/yolo-9-e.pt
```
Jika nama atau lokasi file model Anda berbeda, sesuaikan nilai `MODEL_PATH` pada `config.py`.

### 5. Jalankan Aplikasi
```bash
streamlit run app.py
```
Buka tautan lokal yang tampil di terminal (umumnya `http://localhost:8501`).

---

## Cara Penggunaan & Parameter

1. **Unggah gambar atau video** melalui panel utama.
2. Pilih aturan **APD wajib** di sidebar sesuai kebutuhan area kerja.
3. *(Opsional)* Buka **Pengaturan Lanjutan** di sidebar untuk menyesuaikan parameter berikut:

| Parameter | Default | Berlaku Untuk | Keterangan |
|---|---|---|---|
| **APD wajib** | `Helm & rompi` | Gambar & Video | Pilihan APD yang diperiksa: `Helm & rompi`, `Helm saja`, atau `Rompi saja`. |
| **Confidence minimum** | `0.40` | Gambar & Video | Ambang keyakinan minimum model (`0.10`–`0.90`). |
| **Durasi konfirmasi (detik)** | `2.0` | Video | Lama status *Tidak Aman* bertahan terus-menerus sebelum dicatat sebagai pelanggaran. |
| **Cooldown (detik)** | `10.0` | Video | Jeda minimum (`1.0`–`120.0` dtk) sebelum ID pekerja yang sama dicatat melanggar lagi. |
| **Mode proses video** | `Seimbang` | Video | `Seimbang` (1 dari 2 frame), `Cepat` (1 dari 4 frame, lebih ringan di CPU), atau `Akurat` (semua frame). |

4. Klik **Proses**, lalu tinjau hasil visual, ringkasan metrik, daftar & bukti pelanggaran, serta unduh hasilnya jika diperlukan.

---

## Cara Kerja Evaluasi APD

- **Pencocokan Spasial (`rules.py`):**
  - **Helm (`helmet`):** Titik tengah kotak helm harus berada pada zona atas pekerja (dari `-10%` hingga `33%` tinggi kotak `person`).
  - **Rompi (`safety-vest`):** Titik tengah kotak rompi harus berada pada zona tubuh pekerja (`20%` hingga `75%` tinggi kotak `person`).
- **Klasifikasi Status:**
  - `Aman` — seluruh APD wajib terpenuhi.
  - `Tidak Aman` — disertai alasan spesifik: `Tanpa helm`, `Tanpa rompi`, atau `Tanpa helm & rompi`.
- **Filter Temporal (`update_temporal`):** Pada video, pelanggaran baru dicatat setelah pekerja berstatus *Tidak Aman* selama minimal `Durasi konfirmasi`, lalu dibatasi jeda `Cooldown` per `track_id`.

---

## Struktur Proyek

```text
k3-detection/
├── app.py               # Antarmuka Streamlit & pengaturan parameter
├── config.py            # Konstanta, path model, preset, & label (Single Source of Truth)
├── detector.py          # Pembuatan instance YOLO & inferensi/tracking CPU
├── rules.py             # Evaluasi spasial APD, filter temporal, & cooldown
├── processor.py         # Pipeline pemrosesan gambar & video H.264
├── requirements.txt     # Daftar dependensi Python
├── packages.txt         # Paket sistem Linux (libgl1, libglib2.0-0) untuk cloud deploy
├── .gitignore           # Pengecualian cache, venv, & file model *.pt
├── .streamlit/
│   └── config.toml      # Batas unggahan Streamlit (100 MB)
├── models/
│   └── yolo-9-e.pt      # File bobot model deteksi (tidak masuk ke Git, diunduh otomatis saat deploy)
└── README.md
```

---

## Deploy ke Streamlit Community Cloud (dengan Hugging Face Hub)

Karena file model `models/yolo-9-e.pt` tidak disimpan di GitHub (`.gitignore` & batas file 100 MB GitHub), aplikasi sudah dilengkapi **auto-download dari Hugging Face Hub** saat pertama kali dijalankan.

### 1. Unggah Model ke Hugging Face Hub
1. Buat akun / masuk di [huggingface.co](https://huggingface.co).
2. Buat repositori baru bertipe **Model** (misalnya `username/k3-detection-model`, boleh **Public** atau **Private**).
3. Masuk ke tab **Files and versions** -> **Add file** -> **Upload files**, lalu unggah `models/yolo-9-e.pt`.

### 2. Push Proyek ke GitHub
Pastikan seluruh perubahan sudah di-commit dan di-push ke repositori GitHub Anda (`.streamlit/secrets.toml` dan `models/*.pt` otomatis diabaikan oleh `.gitignore`).

### 3. Deploy di Streamlit Community Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io) dan klik **Create app**.
2. Pilih repositori GitHub, branch `main`, dan main file path **`app.py`**.
3. Klik **Advanced settings**:
   - Pilih **Python version: `3.11`**.
   - Isi kolom **Secrets** dengan format TOML berikut:
     ```toml
     HF_REPO_ID = "username/k3-detection-model"
     HF_FILENAME = "yolo-9-e.pt"
     ```
     *(Opsional — hanya jika repositori Hugging Face bersifat **Private**, tambahkan juga Access Token Read-only Anda:)*
     ```toml
     HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxx"
     ```
     *(Alternatif: Anda juga bisa langsung mengisi `MODEL_URL = "https://huggingface.co/username/k3-detection-model/resolve/main/yolo-9-e.pt"`).*
4. Klik **Deploy!**

### Catatan Performa di Cloud
- `requirements.txt` sudah dikonfigurasi ke **PyTorch CPU-only** (`--extra-index-url https://download.pytorch.org/whl/cpu`) dan `packages.txt` menyertakan `libgl1` & `libglib2.0-0` untuk lingkungan Linux.
- Streamlit Community Cloud hanya menyediakan **CPU** dengan RAM terbatas (~1–2,7 GB). Untuk video panjang, pilih **Mode proses video: Cepat** di *Pengaturan Lanjutan* (atau gunakan model YOLO varian lebih ringan seperti `n`/`s` jika ingin proses lebih cepat).

---

## Dataset

Model dilatih menggunakan dataset *Personal Protective Equipment — Combined Model* (Roboflow Universe, lisensi **CC BY 4.0**), dengan kelas yang digunakan oleh sistem: `person`, `helmet`, dan `safety-vest`.
