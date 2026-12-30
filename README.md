# Deteksi Tahun Produksi Meteran PLN (355.000 Foto — Versi Kaggle `GPU T4 x2`)

Pipeline **Cascade 2 Tahap (Non-YOLO)** yang dioptimalkan khusus untuk **Kaggle Notebooks (`GPU T4 x2`)** agar gratis (**30 jam GPU/minggu per akun**) dan bisa berjalan di background lewat **Save & Run All** hingga 12 jam per run.

## Keunggulan Versi Kaggle
- **Dual-GPU Paralel per Akun:** 1 akun Kaggle `GPU T4 x2` otomatis menjalankan **2 shard secara paralel** (`GPU 0` + `GPU 1` bersamaan). Dengan **5 akun Kaggle** (`NUM_SHARDS = 10`), tiap GPU hanya menangani **~35.500 foto** (~3,5–5 jam di T4 — selesai dalam 1 kali *Save & Run All*!).
- **Aman Kuota Disk 20 GB `/kaggle/working`:** `202612.zip` dibaca read-only dari `/kaggle/input/...` (0 GB disk terpakai); jika berupa split-zip `.001..004`, otomatis digabung di `/tmp/202612.zip`.
- **Stage 2 VLM Siap T4 (`sm_75`):** `stage2_vlm.py` otomatis memilih `dtype="half"` dan `enforce_eager=True` pada GPU T4, dilengkapi resolusi `max_pixels = 1280 * 28 * 28`, prompt bersih, dan post-filter anti-halusinasi `SPLN/PKTN/IEC/generik`.

## Struktur Repositori

```text
pln-meteran-ocr-355k-kaggle/
├── kaggle_pln_355k.ipynb    # Notebook utama Kaggle GPU T4 x2 (Dual-GPU Stage 1, Merge, Dual-GPU Stage 2 VLM)
├── parser_tahun.py          # Parser tahun produksi (4 digit, MM-YY 06-23, Bulan YY, filter SPLN/IEC/imp/kWh/TERA)
├── stage1_ocr.py            # Batch RapidOCR GPU + ZIP streaming + warmup aman + sharding
├── stage2_vlm.py            # VLM Qwen2.5-VL-7B-AWQ (auto dtype=half T4, anti-halusinasi, sharding, merge Excel)
├── requirements.txt         # Dependensi inti
└── tests/
    └── test_parser_tahun.py # Unit tests (parser, keamanan, sharding Stage 1 & Stage 2, auto-dtype T4)
```

## Cara Pakai di Kaggle

### 1. Siapkan Dataset Privat (Sekali Saja)
1. Upload `202612.zip.001..004` (split-zip tidak akan di-auto-ekstrak oleh Kaggle, lalu otomatis digabung ke `/tmp/202612.zip` tanpa memakai kuota `/kaggle/working`) **atau** upload `202612.zip` tunggal (jika Kaggle mengekstraknya otomatis menjadi folder berisi foto, notebook tetap otomatis mendeteksi folder tersebut) ke **Kaggle Dataset** dengan visibilitas **Private** (jangan Public karena berisi foto pelanggan PLN).
2. Upload `parser_tahun.py`, `stage1_ocr.py`, dan `stage2_vlm.py` sebagai Kaggle Private Dataset (atau isi `GITHUB_REPO_URL` di Cell 1).
3. Jika memakai **5 akun Kaggle**, bagikan dataset privat tersebut (*Collaborator → Viewer*) ke ke-4 akun lainnya.

### 2. Pengaturan Notebook di Tiap Akun
1. Upload `kaggle_pln_355k.ipynb` ke Kaggle.
2. Di panel kanan (*Notebook Options*):
   - **Accelerator:** `GPU T4 x2` *(jangan P100)*
   - **Internet:** `On`
   - **Add Input:** tambahkan dataset foto & dataset skrip tadi.
3. Di **Cell 2**, ubah hanya `ACCOUNT_NO`:
   - Akun 1: `ACCOUNT_NO = 1` *(otomatis proses Shard 1 di GPU 0 & Shard 2 di GPU 1)*
   - Akun 2: `ACCOUNT_NO = 2` *(Shard 3 & 4)*
   - Akun 3: `ACCOUNT_NO = 3` *(Shard 5 & 6)*
   - Akun 4: `ACCOUNT_NO = 4` *(Shard 7 & 8)*
   - Akun 5: `ACCOUNT_NO = 5` *(Shard 9 & 10)*
4. Klik **Save Version → Save & Run All (Commit)** — bisa langsung tutup browser! Output `hasil_stage1_partX_of_10.csv` tersimpan otomatis di tab **Output** setelah selesai.

### 3. Gabungkan Hasil & Lanjut Tahap 2 VLM
1. Di 1 notebook baru (bisa tanpa GPU/CPU saja untuk merge): klik **Add Input** → tambahkan **Notebook Output** dari kelima akun → set `RUN_STAGE1 = False` dan `RUN_MERGE_STAGE1 = True` → jalankan Cell 6 untuk menghasilkan `hasil_stage1.csv`.
2. Untuk **Tahap 2 VLM** pada baris `LOW/NONE`: tambahkan `hasil_stage1.csv` sebagai Input di 5 akun (`GPU T4 x2`), set `RUN_STAGE1 = False`, `RUN_STAGE2_VLM = True`, bedakan `ACCOUNT_NO = 1..5`, lalu **Save & Run All**.
3. Terakhir, gabungkan seluruh `hasil_stage2_part*_of_10.csv` dengan `RUN_MERGE_FINAL = True` untuk mendapatkan `hasil_final.xlsx`.

## Menjalankan Unit Test (Lokal)

```bash
python -m unittest discover -s tests -v
```
