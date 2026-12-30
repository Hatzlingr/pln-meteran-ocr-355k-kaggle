"""Tahap 2: Penyempurnaan foto LOW/NONE menggunakan VLM lokal (Qwen2.5-VL via vLLM) + penggabungan hasil.

Dirancang untuk Google Colab GPU L4 (24 GB) atau A100 (40/80 GB):
- Hanya memproses foto berstatus LOW / NONE dari hasil Tahap 1.
- Membaca foto langsung dari /content/202612.zip di memori (tanpa ekstrak 355rb file).
- Memotong 18% bagian bawah (watermark/PII kamera) sebelum dikirim ke VLM.
- Inferensi batch via vLLM + prompt JSON anti-halusinasi (wajib null jika tidak terbaca).
- Checkpoint & resume otomatis ke CSV setiap batch.
- Menyediakan fungsi merge hasil Tahap 1 + Tahap 2 menjadi CSV & Excel final (write_only).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import re
import time
import zipfile

from PIL import Image, ImageOps, UnidentifiedImageError

from parser_tahun import (
    RE_BULAN_2DIGIT,
    RE_KODE_STANDAR,
    RE_KONSTANTA_METER,
    RE_PROD_2DIGIT,
    RE_SPLN_FRAGMEN,
    RE_STANDALONE_MM_YY,
    RE_TERA_KALIBRASI,
    normalisasi_tahun_2digit,
    sanitasi_sel_excel,
    tahun_valid,
)


STAGE2_FIELDS = [
    "file_key",
    "id_pelanggan",
    "tahun_vlm",
    "confidence_vlm",
    "alasan_vlm",
    "raw_output",
]

FINAL_FIELDS = [
    "file_key",
    "id_pelanggan",
    "tahun_produksi",
    "confidence_level",
    "sumber_final",
    "ocr_score",
    "metode_stage1",
    "tahun_stage1",
    "tahun_stage2_vlm",
    "alasan_vlm",
]

PROMPT_VLM = (
    "Kamu melihat foto meteran listrik PLN di Indonesia. "
    "Tugasmu HANYA membaca TAHUN PRODUKSI (4 digit) yang tercetak di nameplate/stiker meteran.\n"
    "ATURAN KETAT:\n"
    "1. ABAIKAN kode standar/sertifikasi (SPLN, IEC, SNI, LMK, PKTN, PB-UMKU), "
    "konstanta imp/kWh, label tera/kalibrasi, nomor seri, dan angka register kWh.\n"
    "2. Cari teks produksi yang nyata di foto: label Prod/Produksi/Mfg, Made in/Buatan, "
    "format MM-YY atau MM/YY (konversi ke 4 digit), atau tahun 4 digit yang berdiri sendiri di nameplate.\n"
    "3. JANGAN MENEBAK. Jika buram, pudar, atau kamu tidak bisa menyalin teks angkanya persis dari foto, "
    "wajib isi tahun dengan null dan confidence NONE.\n"
    "4. Pada field 'alasan', SALIN PERSIS teks mentah yang tercetak di meteran (contoh format: 'Prod MM-YYYY' atau 'MM/YY'), "
    "BUKAN kalimat penjelasan seperti 'terlihat jelas di meteran'.\n"
    "Jawab HANYA satu baris JSON valid:\n"
    '{"tahun": "YYYY" atau null, "confidence": "HIGH"|"MEDIUM"|"LOW"|"NONE", '
    '"alasan": "kutipan persis teks di meteran atau tidak terbaca"}'
)

RE_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
RE_ALASAN_GENERIK = re.compile(
    r"\bterlihat\s+jelas\b|\bdi\s+(?:bodi\s+)?meteran\b|\btertera\s+di\s+meteran\b",
    re.IGNORECASE,
)
MAX_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB safeguard, konsisten dengan stage1_ocr.py


def _muat_gambar_pil(raw_bytes: bytes, crop_bottom: float) -> Image.Image | None:
    if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
        return None
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            if 0.0 < crop_bottom < 0.5:
                img = img.crop((0, 0, w, max(1, int(h * (1.0 - crop_bottom)))))
            return img.copy()
    except Image.DecompressionBombError:
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def parse_respons_vlm(
    teks_output: str,
    tahun_sekarang: int | None = None,
) -> tuple[str, str, str]:
    """Parse JSON output VLM secara defensif -> (tahun, confidence, alasan)."""
    bersih = (teks_output or "").strip()
    match = RE_JSON_BLOCK.search(bersih)
    if not match:
        return "-", "NONE", "output_bukan_json"

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return "-", "NONE", "json_tidak_valid"

    raw_tahun = data.get("tahun")
    raw_conf = str(data.get("confidence", "NONE")).strip().upper()
    alasan = str(data.get("alasan", "")).strip()[:180]

    if raw_conf not in ("HIGH", "MEDIUM", "LOW", "NONE"):
        raw_conf = "LOW"

    if raw_tahun is None:
        return "-", "NONE", alasan

    tahun_str = str(raw_tahun).strip()
    m_yr = re.search(r"\b((?:19|20)\d{2})\b", tahun_str)
    if m_yr and tahun_valid(m_yr.group(1), tahun_sekarang):
        tahun_ok = m_yr.group(1)
    else:
        m_mmyy = RE_STANDALONE_MM_YY.search(tahun_str)
        tahun_ok = normalisasi_tahun_2digit(m_mmyy.group(1), tahun_sekarang) if m_mmyy else None
        if not tahun_ok:
            return "-", "NONE", f"tahun_tidak_valid:{tahun_str}"[:180]
    if raw_conf == "NONE":
        raw_conf = "LOW"

    # Validasi bukti: tolak narasi generik & kode standar/SPLN/PKTN/angka register yang disalahartikan
    if not alasan or RE_ALASAN_GENERIK.search(alasan):
        return "-", "NONE", f"vlm_alasan_generik:{alasan}"[:180]

    alasan_bersih = RE_KODE_STANDAR.sub(" ", alasan)
    alasan_bersih = RE_SPLN_FRAGMEN.sub(" ", alasan_bersih)
    alasan_bersih = RE_KONSTANTA_METER.sub(" ", alasan_bersih)
    alasan_bersih = RE_TERA_KALIBRASI.sub(" ", alasan_bersih)

    cocok_4d = bool(re.search(rf"\b{re.escape(tahun_ok)}\b", alasan_bersih))
    cocok_2d = any(
        normalisasi_tahun_2digit(m.group(1), tahun_sekarang) == tahun_ok
        for regex in (RE_PROD_2DIGIT, RE_STANDALONE_MM_YY, RE_BULAN_2DIGIT)
        for m in regex.finditer(alasan_bersih)
    )
    if not (cocok_4d or cocok_2d):
        return "-", "NONE", f"vlm_bukti_ditolak:{alasan}"[:180]

    return tahun_ok, raw_conf, alasan


def _resolve_vllm_dtype(
    requested_dtype: str = "auto",
    compute_cap: tuple[int, int] | None = None,
) -> str:
    """Pilih dtype vLLM aman: T4/V100 (compute_cap < 8.0) tidak mendukung bfloat16 -> pakai 'half'."""
    if requested_dtype != "auto":
        return requested_dtype
    if compute_cap is None:
        try:
            import torch

            if torch.cuda.is_available():
                compute_cap = torch.cuda.get_device_capability(0)
        except Exception:
            compute_cap = None
    if compute_cap is not None and compute_cap[0] < 8:
        return "half"
    return "auto"


def _baca_target_stage2(
    stage1_csv: Path,
    target_levels: set[str],
    sudah_stage2: set[str],
    limit: int = 0,
    shard_index: int = 1,
    num_shards: int = 1,
) -> list[tuple[str, str]]:
    """Ambil daftar (file_key, id_pelanggan) yang perlu diproses ulang di Tahap 2 (mendukung sharding)."""
    if num_shards < 1 or not (1 <= shard_index <= num_shards):
        raise ValueError(f"Shard Stage 2 tidak valid: shard_index={shard_index}, num_shards={num_shards}")

    semua_target: list[tuple[str, str]] = []
    with stage1_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("file_key", "")
            lvl = row.get("confidence_level", "NONE").upper()
            if not key or lvl not in target_levels:
                continue
            semua_target.append((key, row.get("id_pelanggan", Path(key).stem)))

    # Urutkan deterministik & potong shard SEBELUM filter sudah_stage2 agar batas kloter stabil saat resume
    semua_target.sort(key=lambda x: x[0])
    if num_shards > 1:
        n = len(semua_target)
        awal = (shard_index - 1) * n // num_shards
        akhir = shard_index * n // num_shards
        semua_target = semua_target[awal:akhir]

    targets = [item for item in semua_target if item[0] not in sudah_stage2]
    return targets[:limit] if limit > 0 else targets


def _muat_checkpoint_stage2(csv_path: Path) -> set[str]:
    sudah: set[str] = set()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return sudah
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("file_key"):
                sudah.add(row["file_key"])
    return sudah


def _baca_bytes_dari_sumber(input_path: Path, zf: zipfile.ZipFile | None, file_key: str) -> bytes:
    if zf is not None:
        return zf.read(file_key)
    base = input_path.resolve()
    target = (base / file_key).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Path file_key di luar direktori input: {file_key}") from exc
    return target.read_bytes()


def gabungkan_hasil(
    stage1_csv: Path,
    stage2_csv: Path,
    output_csv: Path,
    export_xlsx: Path | None = None,
) -> None:
    """Gabungkan hasil Tahap 1 (OCR) dan Tahap 2 (VLM) menjadi CSV & Excel final."""
    peta_vlm: dict[str, dict[str, str]] = {}
    if stage2_csv.exists() and stage2_csv.stat().st_size > 0:
        with stage2_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = row.get("file_key")
                if key:
                    peta_vlm[key] = row

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    ringkasan = Counter()
    total = 0

    with (
        stage1_csv.open("r", encoding="utf-8-sig", newline="") as f_in,
        output_csv.open("w", encoding="utf-8-sig", newline="") as f_out,
    ):
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(f_out, fieldnames=FINAL_FIELDS)
        writer.writeheader()

        for row in reader:
            total += 1
            key = row.get("file_key", "")
            tahun_s1 = row.get("tahun_produksi", "-")
            conf_s1 = row.get("confidence_level", "NONE").upper()
            vlm = peta_vlm.get(key)

            if vlm and vlm.get("tahun_vlm", "-") != "-":
                tahun_final = vlm["tahun_vlm"]
                conf_final = vlm.get("confidence_vlm", "MEDIUM").upper()
                sumber = "stage2_vlm"
            elif vlm:
                # VLM menyatakan tidak terbaca (null): pertahankan status NONE jika S1 juga NONE,
                # atau turunkan S1 LOW dengan catatan VLM tidak mengonfirmasi.
                tahun_final = "-" if conf_s1 == "NONE" else tahun_s1
                conf_final = "NONE" if conf_s1 == "NONE" else "LOW"
                sumber = "stage1_unconfirmed_by_vlm" if conf_s1 != "NONE" else "unreadable"
            else:
                tahun_final = tahun_s1
                conf_final = conf_s1
                sumber = "stage1_ocr"

            ringkasan[conf_final] += 1
            writer.writerow(
                {
                    "file_key": key,
                    "id_pelanggan": row.get("id_pelanggan", ""),
                    "tahun_produksi": tahun_final,
                    "confidence_level": conf_final,
                    "sumber_final": sumber,
                    "ocr_score": row.get("ocr_score", "0.0"),
                    "metode_stage1": row.get("metode", ""),
                    "tahun_stage1": tahun_s1,
                    "tahun_stage2_vlm": vlm.get("tahun_vlm", "") if vlm else "",
                    "alasan_vlm": vlm.get("alasan_vlm", "") if vlm else "",
                }
            )

    print(f"\n=== Hasil Gabungan Final ({total:,} foto) ===")
    for lvl in ("HIGH", "MEDIUM", "LOW", "NONE"):
        jml = ringkasan[lvl]
        pct = (jml / total * 100.0) if total else 0.0
        print(f"  - {lvl:6s}: {jml:7,d} ({pct:5.1f}%)")
    print(f"CSV Final : {output_csv}")

    if export_xlsx is not None:
        import openpyxl

        wb = openpyxl.Workbook(write_only=True)
        ws = wb.create_sheet(title="Hasil Final Meteran")
        ws.append(
            [
                "No",
                "ID Pelanggan",
                "Tahun Produksi",
                "Confidence",
                "Sumber",
                "Tahun OCR",
                "Tahun VLM",
                "Alasan VLM",
            ]
        )
        with output_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for no, row in enumerate(csv.DictReader(f), start=1):
                ws.append(
                    [
                        no,
                        sanitasi_sel_excel(row.get("id_pelanggan", "")),
                        sanitasi_sel_excel(row.get("tahun_produksi", "-")),
                        row.get("confidence_level", "NONE"),
                        row.get("sumber_final", ""),
                        sanitasi_sel_excel(row.get("tahun_stage1", "-")),
                        sanitasi_sel_excel(row.get("tahun_stage2_vlm", "")),
                        sanitasi_sel_excel(row.get("alasan_vlm", "")),
                    ]
                )
        export_xlsx.parent.mkdir(parents=True, exist_ok=True)
        wb.save(export_xlsx)
        print(f"Excel Final: {export_xlsx}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tahap 2: VLM Qwen2.5-VL via vLLM untuk foto LOW/NONE + merge hasil final."
    )
    parser.add_argument(
        "--input",
        default="",
        help="Path ke file .zip (mis. /content/202612.zip) atau folder foto.",
    )
    parser.add_argument(
        "--stage1-csv",
        required=True,
        help="Path CSV hasil Tahap 1.",
    )
    parser.add_argument(
        "--output",
        default="hasil_stage2_vlm.csv",
        help="Path checkpoint CSV Tahap 2 (default: hasil_stage2_vlm.csv).",
    )
    parser.add_argument(
        "--levels",
        default="LOW,NONE",
        help="Level confidence dari Tahap 1 yang akan dicek ulang VLM (default: LOW,NONE).",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
        help="Model HuggingFace untuk vLLM (default: Qwen/Qwen2.5-VL-7B-Instruct-AWQ).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Jumlah gambar per batch inferensi vLLM (default: 32).",
    )
    parser.add_argument(
        "--crop-bottom",
        type=float,
        default=0.18,
        help="Proporsi bawah foto yang dipotong sebelum dikirim ke VLM (default: 0.18).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=3072,
        help="Panjang konteks maksimum vLLM agar muat resolusi tinggi + prompt (default: 3072).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Proporsi VRAM GPU yang digunakan vLLM (default: 0.90; di T4 16GB disarankan 0.85).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "half", "float16", "bfloat16"],
        default="auto",
        help="Presisi bobot vLLM (default: auto -> otomatis 'half' pada T4/sm_75).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Matikan CUDA graph capture (otomatis aktif di T4 untuk mencegah OOM).",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=1,
        help="Nomor kloter/GPU (1..num-shards) untuk paralel multi-GPU/akun (default: 1).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total pembagian kloter paralel (mis. 10 untuk 5 akun Kaggle T4x2, default: 1).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Batasi jumlah foto untuk uji coba (0 = semua target LOW/NONE).",
    )
    parser.add_argument(
        "--merge-output",
        default="",
        help="Opsional: path CSV gabungan final setelah selesai.",
    )
    parser.add_argument(
        "--export-xlsx",
        default="",
        help="Opsional: path Excel gabungan final (hanya jika --merge-output diisi).",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Hanya gabungkan Stage 1 & Stage 2 tanpa menjalankan vLLM/GPU.",
    )
    args = parser.parse_args()

    stage1_csv = Path(args.stage1_csv)
    output_csv = Path(args.output)

    if args.merge_only:
        if not args.merge_output:
            raise SystemExit("Harap isi --merge-output saat menggunakan --merge-only.")
        gabungkan_hasil(
            stage1_csv=stage1_csv,
            stage2_csv=output_csv,
            output_csv=Path(args.merge_output),
            export_xlsx=Path(args.export_xlsx) if args.export_xlsx else None,
        )
        return

    if not args.input:
        raise SystemExit("Harap isi --input (path ke 202612.zip atau folder foto).")

    input_path = Path(args.input)
    target_levels = {x.strip().upper() for x in args.levels.split(",") if x.strip()}
    sudah_stage2 = _muat_checkpoint_stage2(output_csv)
    if sudah_stage2:
        print(f"[Resume] {len(sudah_stage2):,} foto sudah diproses di {output_csv}")

    targets = _baca_target_stage2(
        stage1_csv=stage1_csv,
        target_levels=target_levels,
        sudah_stage2=sudah_stage2,
        limit=args.limit,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    if not targets:
        print("[Selesai] Tidak ada foto target baru untuk Tahap 2.")
        if args.merge_output:
            gabungkan_hasil(
                stage1_csv=stage1_csv,
                stage2_csv=output_csv,
                output_csv=Path(args.merge_output),
                export_xlsx=Path(args.export_xlsx) if args.export_xlsx else None,
            )
        return

    shard_info = f" | shard={args.shard_index}/{args.num_shards}" if args.num_shards > 1 else ""
    print(f"[Mulai Tahap 2] {len(targets):,} foto target ({','.join(sorted(target_levels))}){shard_info}")

    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    resolved_dtype = _resolve_vllm_dtype(args.dtype, compute_cap=cap)
    use_eager = args.enforce_eager or (cap is not None and cap[0] < 8)
    print(f"[Model] Memuat {args.model} via vLLM (dtype={resolved_dtype}, enforce_eager={use_eager})...")

    processor = AutoProcessor.from_pretrained(args.model)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": PROMPT_VLM},
            ],
        }
    ]
    prompt_teks = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    llm = LLM(
        model=args.model,
        dtype=resolved_dtype,
        enforce_eager=use_eager,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 1280 * 28 * 28,
        },
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=96)

    zf = (
        zipfile.ZipFile(input_path, "r")
        if input_path.is_file() and input_path.suffix.lower() == ".zip"
        else None
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tulis_header = not output_csv.exists() or output_csv.stat().st_size == 0
    distribusi = Counter()
    mulai = time.perf_counter()

    try:
        with output_csv.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=STAGE2_FIELDS)
            if tulis_header:
                writer.writeheader()

            for start in range(0, len(targets), args.batch_size):
                batch_meta = targets[start : start + args.batch_size]
                vlm_inputs = []
                valid_meta = []

                for file_key, id_pel in batch_meta:
                    try:
                        raw = _baca_bytes_dari_sumber(input_path, zf, file_key)
                        pil_img = _muat_gambar_pil(raw, crop_bottom=args.crop_bottom)
                    except Exception as exc:
                        pil_img = None
                        err_msg = f"{type(exc).__name__}: {exc}"[:150]
                    else:
                        err_msg = "gagal_baca_gambar"

                    if pil_img is None:
                        distribusi["NONE"] += 1
                        writer.writerow(
                            {
                                "file_key": file_key,
                                "id_pelanggan": id_pel,
                                "tahun_vlm": "-",
                                "confidence_vlm": "NONE",
                                "alasan_vlm": err_msg,
                                "raw_output": "",
                            }
                        )
                        continue

                    valid_meta.append((file_key, id_pel))
                    vlm_inputs.append(
                        {
                            "prompt": prompt_teks,
                            "multi_modal_data": {"image": pil_img},
                        }
                    )

                if vlm_inputs:
                    outputs = llm.generate(vlm_inputs, sampling_params=sampling, use_tqdm=False)
                    for (file_key, id_pel), out in zip(valid_meta, outputs):
                        raw_text = out.outputs[0].text.strip() if out.outputs else ""
                        tahun, conf, alasan = parse_respons_vlm(raw_text)
                        distribusi[conf] += 1
                        writer.writerow(
                            {
                                "file_key": file_key,
                                "id_pelanggan": id_pel,
                                "tahun_vlm": tahun,
                                "confidence_vlm": conf,
                                "alasan_vlm": alasan,
                                "raw_output": raw_text[:250],
                            }
                        )

                f.flush()
                os.fsync(f.fileno())
                selesai_n = min(start + args.batch_size, len(targets))
                dt = max(time.perf_counter() - mulai, 1e-6)
                print(
                    f"  [Tahap 2: {selesai_n:,}/{len(targets):,}] {selesai_n / dt:.1f} foto/dtk | "
                    f"HIGH={distribusi['HIGH']} MED={distribusi['MEDIUM']} "
                    f"LOW={distribusi['LOW']} NONE={distribusi['NONE']}"
                )
    finally:
        if zf is not None:
            zf.close()

    durasi = max(time.perf_counter() - mulai, 1e-6)
    print(f"\n[Selesai Tahap 2] {len(targets):,} foto dalam {durasi:.1f} dtk ({len(targets) / durasi:.2f} foto/dtk)")

    if args.merge_output:
        gabungkan_hasil(
            stage1_csv=stage1_csv,
            stage2_csv=output_csv,
            output_csv=Path(args.merge_output),
            export_xlsx=Path(args.export_xlsx) if args.export_xlsx else None,
        )


if __name__ == "__main__":
    main()
