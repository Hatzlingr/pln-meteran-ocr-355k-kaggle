"""Tahap 1: Batch OCR cepat untuk ekstraksi tahun produksi meteran PLN (siap Google Colab GPU & lokal).

Fitur utama:
- Baca langsung dari file .zip (mis. 202612.zip) di memori tanpa ekstrak 355rb file.
- Mendukung RapidOCR modern (Python 3.13+, backend PyTorch GPU / ONNX, model mobile / server) & PaddleOCR.
- Mendukung multi-worker GPU paralel (--workers N, spawn-safe) untuk memaksimalkan utilisasi GPU L4/T4/A100.
- Crop otomatis area watermark kamera bagian bawah sebelum OCR.
- Resize proporsional terkontrol (--target-side, --max-scale) & retry kontras CLAHE opsional.
- Checkpoint & resume otomatis ke CSV (aman jika Colab putus) + ekspor Excel streaming.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from io import BytesIO
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Iterator
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from parser_tahun import (
    HasilDeteksi,
    OcrItem,
    ekstrak_tahun_dari_ocr,
    sanitasi_sel_excel,
)


EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB safeguard per file

CONFIDENCE_RANK = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}

CSV_FIELDS = [
    "file_key",
    "id_pelanggan",
    "tahun_produksi",
    "confidence_level",
    "ocr_score",
    "metode",
    "kandidat_lain",
    "pass_used",
    "teks_ringkas",
]


def _decode_gambar_dari_bytes(raw_bytes: bytes) -> np.ndarray | None:
    """Decode bytes gambar ke BGR OpenCV secara aman (hormati EXIF & proteksi DecompressionBomb)."""
    if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
        return None
    try:
        with Image.open(BytesIO(raw_bytes)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Image.DecompressionBombError:
        # Jangan bypass proteksi decompression bomb Pillow
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        if arr.size == 0:
            return None
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _preprocess_gambar(
    img_bgr: np.ndarray,
    crop_bottom: float,
    target_side: int,
    max_scale: float = 2.5,
) -> np.ndarray:
    """Crop watermark kamera di bagian bawah & resize proporsional tanpa overshoot."""
    h, w = img_bgr.shape[:2]
    if 0.0 < crop_bottom < 0.5:
        batas_h = max(1, int(h * (1.0 - crop_bottom)))
        img_bgr = img_bgr[:batas_h, :]
        h, w = img_bgr.shape[:2]

    sisi_terpanjang = max(h, w)
    if sisi_terpanjang < target_side:
        skala = min(max_scale, target_side / sisi_terpanjang)
        if skala > 1.05:
            img_bgr = cv2.resize(
                img_bgr,
                None,
                fx=skala,
                fy=skala,
                interpolation=cv2.INTER_CUBIC,
            )
    elif sisi_terpanjang > target_side:
        skala = target_side / sisi_terpanjang
        img_bgr = cv2.resize(
            img_bgr,
            None,
            fx=skala,
            fy=skala,
            interpolation=cv2.INTER_AREA,
        )
    return img_bgr


def _tingkatkan_kontras_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """Tingkatkan kontras lokal untuk foto meteran buram/pudar/gelap pada pass retry."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)


class OcrEngineAdapter:
    """Adapter tipis agar RapidOCR (v2/v3 & v1) & PaddleOCR punya antarmuka seragam."""

    def __init__(
        self,
        engine: str,
        device: str,
        target_side: int,
        backend: str = "torch",
        model_type: str = "default",
        ocr_version: str = "default",
        box_thresh: float = 0.3,
        verbose: bool = True,
    ) -> None:
        self.engine_name = engine
        self.backend = backend
        self.model_type = model_type
        self.ocr_version = ocr_version
        self.box_thresh = box_thresh
        self.use_cuda = self._resolve_cuda(device)
        self._mode = ""
        self._engine = self._init_engine(
            engine=engine,
            use_cuda=self.use_cuda,
            target_side=target_side,
            backend=backend,
            model_type=model_type,
            ocr_version=ocr_version,
            box_thresh=box_thresh,
            verbose=verbose,
        )

    @staticmethod
    def _preload_cuda_libs() -> None:
        try:
            import torch  # noqa: F401
        except Exception:
            pass
        try:
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
        except Exception:
            pass

    @staticmethod
    def _resolve_cuda(device: str) -> bool:
        if device == "cpu":
            return False
        if device == "cuda":
            return True
        try:
            import torch

            if torch.cuda.is_available():
                return True
        except Exception:
            pass
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return True
        except Exception:
            pass
        return False

    def _init_engine(
        self,
        engine: str,
        use_cuda: bool,
        target_side: int,
        backend: str,
        model_type: str,
        ocr_version: str,
        box_thresh: float,
        verbose: bool,
    ):
        if engine == "rapidocr":
            if use_cuda:
                self._preload_cuda_libs()
            try:
                from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

                self._mode = "rapidocr_v2"
                params: dict[str, object] = {
                    "Det.limit_side_len": max(1600, target_side),
                    "Det.limit_type": "max",
                    "Det.box_thresh": box_thresh,
                }

                # Pilih versi OCR & ukuran model (server vs mobile)
                ver_map = {
                    "v4": getattr(OCRVersion, "PPOCRV4", None),
                    "v5": getattr(OCRVersion, "PPOCRV5", None),
                    "v6": getattr(OCRVersion, "PPOCRV6", None),
                }
                if model_type == "server":
                    mtype = ModelType.SERVER
                    ver_key = "v5" if ocr_version == "default" else ocr_version
                elif model_type == "mobile":
                    mtype = ModelType.MOBILE
                    ver_key = ocr_version
                else:
                    mtype = None
                    ver_key = ocr_version

                if mtype is not None:
                    params["Det.model_type"] = mtype
                    params["Rec.model_type"] = mtype
                if ver_key in ver_map and ver_map[ver_key] is not None:
                    params["Det.ocr_version"] = ver_map[ver_key]
                    params["Rec.ocr_version"] = ver_map[ver_key]

                if backend == "torch":
                    if verbose:
                        print(
                            f"[OCR] Memuat rapidocr [backend=torch, model={model_type}, "
                            f"ver={ver_key}, box_thresh={box_thresh}] (use_cuda={use_cuda})..."
                        )
                    params.update(
                        {
                            "Det.engine_type": EngineType.TORCH,
                            "Cls.engine_type": EngineType.TORCH,
                            "Rec.engine_type": EngineType.TORCH,
                            "EngineConfig.torch.use_cuda": use_cuda,
                        }
                    )
                else:
                    if verbose:
                        print(
                            f"[OCR] Memuat rapidocr [backend=onnx, model={model_type}, "
                            f"ver={ver_key}, box_thresh={box_thresh}] (use_cuda={use_cuda})..."
                        )
                    params.update(
                        {
                            "EngineConfig.onnxruntime.use_cuda": use_cuda,
                        }
                    )
                return RapidOCR(params=params)
            except ImportError:
                pass

            # Fallback ke paket lama `rapidocr_onnxruntime` (hanya Python <= 3.12)
            from rapidocr_onnxruntime import RapidOCR

            self._mode = "rapidocr_v1"
            if verbose:
                print(f"[OCR] Memuat rapidocr_onnxruntime (use_cuda={use_cuda})...")
            return RapidOCR(
                det_limit_side_len=max(1600, target_side),
                det_limit_type="max",
                det_box_thresh=box_thresh,
                det_use_cuda=use_cuda,
                rec_use_cuda=use_cuda,
                cls_use_cuda=use_cuda,
            )

        if engine == "paddleocr":
            import certifi

            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
            if not use_cuda:
                import paddle.inference as paddle_inference

                orig_create = paddle_inference.create_predictor
                if getattr(orig_create, "__name__", "") != "_create_predictor_no_ir":

                    def _create_predictor_no_ir(config):
                        config.switch_ir_optim(False)
                        return orig_create(config)

                    paddle_inference.create_predictor = _create_predictor_no_ir

            from paddleocr import PaddleOCR

            self._mode = "paddleocr"
            if verbose:
                print(f"[OCR] Memuat PaddleOCR (use_gpu={use_cuda})...")
            return PaddleOCR(
                use_angle_cls=True,
                lang="en",
                use_gpu=use_cuda,
                show_log=False,
                enable_mkldnn=False,
                det_limit_side_len=max(1600, target_side),
                det_db_box_thresh=box_thresh,
            )

        raise ValueError(f"Engine tidak dikenal: {engine}")

    def run(self, img_bgr: np.ndarray, use_cls: bool = False) -> list[OcrItem]:
        if self._mode == "rapidocr_v1":
            result, _ = self._engine(img_bgr, use_det=True, use_cls=use_cls, use_rec=True)
            if not result:
                return []
            return [(item[0], str(item[1]), float(item[2])) for item in result]

        if self._mode == "rapidocr_v2":
            raw = self._engine(img_bgr, use_det=True, use_cls=use_cls, use_rec=True)
            res = raw[0] if isinstance(raw, tuple) else raw
            if not res or getattr(res, "txts", None) is None:
                return []
            txts = list(res.txts)
            boxes = (
                [b.tolist() if hasattr(b, "tolist") else b for b in res.boxes]
                if getattr(res, "boxes", None) is not None
                else [[]] * len(txts)
            )
            scores = (
                list(res.scores)
                if getattr(res, "scores", None) is not None
                else [0.0] * len(txts)
            )
            return [
                (box, str(txt), float(score))
                for box, txt, score in zip(boxes, txts, scores)
            ]

        raw = self._engine.ocr(img_bgr, cls=use_cls)
        baris = (raw[0] if raw else None) or []
        return [(item[0], str(item[1][0]), float(item[1][1])) for item in baris]


def _daftar_target_gambar(
    input_path: Path,
    sudah_diproses: set[str],
    recursive: bool = False,
    limit: int = 0,
    shard_index: int = 1,
    num_shards: int = 1,
) -> list[tuple[str, str]]:
    """Kembalikan daftar [(file_key, id_pelanggan), ...] yang belum diproses (mendukung sharding paralel)."""
    if num_shards < 1 or not (1 <= shard_index <= num_shards):
        raise ValueError(f"Shard tidak valid: shard_index={shard_index}, num_shards={num_shards}")

    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path, "r") as zf:
            semua = [
                (info.filename, Path(info.filename).stem)
                for info in zf.infolist()
                if not info.is_dir()
                and not info.filename.startswith("__MACOSX/")
                and Path(info.filename).suffix.lower() in EKSTENSI_GAMBAR
            ]
        semua.sort(key=lambda x: x[0])
    elif input_path.is_dir():
        pola = input_path.rglob("*") if recursive else input_path.iterdir()
        semua = [
            (p.relative_to(input_path).as_posix(), p.stem)
            for p in sorted(pola)
            if p.is_file() and p.suffix.lower() in EKSTENSI_GAMBAR
        ]
    else:
        raise FileNotFoundError(f"Input tidak ditemukan atau bukan folder/.zip: {input_path}")

    # Potong shard SEBELUM filter checkpoint agar batas tiap akun tidak bergeser saat resume
    if num_shards > 1:
        n = len(semua)
        awal = (shard_index - 1) * n // num_shards
        akhir = shard_index * n // num_shards
        semua = semua[awal:akhir]

    daftar = [item for item in semua if item[0] not in sudah_diproses]
    return daftar[:limit] if limit > 0 else daftar


def _iter_sumber_gambar(
    input_path: Path,
    sudah_diproses: set[str],
    recursive: bool = False,
    limit: int = 0,
    shard_index: int = 1,
    num_shards: int = 1,
) -> tuple[int, Iterator[tuple[str, str, bytes]]]:
    """Kembalikan (total_target, generator (file_key, id_pelanggan, raw_bytes))."""
    daftar = _daftar_target_gambar(
        input_path=input_path,
        sudah_diproses=sudah_diproses,
        recursive=recursive,
        limit=limit,
        shard_index=shard_index,
        num_shards=num_shards,
    )
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        def _gen_zip() -> Iterator[tuple[str, str, bytes]]:
            with zipfile.ZipFile(input_path, "r") as zf:
                for key, id_pel in daftar:
                    yield key, id_pel, zf.read(key)

        return len(daftar), _gen_zip()

    def _gen_dir() -> Iterator[tuple[str, str, bytes]]:
        for key, id_pel in daftar:
            yield key, id_pel, (input_path / key).read_bytes()

    return len(daftar), _gen_dir()


def _muat_checkpoint(csv_path: Path) -> set[str]:
    sudah: set[str] = set()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return sudah
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row.get("file_key")
            if key:
                sudah.add(key)
    return sudah


def _pilih_hasil_terbaik(a: HasilDeteksi, b: HasilDeteksi) -> tuple[HasilDeteksi, int]:
    kunci_a = (CONFIDENCE_RANK.get(a.confidence_level, 0), a.ocr_score)
    kunci_b = (CONFIDENCE_RANK.get(b.confidence_level, 0), b.ocr_score)
    if kunci_b > kunci_a:
        return b, 2
    return a, 1


def ekspor_csv_ke_excel(csv_path: Path, xlsx_path: Path) -> None:
    """Ekspor CSV ke Excel dalam mode write_only (hemat RAM untuk ratusan ribu baris)."""
    import openpyxl

    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet(title="Hasil Meteran")
    ws.append(
        [
            "No",
            "ID Pelanggan",
            "Tahun Produksi",
            "Confidence",
            "Skor OCR",
            "Metode",
            "Kandidat Lain",
            "File",
        ]
    )

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for no, row in enumerate(csv.DictReader(f), start=1):
            ws.append(
                [
                    no,
                    sanitasi_sel_excel(row.get("id_pelanggan", "")),
                    sanitasi_sel_excel(row.get("tahun_produksi", "-")),
                    row.get("confidence_level", "NONE"),
                    row.get("ocr_score", "0.0"),
                    row.get("metode", ""),
                    sanitasi_sel_excel(row.get("kandidat_lain", "")),
                    sanitasi_sel_excel(row.get("file_key", "")),
                ]
            )

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx_path)


def proses_satu_gambar(
    raw_bytes: bytes,
    ocr: OcrEngineAdapter,
    crop_bottom: float,
    target_side: int,
    max_scale: float,
    retry_clahe: bool,
) -> tuple[HasilDeteksi, int]:
    img = _decode_gambar_dari_bytes(raw_bytes)
    if img is None:
        return (
            HasilDeteksi(
                tahun="-",
                confidence_level="NONE",
                ocr_score=0.0,
                metode="gagal_baca",
            ),
            1,
        )

    img_prep = _preprocess_gambar(
        img,
        crop_bottom=crop_bottom,
        target_side=target_side,
        max_scale=max_scale,
    )

    # Pass 1: cepat (tanpa angle_cls karena foto meteran umumnya tegak setelah EXIF)
    ocr_items = ocr.run(img_prep, use_cls=False)
    hasil_p1 = ekstrak_tahun_dari_ocr(ocr_items, tinggi_gambar=img_prep.shape[0])

    if (
        not retry_clahe
        or hasil_p1.confidence_level in ("HIGH", "MEDIUM")
        or (hasil_p1.metode == "fallback_mm_yy" and hasil_p1.ocr_score >= 0.80)
    ):
        return hasil_p1, 1

    # Pass 2: hanya untuk LOW / NONE -> tingkatkan kontras lokal + aktifkan angle_cls
    img_clahe = _tingkatkan_kontras_clahe(img_prep)
    ocr_items_2 = ocr.run(img_clahe, use_cls=True)
    hasil_p2 = ekstrak_tahun_dari_ocr(ocr_items_2, tinggi_gambar=img_clahe.shape[0])
    return _pilih_hasil_terbaik(hasil_p1, hasil_p2)


# --- State global per worker proses (untuk mode --workers > 1) ---
_WORKER_OCR: OcrEngineAdapter | None = None
_WORKER_ZF: zipfile.ZipFile | None = None
_WORKER_CFG: dict[str, object] = {}


def _init_worker(cfg: dict[str, object]) -> None:
    global _WORKER_OCR, _WORKER_ZF, _WORKER_CFG
    _WORKER_CFG = cfg
    input_path = Path(str(cfg["input_path"]))
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        _WORKER_ZF = zipfile.ZipFile(input_path, "r")
    else:
        _WORKER_ZF = None
    _WORKER_OCR = OcrEngineAdapter(
        engine=str(cfg["engine"]),
        device=str(cfg["device"]),
        target_side=int(cfg["target_side"]),
        backend=str(cfg["backend"]),
        model_type=str(cfg["model_type"]),
        ocr_version=str(cfg["ocr_version"]),
        box_thresh=float(cfg["box_thresh"]),
        verbose=False,
    )


def _proses_chunk_worker(chunk: list[tuple[str, str]]) -> list[dict[str, object]]:
    assert _WORKER_OCR is not None
    input_path = Path(str(_WORKER_CFG["input_path"]))
    crop_bottom = float(_WORKER_CFG["crop_bottom"])
    target_side = int(_WORKER_CFG["target_side"])
    max_scale = float(_WORKER_CFG["max_scale"])
    retry_clahe = bool(_WORKER_CFG["retry_clahe"])

    baris_out: list[dict[str, object]] = []
    for file_key, id_pelanggan in chunk:
        try:
            raw_bytes = (
                _WORKER_ZF.read(file_key)
                if _WORKER_ZF is not None
                else (input_path / file_key).read_bytes()
            )
            hasil, pass_used = proses_satu_gambar(
                raw_bytes=raw_bytes,
                ocr=_WORKER_OCR,
                crop_bottom=crop_bottom,
                target_side=target_side,
                max_scale=max_scale,
                retry_clahe=retry_clahe,
            )
        except Exception as exc:
            hasil = HasilDeteksi(
                tahun="-",
                confidence_level="NONE",
                ocr_score=0.0,
                metode="error",
                teks_ringkas=f"{type(exc).__name__}: {exc}"[:200],
            )
            pass_used = 1

        baris_out.append(
            {
                "file_key": file_key,
                "id_pelanggan": id_pelanggan,
                "tahun_produksi": hasil.tahun,
                "confidence_level": hasil.confidence_level,
                "ocr_score": f"{hasil.ocr_score:.4f}",
                "metode": hasil.metode,
                "kandidat_lain": hasil.kandidat_lain,
                "pass_used": pass_used,
                "teks_ringkas": hasil.teks_ringkas,
            }
        )
    return baris_out


def _warmup_unduh_model(cfg: dict[str, object]) -> None:
    """Unduh model sekali di proses terpisah agar worker paralel tidak balapan menulis file bobot."""
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
        ex.submit(_init_worker_once, cfg).result()


def _init_worker_once(cfg: dict[str, object]) -> bool:
    ocr = OcrEngineAdapter(
        engine=str(cfg["engine"]),
        device="cpu",  # Cukup unduh bobot ke cache lokal tanpa mengikat VRAM utama
        target_side=int(cfg["target_side"]),
        backend=str(cfg["backend"]),
        model_type=str(cfg["model_type"]),
        ocr_version=str(cfg["ocr_version"]),
        box_thresh=float(cfg["box_thresh"]),
        verbose=True,
    )
    # RapidOCR v3 mengunduh det/cls/rec secara lazy -> beri teks nyata di gambar dummy agar ketiganya terunduh 1x
    dummy = np.full((120, 320, 3), 255, dtype=np.uint8)
    cv2.putText(dummy, "PROD 2025", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    try:
        ocr.run(dummy, use_cls=True)
    except Exception:
        pass
    return True


def _buat_chunks(
    items: list[tuple[str, str]],
    chunk_size: int,
) -> list[list[tuple[str, str]]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tahap 1: Batch OCR Tahun Produksi Meteran PLN (Colab GPU / Lokal)."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path ke file .zip (mis. /content/202612.zip) atau folder foto.",
    )
    parser.add_argument(
        "--output",
        default="hasil_stage1.csv",
        help="Path output CSV checkpoint (default: hasil_stage1.csv).",
    )
    parser.add_argument(
        "--engine",
        choices=["rapidocr", "paddleocr"],
        default="rapidocr",
        help="Engine OCR (default: rapidocr).",
    )
    parser.add_argument(
        "--backend",
        choices=["torch", "onnx"],
        default="torch",
        help="Backend untuk rapidocr v2+ (default: torch, paling stabil di GPU Colab).",
    )
    parser.add_argument(
        "--model-type",
        choices=["default", "mobile", "server"],
        default="server",
        help="Ukuran model RapidOCR: server (lebih akurat untuk teks kecil), mobile, atau default.",
    )
    parser.add_argument(
        "--ocr-version",
        choices=["default", "v4", "v5", "v6"],
        default="default",
        help="Versi PP-OCR RapidOCR (default: v5 untuk server, bawaan paket untuk mobile/default).",
    )
    parser.add_argument(
        "--box-thresh",
        type=float,
        default=0.3,
        help="Ambang deteksi kotak teks (default: 0.3; lebih kecil lebih sensitif pada teks pudar).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Perangkat inferensi (default: auto).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Jumlah worker proses paralel di GPU/CPU (rekomendasi L4: 3-4, T4: 2-3, default: 1).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=25,
        help="Jumlah foto per chunk worker saat --workers > 1 (default: 25).",
    )
    parser.add_argument(
        "--crop-bottom",
        type=float,
        default=0.18,
        help="Proporsi bagian bawah foto yang dipotong untuk buang watermark (0..0.45, default: 0.18).",
    )
    parser.add_argument(
        "--target-side",
        type=int,
        default=1800,
        help="Target sisi terpanjang gambar setelah resize (default: 1800).",
    )
    parser.add_argument(
        "--max-scale",
        type=float,
        default=2.5,
        help="Batas faktor perbesaran maksimum untuk gambar kecil (default: 2.5).",
    )
    parser.add_argument(
        "--no-retry-clahe",
        action="store_true",
        help="Matikan pass-2 CLAHE untuk foto LOW/NONE (lebih cepat).",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=500,
        help="Simpan/flush checkpoint ke disk setiap N foto (default: 500).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Batasi jumlah foto yang diproses (0 = semua, cocok untuk uji coba 200 foto).",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=1,
        help="Nomor kloter/akun (1..num-shards) untuk jalan paralel beberapa akun Colab (default: 1).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total pembagian kloter/akun paralel (mis. 5 untuk 5 akun Colab, default: 1).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Cari gambar secara rekursif jika --input berupa folder.",
    )
    parser.add_argument(
        "--export-xlsx",
        default="",
        help="Opsional: ekspor hasil CSV ke file .xlsx streaming setelah selesai.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sudah_diproses = _muat_checkpoint(output_path)
    if sudah_diproses:
        print(f"[Resume] Ditemukan {len(sudah_diproses):,} foto sudah diproses di {output_path}")

    daftar_target = _daftar_target_gambar(
        input_path=input_path,
        sudah_diproses=sudah_diproses,
        recursive=args.recursive,
        limit=args.limit,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    total_baru = len(daftar_target)
    if total_baru == 0:
        print("[Selesai] Tidak ada foto baru untuk diproses.")
        if args.export_xlsx and output_path.exists():
            ekspor_csv_ke_excel(output_path, Path(args.export_xlsx))
            print(f"[Excel] Diekspor ke {args.export_xlsx}")
        return

    shard_info = f", shard={args.shard_index}/{args.num_shards}" if args.num_shards > 1 else ""
    print(
        f"[Mulai] Memproses {total_baru:,} foto dari {input_path} -> {output_path} "
        f"(workers={args.workers}, model={args.model_type}, target_side={args.target_side}{shard_info})"
    )

    tulis_header = not output_path.exists() or output_path.stat().st_size == 0
    distribusi = Counter()
    diproses = 0

    try:
        from tqdm import tqdm

        pbar = tqdm(total=total_baru, unit="foto", mininterval=2.0)
    except ImportError:
        pbar = None

    if args.workers > 1:
        worker_cfg: dict[str, object] = {
            "input_path": str(input_path),
            "engine": args.engine,
            "device": args.device,
            "target_side": args.target_side,
            "max_scale": args.max_scale,
            "backend": args.backend,
            "model_type": args.model_type,
            "ocr_version": args.ocr_version,
            "box_thresh": args.box_thresh,
            "crop_bottom": args.crop_bottom,
            "retry_clahe": not args.no_retry_clahe,
        }
        print("[Warmup] Memastikan bobot model tersedia di cache lokal sebelum spawn worker...")
        _warmup_unduh_model(worker_cfg)

        chunks = _buat_chunks(daftar_target, max(1, args.chunk_size))
        ctx = mp.get_context("spawn")
        mulai = time.perf_counter()

        with (
            ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(worker_cfg,),
            ) as executor,
            output_path.open("a", encoding="utf-8-sig", newline="") as f,
        ):
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if tulis_header:
                writer.writeheader()

            sejak_flush = 0
            for hasil_chunk in executor.map(_proses_chunk_worker, chunks):
                for row in hasil_chunk:
                    writer.writerow(row)
                    distribusi[str(row["confidence_level"])] += 1
                n = len(hasil_chunk)
                diproses += n
                sejak_flush += n
                if pbar is not None:
                    pbar.update(n)
                if sejak_flush >= args.flush_every:
                    f.flush()
                    os.fsync(f.fileno())
                    sejak_flush = 0
                    if pbar is None:
                        dt = max(time.perf_counter() - mulai, 1e-6)
                        print(
                            f"  [{diproses:,}/{total_baru:,}] {diproses / dt:.1f} foto/dtk | "
                            f"HIGH={distribusi['HIGH']} MED={distribusi['MEDIUM']} "
                            f"LOW={distribusi['LOW']} NONE={distribusi['NONE']}"
                        )

            f.flush()
            os.fsync(f.fileno())
    else:
        ocr = OcrEngineAdapter(
            engine=args.engine,
            device=args.device,
            target_side=args.target_side,
            backend=args.backend,
            model_type=args.model_type,
            ocr_version=args.ocr_version,
            box_thresh=args.box_thresh,
            verbose=True,
        )
        _, sumber = _iter_sumber_gambar(
            input_path,
            sudah_diproses=sudah_diproses,
            recursive=args.recursive,
            limit=args.limit,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
        )
        mulai = time.perf_counter()

        with output_path.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if tulis_header:
                writer.writeheader()

            for idx, (file_key, id_pelanggan, raw_bytes) in enumerate(sumber, start=1):
                try:
                    hasil, pass_used = proses_satu_gambar(
                        raw_bytes=raw_bytes,
                        ocr=ocr,
                        crop_bottom=args.crop_bottom,
                        target_side=args.target_side,
                        max_scale=args.max_scale,
                        retry_clahe=not args.no_retry_clahe,
                    )
                except Exception as exc:
                    hasil = HasilDeteksi(
                        tahun="-",
                        confidence_level="NONE",
                        ocr_score=0.0,
                        metode="error",
                        teks_ringkas=f"{type(exc).__name__}: {exc}"[:200],
                    )
                    pass_used = 1

                distribusi[hasil.confidence_level] += 1
                diproses = idx
                writer.writerow(
                    {
                        "file_key": file_key,
                        "id_pelanggan": id_pelanggan,
                        "tahun_produksi": hasil.tahun,
                        "confidence_level": hasil.confidence_level,
                        "ocr_score": f"{hasil.ocr_score:.4f}",
                        "metode": hasil.metode,
                        "kandidat_lain": hasil.kandidat_lain,
                        "pass_used": pass_used,
                        "teks_ringkas": hasil.teks_ringkas,
                    }
                )
                if pbar is not None:
                    pbar.update(1)

                if idx % args.flush_every == 0:
                    f.flush()
                    os.fsync(f.fileno())
                    if pbar is None:
                        dt = max(time.perf_counter() - mulai, 1e-6)
                        print(
                            f"  [{idx:,}/{total_baru:,}] {idx / dt:.1f} foto/dtk | "
                            f"HIGH={distribusi['HIGH']} MED={distribusi['MEDIUM']} "
                            f"LOW={distribusi['LOW']} NONE={distribusi['NONE']}"
                        )

            f.flush()
            os.fsync(f.fileno())

    if pbar is not None:
        pbar.close()

    durasi = max(time.perf_counter() - mulai, 1e-6)
    kecepatan = diproses / durasi
    eta_355k_jam = (355_000 / kecepatan) / 3600.0 if kecepatan > 0 else 0.0

    print("\n=== Ringkasan Tahap 1 (OCR) ===")
    print(f"Diproses       : {diproses:,} foto dalam {durasi:.1f} detik ({kecepatan:.2f} foto/detik)")
    print(f"Estimasi 355rb : ~{eta_355k_jam:.1f} jam pada hardware & pengaturan ini")
    for lvl in ("HIGH", "MEDIUM", "LOW", "NONE"):
        jml = distribusi[lvl]
        pct = (jml / diproses) * 100.0 if diproses else 0.0
        print(f"  - {lvl:6s}: {jml:7,d} ({pct:5.1f}%)")
    print(f"Checkpoint CSV : {output_path}")

    if args.export_xlsx:
        ekspor_csv_ke_excel(output_path, Path(args.export_xlsx))
        print(f"Excel diekspor : {args.export_xlsx}")


if __name__ == "__main__":
    main()
