"""Parser tahun produksi meteran PLN berbasis hasil OCR (pure Python, tanpa dependensi ML).

Fitur:
- Filter teks watermark/overlay kamera di bagian bawah foto sambil mempertahankan skor OCR.
- Perbaikan ekstraksi tanggal penuh (DD-MM-YYYY), bulan-tahun, Made In, dan tahun 2 digit.
- Filter kode standar/sertifikasi (SPLN/IEC/SNI/LMK/PKTN/PB-UMKU) termasuk typo OCR umum.
- Penilaian tingkat kepercayaan gabungan (HIGH / MEDIUM / LOW / NONE).
- Sanitasi sel Excel untuk mencegah Excel Formula Injection.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Iterable, Sequence


# Tipe item OCR: (bbox_4_titik, teks, skor_ocr)
OcrItem = tuple[Sequence[Sequence[float]], str, float]

BULAN_PATTERN = (
    r"(?:jan(?:uari|uary)?|feb(?:ruari|ruary)?|mar(?:et|ch)?|apr(?:il)?|mei|may|"
    r"jun(?:i|e)?|jul(?:i|y)?|agu(?:stus)?|aug(?:ust)?|sep(?:tember|t)?|"
    r"okt(?:ober)?|oct(?:ober)?|nov(?:ember)?|des(?:ember)?|dec(?:ember)?)"
)

KATA_PROD_PATTERN = (
    r"(?:tahun\s*produksi|thn\.?\s*produksi|tgl\.?\s*produksi|"
    r"produksi|prodi?\.?|pro[ads]\.?|mfg\.?|manuf(?:actur(?:ed|ing)?)?)"
)

# Pola overlay kamera di bagian bawah foto
RE_LABEL_OVERLAY = re.compile(
    r"\b(?:nama|idpel|alamat|lat\s*/?\s*lon|tanggal)\b",
    re.IGNORECASE,
)
RE_TIMESTAMP_OVERLAY = re.compile(
    r"(?:19|20)\d{2}\s*[-.,/]\s*\d{1,2}\s*[-.,/]\s*\d{1,2}"
    r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?"
)

# 1. Label Produksi + tanggal penuh / bulan-tahun / tahun 4 digit
#    Contoh: "Prod : 08-2025", "Produksi: 01-12-2025", "Produksi Nov 2021", "Tahun Produksi 2020"
RE_PROD_4DIGIT = re.compile(
    rf"\b{KATA_PROD_PATTERN}"
    rf"[\s:./-]*"
    rf"(?:(?:tahun|thn?\.?|{BULAN_PATTERN}|\d{{1,2}}(?:[\s:./-]+\d{{1,2}})?)"
    rf"[\s:./-]+)?"
    rf"((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)

# 2. Label "Made in Indonesia 2019" / "Made in China 2018" / "Buatan Indonesia 2000"
RE_MADE_IN_4DIGIT = re.compile(
    r"\b(?:made\s+in|buatan)\s+[a-z.]+(?:\s+[a-z.]+)?"
    r"[\s:./,-]*(?:tahun|thn\.?)?[\s:./,-]*((?:19|20)\d{2})\b",
    re.IGNORECASE,
)

# 3. Nama bulan + tahun 4 digit (contoh: "Agu 2022", "Nov 2021") dan 2 digit ("Agu 23", "Nov-22")
RE_BULAN_4DIGIT = re.compile(
    rf"\b{BULAN_PATTERN}[\s:./-]+((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
RE_BULAN_2DIGIT = re.compile(
    rf"\b{BULAN_PATTERN}[\s:./-]+(\d{{2}})\b(?![./-]\d|[A-Za-z])",
    re.IGNORECASE,
)

# 4. Label Produksi + bulan (01-12) + tahun 2 digit (contoh: "Produksi: 08-25", "Prodi08-25")
#    Negative lookahead mencegah pemotongan tanggal penuh "01-12-2025" menjadi "12"
RE_PROD_2DIGIT = re.compile(
    rf"\b{KATA_PROD_PATTERN}[\s:./-]*(?:0?[1-9]|1[0-2])[\s./-]+(\d{{2}})\b(?![./-]\d)",
    re.IGNORECASE,
)

# 5. Kode standar / sertifikasi yang mengandung tahun (termasuk typo OCR umum seperti 5PLN, 1EC)
RE_KODE_STANDAR = re.compile(
    r"(?:[S5]PLN|PKTN|KTN|PB\s*[-.]?\s*UMKU|\b(?:SLN|ITP|[S5]NI|[I1]EC|JEC|LMK|TP))"
    r"(?:\s+[I1]EC\b)?"
    r"(?:\s*[:./-]?\s*[\w.-]+(?:\s*[:./-]\s*[\w.-]+)*)?",
    re.IGNORECASE,
)

# Potongan nomor SPLN D3.005 / D3.006 jika kata "SPLN" gagal terbaca OCR (termasuk typo 0/O)
RE_SPLN_FRAGMEN = re.compile(
    r"(?:\b[DO0]?\d+\s*[./-]?\s*)?[0O][0O][56](?:-\d+)?[\s.,:/-]*(?:19|20)\d{2}\w*",
    re.IGNORECASE,
)

# Tanggal lengkap non-produksi (DD/MM/YYYY) di fallback agar tidak rancu dengan tanggal inspeksi/tera
RE_TANGGAL_LENGKAP = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}\b")

# Konstanta meteran (mis. "2000 imp/kWh", "2000 rev/kWh", "2000 r/kWh") & label tera/kalibrasi
RE_KONSTANTA_METER = re.compile(
    r"\b(?:19|20)\d{2}\s*(?:(?:imp|rev|put|puls(?:e|es)?)(?:\s*/\s*kwh)?|r\s*/\s*kwh)\b",
    re.IGNORECASE,
)
RE_TERA_KALIBRASI = re.compile(
    r"\b(?:tera(?:\s+ulang)?|kalibrasi)\b[\s:./-]*(?:\d{1,2}[\s:./-]+){0,2}(?:(?:19|20)\d{2}|\d{2})\b",
    re.IGNORECASE,
)

# Kandidat tahun 4 digit berdiri sendiri
RE_TAHUN_4DIGIT = re.compile(r"(?<![:/])\b((?:19|20)\d{2})\b")

# Format MM-YY berdiri sendiri (bulan wajib 2 digit 01-12) untuk fallback full-frame & VLM
RE_STANDALONE_MM_YY = re.compile(r"(?<![\d./-])\b(?:0[1-9]|1[0-2])[-./](\d{2})\b(?![./-]\d|[A-Za-z])")


@dataclass(frozen=True)
class HasilDeteksi:
    tahun: str
    confidence_level: str  # HIGH | MEDIUM | LOW | NONE
    ocr_score: float
    metode: str
    kandidat_lain: str = ""
    teks_ringkas: str = ""


def tahun_valid(tahun_str: str, tahun_sekarang: int | None = None) -> bool:
    if not tahun_str or not tahun_str.isdigit():
        return False
    batas_atas = tahun_sekarang if tahun_sekarang is not None else datetime.now().year
    tahun = int(tahun_str)
    return 1980 <= tahun <= batas_atas


def normalisasi_tahun_2digit(dua_digit: str, tahun_sekarang: int | None = None) -> str | None:
    if not dua_digit or not dua_digit.isdigit():
        return None
    yy = int(dua_digit)
    batas_atas = tahun_sekarang if tahun_sekarang is not None else datetime.now().year
    abad_ini = 2000 + yy
    if abad_ini <= batas_atas:
        return str(abad_ini)
    tahun_lalu = 1900 + yy
    if 1980 <= tahun_lalu <= batas_atas:
        return str(tahun_lalu)
    return None


def _skor_rata_rata_untuk_span(
    span_start: int,
    span_end: int,
    segmen_posisi: list[tuple[int, int, float]],
) -> float:
    skor_cocok = [
        skor
        for mulai, selesai, skor in segmen_posisi
        if selesai > span_start and mulai < span_end
    ]
    if not skor_cocok:
        return 0.0
    return round(sum(skor_cocok) / len(skor_cocok), 4)


def saring_teks_overlay(
    hasil_ocr: Iterable[OcrItem],
    tinggi_gambar: int,
) -> tuple[str, list[tuple[int, int, float]]]:
    """Buang kotak teks overlay kamera di bagian bawah foto dan catat posisi+skor tiap kotak."""
    items = list(hasil_ocr)
    batas_y_overlay: float | None = None

    for bbox, teks, _ in items:
        if bbox is None or len(bbox) == 0:
            continue
        ys = [p[1] for p in bbox]
        y_atas = min(ys)
        y_tengah = sum(ys) / len(ys)
        if y_tengah >= tinggi_gambar * 0.6 and (
            RE_LABEL_OVERLAY.search(teks) or RE_TIMESTAMP_OVERLAY.search(teks)
        ):
            if batas_y_overlay is None or y_atas < batas_y_overlay:
                batas_y_overlay = y_atas

    bagian_teks: list[str] = []
    segmen_posisi: list[tuple[int, int, float]] = []
    cursor = 0

    for bbox, teks, skor in items:
        teks_strip = teks.strip()
        if not teks_strip:
            continue

        if bbox is not None and len(bbox) > 0:
            ys = [p[1] for p in bbox]
            y_tengah = sum(ys) / len(ys)
            if batas_y_overlay is not None and y_tengah >= batas_y_overlay - 5:
                continue
            # Hanya buang timestamp YYYY-MM-DD jika berada di area bawah atau punya jam HH:MM
            if y_tengah >= tinggi_gambar * 0.6 and RE_TIMESTAMP_OVERLAY.search(teks_strip):
                continue

        if RE_LABEL_OVERLAY.search(teks_strip):
            continue
        if re.search(r"(?:19|20)\d{2}[-.,/]\d{1,2}[-.,/]\d{1,2}\s+\d{1,2}:\d{2}", teks_strip):
            continue

        mulai = cursor
        selesai = cursor + len(teks_strip)
        bagian_teks.append(teks_strip)
        segmen_posisi.append((mulai, selesai, float(skor)))
        cursor = selesai + 1  # +1 untuk spasi pemisah

    return " ".join(bagian_teks), segmen_posisi


def ekstrak_tahun_dari_ocr(
    hasil_ocr: Iterable[OcrItem],
    tinggi_gambar: int,
    tahun_sekarang: int | None = None,
) -> HasilDeteksi:
    """Ekstrak tahun produksi beserta tingkat kepercayaan gabungan (OCR + aturan)."""
    teks_full, segmen_posisi = saring_teks_overlay(hasil_ocr, tinggi_gambar)
    teks_ringkas = teks_full[:250]

    if not teks_full:
        return HasilDeteksi(
            tahun="-",
            confidence_level="NONE",
            ocr_score=0.0,
            metode="tidak_ditemukan",
            teks_ringkas="",
        )

    # Kumpulkan semua kandidat dari teks bersih (tanpa standar, imp/kWh, tanggal lengkap, tera/kalibrasi)
    teks_tanpa_standar = RE_KODE_STANDAR.sub(" ", teks_full)
    teks_tanpa_standar = RE_SPLN_FRAGMEN.sub(" ", teks_tanpa_standar)
    teks_tanpa_standar = RE_KONSTANTA_METER.sub(" ", teks_tanpa_standar)
    teks_tanpa_standar = RE_TANGGAL_LENGKAP.sub(" ", teks_tanpa_standar)
    teks_tanpa_standar = RE_TERA_KALIBRASI.sub(" ", teks_tanpa_standar)
    semua_kandidat_bersih = sorted(
        {
            t
            for t in RE_TAHUN_4DIGIT.findall(teks_tanpa_standar)
            if tahun_valid(t, tahun_sekarang)
        }
    )

    def _kandidat_lain_str(terpilih: str) -> str:
        lain = [t for t in semua_kandidat_bersih if t != terpilih]
        return "|".join(lain)

    # Prioritas 1: Label Produksi + tahun 4 digit
    cocok_prod = [
        (m.group(1), _skor_rata_rata_untuk_span(m.start(), m.end(), segmen_posisi))
        for m in RE_PROD_4DIGIT.finditer(teks_full)
        if tahun_valid(m.group(1), tahun_sekarang)
    ]
    if cocok_prod:
        tahun, skor = max(cocok_prod, key=lambda x: x[1])
        tahun_unik_prod = {t for t, _ in cocok_prod}
        if len(tahun_unik_prod) == 1 and skor >= 0.85:
            level = "HIGH"
        elif skor >= 0.65:
            level = "MEDIUM"
        else:
            level = "LOW"
        return HasilDeteksi(
            tahun=tahun,
            confidence_level=level,
            ocr_score=skor,
            metode="label_produksi",
            kandidat_lain=_kandidat_lain_str(tahun),
            teks_ringkas=teks_ringkas,
        )

    # Prioritas 2: Made in Indonesia / Buatan Indonesia + tahun 4 digit
    cocok_made = [
        (m.group(1), _skor_rata_rata_untuk_span(m.start(), m.end(), segmen_posisi))
        for m in RE_MADE_IN_4DIGIT.finditer(teks_full)
        if tahun_valid(m.group(1), tahun_sekarang)
    ]
    if cocok_made:
        tahun, skor = max(cocok_made, key=lambda x: x[1])
        level = "HIGH" if skor >= 0.85 else ("MEDIUM" if skor >= 0.65 else "LOW")
        return HasilDeteksi(
            tahun=tahun,
            confidence_level=level,
            ocr_score=skor,
            metode="made_in",
            kandidat_lain=_kandidat_lain_str(tahun),
            teks_ringkas=teks_ringkas,
        )

    # Prioritas 3: Nama bulan + tahun 4 digit
    cocok_bulan = [
        (m.group(1), _skor_rata_rata_untuk_span(m.start(), m.end(), segmen_posisi))
        for m in RE_BULAN_4DIGIT.finditer(teks_full)
        if tahun_valid(m.group(1), tahun_sekarang)
    ]
    if cocok_bulan:
        tahun, skor = max(cocok_bulan, key=lambda x: x[1])
        level = "MEDIUM" if skor >= 0.75 else "LOW"
        return HasilDeteksi(
            tahun=tahun,
            confidence_level=level,
            ocr_score=skor,
            metode="bulan_tahun",
            kandidat_lain=_kandidat_lain_str(tahun),
            teks_ringkas=teks_ringkas,
        )

    # Prioritas 4: Label Produksi + MM-YY (2 digit)
    cocok_prod2 = []
    for m in RE_PROD_2DIGIT.finditer(teks_full):
        t_norm = normalisasi_tahun_2digit(m.group(1), tahun_sekarang)
        if t_norm:
            skor = _skor_rata_rata_untuk_span(m.start(), m.end(), segmen_posisi)
            cocok_prod2.append((t_norm, skor))
    if cocok_prod2:
        tahun, skor = max(cocok_prod2, key=lambda x: x[1])
        level = "MEDIUM" if skor >= 0.75 else "LOW"
        return HasilDeteksi(
            tahun=tahun,
            confidence_level=level,
            ocr_score=skor,
            metode="label_produksi_2digit",
            kandidat_lain=_kandidat_lain_str(tahun),
            teks_ringkas=teks_ringkas,
        )

    # Prioritas 5: Fallback dari teks bersih (kode standar & tanggal lengkap sudah dibuang)
    if semua_kandidat_bersih:
        # Hitung skor OCR tiap kandidat dari teks_full (cari kemunculan literal tahun)
        skor_per_tahun: dict[str, float] = {}
        for t in semua_kandidat_bersih:
            matches = list(re.finditer(rf"\b{re.escape(t)}\b", teks_full))
            if matches:
                skor_per_tahun[t] = max(
                    _skor_rata_rata_untuk_span(m.start(), m.end(), segmen_posisi)
                    for m in matches
                )
            else:
                skor_per_tahun[t] = 0.0

        if len(semua_kandidat_bersih) == 1:
            tahun = semua_kandidat_bersih[0]
            skor = skor_per_tahun[tahun]
            level = "MEDIUM" if skor >= 0.80 else "LOW"
            return HasilDeteksi(
                tahun=tahun,
                confidence_level=level,
                ocr_score=skor,
                metode="fallback_tunggal",
                kandidat_lain="",
                teks_ringkas=teks_ringkas,
            )

        # Lebih dari 1 kandidat berbeda -> tandai LOW agar dicek ulang di Tahap 2 (VLM) / QC
        tahun = max(semua_kandidat_bersih)
        skor = skor_per_tahun[tahun]
        return HasilDeteksi(
            tahun=tahun,
            confidence_level="LOW",
            ocr_score=skor,
            metode="fallback_ambigu",
            kandidat_lain=_kandidat_lain_str(tahun),
            teks_ringkas=teks_ringkas,
        )

    # Prioritas 6: Nama bulan + 2 digit (mis. "Agu 23", "Nov-22") lalu fallback MM-YY ("06-23")
    cocok_bln2: list[tuple[str, float]] = []
    for m in RE_BULAN_2DIGIT.finditer(teks_tanpa_standar):
        t_norm = normalisasi_tahun_2digit(m.group(1), tahun_sekarang)
        if not t_norm:
            continue
        literal_matches = list(re.finditer(re.escape(m.group(0)), teks_full))
        skor = (
            max(_skor_rata_rata_untuk_span(lm.start(), lm.end(), segmen_posisi) for lm in literal_matches)
            if literal_matches
            else 0.0
        )
        cocok_bln2.append((t_norm, skor))
    if cocok_bln2:
        tahun, skor = max(cocok_bln2, key=lambda x: (x[1], x[0]))
        unik_bln2 = sorted({t for t, _ in cocok_bln2})
        level = "MEDIUM" if len(unik_bln2) == 1 and skor >= 0.75 else "LOW"
        return HasilDeteksi(
            tahun=tahun,
            confidence_level=level,
            ocr_score=skor,
            metode="bulan_tahun_2digit",
            kandidat_lain="|".join(t for t in unik_bln2 if t != tahun),
            teks_ringkas=teks_ringkas,
        )

    # Prioritas 7: Fallback MM-YY berdiri sendiri (mis. "06-23", "11/22") -> selalu LOW agar diverifikasi VLM
    cocok_mmyy: list[tuple[str, float]] = []
    for m in RE_STANDALONE_MM_YY.finditer(teks_tanpa_standar):
        t_norm = normalisasi_tahun_2digit(m.group(1), tahun_sekarang)
        if not t_norm:
            continue
        literal_matches = list(re.finditer(re.escape(m.group(0)), teks_full))
        skor = (
            max(_skor_rata_rata_untuk_span(lm.start(), lm.end(), segmen_posisi) for lm in literal_matches)
            if literal_matches
            else 0.0
        )
        cocok_mmyy.append((t_norm, skor))
    if cocok_mmyy:
        tahun, skor = max(cocok_mmyy, key=lambda x: (x[1], x[0]))
        unik_mmyy = sorted({t for t, _ in cocok_mmyy})
        lain = "|".join(t for t in unik_mmyy if t != tahun)
        return HasilDeteksi(
            tahun=tahun,
            confidence_level="LOW",
            ocr_score=skor,
            metode="fallback_mm_yy",
            kandidat_lain=lain,
            teks_ringkas=teks_ringkas,
        )

    return HasilDeteksi(
        tahun="-",
        confidence_level="NONE",
        ocr_score=0.0,
        metode="tidak_ditemukan",
        teks_ringkas=teks_ringkas,
    )


def ekstrak_tahun_dari_teks(
    teks: str,
    skor_default: float = 0.90,
    tahun_sekarang: int | None = None,
) -> HasilDeteksi:
    """Helper ringkas untuk pengujian / input teks datar tanpa bounding box."""
    fake_bbox = ((0.0, 0.0), (100.0, 0.0), (100.0, 20.0), (0.0, 20.0))
    return ekstrak_tahun_dari_ocr(
        [(fake_bbox, teks, skor_default)],
        tinggi_gambar=1000,
        tahun_sekarang=tahun_sekarang,
    )


def sanitasi_sel_excel(nilai: object) -> str:
    """Cegah Excel Formula Injection saat menulis nilai teks eksternal ke .xlsx."""
    teks = "" if nilai is None else str(nilai)
    if not teks or teks == "-":
        return teks
    if teks[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + teks
    return teks
