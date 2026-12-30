"""Unit tests untuk parser_tahun, stage1_ocr (ZIP, sharding & checkpoint), dan stage2_vlm (parser & merge)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parser_tahun import (
    ekstrak_tahun_dari_ocr,
    ekstrak_tahun_dari_teks,
    normalisasi_tahun_2digit,
    sanitasi_sel_excel,
    tahun_valid,
)
from stage2_vlm import (
    MAX_IMAGE_BYTES,
    _baca_bytes_dari_sumber,
    _baca_target_stage2,
    _muat_gambar_pil,
    _resolve_vllm_dtype,
    gabungkan_hasil,
    parse_respons_vlm,
)


def _bbox(y1: float, y2: float) -> tuple[tuple[float, float], ...]:
    return ((10.0, y1), (200.0, y1), (200.0, y2), (10.0, y2))


class TestParserTahun(unittest.TestCase):
    def test_validasi_dan_normalisasi_tahun(self) -> None:
        self.assertTrue(tahun_valid("1980", tahun_sekarang=2026))
        self.assertTrue(tahun_valid("2026", tahun_sekarang=2026))
        self.assertFalse(tahun_valid("1979", tahun_sekarang=2026))
        self.assertFalse(tahun_valid("2027", tahun_sekarang=2026))

        self.assertEqual(normalisasi_tahun_2digit("25", tahun_sekarang=2026), "2025")
        self.assertEqual(normalisasi_tahun_2digit("99", tahun_sekarang=2026), "1999")
        self.assertIsNone(normalisasi_tahun_2digit("75", tahun_sekarang=2026))

    def test_regresi_tanggal_lengkap_tidak_terpotong_jadi_2digit(self) -> None:
        res1 = ekstrak_tahun_dari_teks("Produksi: 01-12-2025", skor_default=0.95, tahun_sekarang=2026)
        self.assertEqual(res1.tahun, "2025")
        self.assertEqual(res1.confidence_level, "HIGH")
        self.assertEqual(res1.metode, "label_produksi")

        res2 = ekstrak_tahun_dari_teks("Produksi 15/08/2023", skor_default=0.92, tahun_sekarang=2026)
        self.assertEqual(res2.tahun, "2023")
        self.assertEqual(res2.confidence_level, "HIGH")

    def test_format_meteran_nyata(self) -> None:
        res_csi = ekstrak_tahun_dari_teks(
            "SPLN D3.005: 2022 PB-UMKU: 812010286287400150002 Prod : 08-2025 Garansi 5 tahun",
            skor_default=0.96,
            tahun_sekarang=2026,
        )
        self.assertEqual(res_csi.tahun, "2025")
        self.assertEqual(res_csi.confidence_level, "HIGH")
        self.assertEqual(res_csi.metode, "label_produksi")

        res_wasion = ekstrak_tahun_dari_teks(
            "IEC 62053-21: 2003 IEC 62053-23: 2003 SPLN D3.006-1:2010 Made In Indonesia 2019",
            skor_default=0.91,
            tahun_sekarang=2026,
        )
        self.assertEqual(res_wasion.tahun, "2019")
        self.assertEqual(res_wasion.confidence_level, "HIGH")
        self.assertEqual(res_wasion.metode, "made_in")

        res_2d = ekstrak_tahun_dari_teks("Prodi08-25", skor_default=0.88, tahun_sekarang=2026)
        self.assertEqual(res_2d.tahun, "2025")
        self.assertEqual(res_2d.confidence_level, "MEDIUM")
        self.assertEqual(res_2d.metode, "label_produksi_2digit")

    def test_mm_yy_berdiri_sendiri_di_ocr_dan_anti_false_positive(self) -> None:
        res1 = ekstrak_tahun_dari_teks(
            "SPLN D3.005-1: 2008 06-23",
            skor_default=0.92,
            tahun_sekarang=2026,
        )
        self.assertEqual(res1.tahun, "2023")
        self.assertEqual(res1.confidence_level, "LOW")
        self.assertEqual(res1.metode, "fallback_mm_yy")

        res2 = ekstrak_tahun_dari_teks(
            "IEC 62053-21: 2003 11/22",
            skor_default=0.90,
            tahun_sekarang=2026,
        )
        self.assertEqual(res2.tahun, "2022")
        self.assertEqual(res2.confidence_level, "LOW")
        self.assertEqual(res2.metode, "fallback_mm_yy")

        res_amp = ekstrak_tahun_dari_teks("5-20A 05-20A 230V 50Hz", skor_default=0.95, tahun_sekarang=2026)
        self.assertEqual(res_amp.tahun, "-")
        self.assertEqual(res_amp.confidence_level, "NONE")

        res_tgl = ekstrak_tahun_dari_teks("Tera 01-06-2023", skor_default=0.95, tahun_sekarang=2026)
        self.assertEqual(res_tgl.tahun, "-")
        self.assertEqual(res_tgl.confidence_level, "NONE")

    def test_filter_standar_termasuk_typo_ocr(self) -> None:
        res = ekstrak_tahun_dari_teks(
            "5PLN D3.005-1: 2008 1EC 62053-21: 2003 No. 50905936935 11 2022",
            skor_default=0.88,
            tahun_sekarang=2026,
        )
        self.assertEqual(res.tahun, "2022")
        self.assertEqual(res.confidence_level, "MEDIUM")
        self.assertEqual(res.metode, "fallback_tunggal")

    def test_fallback_ambigu_menghasilkan_low(self) -> None:
        res = ekstrak_tahun_dari_teks(
            "METER LISTRIK 2018 KWH 2024",
            skor_default=0.95,
            tahun_sekarang=2026,
        )
        self.assertEqual(res.tahun, "2024")
        self.assertEqual(res.confidence_level, "LOW")
        self.assertEqual(res.metode, "fallback_ambigu")
        self.assertEqual(res.kandidat_lain, "2018")

    def test_filter_imp_kwh_tera_serta_bulan_2digit_dan_made_in(self) -> None:
        res_imp = ekstrak_tahun_dari_teks(
            "230V 50Hz 2000 imp/kWh 5(60)A",
            skor_default=0.95,
            tahun_sekarang=2026,
        )
        self.assertEqual(res_imp.tahun, "-")
        self.assertEqual(res_imp.confidence_level, "NONE")

        res_tera = ekstrak_tahun_dari_teks(
            "METER LISTRIK 2018 TERA 2024 KALIBRASI 2025",
            skor_default=0.94,
            tahun_sekarang=2026,
        )
        self.assertEqual(res_tera.tahun, "2018")
        self.assertEqual(res_tera.confidence_level, "MEDIUM")

        res_bln2 = ekstrak_tahun_dari_teks("SPLN D3.005: 2008 Agu 23", skor_default=0.91, tahun_sekarang=2026)
        self.assertEqual(res_bln2.tahun, "2023")
        self.assertEqual(res_bln2.metode, "bulan_tahun_2digit")

        res_cn = ekstrak_tahun_dari_teks(
            "IEC 62053-21: 2003 Made in China 2018",
            skor_default=0.92,
            tahun_sekarang=2026,
        )
        self.assertEqual(res_cn.tahun, "2018")
        self.assertEqual(res_cn.confidence_level, "HIGH")
        self.assertEqual(res_cn.metode, "made_in")

    def test_saring_overlay_bawah_tanpa_menghapus_label_atas(self) -> None:
        items = [
            (_bbox(120, 150), "SPLN D3.005-1: 2008", 0.98),
            (_bbox(300, 330), "Prod : 2021-05-14", 0.94),
            (_bbox(720, 750), 'Nama : "TAUFIQ"', 0.99),
            (_bbox(760, 790), 'Tanggal: "2026-11-24 14:50:00"', 0.99),
        ]
        res = ekstrak_tahun_dari_ocr(items, tinggi_gambar=900, tahun_sekarang=2026)
        self.assertEqual(res.tahun, "2021")
        self.assertEqual(res.confidence_level, "HIGH")
        self.assertAlmostEqual(res.ocr_score, 0.94, places=2)

    def test_sanitasi_excel_formula_injection(self) -> None:
        self.assertEqual(sanitasi_sel_excel("141000000003"), "141000000003")
        self.assertEqual(sanitasi_sel_excel("-"), "-")
        self.assertEqual(sanitasi_sel_excel("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0")
        self.assertEqual(sanitasi_sel_excel("+1+1"), "'+1+1")
        self.assertEqual(sanitasi_sel_excel("-1+1"), "'-1+1")
        self.assertEqual(sanitasi_sel_excel("@SUM(A1)"), "'@SUM(A1)")


class TestStage2VlmDanMerge(unittest.TestCase):
    def test_parse_respons_vlm(self) -> None:
        t1, c1, a1 = parse_respons_vlm(
            '```json\n{"tahun": "2022", "confidence": "HIGH", "alasan": "stiker 11 2022"}\n```',
            tahun_sekarang=2026,
        )
        self.assertEqual((t1, c1), ("2022", "HIGH"))
        self.assertIn("2022", a1)

        t2, c2, _ = parse_respons_vlm(
            '{"tahun": null, "confidence": "NONE", "alasan": "terlalu buram"}',
            tahun_sekarang=2026,
        )
        self.assertEqual((t2, c2), ("-", "NONE"))

        t3, c3, _ = parse_respons_vlm(
            '{"tahun": "2099", "confidence": "HIGH", "alasan": "halusinasi"}',
            tahun_sekarang=2026,
        )
        self.assertEqual((t3, c3), ("-", "NONE"))

    def test_parse_respons_vlm_format_mm_yy(self) -> None:
        t1, c1, _ = parse_respons_vlm(
            '{"tahun": "06-23", "confidence": "HIGH", "alasan": "stiker 06-23"}',
            tahun_sekarang=2026,
        )
        self.assertEqual((t1, c1), ("2023", "HIGH"))

        t2, c2, _ = parse_respons_vlm(
            '{"tahun": "08/25", "confidence": "MEDIUM", "alasan": "08/25"}',
            tahun_sekarang=2026,
        )
        self.assertEqual((t2, c2), ("2025", "MEDIUM"))

        t3, c3, _ = parse_respons_vlm(
            '{"tahun": "13-23", "confidence": "HIGH", "alasan": "bulan invalid"}',
            tahun_sekarang=2026,
        )
        self.assertEqual((t3, c3), ("-", "NONE"))

    def test_parse_respons_vlm_tolak_halusinasi_spln_pktn_kwh_dan_generik(self) -> None:
        # Kasus gagal nyata dari uji 50 foto Colab -> wajib ditolak (NONE)
        kasus_tolak = [
            '{"tahun": "2008", "confidence": "HIGH", "alasan": "SPLN D3.005-1: 2008"}',
            '{"tahun": "2008", "confidence": "HIGH", "alasan": "SPLN D3.005-1: 2008 / 2022"}',
            '{"tahun": "2019", "confidence": "HIGH", "alasan": "PKTN 7.23/PKCN 4.3.1/TP/05/2019"}',
            '{"tahun": "2022", "confidence": "HIGH", "alasan": "SPLN D3.005-2022"}',
            '{"tahun": "2013", "confidence": "HIGH", "alasan": "01713"}',
            '{"tahun": "2023", "confidence": "HIGH", "alasan": "Tahun produksi 2023 terlihat jelas di meteran"}',
            '{"tahun": "2008", "confidence": "HIGH", "alasan": "Produksi 2008 terlihat jelas di bodi meteran"}',
        ]
        for raw in kasus_tolak:
            t, c, _ = parse_respons_vlm(raw, tahun_sekarang=2026)
            self.assertEqual((t, c), ("-", "NONE"), f"Seharusnya ditolak: {raw}")

        # Kasus valid nyata dari uji 50 foto Colab -> wajib tetap diterima
        kasus_terima = [
            ('{"tahun": "2025", "confidence": "HIGH", "alasan": "08/25"}', ("2025", "HIGH")),
            ('{"tahun": "2025", "confidence": "HIGH", "alasan": "Prod 08-25"}', ("2025", "HIGH")),
            ('{"tahun": "2005", "confidence": "HIGH", "alasan": "Prod 2005"}', ("2005", "HIGH")),
            ('{"tahun": "2021", "confidence": "HIGH", "alasan": "Produksi: Oktober 2021"}', ("2021", "HIGH")),
            ('{"tahun": "2016", "confidence": "HIGH", "alasan": "Prod 2016"}', ("2016", "HIGH")),
            ('{"tahun": "2025", "confidence": "HIGH", "alasan": "Prod 8-25"}', ("2025", "HIGH")),
        ]
        for raw, expected in kasus_terima:
            t, c, _ = parse_respons_vlm(raw, tahun_sekarang=2026)
            self.assertEqual((t, c), expected, f"Seharusnya diterima: {raw}")

    def test_gabungkan_hasil_stage1_dan_stage2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            s1 = p / "s1.csv"
            s2 = p / "s2.csv"
            out = p / "final.csv"

            with s1.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "file_key",
                        "id_pelanggan",
                        "tahun_produksi",
                        "confidence_level",
                        "ocr_score",
                        "metode",
                        "kandidat_lain",
                        "pass_used",
                        "teks_ringkas",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "file_key": "a.jpg",
                        "id_pelanggan": "a",
                        "tahun_produksi": "2025",
                        "confidence_level": "HIGH",
                        "ocr_score": "0.97",
                        "metode": "label_produksi",
                        "kandidat_lain": "",
                        "pass_used": "1",
                        "teks_ringkas": "Prod 08-2025",
                    }
                )
                w.writerow(
                    {
                        "file_key": "b.jpg",
                        "id_pelanggan": "b",
                        "tahun_produksi": "-",
                        "confidence_level": "NONE",
                        "ocr_score": "0.0",
                        "metode": "tidak_ditemukan",
                        "kandidat_lain": "",
                        "pass_used": "2",
                        "teks_ringkas": "",
                    }
                )

            with s2.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "file_key",
                        "id_pelanggan",
                        "tahun_vlm",
                        "confidence_vlm",
                        "alasan_vlm",
                        "raw_output",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "file_key": "b.jpg",
                        "id_pelanggan": "b",
                        "tahun_vlm": "2019",
                        "confidence_vlm": "MEDIUM",
                        "alasan_vlm": "terbaca samar 2019",
                        "raw_output": "{}",
                    }
                )

            gabungkan_hasil(s1, s2, out)
            with out.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["tahun_produksi"], "2025")
            self.assertEqual(rows[0]["sumber_final"], "stage1_ocr")
            self.assertEqual(rows[1]["tahun_produksi"], "2019")
            self.assertEqual(rows[1]["confidence_level"], "MEDIUM")
            self.assertEqual(rows[1]["sumber_final"], "stage2_vlm")

    def test_stage2_keamanan_path_traversal_dan_batas_ukuran(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "foto"
            data_dir.mkdir()
            (root / "rahasia.txt").write_bytes(b"secret")
            (data_dir / "ok.jpg").write_bytes(b"valid_bytes")

            self.assertEqual(_baca_bytes_dari_sumber(data_dir, None, "ok.jpg"), b"valid_bytes")

            with self.assertRaises(ValueError):
                _baca_bytes_dari_sumber(data_dir, None, "../rahasia.txt")
            with self.assertRaises(ValueError):
                _baca_bytes_dari_sumber(data_dir, None, str((root / "rahasia.txt").resolve()))

        # Ukuran di atas MAX_IMAGE_BYTES harus ditolak tanpa decode
        oversized = b"\x00" * (MAX_IMAGE_BYTES + 1)
        self.assertIsNone(_muat_gambar_pil(oversized, crop_bottom=0.18))

    def test_stage2_auto_dtype_t4_dan_sharding_resume(self) -> None:
        # T4 (sm_75, major < 8) wajib auto -> "half"; L4/A100 (major >= 8) tetap "auto"
        self.assertEqual(_resolve_vllm_dtype("auto", compute_cap=(7, 5)), "half")
        self.assertEqual(_resolve_vllm_dtype("auto", compute_cap=(8, 9)), "auto")
        self.assertEqual(_resolve_vllm_dtype("bfloat16", compute_cap=(7, 5)), "bfloat16")

        with tempfile.TemporaryDirectory() as tmp:
            s1 = Path(tmp) / "s1.csv"
            with s1.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["file_key", "id_pelanggan", "confidence_level"])
                w.writeheader()
                # Sengaja tulis urutan terbalik untuk menguji determinisme sort sebelum sharding
                for i in reversed(range(11)):
                    lvl = "HIGH" if i % 4 == 0 else "NONE"
                    w.writerow({"file_key": f"img_{i:02d}.jpg", "id_pelanggan": f"id{i}", "confidence_level": lvl})

            # Ada 8 item NONE (i=1,2,3,5,6,7,9,10) -> terurut & bagi 4 shard tanpa overlap
            all_shards = []
            for idx in range(1, 5):
                t = _baca_target_stage2(s1, {"LOW", "NONE"}, sudah_stage2=set(), shard_index=idx, num_shards=4)
                all_shards.append([k for k, _ in t])

            flat = [k for s in all_shards for k in s]
            self.assertEqual(flat, sorted(flat))
            self.assertEqual(len(flat), 8)
            self.assertEqual(len(set(flat)), 8)

            # Resume pada shard 2 tidak menggeser batas ke shard 3
            s2_awal = all_shards[1]
            s2_resume = [
                k
                for k, _ in _baca_target_stage2(
                    s1, {"LOW", "NONE"}, sudah_stage2={s2_awal[0]}, shard_index=2, num_shards=4
                )
            ]
            self.assertEqual(s2_resume, s2_awal[1:])

            with self.assertRaises(ValueError):
                _baca_target_stage2(s1, {"NONE"}, sudah_stage2=set(), shard_index=0, num_shards=4)


class TestZipStreamingDanSharding(unittest.TestCase):
    def test_zip_streaming_dan_skip_checkpoint(self) -> None:
        try:
            import stage1_ocr
        except ImportError:
            self.skipTest("Dependensi cv2/PIL belum terpasang di environment lokal.")

        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "sample.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("sub/141000000001.jpg", b"dummy1")
                zf.writestr("sub/141000000002.jpg", b"dummy2")
                zf.writestr("__MACOSX/sub/._141000000001.jpg", b"junk")
                zf.writestr("sub/readme.txt", b"ignore")

            total, gen = stage1_ocr._iter_sumber_gambar(
                zpath,
                sudah_diproses={"sub/141000000001.jpg"},
            )
            hasil = list(gen)
            self.assertEqual(total, 1)
            self.assertEqual(len(hasil), 1)
            self.assertEqual(hasil[0][0], "sub/141000000002.jpg")
            self.assertEqual(hasil[0][1], "141000000002")
            self.assertEqual(hasil[0][2], b"dummy2")

    def test_sharding_5_akun_tanpa_overlap_dan_stabil_saat_resume(self) -> None:
        try:
            import stage1_ocr
        except ImportError:
            self.skipTest("Dependensi cv2/PIL belum terpasang di environment lokal.")

        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "batch.zip"
            expected_keys = [f"202612/id_{i:02d}.jpg" for i in range(13)]
            with zipfile.ZipFile(zpath, "w") as zf:
                for k in expected_keys:
                    zf.writestr(k, b"img")

            semua_shard: list[list[str]] = []
            for idx in range(1, 6):
                items = stage1_ocr._daftar_target_gambar(
                    zpath,
                    sudah_diproses=set(),
                    shard_index=idx,
                    num_shards=5,
                )
                semua_shard.append([k for k, _ in items])

            flat = [k for s in semua_shard for k in s]
            self.assertEqual(len(flat), len(set(flat)))
            self.assertEqual(sorted(flat), expected_keys)

            shard2_awal = semua_shard[1]
            shard2_resume = [
                k
                for k, _ in stage1_ocr._daftar_target_gambar(
                    zpath,
                    sudah_diproses={shard2_awal[0]},
                    shard_index=2,
                    num_shards=5,
                )
            ]
            self.assertEqual(shard2_resume, shard2_awal[1:])

            with self.assertRaises(ValueError):
                stage1_ocr._daftar_target_gambar(zpath, sudah_diproses=set(), shard_index=0, num_shards=5)
            with self.assertRaises(ValueError):
                stage1_ocr._daftar_target_gambar(zpath, sudah_diproses=set(), shard_index=6, num_shards=5)


if __name__ == "__main__":
    unittest.main()
