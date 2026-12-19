import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from colab_backend import fusion_pipeline as fp  # noqa: E402
    HAS_FP = True
except ImportError:
    fp = None  # type: ignore
    HAS_FP = False

from colab_backend import storage_db  # noqa: E402


class TestColabFusionAndStorage(unittest.TestCase):
    @unittest.skipUnless(HAS_FP, "Requires Colab OpenCV/NumPy packages")
    def test_parse_drone_srt_and_rf_csv(self):
        assert fp is not None
        srt = """1
00:00:00,000 --> 00:00:02,000
2026-12-14 09:41:12
[focal_len : 24.0] [latitude: -6.158380] [longitude: 106.905390] [rel_alt: 50.0 abs_alt: 56.0] [gb_yaw: 180.0 gb_pitch: -12.0]
"""
        pts = fp.parse_drone_srt(srt)
        self.assertEqual(len(pts), 1)
        self.assertAlmostEqual(pts[0]["lat"], -6.15838, places=5)
        self.assertAlmostEqual(pts[0]["lon"], 106.90539, places=5)
        self.assertAlmostEqual(pts[0]["gimbalYawDeg"], 180.0, places=1)
        self.assertAlmostEqual(pts[0]["focalLenMm"], 24.0, places=1)

        csv_text = (
            "scan_time,lat,lon,altitude,mcc,mnc,operator_name,rat,band,arfcn,pci,rsrp,sinr\n"
            "2026-12-14T09:41:12Z,-6.15838,106.90539,56.0,510,10,Telkomsel,5G NR,n40,465210,304,-52.1,21.5\n"
        )
        entries, warnings = fp.parse_rf_csv_or_json(csv_text, "scan.csv")
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(warnings), 0)
        self.assertEqual(entries[0]["rat"], "5G NR")
        self.assertEqual(entries[0]["pci"], 304)
        self.assertAlmostEqual(entries[0]["rsrp"], -52.1, places=1)

    @unittest.skipUnless(HAS_FP, "Requires Colab OpenCV/NumPy packages")
    def test_reconstruct_3dgs_and_binary_splat_encoding(self):
        assert fp is not None
        srt_pts = fp.parse_drone_srt(
            "1\n00:00:00,000 --> 00:00:02,000\n[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 46.0]\n"
        )
        cloud = fp.reconstruct_3dgs_splats(
            srt_points=srt_pts,
            video_frames=[],
            tower_lat=-6.15838,
            tower_lon=106.90529,
            height_meters=60.0,
            structure_type="SST 4-Leg",
            datum_m=6.0,
            source_name="unit.srt",
        )
        self.assertGreater(cloud["pointCount"], 500)
        self.assertEqual(cloud["scales"].shape, (cloud["pointCount"], 3))
        self.assertEqual(cloud["quats"].shape, (cloud["pointCount"], 4))
        self.assertEqual(cloud["opacities"].shape, (cloud["pointCount"],))

        splat_bytes = fp.encode_splat_binary(
            cloud["positions"],
            cloud["colors"],
            cloud["scales"],
            cloud.get("quats"),
            cloud.get("opacities"),
        )
        self.assertEqual(len(splat_bytes), cloud["pointCount"] * 32)
        x, y, z, sx, sy, sz, r, g, b, a, qw, qx, qy, qz = struct.unpack("<6f8B", splat_bytes[:32])
        self.assertGreater(sx, 0.0)
        self.assertGreater(sy, 0.0)
        self.assertGreater(sz, 0.0)
        self.assertGreater(a, 100)
        self.assertGreater(qw, 200)

        ply_bytes = fp.encode_ply_text(cloud["positions"], cloud["colors"]).decode("utf-8")
        self.assertIn("format ascii 1.0", ply_bytes)
        self.assertIn(f"element vertex {cloud['pointCount']}", ply_bytes)

    def test_sqlite_tower_crud_isolated(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(
            os.environ, {"DB_HOST": "", "DB_NAME": "", "DB_USER": ""}, clear=False
        ):
            orig_data = storage_db.DATA_DIR
            orig_clouds = storage_db.CLOUDS_DIR
            orig_reports = storage_db.REPORTS_DIR
            orig_db = storage_db.DB_PATH
            try:
                tmp_path = Path(tmpdir)
                storage_db.DATA_DIR = tmp_path
                storage_db.CLOUDS_DIR = tmp_path / "clouds"
                storage_db.REPORTS_DIR = tmp_path / "reports"
                storage_db.DB_PATH = tmp_path / "test_aerotower.db"

                init_info = storage_db.init_db()
                self.assertEqual(init_info["dbEngine"], "sqlite")
                storage_db.upsert_tower_record(
                    {
                        "id": "tw-py-1",
                        "code": "PY-01",
                        "name": "Isolated Python Tower",
                        "lat": -6.2,
                        "lon": 106.8,
                        "heightMeters": 55,
                        "ringCount": 14,
                        "structureType": "SST 3-Leg",
                        "assets": [{"id": "a1", "auditStatus": "Verified"}],
                    }
                )
                rows = storage_db.list_towers_with_latest_jobs()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["code"], "PY-01")
                self.assertEqual(rows[0]["rfVerifiedProgress"], 100)

                deleted = storage_db.delete_tower_record("tw-py-1")
                self.assertTrue(deleted)
                self.assertEqual(storage_db.list_towers_with_latest_jobs(), [])
            finally:
                storage_db.DATA_DIR = orig_data
                storage_db.CLOUDS_DIR = orig_clouds
                storage_db.REPORTS_DIR = orig_reports
                storage_db.DB_PATH = orig_db

    def test_postgres_config_and_placeholder_conversion(self):
        from unittest.mock import patch

        with patch.dict(
            os.environ,
            {
                "DB_HOST": "pg.example.internal",
                "DB_PORT": "5433",
                "DB_NAME": "aerotower_prod",
                "DB_USER": "aero_user",
                "DB_PASSWORD": "secret-value",
                "DB_SSL": "true",
                "DB_SCHEMA": "aerotower_v2",
            },
            clear=False,
        ):
            cfg = storage_db._get_pg_config()
            self.assertTrue(cfg["enabled"])
            self.assertEqual(cfg["host"], "pg.example.internal")
            self.assertEqual(cfg["port"], 5433)
            self.assertEqual(cfg["dbname"], "aerotower_prod")
            self.assertEqual(cfg["user"], "aero_user")
            self.assertEqual(cfg["sslmode"], "require")
            self.assertEqual(cfg["schema"], "aerotower_v2")
            identity = storage_db._db_identity()
            self.assertEqual(identity["dbEngine"], "postgresql")
            self.assertNotIn("secret-value", str(identity))

        self.assertEqual(storage_db._sanitize_pg_schema("public; DROP TABLE towers"), "public")
        self.assertEqual(storage_db._parse_pg_sslmode("false"), "disable")
        self.assertEqual(storage_db._parse_pg_sslmode("verify-full"), "verify-full")
        self.assertEqual(
            storage_db._convert_placeholders_to_pg("SELECT * FROM towers WHERE id = ? AND note = 'why?' AND code = ?"),
            "SELECT * FROM towers WHERE id = %s AND note = 'why?' AND code = %s",
        )

    def test_corrupted_json_columns_fallback_safely(self):
        import sqlite3
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(
            os.environ, {"DB_HOST": "", "DB_NAME": "", "DB_USER": ""}, clear=False
        ):
            orig_data = storage_db.DATA_DIR
            orig_clouds = storage_db.CLOUDS_DIR
            orig_reports = storage_db.REPORTS_DIR
            orig_db = storage_db.DB_PATH
            try:
                tmp_path = Path(tmpdir)
                storage_db.DATA_DIR = tmp_path
                storage_db.CLOUDS_DIR = tmp_path / "clouds"
                storage_db.REPORTS_DIR = tmp_path / "reports"
                storage_db.DB_PATH = tmp_path / "test_corrupt.db"

                storage_db.init_db()
                storage_db.upsert_tower_record(
                    {
                        "id": "tw-corrupt",
                        "code": "CRPT-01",
                        "name": "Corrupt JSON Guard Tower",
                        "lat": -6.2,
                        "lon": 106.8,
                        "heightMeters": 50,
                        "ringCount": 12,
                    }
                )
                conn = sqlite3.connect(str(storage_db.DB_PATH))
                try:
                    conn.execute(
                        "UPDATE towers SET assets_json = '{bad-json' WHERE tower_id = ?",
                        ("tw-corrupt",),
                    )
                    conn.execute(
                        """
                        INSERT INTO fusion_jobs (
                            job_id, tower_id, created_at, sam_mode, gsplat_mode,
                            splat_point_count, report_json, assets_json, flight_frames_json, previews_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "job-corrupt",
                            "tw-corrupt",
                            "2026-12-16T00:00:00Z",
                            "sam3.1",
                            "3dgs",
                            1500,
                            "{bad-report",
                            "[bad-assets",
                            "not-json",
                            "{bad-prev",
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()

                towers = storage_db.list_towers_with_latest_jobs()
                self.assertEqual(len(towers), 1)
                self.assertEqual(towers[0]["assets"], [])
                self.assertEqual(towers[0]["flightFrames"], [])
                self.assertEqual(towers[0]["previews"], {})

                job = storage_db.get_fusion_job("job-corrupt")
                self.assertIsNotNone(job)
                assert job is not None
                self.assertEqual(job["report"], {})
                self.assertEqual(job["assets"], [])
                self.assertEqual(job["flightFrames"], [])
            finally:
                storage_db.DATA_DIR = orig_data
                storage_db.CLOUDS_DIR = orig_clouds
                storage_db.REPORTS_DIR = orig_reports
                storage_db.DB_PATH = orig_db

    @unittest.skipUnless(HAS_FP, "Requires Colab OpenCV/NumPy packages")
    def test_srt_only_fusion_reports_no_rf_lock_without_fabricating_carrier(self):
        assert fp is not None
        srt_pts = fp.parse_drone_srt(
            "1\n00:00:00,000 --> 00:00:02,000\n[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 46.0]\n"
        )
        cloud = fp.reconstruct_3dgs_splats(
            srt_points=srt_pts,
            video_frames=[],
            tower_lat=-6.15838,
            tower_lon=106.90529,
            height_meters=60.0,
            structure_type="SST 4-Leg",
            datum_m=6.0,
            source_name="pose-only.srt",
        )
        result = fp.run_sam31_segmentation_and_rf_fusion(
            tower_id="tw-pose-only",
            tower_name="Pose Only Tower",
            tower_lat=-6.15838,
            tower_lon=106.90529,
            height_meters=60.0,
            ring_count=15,
            srt_points=srt_pts,
            rf_logs=[],
            video_frames=[],
            splat=cloud,
            time_drift_sec=0.0,
            datum_m=6.0,
            operators=[],
            bands=[],
        )
        self.assertEqual(result["assets"], [])
        self.assertEqual(len(result["flightFrames"]), 1)
        frame = result["flightFrames"][0]
        self.assertFalse(frame["rfMatched"])
        self.assertEqual(frame["operatorName"], "No RF Lock")
        self.assertEqual(frame["mcc"], "--")
        self.assertEqual(frame["mnc"], "--")
        self.assertEqual(frame["band"], "N/A")

    def test_colab_main_sanitize_json_replaces_non_finite_floats(self):
        import json
        import math

        try:
            from colab_backend import main as colab_main
        except ImportError:
            self.skipTest("Requires Colab FastAPI dependencies")

        payload = {"ok": 1.5, "nan": float("nan"), "nested": [float("inf"), -float("inf")]}
        cleaned = colab_main._sanitize_json(payload)
        encoded = json.dumps(cleaned, allow_nan=False)
        self.assertIn('"nan": null', encoded)
        self.assertTrue(math.isfinite(cleaned["ok"]))

    def test_colab_video_chunked_spool_and_413_cleanup(self):
        import asyncio
        import io

        try:
            from fastapi import HTTPException
            from starlette.datastructures import UploadFile
            from colab_backend import main as colab_main
        except ImportError:
            self.skipTest("Requires Colab FastAPI dependencies")

        self.assertEqual(colab_main._sanitize_video_extension("../../hack.exe"), ".mp4")
        self.assertEqual(colab_main._sanitize_video_extension("DJI_0012.MOV"), ".mov")
        self.assertGreaterEqual(colab_main.MAX_VIDEO_UPLOAD_MB, 1536)

        # Valid video spools to temp file without error
        good_upload = UploadFile(file=io.BytesIO(b"A" * 2048), filename="flight.mov")
        tmp_path, name, total = asyncio.run(
            colab_main._spool_upload_to_tempfile(good_upload, max_bytes=4096)
        )
        try:
            self.assertIsNotNone(tmp_path)
            self.assertEqual(name, "flight.mov")
            self.assertEqual(total, 2048)
            assert tmp_path is not None
            self.assertTrue(os.path.exists(tmp_path))
        finally:
            colab_main._cleanup_temp_path(tmp_path)

        # Oversized upload must raise HTTP 413 and delete any partial temp file
        before_files = set(os.listdir(tempfile.gettempdir()))
        big_upload = UploadFile(file=io.BytesIO(b"B" * 5000), filename="huge.mp4")
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(colab_main._spool_upload_to_tempfile(big_upload, max_bytes=4096))
        self.assertEqual(ctx.exception.status_code, 413)
        after_files = set(os.listdir(tempfile.gettempdir()))
        new_aerotower_tmps = [f for f in (after_files - before_files) if f.startswith("aerotower_vid_")]
        self.assertEqual(new_aerotower_tmps, [])

    @unittest.skipUnless(HAS_FP, "Requires Colab OpenCV/NumPy packages")
    def test_short_tower_3dgs_retains_ground_ring_and_video_detects_pending_rf(self):
        assert fp is not None
        srt_pts = fp.parse_drone_srt(
            "1\n00:00:00,000 --> 00:00:02,000\n[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 20.0]\n"
            "2\n00:00:02,000 --> 00:00:04,000\n[latitude: -6.15844] [longitude: 106.90524] [rel_alt: 18.0]\n"
        )
        cloud = fp.reconstruct_3dgs_splats(
            srt_points=srt_pts,
            video_frames=[],
            tower_lat=-6.15838,
            tower_lon=106.90529,
            height_meters=24.0,
            structure_type="Monopole",
            datum_m=2.0,
            source_name="short-tower.srt",
        )
        pos = cloud["positions"]
        ground_pts = pos[pos[:, 1] < 0.25]
        radial = (ground_pts[:, 0] ** 2 + ground_pts[:, 2] ** 2) ** 0.5
        self.assertGreater(len(ground_pts), 50)
        self.assertGreater(float(radial.max()), 4.0)
        self.assertIn("gsplatNotice", cloud)

        # Simulated extracted video keyframe (minimal JPEG bytes + motion telemetry)
        from PIL import Image
        import io as _io

        import base64 as _b64

        img_buf = _io.BytesIO()
        Image.new("RGB", (64, 64), color=(180, 190, 200)).save(img_buf, format="JPEG")
        fake_b64 = _b64.b64encode(img_buf.getvalue()).decode("ascii")
        fake_frames = [
            {
                "index": 0,
                "frameIndex": 0,
                "timeSec": 0.0,
                "elapsedSec": 0.0,
                "timestamp": "2026-12-14T09:41:12Z",
                "lat": -6.15830,
                "lon": 106.90535,
                "altitudeAgl": 20.0,
                "headingDeg": 180.0,
                "gimbalPitchDeg": -12.0,
                "width": 64,
                "height": 64,
                "flowPx": 4.2,
                "previewUrl": f"data:image/jpeg;base64,{fake_b64}",
                "jpegBytes": img_buf.getvalue(),
            }
        ]
        result = fp.run_sam31_segmentation_and_rf_fusion(
            tower_id="tw-video-only",
            tower_name="Video No RF Tower",
            tower_lat=-6.15838,
            tower_lon=106.90529,
            height_meters=24.0,
            ring_count=8,
            srt_points=srt_pts,
            rf_logs=[],
            video_frames=fake_frames,
            splat=cloud,
            time_drift_sec=0.0,
            datum_m=2.0,
            operators=[],
            bands=[],
        )
        self.assertGreater(len(result["assets"]), 0)
        self.assertTrue(all(a["auditStatus"] == "Pending RF" for a in result["assets"]))
        self.assertTrue(all(not f["rfMatched"] and f["operatorName"] == "No RF Lock" for f in result["flightFrames"]))

    def test_colab_logging_utils_job_ring_isolation(self):
        from colab_backend import logging_utils

        logging_utils.configure_logging()
        test_logger = logging_utils.get_logger("aerotower.test")
        t1 = logging_utils.set_log_job_id("job-unit-alpha")
        try:
            test_logger.info("alpha stage marker")
        finally:
            logging_utils.reset_log_job_id(t1)

        t2 = logging_utils.set_log_job_id("job-unit-beta")
        try:
            test_logger.warning("beta warning marker")
        finally:
            logging_utils.reset_log_job_id(t2)

        alpha_logs = logging_utils.get_recent_logs(job_id="job-unit-alpha", limit=20)
        beta_logs = logging_utils.get_recent_logs(job_id="job-unit-beta", limit=20)
        self.assertTrue(any("alpha stage marker" in row["message"] for row in alpha_logs))
        self.assertFalse(any("beta warning marker" in row["message"] for row in alpha_logs))
        self.assertTrue(any("beta warning marker" in row["message"] for row in beta_logs))

    @unittest.skipUnless(HAS_FP, "Requires Colab OpenCV/NumPy packages")
    def test_bom_gps_loss_filtering_and_monotonic_time_drift_matching(self):
        assert fp is not None
        csv_text = (
            "\ufeffscan_time,lat,lon,altitude,mcc,mnc,operator_name,rat,band,arfcn,pci,rsrp,sinr\n"
            "2026-12-14T09:41:12Z,0,0,50,510,10,Telkomsel,5G NR,n40,465210,101,-52.0,20.0\n"
            "2026-12-14T09:41:15Z,-6.15830,106.90535,52,510,10,Telkomsel,5G NR,n40,465210,304,-53.0,22.0\n"
            "2026-12-14T09:48:30Z,-6.15830,106.90535,52,510,10,Telkomsel,LTE,B3,1850,999,-51.0,21.0\n"
        )
        entries, warnings = fp.parse_rf_csv_or_json(csv_text, "bom.csv")
        self.assertEqual(len(entries), 2)
        self.assertEqual(len(warnings), 1)

        srt_pts = fp.parse_drone_srt(
            "\ufeff1\n00:00:00,000 --> 00:00:02,000\n2026-12-14 09:41:14\n[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 46.0]\n"
        )
        cloud = fp.reconstruct_3dgs_splats(
            srt_points=srt_pts,
            video_frames=[],
            tower_lat=-6.15838,
            tower_lon=106.90529,
            height_meters=60.0,
            structure_type="SST 4-Leg",
            datum_m=6.0,
            source_name="bom.srt",
        )
        res = fp.run_sam31_segmentation_and_rf_fusion(
            tower_id="tw-bom",
            tower_name="BOM Tower",
            tower_lat=-6.15838,
            tower_lon=106.90529,
            height_meters=60.0,
            ring_count=15,
            srt_points=srt_pts,
            rf_logs=entries,
            video_frames=[],
            splat=cloud,
            time_drift_sec=0.0,
            datum_m=6.0,
            operators=[],
            bands=[],
        )
        self.assertEqual(len(res["flightFrames"]), 1)
        self.assertEqual(res["flightFrames"][0]["pci"], 304)

    def test_colab_report_html_handles_none_kpi_values(self):
        from unittest.mock import patch

        try:
            from colab_backend import main as colab_main
        except ImportError:
            self.skipTest("Requires Colab FastAPI dependencies")

        job_id = "job-none-kpi-test"
        fake_job = {
            "towerId": "tw-none",
            "samMode": "spatial-3dgs-clustering",
            "gsplatMode": "pytorch-cpu-3dgs",
            "assets": [],
            "previews": {},
            "report": {
                "towerName": None,
                "splatPointCount": None,
                "segmentedAssetCount": "invalid",
                "verifiedAssetCount": None,
                "syncedFrameCount": None,
                "rfCount": None,
                "samMode": None,
                "gsplatMode": None,
            },
        }
        with patch.object(colab_main, "get_fusion_job", return_value=fake_job):
            resp = colab_main.download_report_html(job_id)
        self.assertEqual(resp.status_code, 200)
        html_str = resp.body.decode("utf-8")
        self.assertIn("Aero Tower Digital Twin", html_str)
        self.assertIn(job_id, html_str)

    def test_colab_execute_pipeline_rejects_out_of_range_coords(self):
        try:
            from colab_backend import main as colab_main
        except ImportError:
            self.skipTest("Requires Colab FastAPI dependencies")

        with self.assertRaises(ValueError):
            colab_main._execute_fusion_pipeline(
                job_id="job-bad-lat",
                video_path=None,
                video_filename=None,
                srt_points=[
                    {
                        "index": 0,
                        "startTimeSec": 0.0,
                        "endTimeSec": 1.0,
                        "scanTimeIso": "2026-12-14T09:41:12Z",
                        "epochMs": 0.0,
                        "lat": 145.0,
                        "lon": 106.8,
                        "altitudeMsl": 50.0,
                        "relAltM": 44.0,
                    }
                ],
                srt_filename="bad.srt",
                rf_entries=[],
                rf_warnings=[],
                tower_id="tw-bad",
                tower_name="Bad Coord",
                tower_code="BAD",
                tower_region="Test",
                tower_address="",
                tower_lat=145.0,
                tower_lon=106.8,
                height_meters=60.0,
                ring_count=15,
                structure_type="SST 4-Leg",
                time_drift_sec=0.0,
                datum_m=0.0,
                operators=[],
                bands=[],
            )

    @unittest.skipUnless(HAS_FP, "Requires Colab OpenCV/NumPy packages")
    def test_analyze_video_frame_optical_flow_numpy2_scalars(self):
        import numpy as np

        assert fp is not None
        def _make_box_frame(shift_x: int):
            img = np.zeros((180, 320, 3), dtype=np.uint8)
            x0, x1 = 120 + shift_x, 200 + shift_x
            img[40:140, x0:x1] = 220
            # Textured interior (diagonal + 8px stripes) ensures both Shi-Tomasi
            # corners and 4px-strided Sobel sampling detect edges on any shift.
            for r in range(44, 136, 8):
                img[r : r + 3, x0 + 4 : x1 - 4] = 40
            for c in range(x0 + 4, x1 - 4, 8):
                img[44:136, c : c + 3] = 40
            return img

        frame1 = _make_box_frame(0)
        frame2 = _make_box_frame(6)

        _, prev_gray, prev_pts, _ = fp._analyze_video_frame(frame1, None, None, 0, 0.0)
        rec2, _, _, mean_flow = fp._analyze_video_frame(frame2, prev_gray, prev_pts, 1, 0.5)
        self.assertGreater(mean_flow, 1.0)
        self.assertLess(mean_flow, 15.0)
        self.assertGreater(len(rec2["features"]), 0)

    def test_health_probes_bounded_and_no_create_on_timeout(self):
        import threading
        import time
        from unittest.mock import MagicMock, patch

        # Generic timeout must not be treated as a missing bucket
        self.assertFalse(storage_db._is_s3_missing_bucket_error(TimeoutError("connect timed out")))

        class _Fake404(Exception):
            code = "NoSuchBucket"

        self.assertTrue(storage_db._is_s3_missing_bucket_error(_Fake404("missing")))

        client = storage_db.RustFSClient()
        client.endpoint = "http://127.0.0.1:9"
        client.access_key = "ak"
        client.secret_key = "sk"
        client.bucket = "test-bucket"

        mock_s3 = MagicMock()
        mock_s3.head_bucket.side_effect = TimeoutError("simulated timeout")

        with patch.object(storage_db, "HAS_BOTO3", True), patch.object(
            client, "_get_health_client", return_value=mock_s3
        ):
            res = client.check_health(ttl_sec=0.0, max_wait_sec=1.0)
            self.assertFalse(res["connected"])
            self.assertIn("simulated timeout", res["reason"])
            mock_s3.create_bucket.assert_not_called()

        # Verify wall-clock bound even when underlying S3 call stalls
        slow_client = storage_db.RustFSClient()
        slow_client.endpoint = "http://127.0.0.1:9"
        slow_client.access_key = "ak"
        slow_client.secret_key = "sk"
        slow_client.bucket = "slow-bucket"

        release = threading.Event()
        slow_s3 = MagicMock()
        slow_s3.head_bucket.side_effect = lambda **_: release.wait(timeout=5.0)
        try:
            with patch.object(storage_db, "HAS_BOTO3", True), patch.object(
                slow_client, "_get_health_client", return_value=slow_s3
            ):
                t0 = time.monotonic()
                res2 = slow_client.check_health(ttl_sec=0.0, max_wait_sec=0.25)
                dt = time.monotonic() - t0
                self.assertFalse(res2["connected"])
                self.assertIn("timed out", res2["reason"])
                self.assertLess(dt, 1.0)
        finally:
            release.set()

    def test_colmap_gsplat_parsers_alignment_and_filtering(self):
        import struct
        import tempfile
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Requires NumPy for COLMAP math tests")
        from colab_backend import colmap_gsplat as cg

        # 1. Binary cameras.bin / images.bin / points3D.bin round-trip
        with tempfile.TemporaryDirectory() as tmp:
            cams_path = os.path.join(tmp, "cameras.bin")
            with open(cams_path, "wb") as f:
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<iiQQ", 1, 2, 1280, 720))  # SIMPLE_RADIAL
                f.write(struct.pack("<4d", 950.0, 640.0, 360.0, -0.04))
            cams = cg.parse_colmap_cameras_bin(cams_path)
            self.assertEqual(cams[1]["model"], "SIMPLE_RADIAL")
            K, dist = cg.camera_intrinsics_matrix(cams[1])
            self.assertAlmostEqual(float(K[0, 0]), 950.0)
            self.assertIsNotNone(dist)

            imgs_path = os.path.join(tmp, "images.bin")
            with open(imgs_path, "wb") as f:
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<idddddddi", 7, 1.0, 0.0, 0.0, 0.0, 1.0, -2.0, 5.0, 1))
                f.write(b"frame_00000.jpg\x00")
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<ddq", 100.0, 200.0, 42))
            imgs = cg.parse_colmap_images_bin(imgs_path)
            self.assertEqual(imgs[7]["name"], "frame_00000.jpg")
            self.assertEqual(imgs[7]["camera_id"], 1)

            pts_path = os.path.join(tmp, "points3D.bin")
            with open(pts_path, "wb") as f:
                f.write(struct.pack("<Q", 2))
                f.write(struct.pack("<QdddBBBd", 1, 0.5, 1.5, 2.5, 220, 60, 50, 0.4))
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<ii", 7, 0))
                f.write(struct.pack("<QdddBBBd", 2, -0.5, 0.5, 1.0, 200, 200, 200, 0.3))
                f.write(struct.pack("<Q", 0))
            xyz, rgb, err = cg.parse_colmap_points3d_bin(pts_path)
            self.assertEqual(xyz.shape, (2, 3))
            self.assertAlmostEqual(float(rgb[0, 0]), 220.0 / 255.0, places=4)
            self.assertAlmostEqual(float(err[0]), 0.4)

        # 2. Exact camera projection invariance under similarity transform
        rng = np.random.default_rng(7)
        pts_old = rng.normal(size=(12, 3))
        R_wc = cg._qvec_to_rotmat(np.array([0.85, 0.2, -0.35, 0.33]))
        t_wc = np.array([1.2, -0.7, 4.5], dtype=np.float64)
        R_align = cg._qvec_to_rotmat(np.array([0.7, -0.4, 0.5, 0.3]))
        t_align = np.array([-3.0, 2.5, 1.1], dtype=np.float64)
        scale = 2.75
        pts_new, R_new, t_new = cg.transform_point_and_viewmat(scale, R_align, t_align, pts_old, R_wc, t_wc)
        cam_old = (pts_old @ R_wc.T) + t_wc
        cam_new = (pts_new @ R_new.T) + t_new
        np.testing.assert_allclose(cam_new, scale * cam_old, atol=1e-6)

        # 3. Cylinder masking strips surrounding rooftop & high sky floaters while retaining tower core
        tower_n = 250
        tower_pts = np.column_stack([
            rng.uniform(-0.8, 0.8, tower_n),
            rng.uniform(0.4, 9.5, tower_n),
            rng.uniform(-0.8, 0.8, tower_n),
        ]).astype(np.float32)
        roof_pts = np.column_stack([
            rng.uniform(7.0, 14.0, 80),
            rng.uniform(0.5, 3.0, 80),
            rng.uniform(7.0, 14.0, 80),
        ]).astype(np.float32)
        sky_pts = np.column_stack([
            rng.uniform(-1.0, 1.0, 40),
            rng.uniform(14.0, 19.0, 40),
            rng.uniform(-1.0, 1.0, 40),
        ]).astype(np.float32)
        all_pts = np.vstack([tower_pts, roof_pts, sky_pts])
        all_col = np.full_like(all_pts, 0.6)
        all_scl = np.full_like(all_pts, 0.08)
        all_q = np.zeros((len(all_pts), 4), dtype=np.float32)
        all_q[:, 0] = 1.0
        all_op = np.full((len(all_pts),), 0.85, dtype=np.float32)
        f_pos, _, _, _, _ = cg.filter_tower_cylinder_gaussians(
            all_pts, all_col, all_scl, all_q, all_op, height_meters=40.0, world_scale=0.25, max_splats=45000
        )
        self.assertGreaterEqual(len(f_pos), 200)
        self.assertTrue(np.all(np.hypot(f_pos[:, 0], f_pos[:, 2]) <= 6.0))
        self.assertTrue(np.all(f_pos[:, 1] <= 11.5))


if __name__ == "__main__":
    unittest.main()


