"""Unit, regression, and smoke tests for FireWatch AI (Phase 2A.1 & Phase 2B prep).

Run with:
    python -B -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import inference  # noqa: E402


class TestInferenceModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model_available = MODEL_PATH.is_file()
        cls.model = inference.load_model(MODEL_PATH) if cls.model_available else None

    def _write_dummy_avi(self, path: Path, frames: int = 4, size: tuple[int, int] = (160, 120)) -> None:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"XVID"), 5.0, size)
        for _ in range(frames):
            writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
        writer.release()

    def test_load_model_missing_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                inference.load_model(Path(tmp) / "missing.pt")

    def test_inspect_model_metadata_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta = inference.inspect_model_metadata(Path(tmp) / "missing.pt")
            self.assertFalse(meta["exists"])
            self.assertEqual(meta["architecture"], "Unknown")

    def test_inspect_model_metadata_corrupt_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "corrupt.pt"
            bad.write_bytes(b"definitely not a torch checkpoint")
            with self.assertRaises(ValueError) as ctx:
                inference.inspect_model_metadata(bad)
            self.assertIn("Could not read model checkpoint", str(ctx.exception))

    def test_inspect_model_metadata_actual_checkpoint(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        meta = inference.inspect_model_metadata(MODEL_PATH)
        self.assertTrue(meta["exists"])
        self.assertEqual(meta["architecture"], "YOLO26n")
        self.assertEqual(meta["yaml_file"], "yolo26n.yaml")
        self.assertEqual(meta["names"], {0: "fire", 1: "smoke"})
        self.assertEqual(meta["nc"], 2)
        self.assertEqual(len(meta["sha256"]), 64)
        self.assertIs(meta["yaml_end2end"], True)
        self.assertIs(meta["checkpoint_private_end2end"], False)
        self.assertIs(meta["has_one2one_head"], True)

    def test_analyze_image_zero_byte_raises_value_error(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "zero.jpg"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError) as ctx:
                inference.analyze_image(self.model, empty, Path(tmp) / "out.jpg", conf=0.25)
            self.assertIn("0 bytes", str(ctx.exception))

    def test_validate_image_wraps_cv2_error_as_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "bad_buf.jpg"
            img.write_bytes(b"nonempty")
            with mock.patch.object(inference.cv2, "imread", side_effect=cv2.error("mock imdecode error")):
                with self.assertRaises(ValueError) as ctx:
                    inference.validate_image_file(img)
                self.assertIn("Unsupported or corrupt image", str(ctx.exception))

    def test_analyze_image_corrupt_raises_value_error(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "corrupt.jpg"
            bad.write_bytes(b"not a real image")
            with self.assertRaises(ValueError) as ctx:
                inference.analyze_image(self.model, bad, Path(tmp) / "out.jpg", conf=0.25)
            self.assertIn("Unsupported or corrupt image", str(ctx.exception))

    def test_analyze_image_invalid_conf_raises(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "ok.png"
            cv2.imwrite(str(img), np.zeros((128, 128, 3), dtype=np.uint8))
            for bad_conf in (1.5, -0.1, float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError, msg=f"conf={bad_conf} should raise ValueError"):
                    inference.analyze_image(self.model, img, Path(tmp) / "out.jpg", conf=bad_conf)

    def test_analyze_image_valid_sample_and_schema(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        sample = (
            PROJECT_ROOT
            / "outputs"
            / "fire_smoke_inference"
            / "five_image_test"
            / "000117_jpg.rf.c920477f7cd04ff1b142a5485df54019.jpg"
        )
        if not sample.is_file():
            self.skipTest("Sample image missing")
        with tempfile.TemporaryDirectory() as tmp:
            out_low = Path(tmp) / "low.jpg"
            out_high = Path(tmp) / "high.jpg"
            r_low = inference.analyze_image(self.model, sample, out_low, conf=0.10)
            r_high = inference.analyze_image(self.model, sample, out_high, conf=0.90)
            self.assertTrue(out_low.is_file())
            self.assertTrue(out_high.is_file())
            expected_keys = {"output_path", "detections", "fire_count", "smoke_count", "frame_width", "frame_height"}
            self.assertEqual(set(r_low.keys()), expected_keys)
            self.assertEqual(r_low["frame_width"], 640)
            self.assertEqual(r_low["frame_height"], 640)
            self.assertGreaterEqual(len(r_low["detections"]), 1)
            self.assertGreaterEqual(len(r_low["detections"]), len(r_high["detections"]))
            self.assertEqual(r_low["fire_count"], sum(d["class"] == "fire" for d in r_low["detections"]))
            self.assertEqual(r_low["smoke_count"], sum(d["class"] == "smoke" for d in r_low["detections"]))
            for det in r_low["detections"]:
                self.assertIn(det["class"], {"fire", "smoke"})
                self.assertGreaterEqual(det["confidence"], 0.10)
                self.assertLessEqual(det["confidence"], 1.0)
                self.assertTrue(0.0 <= det["x1"] <= det["x2"] <= 640.0)
                self.assertTrue(0.0 <= det["y1"] <= det["y2"] <= 640.0)

    def test_analyze_video_corrupt_preserves_existing_output(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad = tmp_path / "corrupt.mp4"
            out = tmp_path / "out.mp4"
            bad.write_bytes(b"not a video")
            out.write_bytes(b"existing-sentinel")
            with self.assertRaises(RuntimeError):
                inference.analyze_video(self.model, bad, out, conf=0.25)
            self.assertEqual(out.read_bytes(), b"existing-sentinel")

    def test_analyze_video_zero_frames_raises_and_preserves_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "empty_frames.mp4"
            out = tmp_path / "out.mp4"
            src.write_bytes(b"stub")
            out.write_bytes(b"keep-me")

            class EmptyCapture:
                def isOpened(self) -> bool:
                    return True

                def get(self, prop: int) -> float:
                    if prop == cv2.CAP_PROP_FPS:
                        return 25.0
                    if prop == cv2.CAP_PROP_FRAME_WIDTH:
                        return 640.0
                    if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                        return 480.0
                    return 0.0

                def read(self):
                    return False, None

                def release(self) -> None:
                    pass

            with mock.patch.object(inference.cv2, "VideoCapture", return_value=EmptyCapture()):
                with self.assertRaises(RuntimeError) as ctx:
                    inference.analyze_video(object(), src, out, conf=0.25)
            self.assertIn("No readable frames", str(ctx.exception))
            self.assertEqual(out.read_bytes(), b"keep-me")
            self.assertFalse((tmp_path / "temp_out.mp4").exists())
            self.assertFalse((tmp_path / "h264_out.mp4").exists())

    def test_analyze_video_ffmpeg_missing_fallback_and_cleanup(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "tiny.avi"
            out = tmp_path / "annotated.mp4"
            out.write_bytes(b"stale")
            self._write_dummy_avi(src, frames=4)

            with mock.patch.object(inference, "check_ffmpeg_available", return_value=False):
                res = inference.analyze_video(self.model, src, out, conf=0.25)

            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 0)
            self.assertNotEqual(out.read_bytes(), b"stale")
            self.assertEqual(res["frames_processed"], 4)
            self.assertEqual(res["codec"], "mp4v")
            self.assertFalse(res["browser_playable"])
            self.assertIsNotNone(res["warning"])
            self.assertIn("fire_frames", res)
            self.assertIn("smoke_frames", res)
            self.assertEqual(res["fps"], 5.0)
            self.assertFalse((tmp_path / "temp_annotated.mp4").exists())
            self.assertFalse((tmp_path / "h264_annotated.mp4").exists())

    def test_analyze_video_ffmpeg_success_h264_flags_and_cleanup(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "tiny.avi"
            out = tmp_path / "annotated.mp4"
            out.write_bytes(b"stale")
            self._write_dummy_avi(src, frames=3)

            captured_cmd = {}

            def fake_ffmpeg(cmd, **kwargs):
                captured_cmd["cmd"] = list(cmd)
                Path(cmd[-1]).write_bytes(b"mock-h264-output")
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch.object(inference, "check_ffmpeg_available", return_value=True),
                mock.patch.object(inference.subprocess, "run", side_effect=fake_ffmpeg),
            ):
                res = inference.analyze_video(self.model, src, out, conf=0.25)

            cmd = captured_cmd["cmd"]
            self.assertNotIn("-level", cmd)
            self.assertNotIn("3.0", cmd)
            self.assertNotIn("-profile:v", cmd)
            self.assertIn("-c:v", cmd)
            self.assertEqual(cmd[cmd.index("-c:v") + 1], "libx264")
            self.assertIn("-pix_fmt", cmd)
            self.assertEqual(cmd[cmd.index("-pix_fmt") + 1], "yuv420p")
            self.assertIn("-vf", cmd)
            self.assertEqual(cmd[cmd.index("-vf") + 1], "pad=ceil(iw/2)*2:ceil(ih/2)*2")
            self.assertIn("-movflags", cmd)
            self.assertEqual(cmd[cmd.index("-movflags") + 1], "+faststart")
            self.assertEqual(res["codec"], "h264")
            self.assertTrue(res["browser_playable"])
            self.assertIsNone(res["warning"])
            self.assertEqual(out.read_bytes(), b"mock-h264-output")
            self.assertFalse((tmp_path / "temp_annotated.mp4").exists())
            self.assertFalse((tmp_path / "h264_annotated.mp4").exists())

    def test_analyze_video_cleans_temp_on_predict_error_and_preserves_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "tiny.avi"
            out = tmp_path / "annotated.mp4"
            out.write_bytes(b"existing-valid")
            self._write_dummy_avi(src, frames=3)

            class BoomModel:
                names = {0: "fire", 1: "smoke"}

                def predict(self, *args, **kwargs):
                    raise RuntimeError("simulated failure")

            with self.assertRaises(RuntimeError):
                inference.analyze_video(BoomModel(), src, out, conf=0.25)

            self.assertEqual(out.read_bytes(), b"existing-valid")
            self.assertFalse((tmp_path / "temp_annotated.mp4").exists())
            self.assertFalse((tmp_path / "h264_annotated.mp4").exists())

    def test_analyze_video_ffmpeg_failure_falls_back_to_mp4v_with_warning(self) -> None:
        if not self.model_available:
            self.skipTest("models/best.pt not present")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "tiny.avi"
            out = tmp_path / "annotated.mp4"
            out.write_bytes(b"stale")
            self._write_dummy_avi(src, frames=3)

            with (
                mock.patch.object(inference, "check_ffmpeg_available", return_value=True),
                mock.patch.object(
                    inference.subprocess,
                    "run",
                    side_effect=subprocess.CalledProcessError(1, "ffmpeg", stderr=b"boom"),
                ),
            ):
                res = inference.analyze_video(self.model, src, out, conf=0.25)

            self.assertTrue(out.is_file())
            self.assertNotEqual(out.read_bytes(), b"stale")
            self.assertEqual(res["codec"], "mp4v")
            self.assertFalse(res["browser_playable"])
            self.assertIn("re-encoding failed", res["warning"])
            cap = cv2.VideoCapture(str(out))
            self.assertTrue(cap.isOpened())
            read_frames = 0
            while cap.read()[0]:
                read_frames += 1
            cap.release()
            self.assertEqual(read_frames, 3)
            self.assertFalse((tmp_path / "temp_annotated.mp4").exists())
            self.assertFalse((tmp_path / "h264_annotated.mp4").exists())


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_all_pages_render_from_different_cwd(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_file = PROJECT_ROOT / "app" / "streamlit_app.py"
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as other_cwd:
            os.chdir(other_cwd)
            try:
                at = AppTest.from_file(str(app_file), default_timeout=30)
                at.run()
                self.assertEqual(len(at.exception), 0)
                self.assertEqual(
                    at.sidebar.radio[0].options,
                    ["Overview", "Video Analysis", "Risk Reports", "Model Information"],
                )
                sidebar_text = " ".join(m.value for m in at.sidebar.markdown) + " ".join(
                    i.value for i in at.sidebar.info
                )
                self.assertNotIn("Colab Sandbox Helper", sidebar_text)

                at.sidebar.radio[0].set_value("Video Analysis").run()
                self.assertEqual(len(at.exception), 0)

                at.sidebar.radio[0].set_value("Risk Reports").run()
                self.assertEqual(len(at.exception), 0)
                self.assertTrue(any("not integrated" in i.value.lower() for i in at.info))

                at.sidebar.radio[0].set_value("Model Information").run()
                self.assertEqual(len(at.exception), 0)
                combined_md = " ".join(m.value for m in at.markdown)
                self.assertIn("YOLO26n", combined_md)
                self.assertNotIn("Architecture: YOLOv8", combined_md)
            finally:
                os.chdir(orig_cwd)

    def test_missing_model_shows_error_badge(self) -> None:
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "app").mkdir()
            (tmp_root / "src").mkdir()
            shutil.copy2(PROJECT_ROOT / "app" / "streamlit_app.py", tmp_root / "app" / "streamlit_app.py")
            shutil.copy2(PROJECT_ROOT / "src" / "inference.py", tmp_root / "src" / "inference.py")

            at = AppTest.from_file(str(tmp_root / "app" / "streamlit_app.py"), default_timeout=30)
            at.run()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(any("Missing" in e.value for e in at.sidebar.error))
            self.assertEqual(len(at.sidebar.success), 0)

    def test_interactive_image_analyze_csv_headers_and_tab_switch_retention(self) -> None:
        if not MODEL_PATH.is_file():
            self.skipTest("models/best.pt not present")
        sample = (
            PROJECT_ROOT
            / "outputs"
            / "fire_smoke_inference"
            / "five_image_test"
            / "000117_jpg.rf.c920477f7cd04ff1b142a5485df54019.jpg"
        )
        if not sample.is_file():
            self.skipTest("Sample image missing")

        import streamlit as st
        from streamlit.testing.v1 import AppTest

        class FakeUploadedFile(io.BytesIO):
            def __init__(self, data: bytes, name: str):
                super().__init__(data)
                self.name = name
                self.size = len(data)

        sample_bytes = sample.read_bytes()
        created_session_dir: Path | None = None
        app_file = PROJECT_ROOT / "app" / "streamlit_app.py"
        expected_headers = ["frame", "class", "confidence", "x1", "y1", "x2", "y2"]

        try:
            # 1. Non-empty detection flow + tab-switch retention + Clear button
            with mock.patch.object(
                st,
                "file_uploader",
                side_effect=lambda *a, **kw: FakeUploadedFile(sample_bytes, "000117_test.jpg"),
            ):
                at = AppTest.from_file(str(app_file), default_timeout=30)
                at.run()
                at.sidebar.radio[0].set_value("Video Analysis").run()
                at.radio[0].set_value("Image").run()
                self.assertEqual(len(at.exception), 0)
                analyze_btn = [b for b in at.button if "Analyze" in b.label][0]
                analyze_btn.click().run()
                self.assertEqual(len(at.exception), 0)
                fw_result = at.session_state["fw_result"]
                self.assertEqual(fw_result["type"], "Image")
                self.assertGreaterEqual(len(fw_result["rows"]), 1)
                csv_path = Path(fw_result["csv_path"])
                created_session_dir = csv_path.parent
                with csv_path.open("r", encoding="utf-8", newline="") as handle:
                    rows = list(csv.reader(handle))
                self.assertEqual(rows[0], expected_headers)
                self.assertEqual(len(rows) - 1, len(fw_result["rows"]))

            # 2. Switch tabs when file_uploader unmounts and returns None on revisit
            at.sidebar.radio[0].set_value("Model Information").run()
            self.assertEqual(len(at.exception), 0)
            at.sidebar.radio[0].set_value("Video Analysis").run()
            self.assertEqual(len(at.exception), 0)
            self.assertIn("fw_result", at.session_state)
            self.assertTrue(any("Analysis Results" in s.value for s in at.subheader))
            self.assertEqual(at.radio[0].value, "Image")

            # 3. Clear results button removes state cleanly
            clear_btn = [b for b in at.button if "Clear results" in b.label][0]
            clear_btn.click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertNotIn("fw_result", at.session_state)

            # 4. Empty-detection image still emits CSV headers
            ok, buf = cv2.imencode(".png", np.zeros((128, 128, 3), dtype=np.uint8))
            self.assertTrue(ok)
            black_bytes = buf.tobytes()
            with mock.patch.object(
                st,
                "file_uploader",
                side_effect=lambda *a, **kw: FakeUploadedFile(black_bytes, "blank.png"),
            ):
                at.radio[0].set_value("Image").run()
                analyze_btn = [b for b in at.button if "Analyze" in b.label][0]
                analyze_btn.click().run()
                self.assertEqual(len(at.exception), 0)
                empty_res = at.session_state["fw_result"]
                self.assertEqual(empty_res["rows"], [])
                empty_csv = Path(empty_res["csv_path"])
                created_session_dir = empty_csv.parent
                with empty_csv.open("r", encoding="utf-8", newline="") as handle:
                    empty_rows = list(csv.reader(handle))
                self.assertEqual(empty_rows, [expected_headers])
        finally:
            if created_session_dir and created_session_dir.exists():
                shutil.rmtree(created_session_dir, ignore_errors=True)


class TestPhase2BScripts(unittest.TestCase):
    def _import_script(self, module_name: str):
        scripts_dir = str(PROJECT_ROOT / "scripts")
        inserted = scripts_dir not in sys.path
        if inserted:
            sys.path.insert(0, scripts_dir)
        try:
            return __import__(module_name)
        finally:
            if inserted and scripts_dir in sys.path:
                sys.path.remove(scripts_dir)

    def _make_dhash_grid_image(self, flipped_rows: tuple[int, ...] = ()) -> np.ndarray:
        # Row 7 is strictly decreasing (8 '1' bits) so the base hash stays at
        # Hamming distance 8 (> 4) from the solid-color hash (0x0000000000000000)
        # used by exact-duplicate fixtures in the same test.
        base_row = np.array([10, 40, 70, 100, 130, 160, 190, 220, 250], dtype=np.uint8)
        grid = np.tile(base_row, (8, 1))
        grid[7] = base_row[::-1]
        for row in flipped_rows:
            grid[row, 2], grid[row, 3] = 240, 15
        bgr = np.repeat(grid[:, :, None], 3, axis=2)
        return cv2.resize(bgr, (90, 80), interpolation=cv2.INTER_NEAREST)

    def test_scripts_cli_help(self) -> None:
        for script_name in ("evaluate_model.py", "check_dataset_quality.py"):
            script = PROJECT_ROOT / "scripts" / script_name
            proc = subprocess.run(
                [sys.executable, "-B", str(script), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{script_name} --help failed: {proc.stderr}")

    def test_dataset_quality_checker_roboflow_suffix_and_regressions(self) -> None:
        cdq = self._import_script("check_dataset_quality")

        # IR-002a: Numbered filenames must NOT collide after suffix stripping.
        self.assertNotEqual(
            cdq.normalize_base_stem("cat_01.rf.aaaaaaaaaaaaaaaa1111111111111111"),
            cdq.normalize_base_stem("cat_02.rf.bbbbbbbbbbbbbbbb2222222222222222"),
        )
        self.assertNotEqual(
            cdq.normalize_base_stem("fire_frame1.rf.aaaaaaaaaaaaaaaa1111111111111111"),
            cdq.normalize_base_stem("fire_frame2.rf.bbbbbbbbbbbbbbbb2222222222222222"),
        )
        self.assertEqual(
            cdq.normalize_base_stem("Img_1392_jpg.rf.aaaaaaaaaaaaaaaa1111111111111111"),
            cdq.normalize_base_stem("Img_1392_jpg.rf.bbbbbbbbbbbbbbbb2222222222222222"),
        )
        self.assertEqual(
            cdq.normalize_base_stem("000117_png_jpg.rf.c920477f7cd04ff1b142a5485df54019"),
            "000117",
        )

        # Deterministic dHash distance pair: 1 <= d <= 4 (near-dup) and d > 4 (negative control).
        base_img = self._make_dhash_grid_image()
        near_img = self._make_dhash_grid_image(flipped_rows=(0, 3))
        far_img = self._make_dhash_grid_image(flipped_rows=(0, 1, 2, 4, 5, 6))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "valid"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir(parents=True)
            (root / "data.yaml").write_text("nc: 2\nnames: ['fire', 'smoke']\n", encoding="utf-8")

            # Exact dup + valid stem overlap
            exact = np.full((32, 32, 3), 120, dtype=np.uint8)
            cv2.imwrite(str(root / "train" / "images" / "Img_1392_jpg.rf.aaaaaaaaaaaaaaaa1111111111111111.jpg"), exact)
            cv2.imwrite(str(root / "valid" / "images" / "Img_1392_jpg.rf.bbbbbbbbbbbbbbbb2222222222222222.jpg"), exact)
            (root / "train" / "labels" / "Img_1392_jpg.rf.aaaaaaaaaaaaaaaa1111111111111111.txt").write_text(
                "0 0.5 0.5 0.4 0.4\n0 0.95 0.50 0.50 0.40\n", encoding="utf-8"
            )
            (root / "valid" / "labels" / "Img_1392_jpg.rf.bbbbbbbbbbbbbbbb2222222222222222.txt").write_text(
                "\n", encoding="utf-8"
            )

            # Near-duplicate (nonzero Hamming distance in [1, 4]) + negative control (Hamming > 4)
            base_path = root / "train" / "images" / "cat_01.rf.cccccccccccccccc3333333333333333.png"
            near_path = root / "valid" / "images" / "cat_02.rf.dddddddddddddddd4444444444444444.png"
            far_path = root / "valid" / "images" / "far_ctrl_jpg.rf.eeeeeeeeeeeeeeee5555555555555555.png"
            cv2.imwrite(str(base_path), base_img)
            cv2.imwrite(str(near_path), near_img)
            cv2.imwrite(str(far_path), far_img)
            for lbl_p in (
                root / "train" / "labels" / "cat_01.rf.cccccccccccccccc3333333333333333.txt",
                root / "valid" / "labels" / "cat_02.rf.dddddddddddddddd4444444444444444.txt",
                root / "valid" / "labels" / "far_ctrl_jpg.rf.eeeeeeeeeeeeeeee5555555555555555.txt",
            ):
                lbl_p.write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")

            _, h_base, err_b = cdq.compute_dhash(base_path)
            _, h_near, err_n = cdq.compute_dhash(near_path)
            _, h_far, err_f = cdq.compute_dhash(far_path)
            self.assertIsNone(err_b)
            self.assertIsNone(err_n)
            self.assertIsNone(err_f)
            dist_near = (h_base ^ h_near).bit_count()
            dist_far = (h_base ^ h_far).bit_count()
            self.assertTrue(1 <= dist_near <= 4, f"Expected near-dup Hamming in [1, 4], got {dist_near}")
            self.assertGreater(dist_far, 4, f"Expected negative-control Hamming > 4, got {dist_far}")

            # Duplicate stems with different extensions + corrupt + zero-byte image
            cv2.imwrite(str(root / "train" / "images" / "dupstem.jpg"), exact)
            cv2.imwrite(str(root / "train" / "images" / "dupstem.png"), exact)
            (root / "train" / "labels" / "dupstem.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            (root / "train" / "images" / "corrupt.jpg").write_bytes(b"NOT_A_JPEG")
            (root / "train" / "images" / "empty.jpg").write_bytes(b"")

            report = cdq.audit_dataset(root, dhash_threshold=4)
            self.assertEqual(report["splits"]["train"]["valid_bbox_rows"], 3)
            self.assertEqual(report["splits"]["train"]["box_outside_image_rows"], 1)
            self.assertEqual(report["splits"]["train"]["invalid_rows"], 1)
            self.assertEqual(report["splits"]["train"]["duplicate_stem_groups_count"], 1)
            self.assertEqual(report["splits"]["train"]["images"], 6)
            self.assertEqual(report["splits"]["train"]["corrupt_images_count"], 2)
            corrupt_files = {c["file"] for c in report["splits"]["train"]["corrupt_images"]}
            self.assertEqual(corrupt_files, {"corrupt.jpg", "empty.jpg"})
            self.assertEqual(report["splits"]["val"]["folder"], "valid")
            self.assertEqual(report["splits"]["val"]["empty_background_labels"], 1)
            self.assertEqual(report["leakage_and_duplicates"]["exact_duplicate_groups_cross_split"], 1)
            self.assertEqual(report["leakage_and_duplicates"]["base_stem_cross_split_count"], 1)

            cross_near = report["leakage_and_duplicates"]["dhash_near_dup_samples_cross_split"]
            cat_groups = [
                g for g in cross_near
                if any("cat_01" in loc for loc in g["locations"])
                and any("cat_02" in loc for loc in g["locations"])
            ]
            self.assertEqual(len(cat_groups), 1)
            self.assertEqual(
                cat_groups[0]["locations"],
                [
                    "train/cat_01.rf.cccccccccccccccc3333333333333333.png",
                    "val/cat_02.rf.dddddddddddddddd4444444444444444.png",
                ],
            )
            self.assertEqual(cat_groups[0]["min_cross_split_hamming"], dist_near)
            self.assertFalse(
                any("far_ctrl" in loc for g in cross_near for loc in g["locations"]),
                "Negative control with Hamming > 4 must not cluster at threshold 4",
            )

            # --fail-on-issues returns exit code 1 on dirty dataset
            proc_dirty = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "check_dataset_quality.py"),
                 "--dataset-dir", str(root), "--fail-on-issues"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_dirty.returncode, 1)

    def test_dataset_quality_checker_corrupt_no_ultralytics_autoupdate(self) -> None:
        import PIL.Image
        import ultralytics.utils.checks as ult_checks

        cdq = self._import_script("check_dataset_quality")
        self.assertEqual(getattr(PIL.Image.open, "__module__", ""), "ultralytics.utils.patches")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train" / "images").mkdir(parents=True)
            (root / "train" / "labels").mkdir(parents=True)
            (root / "train" / "images" / "corrupt.jpg").write_bytes(b"NOT_A_JPEG")
            (root / "train" / "images" / "zero.jpg").write_bytes(b"")
            valid_p = root / "train" / "images" / "valid.jpg"
            rng = np.random.default_rng(3)
            cv2.imwrite(str(valid_p), rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
            trunc_bytes = valid_p.read_bytes()
            (root / "train" / "images" / "trunc.jpg").write_bytes(trunc_bytes[: len(trunc_bytes) // 3])

            with mock.patch.object(
                ult_checks,
                "check_requirements",
                side_effect=AssertionError("AutoUpdate check_requirements must not be called"),
            ) as mock_check_req:
                report = cdq.audit_dataset(root, expected_nc=2)
                mock_check_req.assert_not_called()

            corrupt_files = {c["file"] for c in report["splits"]["train"]["corrupt_images"]}
            self.assertIn("corrupt.jpg", corrupt_files)
            self.assertIn("zero.jpg", corrupt_files)

    def test_dataset_quality_checker_ultralytics_layout_nested_and_clean_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images" / "train" / "nested").mkdir(parents=True)
            (root / "labels" / "train" / "nested").mkdir(parents=True)
            (root / "images" / "val").mkdir(parents=True)
            (root / "labels" / "val").mkdir(parents=True)
            (root / "data.yaml").write_text(
                f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnc: 2\nnames: ['fire', 'smoke']\n",
                encoding="utf-8",
            )
            rng = np.random.default_rng(7)
            img_a = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            img_b = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "images" / "train" / "nested" / "scene_a.png"), img_a)
            (root / "labels" / "train" / "nested" / "scene_a.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            cv2.imwrite(str(root / "images" / "val" / "scene_b.png"), img_b)
            (root / "labels" / "val" / "scene_b.txt").write_text("1 0.4 0.4 0.3 0.3\n", encoding="utf-8")

            out_json = root / "report.json"
            proc = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "check_dataset_quality.py"),
                 "--dataset-dir", str(root), "--fail-on-issues", "--output-json", str(out_json)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["splits"]["train"]["exists"])
            self.assertFalse(report["splits"]["train"]["external_path"])
            self.assertEqual(report["splits"]["train"]["folder"], "images/train")
            self.assertEqual(report["splits"]["train"]["images"], 1)
            self.assertEqual(report["splits"]["val"]["images"], 1)
            self.assertFalse(report["summary"]["has_issues"])

    def test_external_path_escape_blocked_and_opt_in(self) -> None:
        cdq = self._import_script("check_dataset_quality")
        evm = self._import_script("evaluate_model")
        rng = np.random.default_rng(11)
        img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            # Sibling directory outside dataset root
            sibling = parent / "train"
            (sibling / "images").mkdir(parents=True)
            (sibling / "labels").mkdir(parents=True)
            cv2.imwrite(str(sibling / "images" / "outside.png"), img)
            (sibling / "labels" / "outside.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

            ds = parent / "ds"
            (ds / "train" / "images").mkdir(parents=True)
            (ds / "train" / "labels").mkdir(parents=True)
            (ds / "valid" / "images").mkdir(parents=True)
            (ds / "valid" / "labels").mkdir(parents=True)
            cv2.imwrite(str(ds / "train" / "images" / "inside.png"), img)
            (ds / "train" / "labels" / "inside.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            cv2.imwrite(str(ds / "valid" / "images" / "val_in.png"), img)
            (ds / "valid" / "labels" / "val_in.txt").write_text("1 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            yaml_path = ds / "data.yaml"
            yaml_path.write_text(
                "train: ../train/images\nval: ../valid/images\nnc: 2\nnames: ['fire', 'smoke']\n",
                encoding="utf-8",
            )

            # 1. Existing sibling directory MUST be blocked by default in both scripts
            proc_cdq_block = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "check_dataset_quality.py"),
                 "--dataset-dir", str(ds)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_cdq_block.returncode, 2)
            self.assertIn(str(sibling.resolve()), proc_cdq_block.stderr)
            self.assertIn("--allow-external-paths", proc_cdq_block.stderr)

            with self.assertRaises(ValueError) as ctx_evm:
                evm._resolve_split_dirs(yaml_path, "train", allow_external_paths=False)
            self.assertIn(str(sibling.resolve()), str(ctx_evm.exception))

            if MODEL_PATH.is_file():
                ext_val = parent / "valid"
                (ext_val / "images").mkdir(parents=True)
                (ext_val / "labels").mkdir(parents=True)
                proc_evm_block = subprocess.run(
                    [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "evaluate_model.py"),
                     "--weights", str(MODEL_PATH), "--data", str(yaml_path), "--split", "val",
                     "--output-json", str(parent / "blocked.json")],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc_evm_block.returncode, 2)
                self.assertIn(str(ext_val.resolve()), proc_evm_block.stderr)
                self.assertIn("--allow-external-paths", proc_evm_block.stderr)
                shutil.rmtree(ext_val)

            # 2. Explicit opt-in allows inspecting the external sibling directory
            rep_ext = cdq.audit_dataset(ds, allow_external_paths=True)
            self.assertTrue(rep_ext["splits"]["train"]["external_path"])
            self.assertEqual(rep_ext["splits"]["train"]["images_dir"], str((sibling / "images").resolve()))
            self.assertFalse(rep_ext["splits"]["val"]["external_path"])
            self.assertIsNotNone(rep_ext["splits"]["val"]["path_warning"])

            # 3. Removing the sibling makes ../train/images nonexistent -> safe internal fallback with warning
            shutil.rmtree(sibling)
            rep_fb = cdq.audit_dataset(ds, allow_external_paths=False)
            self.assertFalse(rep_fb["splits"]["train"]["external_path"])
            self.assertIsNotNone(rep_fb["splits"]["train"]["path_warning"])
            self.assertEqual(rep_fb["splits"]["train"]["images_dir"], str((ds / "train" / "images").resolve()))

    def test_evaluate_model_malformed_gt_excluded_from_counts(self) -> None:
        evm = self._import_script("evaluate_model")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "images" / "val"
            lbls = root / "labels" / "val"
            imgs.mkdir(parents=True)
            lbls.mkdir(parents=True)
            cv2.imwrite(str(imgs / "mixed.jpg"), np.full((64, 64, 3), 100, dtype=np.uint8))
            (lbls / "mixed.txt").write_text(
                "\n".join([
                    "0 0.5 0.5 0.4 0.4",                     # valid fire
                    "1 0.5 0.5 1.0 1.0",                     # valid smoke (exact borders)
                    "0 nan 0.5 0.2 0.2",                     # invalid nan
                    "0 0.5 inf 0.2 0.2",                     # invalid inf
                    "0 0.5 0.5 -0.2 0.2",                    # invalid negative width
                    "0 0.5 0.5 0.2 -0.2",                    # invalid negative height
                    "0 1.2 0.5 0.2 0.2",                     # invalid out-of-range x
                    "0 0.95 0.5 0.5 0.4",                    # box outside image (x2=1.2)
                    "2 0.5 0.5 0.2 0.2",                     # invalid class >= nc
                    "-1 0.5 0.5 0.2 0.2",                    # invalid negative class
                    "0.5 0.5 0.5 0.2 0.2",                   # invalid non-integer class
                    "0 0.5 0.5",                             # invalid 3-column row
                    "1 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4",     # polygon row
                ]),
                encoding="utf-8",
            )
            cv2.imwrite(str(imgs / "neg_bg.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))
            (lbls / "neg_bg.txt").write_text("\n", encoding="utf-8")

            counts, negs = evm._inspect_split_counts(imgs, lbls, {0: "fire", 1: "smoke"}, expected_nc=2)
            self.assertEqual(counts["gt_instance_counts_by_class"], {"fire": 1, "smoke": 1})
            self.assertEqual(counts["valid_gt_bbox_count"], 2)
            self.assertEqual(counts["polygon_rows"], 1)
            self.assertEqual(counts["box_outside_image_rows"], 1)
            self.assertEqual(counts["invalid_rows"], 10)
            self.assertEqual(counts["empty_label_negative_image_count"], 1)
            self.assertEqual(len(negs), 1)

    def test_evaluate_model_end_to_end_synthetic_and_non_dict_guard(self) -> None:
        if not MODEL_PATH.is_file():
            self.skipTest("models/best.pt not present")
        import torch

        orig_yolo_cfg = os.environ.get("YOLO_CONFIG_DIR")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yolo_cfg_dir = root / "ultralytics_cfg"
            mpl_cfg_dir = root / "mpl_cfg"
            yolo_cfg_dir.mkdir()
            mpl_cfg_dir.mkdir()
            sub_env = os.environ.copy()
            sub_env["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)
            sub_env["MPLCONFIGDIR"] = str(mpl_cfg_dir)

            # Non-dict checkpoint guard (IR-012)
            bad_pt = root / "nondict.pt"
            torch.save([1, 2, 3], bad_pt)
            yaml_path = root / "data.yaml"
            (root / "images" / "val").mkdir(parents=True)
            (root / "labels" / "val").mkdir(parents=True)
            yaml_path.write_text(
                f"path: {root.as_posix()}\ntrain: images/val\nval: images/val\nnc: 2\nnames: ['fire', 'smoke']\n",
                encoding="utf-8",
            )
            proc_bad = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "evaluate_model.py"),
                 "--weights", str(bad_pt), "--data", str(yaml_path), "--split", "val",
                 "--output-json", str(root / "bad.json")],
                capture_output=True,
                text=True,
                env=sub_env,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 2)
            self.assertIn("expected dict", proc_bad.stderr)

            # Synthetic 2-image evaluation (1 fire GT image + 1 empty-label negative, 0 smoke GT)
            img = np.full((160, 160, 3), 100, dtype=np.uint8)
            cv2.imwrite(str(root / "images" / "val" / "pos_fire.jpg"), img)
            (root / "labels" / "val" / "pos_fire.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            cv2.imwrite(str(root / "images" / "val" / "neg_bg.jpg"), np.zeros((160, 160, 3), dtype=np.uint8))
            (root / "labels" / "val" / "neg_bg.txt").write_text("\n", encoding="utf-8")

            eval_json = root / "eval.json"
            runs_dir = root / "eval_runs"
            proc = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "evaluate_model.py"),
                 "--weights", str(MODEL_PATH), "--data", str(yaml_path), "--split", "val",
                 "--imgsz", "160", "--batch", "2", "--conf", "0.25",
                 "--project", str(runs_dir), "--name", "synth",
                 "--output-json", str(eval_json)],
                capture_output=True,
                text=True,
                env=sub_env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rep = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertFalse(rep["evaluation_config"]["map_plots_enabled"])
            self.assertFalse((runs_dir / "synth_map" / "confusion_matrix.png").exists())
            self.assertIn("truncated_mAP50_at_conf", rep["operating_point_metrics"])
            self.assertNotIn("mAP50", rep["operating_point_metrics"])
            self.assertEqual(rep["standard_map_metrics_conf_0_001"]["class_metrics"]["smoke"]["status"], "no_gt_instances")
            self.assertIsNone(rep["standard_map_metrics_conf_0_001"]["class_metrics"]["smoke"]["mAP50"])
            self.assertEqual(len(rep["evaluation_config"]["data_yaml_sha256"]), 64)
            self.assertIn("cuda_version", rep["environment"])
            self.assertIn("git_commit", rep["environment"])
            self.assertIn("runtime_model_end2end", rep["checkpoint"])
            self.assertEqual(rep["split_counts"]["split_image_count"], 2)
            self.assertEqual(rep["split_counts"]["empty_label_negative_image_count"], 1)
            self.assertEqual(rep["split_counts"]["gt_instance_counts_by_class"], {"fire": 1, "smoke": 0})
            self.assertEqual(rep["split_counts"]["valid_gt_bbox_count"], 1)
            self.assertEqual(rep["split_counts"]["invalid_rows"], 0)
            self.assertEqual(rep["split_counts"]["polygon_rows"], 0)
            self.assertFalse(rep["split_counts"]["external_path"])
            self.assertTrue(rep["hard_negative_evaluation"]["evaluated"])
            self.assertEqual(os.environ.get("YOLO_CONFIG_DIR"), orig_yolo_cfg)

    def test_phase2b_yaml_wrapper_schema_and_momentum(self) -> None:
        import yaml
        from ultralytics.cfg import DEFAULT_CFG_DICT

        cfg_path = PROJECT_ROOT / "configs" / "phase2b_fire_smoke_train.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertIs(cfg["metadata"]["direct_yolo_cfg_compatible"], False)
        self.assertEqual(cfg["train_args"]["momentum"], 0.9)
        self.assertEqual(cfg["train_args"]["device"], "")
        unknown = sorted(set(cfg["train_args"]) - set(DEFAULT_CFG_DICT))
        self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
