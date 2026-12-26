import hashlib
import logging
import math
import pickle
import shutil
import subprocess
from pathlib import Path

import cv2
import torch
import ultralytics
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def check_ffmpeg_available() -> bool:
    """Return True if an ffmpeg executable is available on PATH."""
    return shutil.which("ffmpeg") is not None


def inspect_model_metadata(model_path) -> dict:
    """Inspect a trusted local YOLO checkpoint without modifying it."""
    model_path = Path(model_path)
    meta = {
        "path": str(model_path),
        "exists": model_path.is_file(),
        "size_bytes": None,
        "sha256": None,
        "architecture": "Unknown",
        "yaml_file": None,
        "names": {},
        "nc": None,
        "checkpoint_ultralytics_version": None,
        "installed_ultralytics_version": ultralytics.__version__,
        "yaml_end2end": None,
        "checkpoint_private_end2end": None,
        "has_one2one_head": None,
        "license": None,
        "train_epochs": None,
        "train_imgsz": None,
        "train_name": None,
    }
    if not model_path.is_file():
        return meta

    meta["size_bytes"] = model_path.stat().st_size
    digest = hashlib.sha256()
    with model_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    meta["sha256"] = digest.hexdigest()

    # NOTE: weights_only=False is required by Ultralytics .pt checkpoints.
    # Only call this on trusted project model weights.
    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    except (pickle.UnpicklingError, EOFError, RuntimeError, OSError, ValueError, TypeError) as exc:
        raise ValueError(f"Could not read model checkpoint '{model_path.name}': {exc}") from exc
    if isinstance(ckpt, dict):
        meta["checkpoint_ultralytics_version"] = ckpt.get("version")
        meta["license"] = ckpt.get("license")
        train_args = ckpt.get("train_args") or {}
        if isinstance(train_args, dict):
            meta["train_epochs"] = train_args.get("epochs")
            meta["train_imgsz"] = train_args.get("imgsz")
            meta["train_name"] = train_args.get("name")

        model_obj = ckpt.get("model")
        if model_obj is not None:
            names = getattr(model_obj, "names", {})
            meta["names"] = dict(names) if isinstance(names, dict) else dict(enumerate(names))
            meta["nc"] = getattr(model_obj, "nc", len(meta["names"]) or None)
            model_yaml = getattr(model_obj, "yaml", {}) or {}
            if isinstance(model_yaml, dict):
                yaml_file = model_yaml.get("yaml_file")
                meta["yaml_file"] = yaml_file
                meta["yaml_end2end"] = model_yaml.get("end2end")
                if yaml_file:
                    stem = Path(str(yaml_file)).stem
                    if stem.lower().startswith("yolo"):
                        meta["architecture"] = f"YOLO{stem[4:]}"
                    else:
                        meta["architecture"] = stem
            layers = getattr(model_obj, "model", None)
            if layers is not None and len(layers) > 0:
                head = layers[-1]
                meta["checkpoint_private_end2end"] = head.__dict__.get("_end2end")
                meta["has_one2one_head"] = hasattr(head, "one2one_cv2") and hasattr(head, "one2one_cv3")

    return meta


def load_model(model_path):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return YOLO(str(model_path))


def _validate_conf(conf: float) -> float:
    conf = float(conf)
    if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
        raise ValueError(f"Confidence threshold must be between 0.0 and 1.0, got {conf}.")
    return conf


def validate_image_file(image_path):
    """Ensure the image exists and can be decoded by OpenCV before inference."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if image_path.stat().st_size == 0:
        raise ValueError(f"Unsupported or corrupt image file (0 bytes): {image_path.name}")
    try:
        frame = cv2.imread(str(image_path))
    except cv2.error as exc:
        # Ultralytics patches cv2.imread -> cv2.imdecode, which raises cv2.error on bad buffers.
        raise ValueError(f"Unsupported or corrupt image file: {image_path.name}") from exc
    if frame is None or frame.size == 0:
        raise ValueError(f"Unsupported or corrupt image file: {image_path.name}")
    return frame


def analyze_image(model, image_path, output_path, conf=0.25):
    conf = _validate_conf(conf)
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate before calling Ultralytics so corrupt inputs produce a clear error.
    frame = validate_image_file(image_path)
    height, width = frame.shape[:2]

    results = model.predict(
        source=frame,
        conf=conf,
        verbose=False,
    )
    result = results[0]
    annotated = result.plot()
    try:
        saved = cv2.imwrite(str(output_path), annotated)
    except cv2.error as exc:
        raise RuntimeError(f"Could not save annotated image to {output_path.name}.") from exc
    if not saved:
        raise RuntimeError(f"Could not save annotated image: {output_path.name}")

    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        detections.append({
            "class": model.names[class_id],
            "confidence": round(float(box.conf[0].item()), 4),
            "x1": round(float(box.xyxy[0][0].item()), 2),
            "y1": round(float(box.xyxy[0][1].item()), 2),
            "x2": round(float(box.xyxy[0][2].item()), 2),
            "y2": round(float(box.xyxy[0][3].item()), 2),
        })

    return {
        "output_path": str(output_path),
        "detections": detections,
        "fire_count": sum(d["class"] == "fire" for d in detections),
        "smoke_count": sum(d["class"] == "smoke" for d in detections),
        "frame_width": width,
        "frame_height": height,
    }


def _unlink_quietly(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        logger.warning("Could not remove temporary file %s: %s", path, exc)


def analyze_video(model, video_path, output_path, conf=0.25):
    conf = _validate_conf(conf)
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path.name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions.")

    temp_output_path = output_path.with_name("temp_" + output_path.name)
    h264_output_path = output_path.with_name("h264_" + output_path.name)
    writer = None
    final_ready = False

    frame_count = 0
    fire_frames = 0
    smoke_frames = 0
    detection_rows = []
    codec = "mp4v"
    browser_playable = False
    warning = None

    try:
        writer = cv2.VideoWriter(
            str(temp_output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create temporary output video: {temp_output_path.name}")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = model.predict(frame, conf=conf, verbose=False)[0]
            annotated = result.plot()
            writer.write(annotated)
            frame_count += 1

            classes_in_frame = set()
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                label = model.names[class_id]
                classes_in_frame.add(label)
                detection_rows.append({
                    "frame": frame_count,
                    "class": label,
                    "confidence": round(float(box.conf[0].item()), 4),
                    "x1": round(float(box.xyxy[0][0].item()), 2),
                    "y1": round(float(box.xyxy[0][1].item()), 2),
                    "x2": round(float(box.xyxy[0][2].item()), 2),
                    "y2": round(float(box.xyxy[0][3].item()), 2),
                })

            fire_frames += int("fire" in classes_in_frame)
            smoke_frames += int("smoke" in classes_in_frame)

        cap.release()
        cap = None
        writer.release()
        writer = None

        if frame_count == 0:
            raise RuntimeError("No readable frames found in uploaded video.")

        if check_ffmpeg_available():
            try:
                _unlink_quietly(h264_output_path)
                # Pad odd dimensions to even for yuv420p without cropping/scaling distortion,
                # omit hardcoded Level 3.0 so libx264 selects a compliant level for 1080p+,
                # and add +faststart so the moov atom is placed upfront for browser streaming.
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", str(temp_output_path),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        str(h264_output_path),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                if h264_output_path.is_file() and h264_output_path.stat().st_size > 0:
                    h264_output_path.replace(output_path)
                    codec = "h264"
                    browser_playable = True
                    final_ready = True
                else:
                    raise RuntimeError("FFmpeg produced an empty output file.")
            except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
                logger.warning("FFmpeg H.264 re-encoding failed; falling back to mp4v: %s", exc)
                warning = (
                    "FFmpeg H.264 re-encoding failed. Saved fallback MP4 (mp4v codec), "
                    "which may not play in some web browsers; download the file to view it locally."
                )
        else:
            warning = (
                "FFmpeg is not installed on this system. Saved fallback MP4 (mp4v codec), "
                "which may not play in some web browsers; install FFmpeg for H.264 playback "
                "or download the output file to view it locally."
            )

        if not final_ready:
            if not temp_output_path.is_file() or temp_output_path.stat().st_size == 0:
                raise RuntimeError("Video writer produced an empty output file.")
            try:
                temp_output_path.replace(output_path)
            except OSError as exc:
                raise RuntimeError(
                    f"Could not save output video '{output_path.name}'; it may be locked by another program."
                ) from exc
            final_ready = True
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        _unlink_quietly(temp_output_path)
        _unlink_quietly(h264_output_path)

    return {
        "output_path": str(output_path),
        "frames_processed": frame_count,
        "fire_frames": fire_frames,
        "smoke_frames": smoke_frames,
        "detections": detection_rows,
        "codec": codec,
        "browser_playable": browser_playable,
        "warning": warning,
        "frame_width": width,
        "frame_height": height,
        "fps": round(float(fps), 3),
    }
