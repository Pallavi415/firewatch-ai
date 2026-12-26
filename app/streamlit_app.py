import logging
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

# Resolve project paths relative to this file so launch CWD does not break imports or weights.
PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
MODEL_PATH = PROJECT_DIR / "models" / "best.pt"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "dashboard"
MAX_UPLOAD_MB = 100
SESSION_RETENTION_SECONDS = 24 * 3600
DETECTION_CSV_COLUMNS = ["frame", "class", "confidence", "x1", "y1", "x2", "y2"]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import (  # noqa: E402
    analyze_image,
    analyze_video,
    check_ffmpeg_available,
    inspect_model_metadata,
    load_model,
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="FireWatch AI | Safety Command Center",
    page_icon="🔥",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_cached_model(model_path_str: str, mtime_ns: int):
    # mtime_ns invalidates cache automatically if checkpoint bytes change on disk.
    del mtime_ns
    return load_model(model_path_str)


@st.cache_data(show_spinner=False)
def get_cached_metadata(model_path_str: str, mtime_ns: int) -> dict:
    del mtime_ns
    return inspect_model_metadata(model_path_str)


def _prune_old_session_dirs(max_age_seconds: int = SESSION_RETENTION_SECONDS) -> None:
    if not OUTPUT_DIR.is_dir():
        return
    cutoff = time.time() - max_age_seconds
    for entry in OUTPUT_DIR.glob("session_*"):
        if not entry.is_dir():
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            logger.debug("Skipping session cleanup for %s", entry)


def get_session_output_dir() -> Path:
    _prune_old_session_dirs()
    session_id = st.session_state.setdefault("fw_session_id", uuid.uuid4().hex[:8])
    session_dir = OUTPUT_DIR / f"session_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def _build_detection_csv_df(rows: list[dict], input_type: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=DETECTION_CSV_COLUMNS)
    normalized = []
    for row in rows:
        normalized.append({
            "frame": row.get("frame", 1 if input_type == "Image" else None),
            "class": row.get("class"),
            "confidence": row.get("confidence"),
            "x1": row.get("x1"),
            "y1": row.get("y1"),
            "x2": row.get("x2"),
            "y2": row.get("y2"),
        })
    return pd.DataFrame(normalized, columns=DETECTION_CSV_COLUMNS)


def load_model_metadata_safe() -> dict:
    if not MODEL_PATH.is_file():
        return inspect_model_metadata(MODEL_PATH)
    return get_cached_metadata(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)


st.markdown("""
<style>
.stApp {background:#080d18;color:#eef2ff}
[data-testid="stSidebar"] {background:#0d1422}
.block-container {padding-top:1.5rem;max-width:1500px}
.hero {padding:22px;border:1px solid #293951;border-radius:18px;
background:linear-gradient(110deg,#19263b,#101827);margin-bottom:20px}
div.stButton>button {background:#f97345;color:white;border:0;
border-radius:9px;font-weight:700;min-height:42px}
</style>
""", unsafe_allow_html=True)

model_available = MODEL_PATH.is_file()
ffmpeg_available = check_ffmpeg_available()

with st.sidebar:
    st.markdown("## 🔥 FireWatch AI")
    st.caption("SAFETY INTELLIGENCE PROTOTYPE")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Video Analysis", "Risk Reports", "Model Information"],
    )
    st.divider()
    if model_available:
        st.success("Model Weights Available")
    else:
        st.error("Model Weights Missing")
    st.caption("YOLO26n · Fire / Smoke")
    if not ffmpeg_available:
        st.caption("FFmpeg: not found (MP4 fallback)")
    else:
        st.caption("FFmpeg: available (H.264)")

st.markdown("""
<div class="hero">
  <div style="color:#ff9b66;letter-spacing:2px;font-size:11px">
  EDUCATIONAL COMPUTER-VISION PROTOTYPE</div>
  <h1>FireWatch Command Center</h1>
  <p>Analyze prerecorded footage. Detect fire and smoke boxes. Review model outputs.</p>
</div>
""", unsafe_allow_html=True)

if page == "Overview":
    st.subheader("Project Overview")
    st.write(
        "FireWatch AI is an educational prototype for reviewing prerecorded images and videos "
        "using a custom-trained **YOLO26n** fire/smoke detector. It is **not** a certified alarm "
        "or life-safety system."
    )

    col_impl, col_plan = st.columns(2)
    with col_impl:
        st.markdown("#### Currently Implemented")
        st.markdown(
            "- Image upload and inference (`JPG`, `JPEG`, `PNG`, `WEBP`)\n"
            "- Prerecorded video upload and frame-by-frame inference (`MP4`, `AVI`, `MOV`, `MKV`)\n"
            "- Adjustable confidence threshold (`0.05`–`0.95`)\n"
            "- Bounding-box visualization and downloadable outputs/CSV\n"
            "- Distinction between bounding-box detections and frames containing detections"
        )
    with col_plan:
        st.markdown("#### Planned / Not Integrated")
        st.markdown(
            "- **Risk Reports:** placeholder only (no risk scoring in this app)\n"
            "- **Unique incident tracking:** not implemented (no object tracker)\n"
            "- **Temporal fire progression:** notebook-only experiment, not validated\n"
            "- **PPE compliance & proximity:** not trained or integrated\n"
            "- **Live CCTV / alerting:** not implemented"
        )

    if not model_available:
        st.error("Model checkpoint not found at `models/best.pt`. Place the weights there before running analysis.")
    elif not ffmpeg_available:
        st.warning(
            "FFmpeg was not detected on PATH. Video analysis will still run, but fallback `mp4v` "
            "output may not play in web browsers (download the output file to view locally)."
        )

elif page == "Video Analysis":
    st.subheader("Video & Image Analysis")
    st.caption(
        "Upload prerecorded footage and run the included fire/smoke model "
        f"(max upload size: {MAX_UPLOAD_MB} MB)."
    )

    saved_input_type = st.session_state.get("fw_last_input_type", "Video")
    input_options = ["Video", "Image"]
    input_type = st.radio(
        "Input type",
        input_options,
        index=input_options.index(saved_input_type) if saved_input_type in input_options else 0,
        horizontal=True,
    )
    file_types = ["mp4", "avi", "mov", "mkv"] if input_type == "Video" else [
        "jpg", "jpeg", "png", "webp"
    ]
    uploaded = st.file_uploader("Choose a file", type=file_types)
    conf = st.slider("Detection confidence threshold", 0.05, 0.95, 0.25, 0.05)

    # Clear stale results only when the user explicitly switches input type or uploads
    # a different file — NOT when `st.file_uploader` returns None after switching tabs.
    previous_result = st.session_state.get("fw_result")
    if input_type != saved_input_type:
        st.session_state["fw_last_input_type"] = input_type
        if previous_result and previous_result.get("type") != input_type:
            st.session_state.pop("fw_result", None)
            previous_result = None

    current_source_key = (
        (input_type, uploaded.name, uploaded.size) if uploaded is not None else None
    )
    if (
        uploaded is not None
        and previous_result
        and previous_result.get("source_key") != current_source_key
    ):
        st.session_state.pop("fw_result", None)

    if uploaded:
        file_size_mb = uploaded.size / (1024 * 1024)
        if file_size_mb > MAX_UPLOAD_MB:
            st.error(
                f"Uploaded file is {file_size_mb:.1f} MB, exceeding the {MAX_UPLOAD_MB} MB limit. "
                "Please upload a smaller clip or image."
            )
        else:
            st.markdown("#### Input preview")
            if input_type == "Video":
                st.video(uploaded)
            else:
                # Keep use_container_width for Streamlit <1.50 compatibility (1.48.0 lacks width="stretch" on st.image).
                st.image(uploaded, use_container_width=True)

            if st.button("⚡ Analyze with FireWatch AI", type="primary"):
                suffix = Path(uploaded.name).suffix.lower()
                input_path = None

                try:
                    if not MODEL_PATH.is_file():
                        st.error("Trained model checkpoint not found at `models/best.pt`.")
                        st.stop()

                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded.getbuffer())
                        input_path = Path(tmp.name)

                    session_dir = get_session_output_dir()

                    with st.spinner("Loading model and analyzing input... ⏳"):
                        model = get_cached_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)

                        if input_type == "Image":
                            output_path = session_dir / "annotated_image.jpg"
                            result = analyze_image(model, input_path, output_path, conf)
                            rows = result["detections"]
                            fire_boxes = result["fire_count"]
                            smoke_boxes = result["smoke_count"]
                            fire_frames = int(fire_boxes > 0)
                            smoke_frames = int(smoke_boxes > 0)
                            frames = 1
                            browser_playable = True
                            codec = "jpeg"
                            warning = None
                        else:
                            output_path = session_dir / "annotated_video.mp4"
                            result = analyze_video(model, input_path, output_path, conf)
                            rows = result["detections"]
                            fire_boxes = sum(r["class"] == "fire" for r in rows)
                            smoke_boxes = sum(r["class"] == "smoke" for r in rows)
                            fire_frames = result["fire_frames"]
                            smoke_frames = result["smoke_frames"]
                            frames = result["frames_processed"]
                            browser_playable = result["browser_playable"]
                            codec = result["codec"]
                            warning = result["warning"]

                        csv_path = session_dir / "detections.csv"
                        _build_detection_csv_df(rows, input_type).to_csv(csv_path, index=False)

                        st.session_state["fw_last_input_type"] = input_type
                        st.session_state["fw_result"] = {
                            "source_key": current_source_key,
                            "type": input_type,
                            "output_path": str(output_path),
                            "csv_path": str(csv_path),
                            "name": output_path.name,
                            "rows": rows,
                            "fire_boxes": fire_boxes,
                            "smoke_boxes": smoke_boxes,
                            "fire_frames": fire_frames,
                            "smoke_frames": smoke_frames,
                            "frames": frames,
                            "conf": conf,
                            "codec": codec,
                            "browser_playable": browser_playable,
                            "warning": warning,
                        }

                except FileNotFoundError:
                    logger.exception("Required file missing during analysis")
                    st.error("A required model or input file could not be found.")
                except ValueError as exc:
                    logger.warning("Invalid input during analysis: %s", exc)
                    st.error(f"Could not process the uploaded file: {exc}")
                except RuntimeError as exc:
                    logger.exception("Runtime failure during analysis")
                    st.error(f"Analysis could not be completed: {exc}")
                except Exception:
                    logger.exception("Unexpected error during analysis")
                    st.error(
                        "An unexpected error occurred while analyzing the uploaded file. "
                        "Check application logs for details."
                    )
                finally:
                    if input_path and input_path.exists():
                        try:
                            input_path.unlink()
                        except OSError:
                            logger.warning("Failed to remove temporary input file: %s", input_path)

    result = st.session_state.get("fw_result")
    if result:
        st.divider()
        st.subheader("Analysis Results")

        if result["type"] == "Image":
            a, b, c = st.columns(3)
            a.metric("Fire bounding boxes", result["fire_boxes"])
            b.metric("Smoke bounding boxes", result["smoke_boxes"])
            c.metric("Frames processed", result["frames"])
            st.caption(
                f"Predictions at confidence threshold {result['conf']:.2f}. "
                "Box counts are model predictions, not confirmed hazards."
            )
        else:
            a, b, c, d = st.columns(4)
            a.metric("Fire box detections", result["fire_boxes"])
            b.metric("Smoke box detections", result["smoke_boxes"])
            c.metric("Frames w/ fire | smoke", f"{result['fire_frames']} | {result['smoke_frames']}")
            d.metric("Frames processed", result["frames"])
            st.caption(
                f"Predictions at confidence threshold {result['conf']:.2f}. "
                "Box detections sum predictions across every frame and are **not** unique object "
                "or incident counts (no object tracking is implemented)."
            )

        if result.get("warning"):
            st.warning(result["warning"])

        output_path = Path(result["output_path"])
        if output_path.is_file():
            st.markdown("#### Annotated output")
            if result["type"] == "Image":
                # Keep use_container_width for Streamlit <1.50 compatibility.
                st.image(str(output_path), use_container_width=True)
                mime = "image/jpeg"
            else:
                if not result.get("browser_playable", True):
                    st.info(
                        f"Encoded with `{result.get('codec', 'mp4v')}`. If inline playback is blank, "
                        "use the download button below to open the video in a desktop player."
                    )
                st.video(str(output_path))
                mime = "video/mp4"

            # Pass a binary file handle rather than eagerly materializing read_bytes() on every rerun.
            with output_path.open("rb") as out_fh:
                st.download_button(
                    "⬇ Download annotated output",
                    data=out_fh,
                    file_name=result["name"],
                    mime=mime,
                )

        rows = result["rows"]
        if rows:
            st.markdown("#### Prediction details (bounding-box rows)")
            st.dataframe(_build_detection_csv_df(rows, result["type"]), use_container_width=True)
        else:
            st.info("No detections found at the selected confidence threshold.")

        csv_path = Path(result["csv_path"])
        if csv_path.is_file():
            with csv_path.open("rb") as csv_fh:
                st.download_button(
                    "⬇ Download detection CSV",
                    data=csv_fh,
                    file_name="firewatch_detections.csv",
                    mime="text/csv",
                )

        if st.button("Clear results"):
            st.session_state.pop("fw_result", None)
            st.rerun()

elif page == "Risk Reports":
    st.subheader("Risk Reports (Planned / Not Implemented)")
    st.info(
        "Automated risk scoring and risk reports are **not integrated** into this application. "
        "Earlier experiments in `06_fire_risk_engine.ipynb` remain unvalidated notebook prototypes "
        "and are excluded from live reporting."
    )
    st.caption(
        "No risk score or alert level is generated here. FireWatch AI currently provides only "
        "frame-level fire/smoke bounding-box predictions for educational review."
    )

elif page == "Model Information":
    st.subheader("Model Information")
    try:
        meta = load_model_metadata_safe()
    except Exception:
        logger.exception("Could not inspect model metadata")
        st.error("Could not read checkpoint metadata from `models/best.pt`.")
        meta = {"exists": MODEL_PATH.is_file(), "architecture": "Unavailable", "names": {}}

    class_list = ", ".join(str(name) for _, name in sorted(meta["names"].items())) if meta["names"] else "Unavailable"
    st.write(f"**Architecture:** {meta['architecture']}" + (f" (`{meta['yaml_file']}`)" if meta.get("yaml_file") else ""))
    st.write(f"**Classes ({meta['nc']}):** {class_list}" if meta.get("nc") is not None else f"**Classes:** {class_list}")
    st.write("**Weights path:** `models/best.pt`")
    st.write(f"**Model available:** {meta['exists']}")
    if meta["exists"]:
        st.write(f"**File size:** {meta['size_bytes'] / (1024 * 1024):.2f} MB ({meta['size_bytes']:,} bytes)")
        st.write(f"**SHA-256:** `{meta['sha256']}`")
        st.write(f"**Training run:** `{meta['train_name']}` (epochs={meta['train_epochs']}, imgsz={meta['train_imgsz']})")
        st.write(f"**Checkpoint Ultralytics version:** `{meta['checkpoint_ultralytics_version']}`")
        st.write(f"**Installed Ultralytics version:** `{meta['installed_ultralytics_version']}`")
        st.write(
            f"**Head metadata:** YAML `end2end={meta['yaml_end2end']}`, "
            f"checkpoint `_end2end={meta['checkpoint_private_end2end']}`, "
            f"`one2one` modules present={meta['has_one2one_head']}"
        )
        if meta.get("license"):
            st.write(f"**Checkpoint license field:** {meta['license']}")

        if meta["checkpoint_ultralytics_version"] != meta["installed_ultralytics_version"]:
            st.warning(
                f"Version mismatch: checkpoint was saved with Ultralytics "
                f"`{meta['checkpoint_ultralytics_version']}`, while this environment runs "
                f"`{meta['installed_ultralytics_version']}`. Cross-version inference parity "
                "has not been verified against the original dataset."
            )
        if meta["yaml_end2end"] is True and meta["checkpoint_private_end2end"] is False:
            st.info(
                "Note: this checkpoint was saved with `yaml_file` declaring `end2end: True` "
                "and contains `one2one` layers, yet `_end2end` is stored as `False` in the "
                "serialized `Detect` head (so inference runs the `one2many` branch + NMS). "
                "See `README.md` for details."
            )

    st.markdown("#### Saved Evaluation Artifacts (Not Independently Reproduced)")
    st.markdown(
        "- `reports/fire_smoke_test_metrics.json` records Colab-reported test metrics "
        "(precision 90.71%, recall 82.73%, mAP@50 87.07%, mAP@50–95 59.71% on 300 images / 480 instances). "
        "These metrics have **not** been reproduced here because the dataset is not in the repository.\n"
        "- Plots under `docs/images/` are copied from the **validation** run (`yolo26n_fire_smoke_v1`), "
        "not the test-split run (`runs/fire_smoke/yolo26n_fire_smoke_test_v1/`).\n"
        "- Known dataset/model limitations include duplicate/near-duplicate risk, zero negative training images, "
        "and smoke→fire confusion on out-of-domain FIRESENSE videos."
    )
    st.caption("This dashboard provides educational decision support only, not certified emergency detection.")
