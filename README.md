# FireWatch AI 🔥

FireWatch AI is an educational computer-vision prototype for reviewing prerecorded fire and smoke footage. It uses a custom-trained **YOLO26n** model (`models/best.pt`) and a Streamlit interface to analyze uploaded images and videos, display bounding-box annotations, and export detection records.

> **Project status:** Educational prototype (Phase 2A stabilized). Image and prerecorded video inference are implemented. **Risk Reports** is currently planned/incomplete (no live risk scoring). PPE detection, firefighter proximity analysis, unique object/incident tracking, temporal fire-progression assessment, MLflow/DVC tracking, and live CCTV alerting are **not** integrated into the app. This project is not a certified alarm or life-safety system.

## Features

- Upload images: `JPG`, `JPEG`, `PNG`, `WEBP` (0-byte/corrupt image validation before inference; 100 MB upload limit).
- Upload prerecorded videos: `MP4`, `AVI`, `MOV`, `MKV` (100 MB upload limit).
- Run the included YOLO26n fire/smoke detector with an adjustable confidence threshold (`0.05`–`0.95`, default `0.25`).
- View annotated output with bounding boxes, plus explicit distinction between **per-frame bounding-box detections** and **frames containing detections** (no unique incident tracking).
- Download annotated media and detection CSV files (consistent header schema including empty results; stored per Streamlit session under gitignored `outputs/dashboard/session_<id>/` with 24-hour pruning).
- Inspect dynamic checkpoint metadata (architecture, classes, SHA-256, Ultralytics versions, `end2end` head metadata) on the **Model Information** page.
- Check FFmpeg availability and warn explicitly if video output falls back to browser-incompatible `mp4v` (H.264 command pads odd dimensions for `yuv420p`, lets `libx264` auto-select level for 1080p+, and adds `-movflags +faststart`; live FFmpeg transcoding & browser playback remain unverified on Windows hosts without FFmpeg).
- Reuse inference helpers in `src/inference.py` (with model caching via `@st.cache_resource` in the dashboard).

## Repository Structure

```text
firewatch-ai/
├── app/
│   └── streamlit_app.py                  # Streamlit interface (Overview, Video Analysis, Risk Reports, Model Info)
├── src/
│   └── inference.py                      # Image/video inference, FFmpeg check, metadata inspection
├── models/
│   └── best.pt                           # Trained YOLO26n weights (exact copy of yolo26n_fire_smoke_v1 best.pt)
├── configs/
│   ├── ppe_training_config.json          # Incomplete Colab config (PPE model NOT trained)
│   └── phase2b_fire_smoke_train.yaml     # Proposed Phase 2B training config template (NOT historical)
├── scripts/
│   ├── check_dataset_quality.py          # Phase 2B read-only dataset audit & leakage detector
│   └── evaluate_model.py                 # Phase 2B reproducible evaluation CLI (requires dataset)
├── tests/
│   └── test_inference.py                 # Automated unit & Streamlit AppTest smoke tests
├── docs/images/                          # Validation-split plots copied from yolo26n_fire_smoke_v1 (NOT test split)
├── runs/                                 # Saved Colab training/val/test artifacts (incl. discarded finetune_v1)
├── reports/                              # Saved Colab metrics JSONs (NOT independently reproduced)
├── outputs/                              # Historical sample outputs, CSVs, and notebook evaluation artifacts
├── 01_pretrained_yolo_baseline.ipynb     # Colab-only historical notebook
├── 02_dataset_preparation.ipynb          # Colab-only historical notebook
├── 03_train_fire_smoke.ipynb             # Colab-only historical notebook
├── 04_fire_smoke_inference.ipynb         # Colab-only historical notebook (duplicate 04_ prefix)
├── 04_train_ppe.ipynb                    # Incomplete/broken Colab notebook (no training code; NameError at index 6 / orig Cell 5)
├── 05_temporal_analysis.ipynb            # Colab-only experimental notebook (not integrated)
├── 06_fire_risk_engine.ipynb             # Colab-only experimental notebook (not integrated)
├── 07_firewatch_dashboard.ipynb          # Colab-only historical notebook (app now maintained in app/ & src/)
├── requirements.txt                      # Python dependencies (see ultralytics compatibility note)
├── packages.txt                          # Linux system packages (ffmpeg, libgl1, libglib2.0-0)
└── .gitignore
```

## Model & Compatibility

The included `models/best.pt` checkpoint (`5,453,189` bytes, SHA-256 `74c7a04d7f196b3d4dcab8c1c12303e76b3686e73896ce0a7b670e5c51299296`) is a custom-trained **YOLO26n** detector (`yaml_file: yolo26n.yaml`, classes `{0: 'fire', 1: 'smoke'}`), identical to `runs/fire_smoke/yolo26n_fire_smoke_v1/weights/best.pt` (Epoch 49). It is **not** YOLOv8.

### Dependency compatibility caveat (FW-003)

- `models/best.pt` was trained and saved in Google Colab with **`ultralytics==8.4.190`**, `torch==2.11.0+cu130`, and Python `3.13.16`.
- Although `yolo26n.yaml` declares `end2end: True` and trained `one2one_cv2`/`one2one_cv3` layers exist inside the checkpoint, the serialized `Detect` head stores **`_end2end: False`**, so inference under `ultralytics==8.4.62` runs via the `one2many` branch + NMS.
- Ultralytics versions `<8.4.0` predate YOLO26 and cannot load `models/best.pt`.
- **`requirements.txt` is intentionally not pinned to `8.4.190` yet** because `8.4.190` could not be installed and parity-tested in the local audit environment without the dataset. Verify inference parity on a clean dataset before pinning a final version.

### Saved evaluation artifacts (not independently reproduced)

- `reports/fire_smoke_test_metrics.json` records Colab-reported test metrics (manually serialized in `03_train_fire_smoke.ipynb` index 22 / orig Cell 21): precision `90.71%`, recall `82.73%`, mAP@50 `87.07%`, mAP@50–95 `59.71%` (300 images, 480 instances).
- `docs/images/` plots are exact copies of the **validation** run (`runs/fire_smoke/yolo26n_fire_smoke_v1/`), **not** the test-split run (`runs/fire_smoke/yolo26n_fire_smoke_test_v1/`).
- Saved confusion matrices in both `val` and `test` show very high `background -> fire` counts (`7,619` val / `3,066` test) because Ultralytics `8.4.190` plotted them near `conf≈0.001`, not at the app's default `conf=0.25`.
- `reports/fire_smoke_finetuning_comparison.json` compares the original model evaluated at `conf=0.10` against the fine-tuned run at default `conf=0.001` (and `optimizer=auto` ignored `lr0=0.001` in `finetune_v1`). The original checkpoint remains deployed.

## Dataset Provenance (Not Included in Repository)

The `datasets/` directory is excluded by `.gitignore`, so the notebooks cannot be independently reproduced from this clone alone. Recorded external sources from the notebooks:

- **Fire/smoke training dataset (`fire_smoke_v2`):** Roboflow `fire-detection-h94rn` / `fire-and-smoke-detection-ydjqh` v2 (4,304 images: 3,320 train, 684 val, 300 test; 0 empty/background images). Audit inspection of saved batch plots revealed burst-frame lighter selfies across splits, at least one mislabeled image present in both `val` and `test`, watermarked stock media, and class-ratio imbalance across splits (`55.1:44.9` train vs `81.6:18.4` val vs `75.2:24.8` test).
- **PPE dataset (`ppe_compliance_v2`):** Roboflow `izanagi` / `ppe-detection-and-compliance` v2 (9,663 images, 13 classes). **Never trained.**
- **Video evaluation set (FIRESENSE):** Zenodo record `836749` (49 videos: 27 fire, 22 smoke). Only 13 positive videos (`11` fire, `2` smoke) were evaluated in NB05, and 7 videos (at `imgsz=416`) in NB06.

Check each source dataset's license terms before redistribution. `models/best.pt` embeds `license: AGPL-3.0 (https://ultralytics.com/license)`.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Pallavi415/firewatch-ai.git
cd firewatch-ai
```

### 2. Create a virtual environment and install dependencies

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install `ffmpeg` locally if you want H.264 browser-playable MP4 output from video analysis. Without `ffmpeg`, `src/inference.py` saves fallback `mp4v` video and displays an explicit warning in the UI.

### 3. Start the dashboard

The app resolves paths relative to `app/streamlit_app.py`, so it works from the repo root or another working directory:

```bash
streamlit run app/streamlit_app.py
```

### 4. Run automated checks

```bash
python -m unittest discover -s tests -v
```

## Deployment Status

Live deployment on **Streamlit Community Cloud has not been verified**. `packages.txt` lists `ffmpeg`, `libgl1`, and `libglib2.0-0` for Linux hosting, and `requirements.txt` lists Python packages. Before claiming deployed status, test a clean Linux install (including checking for `opencv-python` vs `opencv-python-headless` conflicts), model loading, memory usage on the 1 GB free tier, and both image and H.264 video playback in a browser.

## Current Limitations

- **Generalization & class confusion:** On FIRESENSE smoke video `testpos02.818.avi`, the model detected `0%` smoke and falsely predicted `fire` on `96.5%` of sampled frames (`imgsz=640`, NB05). A local sanity check on `outputs/bus_baseline.jpg` (zero-emission electric bus) produced a false-positive `smoke` box at `conf=0.4781` (with `_end2end=False` / `one2many+NMS`).
- **Dataset quality & reproducibility:** Training datasets are absent from Git; saved batch plots show duplicate/leakage/watermark/domain-bias issues and zero negative training images.
- **Notebooks:** All 8 root `.ipynb` files are Colab-only historical records referencing `/content/drive/MyDrive/FireWatch-AI/`. `04_fire_smoke_inference.ipynb` and `04_train_ppe.ipynb` share a duplicate `04_` prefix; `04_train_ppe.ipynb` has no training code and fails with `NameError` at index 6 (orig Cell 5).
- **Risk Reports & Temporal Analysis:** Placeholder / notebook-only experiments, not validated or integrated into the app.
- **PPE, Proximity, Live CCTV, MLflow/DVC:** Not implemented.
- **Video counting:** Box detections count predictions across frames, not unique objects or incidents.
- **Safety:** Not certified for fire alarms, emergency response, or life-safety decisions.

## Disclaimer

FireWatch AI is an educational development prototype for decision support only. It can emit false positives and miss real hazards. Do not use it in place of certified alarms, trained personnel, or emergency procedures.

## Author

**Pallavi Dahiya** · [GitHub: @Pallavi415](https://github.com/Pallavi415)
