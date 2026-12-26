"""Phase 2B reproducible YOLO evaluation CLI (requires local curated dataset).

Programmatically runs Ultralytics validation on a specified split and operating
confidence threshold, saving standard full-curve mAP metrics (conf=0.001, no
confusing low-conf confusion matrix plot), operating-point metrics and plots
(conf=args.conf), explicit zero-GT class entries, optional hard-negative FP
counts, environment/git/YAML hashes, and runtime end-to-end head state.

Example:
    python scripts/evaluate_model.py \
        --weights models/best.pt \
        --data path/to/curated/data.yaml \
        --split test \
        --imgsz 640 \
        --conf 0.25 \
        --iou 0.7 \
        --output-json reports/phase2b_test_metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BBOX_EPS = 1e-6


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_git_info(repo_dir: Path) -> tuple[str | None, bool | None]:
    try:
        commit_proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if commit_proc.returncode != 0:
            return None, None
        commit = commit_proc.stdout.strip() or None
        status_proc = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return commit, dirty
    except OSError:
        return None, None


def _derive_labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            parts[idx] = "labels"
            return Path(*parts)
    return images_dir.parent / "labels"


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _resolve_split_dirs(
    data_yaml: Path,
    split: str,
    allow_external_paths: bool = False,
) -> tuple[Path | None, Path | None, bool, str | None]:
    """Resolve (images_dir, labels_dir, is_external, path_warning) safely.

    Matches `check_dataset_quality.py`: existing paths resolving outside the
    `data.yaml` directory are rejected unless `allow_external_paths=True`.
    """
    import yaml

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    root = data_yaml.parent.resolve()
    raw_base = cfg.get("path")
    if raw_base:
        base = Path(str(raw_base))
        base = (root / base).resolve() if not base.is_absolute() else base.resolve()
    else:
        base = root

    path_warning = None
    yaml_keys = (split, "valid") if split == "val" else (split,)
    for key in yaml_keys:
        raw_entry = cfg.get(key)
        if isinstance(raw_entry, str) and raw_entry.strip():
            entry = Path(raw_entry.strip())
            entry = (base / entry).resolve() if not entry.is_absolute() else entry.resolve()
            within_root = _is_within_root(entry, root)
            if entry.is_dir():
                if not within_root and not allow_external_paths:
                    raise ValueError(
                        f"Split '{split}' ({key}: {raw_entry!r}) resolves outside dataset root "
                        f"'{root}': '{entry}'. Refusing to inspect external directory; "
                        "pass --allow-external-paths to opt in."
                    )
                labels_dir = _derive_labels_dir(entry).resolve()
                if not _is_within_root(labels_dir, root) and not allow_external_paths:
                    raise ValueError(
                        f"Derived labels directory for split '{split}' resolves outside dataset root "
                        f"'{root}': '{labels_dir}'. Pass --allow-external-paths to opt in."
                    )
                return entry, labels_dir, (not within_root), None
            if not within_root:
                path_warning = (
                    f"Ignoring nonexistent external data.yaml path for '{split}' "
                    f"({key}: {raw_entry!r} -> '{entry}'); falling back to internal layout."
                )

    aliases = ("valid", "val") if split == "val" else (split,)
    for alias in aliases:
        rob_imgs = (root / alias / "images").resolve()
        if rob_imgs.is_dir() and _is_within_root(rob_imgs, root):
            return rob_imgs, root / alias / "labels", False, path_warning
        ult_imgs = (root / "images" / alias).resolve()
        if ult_imgs.is_dir() and _is_within_root(ult_imgs, root):
            return ult_imgs, root / "labels" / alias, False, path_warning
    return None, None, False, path_warning


def _validate_yolo_bbox_line(line: str, expected_nc: int | None) -> tuple[str, int | None]:
    """Validate one non-empty YOLO detection label line using rules matching check_dataset_quality.py.

    Returns (status, class_id) where status is one of:
    'valid', 'polygon', 'box_outside_image', 'invalid'.
    """
    parts = line.split()
    if len(parts) != 5:
        if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
            return "polygon", None
        return "invalid", None
    try:
        cid_f = float(parts[0])
        x, y, w, h = map(float, parts[1:])
    except ValueError:
        return "invalid", None

    coords_valid = (
        math.isfinite(cid_f)
        and cid_f.is_integer()
        and cid_f >= 0
        and (expected_nc is None or int(cid_f) < expected_nc)
        and all(math.isfinite(v) for v in (x, y, w, h))
        and (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0)
    )
    if not coords_valid:
        return "invalid", None
    if (
        (x - w / 2.0) < -BBOX_EPS
        or (y - h / 2.0) < -BBOX_EPS
        or (x + w / 2.0) > 1.0 + BBOX_EPS
        or (y + h / 2.0) > 1.0 + BBOX_EPS
    ):
        return "box_outside_image", None
    return "valid", int(cid_f)


def _inspect_split_counts(
    images_dir: Path | None,
    labels_dir: Path | None,
    names: dict[int, str],
    expected_nc: int | None = None,
) -> tuple[dict, list[Path]]:
    gt_counts = {str(names[i]): 0 for i in sorted(names)}
    if expected_nc is None and names:
        expected_nc = len(names)
    if images_dir is None or not images_dir.is_dir():
        return {
            "images_dir": None,
            "labels_dir": None,
            "split_image_count": None,
            "empty_label_negative_image_count": None,
            "missing_label_image_count": None,
            "valid_gt_bbox_count": 0,
            "polygon_rows": 0,
            "box_outside_image_rows": 0,
            "invalid_rows": 0,
            "gt_instance_counts_by_class": gt_counts,
        }, []

    image_paths = sorted(
        p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    labels_by_rel_stem = {}
    if labels_dir is not None and labels_dir.is_dir():
        for lbl_path in labels_dir.rglob("*.txt"):
            if lbl_path.is_file():
                rel_stem = lbl_path.relative_to(labels_dir).with_suffix("").as_posix()
                labels_by_rel_stem[rel_stem] = lbl_path

    negative_paths: list[Path] = []
    missing_label_count = 0
    polygon_rows = 0
    box_outside_image_rows = 0
    invalid_rows = 0
    valid_bbox_count = 0
    raw_counter: Counter[int] = Counter()

    for img_path in image_paths:
        rel_stem = img_path.relative_to(images_dir).with_suffix("").as_posix()
        lbl_path = labels_by_rel_stem.get(rel_stem)
        if lbl_path is None:
            missing_label_count += 1
            continue
        lines = [
            ln.strip()
            for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]
        if not lines:
            negative_paths.append(img_path)
            continue
        for ln in lines:
            status, cid = _validate_yolo_bbox_line(ln, expected_nc=expected_nc)
            if status == "valid" and cid is not None:
                raw_counter[cid] += 1
                valid_bbox_count += 1
            elif status == "polygon":
                polygon_rows += 1
            elif status == "box_outside_image":
                box_outside_image_rows += 1
                invalid_rows += 1
            else:
                invalid_rows += 1

    for cid, count in sorted(raw_counter.items()):
        cls_name = str(names.get(cid, cid))
        gt_counts[cls_name] = count

    return {
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir) if labels_dir is not None else None,
        "split_image_count": len(image_paths),
        "empty_label_negative_image_count": len(negative_paths),
        "missing_label_image_count": missing_label_count,
        "valid_gt_bbox_count": valid_bbox_count,
        "polygon_rows": polygon_rows,
        "box_outside_image_rows": box_outside_image_rows,
        "invalid_rows": invalid_rows,
        "gt_instance_counts_by_class": gt_counts,
    }, negative_paths


def _get_runtime_end2end(model) -> bool | None:
    try:
        layers = getattr(getattr(model, "model", None), "model", None)
        if layers is not None and len(layers) > 0:
            val = getattr(layers[-1], "end2end", None)
            if isinstance(val, bool):
                return val
    except Exception:
        pass
    return None


def _evaluate_hard_negatives(
    model,
    negative_paths: list[Path],
    imgsz: int,
    batch: int,
    conf: float,
    iou: float,
    device: str,
) -> dict:
    if not negative_paths:
        return {
            "evaluated": False,
            "negative_images": 0,
            "negative_images_with_fp": None,
            "hard_negative_fp_rate": None,
            "hard_negative_fp_boxes_total": None,
            "note": "No empty-label background/negative images present in evaluated split.",
        }

    step = max(1, int(batch))
    fp_images = 0
    fp_boxes = 0
    for start in range(0, len(negative_paths), step):
        chunk = [str(p) for p in negative_paths[start : start + step]]
        results = model.predict(
            source=chunk,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            verbose=False,
        )
        for res in results:
            n_boxes = len(res.boxes) if res.boxes is not None else 0
            if n_boxes > 0:
                fp_images += 1
                fp_boxes += n_boxes

    return {
        "evaluated": True,
        "conf": conf,
        "negative_images": len(negative_paths),
        "negative_images_with_fp": fp_images,
        "hard_negative_fp_rate": round(fp_images / len(negative_paths), 4),
        "hard_negative_fp_boxes_total": fp_boxes,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducibly evaluate a YOLO checkpoint and serialize metrics to JSON."
    )
    parser.add_argument("--weights", required=True, type=Path, help="Path to .pt checkpoint.")
    parser.add_argument("--data", required=True, type=Path, help="Path to dataset data.yaml.")
    parser.add_argument(
        "--split",
        default="test",
        choices=("val", "test"),
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size.")
    parser.add_argument("--batch", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Explicit confidence threshold for operating-point confusion matrix and plots.",
    )
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--device", default="cpu", help="Device ('cpu', '0', etc.).")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/phase2b_eval"),
        help="Output project folder for Ultralytics plots.",
    )
    parser.add_argument("--name", default="eval_run", help="Run subdirectory name.")
    parser.add_argument(
        "--output-json",
        required=True,
        type=Path,
        help="Destination path for JSON evaluation report.",
    )
    parser.add_argument(
        "--allow-external-paths",
        action="store_true",
        help=(
            "Allow data.yaml split paths that resolve outside the data.yaml directory "
            "(disabled by default to avoid silently reading unrelated sibling directories)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.weights.is_file():
        print(f"ERROR: weights file not found: {args.weights}", file=sys.stderr)
        return 2
    if not args.data.is_file():
        print(f"ERROR: data YAML not found: {args.data}", file=sys.stderr)
        return 2
    if not math.isfinite(args.conf) or not 0.0 <= args.conf <= 1.0:
        print(f"ERROR: --conf must be finite and in [0.0, 1.0], got {args.conf}", file=sys.stderr)
        return 2

    import torch
    import ultralytics
    from ultralytics import YOLO

    # NOTE: weights_only=False is required by Ultralytics .pt checkpoints.
    # Only run this script on trusted project model weights.
    try:
        ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"ERROR: failed to load checkpoint {args.weights}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(ckpt, dict):
        print(
            f"ERROR: unsupported checkpoint format in {args.weights}: expected dict, got {type(ckpt).__name__}",
            file=sys.stderr,
        )
        return 2

    ckpt_model = ckpt.get("model")
    model_yaml = getattr(ckpt_model, "yaml", {}) or {}
    layers = getattr(ckpt_model, "model", None)
    head_private_end2end = layers[-1].__dict__.get("_end2end") if layers else None

    model = YOLO(str(args.weights))
    runtime_end2end = _get_runtime_end2end(model)
    names = dict(model.names) if isinstance(model.names, dict) else dict(enumerate(model.names))

    try:
        images_dir, labels_dir, is_external, path_warning = _resolve_split_dirs(
            args.data,
            args.split,
            allow_external_paths=args.allow_external_paths,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    split_counts, negative_paths = _inspect_split_counts(
        images_dir,
        labels_dir,
        names,
        expected_nc=len(names) if names else None,
    )
    split_counts["external_path"] = is_external
    split_counts["path_warning"] = path_warning
    gt_counts = split_counts["gt_instance_counts_by_class"]

    # Disable plots on the conf=0.001 full-curve mAP pass to avoid emitting
    # misleading high-FP low-confidence confusion matrices.
    metrics_map = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=0.001,
        iou=args.iou,
        device=args.device,
        plots=False,
        project=str(args.project),
        name=f"{args.name}_map",
        exist_ok=True,
    )

    metrics_op = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        plots=True,
        project=str(args.project),
        name=f"{args.name}_conf_{args.conf:.2f}",
        exist_ok=True,
    )

    hard_neg_report = _evaluate_hard_negatives(
        model,
        negative_paths,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )

    ap_indices = {
        int(cls_id): idx for idx, cls_id in enumerate(getattr(metrics_map.box, "ap_class_index", []))
    }
    class_metrics_map = {}
    for cls_id in sorted(names):
        cls_name = str(names[cls_id])
        if cls_id in ap_indices:
            p_val, r_val, ap50_val, ap_val = metrics_map.box.class_result(ap_indices[cls_id])
            class_metrics_map[cls_name] = {
                "status": "evaluated",
                "gt_instances": gt_counts.get(cls_name),
                "precision": round(float(p_val), 4),
                "recall": round(float(r_val), 4),
                "mAP50": round(float(ap50_val), 4),
                "mAP50_95": round(float(ap_val), 4),
            }
        else:
            class_metrics_map[cls_name] = {
                "status": "no_gt_instances",
                "gt_instances": gt_counts.get(cls_name, 0),
                "precision": None,
                "recall": None,
                "mAP50": None,
                "mAP50_95": None,
            }

    cm_matrix = None
    if getattr(metrics_op, "confusion_matrix", None) is not None:
        raw_matrix = getattr(metrics_op.confusion_matrix, "matrix", None)
        if raw_matrix is not None:
            cm_matrix = raw_matrix.tolist()

    repo_root = Path(__file__).resolve().parent.parent
    git_commit, git_dirty = _get_git_info(repo_root)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "ultralytics": ultralytics.__version__,
            "cuda_available": torch.cuda.is_available(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        },
        "checkpoint": {
            "path": str(args.weights),
            "sha256": sha256_file(args.weights),
            "size_bytes": args.weights.stat().st_size,
            "checkpoint_ultralytics_version": ckpt.get("version"),
            "yaml_file": model_yaml.get("yaml_file"),
            "yaml_end2end": model_yaml.get("end2end"),
            "checkpoint_private_end2end": head_private_end2end,
            "runtime_model_end2end": runtime_end2end,
            "names": names,
        },
        "evaluation_config": {
            "data_yaml": str(args.data),
            "data_yaml_sha256": sha256_file(args.data),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "iou": args.iou,
            "map_conf": 0.001,
            "map_plots_enabled": False,
            "operating_conf": args.conf,
            "operating_plots_enabled": True,
            "device": args.device,
        },
        "split_counts": split_counts,
        "standard_map_metrics_conf_0_001": {
            "precision": round(float(metrics_map.box.mp), 4),
            "recall": round(float(metrics_map.box.mr), 4),
            "mAP50": round(float(metrics_map.box.map50), 4),
            "mAP50_95": round(float(metrics_map.box.map), 4),
            "class_metrics": class_metrics_map,
            "speed_ms_per_image": {k: round(float(v), 3) for k, v in metrics_map.speed.items()},
            "note": "Computed at conf=0.001 over the full PR curve with plots disabled to avoid misleading low-conf confusion matrices.",
        },
        "operating_point_metrics": {
            "conf": args.conf,
            "precision": round(float(metrics_op.box.mp), 4),
            "recall": round(float(metrics_op.box.mr), 4),
            "truncated_mAP50_at_conf": round(float(metrics_op.box.map50), 4),
            "truncated_mAP50_95_at_conf": round(float(metrics_op.box.map), 4),
            "confusion_matrix_labels": [names[i] for i in sorted(names)] + ["background"],
            "confusion_matrix_pred_by_true": cm_matrix,
            "note": (
                "Precision, recall, and confusion matrix reflect the explicit operating threshold "
                f"conf={args.conf}. truncated_mAP* values are NOT full-curve PR mAP; use "
                "standard_map_metrics_conf_0_001 for standard mAP comparisons."
            ),
        },
        "hard_negative_evaluation": hard_neg_report,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved reproducible evaluation report: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
