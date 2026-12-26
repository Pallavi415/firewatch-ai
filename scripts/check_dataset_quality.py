"""Phase 2B read-only dataset quality and leakage-risk checker.

Inspects a YOLO detection dataset directory WITHOUT modifying, deleting, or
relabeling any files. Flags:
  - Missing/orphan image and label pairs (supporting nested subdirs and
    duplicate stems with different extensions)
  - Empty (background / negative) label file counts
  - Corrupt or unreadable images (when dHash/image decode is enabled)
  - Non-5-value (polygon/malformed) annotation rows, out-of-range coordinates,
    and bounding boxes extending outside image boundaries ([0, 1])
  - Class distribution and imbalance across train/val/test splits
  - Exact SHA-256 duplicate images within and across splits
  - Base-stem overlaps across splits (stripping only image-extension tokens
    before Roboflow `.rf.<hash>` suffixes to avoid false collisions)
  - Perceptual difference-hash (dHash) exact and Hamming-distance near-duplicate
    clusters across splits

Example:
    python scripts/check_dataset_quality.py \
        --dataset-dir path/to/fire_smoke_dataset \
        --dhash-threshold 4 \
        --fail-on-issues \
        --output-json reports/dataset_quality_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Match only known image-extension tokens before `.rf.<hash>` so numbered stems
# like `cat_01.rf.<hex>` and `cat_02.rf.<hex>` are NOT collapsed to `cat`.
ROBOFLOW_SUFFIX_RE = re.compile(
    r"(?:_(?:jpg|jpeg|png|webp|bmp))+\.rf\.[0-9a-fA-F]{16,}$",
    re.IGNORECASE,
)
DEFAULT_DHASH_THRESHOLD = 4
BBOX_EPS = 1e-6


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_base_stem(filename_stem: str) -> str:
    """Strip Roboflow image-extension + `.rf.<hash>` suffix to surface exported copies."""
    cleaned = ROBOFLOW_SUFFIX_RE.sub("", filename_stem)
    return cleaned.lower()


def _open_pil_image(path: Path):
    """Open an image with unpatched PIL.Image.open when Ultralytics is already imported.

    Ultralytics monkey-patches PIL.Image.open to call check_requirements("pi-heif")
    on decode failure, which triggers AutoUpdate attempts on corrupt files.
    We stay completely independent of Ultralytics imports and never mutate global
    update settings or PIL.Image.open.
    """
    from PIL import Image

    if getattr(Image.open, "__module__", "") == "ultralytics.utils.patches":
        patches_mod = sys.modules.get("ultralytics.utils.patches")
        raw_open = getattr(patches_mod, "_image_open", None)
        if callable(raw_open):
            return raw_open(path)
    return Image.open(path)


def compute_dhash(path: Path, hash_size: int = 8) -> tuple[str | None, int | None, str | None]:
    """Compute a stdlib+Pillow difference hash, returning (hex_hash, int_hash, error)."""
    try:
        if path.stat().st_size == 0:
            return None, None, "EmptyImageError: 0-byte image file"

        from PIL import Image

        with _open_pil_image(path) as img:
            gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            pixels = list(gray.getdata())
        bits = []
        width = hash_size + 1
        for row in range(hash_size):
            offset = row * width
            for col in range(hash_size):
                bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
        val = int("".join(bits), 2)
        return f"{val:0{hash_size * hash_size // 4}x}", val, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _bit_buckets(value: int, num_bits: int, num_buckets: int) -> list[tuple[int, int]]:
    """Split an integer hash into `num_buckets` disjoint bit slices (pigeonhole index)."""
    base, rem = divmod(num_bits, num_buckets)
    buckets = []
    shift = 0
    for idx in range(num_buckets):
        width = base + (1 if idx < rem else 0)
        mask = (1 << width) - 1
        buckets.append((idx, (value >> shift) & mask))
        shift += width
    return buckets


def _cluster_near_dhashes(
    dhash_int_to_locations: dict[int, list[str]],
    threshold: int,
    num_bits: int = 64,
) -> tuple[list[dict], list[dict]]:
    """Cluster unique dHash values within Hamming distance <= threshold using exact pigeonhole indexing."""
    unique_hashes = sorted(dhash_int_to_locations)
    parent = {h: h for h in unique_hashes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if threshold > 0 and len(unique_hashes) > 1:
        num_buckets = threshold + 1
        bucket_map: dict[tuple[int, int], list[int]] = defaultdict(list)
        for h in unique_hashes:
            for bkey in _bit_buckets(h, num_bits, num_buckets):
                bucket_map[bkey].append(h)

        seen_pairs: set[tuple[int, int]] = set()
        for members in bucket_map.values():
            if len(members) < 2:
                continue
            for i, ha in enumerate(members):
                for hb in members[i + 1 :]:
                    pair = (ha, hb) if ha < hb else (hb, ha)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    if (ha ^ hb).bit_count() <= threshold:
                        union(ha, hb)

    clusters: dict[int, list[int]] = defaultdict(list)
    for h in unique_hashes:
        clusters[find(h)].append(h)

    all_groups = []
    cross_split_groups = []
    for hashes in clusters.values():
        locations = sorted(loc for h in hashes for loc in dhash_int_to_locations[h])
        if len(locations) < 2:
            continue
        # Track the minimum Hamming distance between items from different splits (when applicable).
        min_cross_dist = None
        split_hashes = []
        for h in hashes:
            for loc in dhash_int_to_locations[h]:
                split_hashes.append((loc.split("/", 1)[0], h))
        splits_present = {s for s, _ in split_hashes}
        if len(splits_present) > 1:
            for i, (sa, ha) in enumerate(split_hashes):
                for sb, hb in split_hashes[i + 1 :]:
                    if sa != sb:
                        dist = (ha ^ hb).bit_count()
                        if min_cross_dist is None or dist < min_cross_dist:
                            min_cross_dist = dist

        group_info = {
            "locations": locations,
            "unique_hashes": len(hashes),
            "min_cross_split_hamming": min_cross_dist,
        }
        all_groups.append(group_info)
        if len(splits_present) > 1:
            cross_split_groups.append(group_info)

    return all_groups, cross_split_groups


def _derive_labels_dir(images_dir: Path) -> Path:
    """Derive a YOLO labels directory by replacing the last `images` path segment."""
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
    dataset_dir: Path,
    cfg: dict,
    yaml_path: Path,
    canonical: str,
    aliases: tuple[str, ...],
    allow_external_paths: bool = False,
) -> tuple[Path | None, Path | None, str | None, bool, str | None]:
    """Resolve (images_dir, labels_dir, folder_label, is_external, path_warning).

    By default, refuses to silently inspect any existing directory that escapes
    `dataset_dir` (for example Roboflow's `train: ../train/images` hitting an
    unrelated sibling folder). Pass `allow_external_paths=True` to opt in.
    """
    dataset_root = dataset_dir.resolve()
    yaml_keys = (canonical, "valid") if canonical == "val" else (canonical,)
    raw_base = cfg.get("path")
    if raw_base:
        base_path = Path(str(raw_base))
        if not base_path.is_absolute():
            base_path = (yaml_path.parent / base_path).resolve()
        else:
            base_path = base_path.resolve()
    else:
        base_path = dataset_root

    path_warning = None
    for key in yaml_keys:
        raw_entry = cfg.get(key)
        if isinstance(raw_entry, str) and raw_entry.strip():
            entry_path = Path(raw_entry.strip())
            if not entry_path.is_absolute():
                entry_path = (base_path / entry_path).resolve()
            else:
                entry_path = entry_path.resolve()
            within_root = _is_within_root(entry_path, dataset_root)

            if entry_path.is_dir():
                if not within_root and not allow_external_paths:
                    raise ValueError(
                        f"Split '{canonical}' ({key}: {raw_entry!r}) resolves outside dataset root "
                        f"'{dataset_root}': '{entry_path}'. Refusing to inspect external directory; "
                        "pass --allow-external-paths to opt in."
                    )
                labels_dir = _derive_labels_dir(entry_path).resolve()
                if not _is_within_root(labels_dir, dataset_root) and not allow_external_paths:
                    raise ValueError(
                        f"Derived labels directory for split '{canonical}' resolves outside dataset root "
                        f"'{dataset_root}': '{labels_dir}'. Pass --allow-external-paths to opt in."
                    )
                try:
                    folder_label = entry_path.relative_to(dataset_root).as_posix()
                except ValueError:
                    folder_label = str(entry_path)
                return entry_path, labels_dir, folder_label, (not within_root), None
            if not within_root:
                path_warning = (
                    f"Ignoring nonexistent external data.yaml path for '{canonical}' "
                    f"({key}: {raw_entry!r} -> '{entry_path}'); falling back to internal layout."
                )

    # Fallback: Roboflow layout (`<alias>/images`) or Ultralytics layout (`images/<alias>`).
    for alias in aliases:
        split_root = (dataset_root / alias).resolve()
        if split_root.is_dir() and _is_within_root(split_root, dataset_root):
            return split_root / "images", split_root / "labels", split_root.name, False, path_warning
        ultralytics_imgs = (dataset_root / "images" / alias).resolve()
        if ultralytics_imgs.is_dir() and _is_within_root(ultralytics_imgs, dataset_root):
            return ultralytics_imgs, dataset_root / "labels" / alias, f"images/{alias}", False, path_warning

    return None, None, None, False, path_warning


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only YOLO dataset quality, balance, and cross-split leakage checker."
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        type=Path,
        help="Dataset root containing data.yaml or train/valid(or val)/test.",
    )
    parser.add_argument(
        "--nc",
        type=int,
        default=None,
        help="Expected number of classes (read from data.yaml if omitted).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON report output path.")
    parser.add_argument(
        "--skip-dhash",
        action="store_true",
        help="Skip perceptual dHash calculation and image decode checks (faster on very large datasets).",
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=DEFAULT_DHASH_THRESHOLD,
        help=(
            "Max 64-bit dHash Hamming distance for near-duplicate clustering (0-16, default: 4). "
            "0 = exact dHash only; 1-4 = tight near-duplicates (low false-positive risk); "
            "5-10 = looser (higher false-positive risk on uniform/flat images)."
        ),
    )
    parser.add_argument(
        "--fail-on-issues",
        action="store_true",
        help="Return exit code 1 if corrupt images, invalid/polygon labels, missing/orphan pairs, duplicate stems, or cross-split leaks are detected.",
    )
    parser.add_argument(
        "--allow-external-paths",
        action="store_true",
        help=(
            "Allow data.yaml split paths that resolve outside --dataset-dir "
            "(disabled by default to avoid silently auditing unrelated sibling directories)."
        ),
    )
    return parser.parse_args(argv)


def audit_dataset(
    dataset_dir: Path,
    expected_nc: int | None = None,
    skip_dhash: bool = False,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
    allow_external_paths: bool = False,
) -> dict:
    if not 0 <= dhash_threshold <= 16:
        raise ValueError(f"dhash_threshold must be between 0 and 16, got {dhash_threshold}.")

    names: dict[int, str] = {}
    cfg: dict = {}
    yaml_path = dataset_dir / "data.yaml"
    if yaml_path.is_file():
        import yaml

        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        raw_names = cfg.get("names", {})
        if isinstance(raw_names, list):
            names = dict(enumerate(raw_names))
        elif isinstance(raw_names, dict):
            names = {int(k): str(v) for k, v in raw_names.items()}
        if expected_nc is None and cfg.get("nc") is not None:
            expected_nc = int(cfg["nc"])

    split_aliases = {"train": ("train",), "val": ("valid", "val"), "test": ("test",)}
    splits_report: dict[str, dict] = {}
    sha_to_locations: dict[str, list[str]] = defaultdict(list)
    dhash_hex_to_locations: dict[str, list[str]] = defaultdict(list)
    dhash_int_to_locations: dict[int, list[str]] = defaultdict(list)
    base_stem_to_splits: dict[str, set[str]] = defaultdict(set)

    total_corrupt_images = 0
    total_invalid_rows = 0
    total_polygon_rows = 0
    total_missing_labels = 0
    total_orphan_labels = 0
    total_dup_stem_groups = 0

    for canonical, aliases in split_aliases.items():
        img_dir, lbl_dir, folder_label, is_external, path_warning = _resolve_split_dirs(
            dataset_dir,
            cfg,
            yaml_path,
            canonical,
            aliases,
            allow_external_paths=allow_external_paths,
        )
        if img_dir is None or not img_dir.is_dir():
            splits_report[canonical] = {"exists": False}
            if path_warning:
                splits_report[canonical]["path_warning"] = path_warning
            continue

        image_paths = sorted(
            p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        images_by_rel_stem: dict[str, list[Path]] = defaultdict(list)
        for img_path in image_paths:
            rel_stem = img_path.relative_to(img_dir).with_suffix("").as_posix()
            images_by_rel_stem[rel_stem].append(img_path)

        dup_stem_groups = [
            sorted(p.relative_to(img_dir).as_posix() for p in paths)
            for paths in images_by_rel_stem.values()
            if len(paths) > 1
        ]

        label_paths = sorted(
            p for p in (lbl_dir.rglob("*.txt") if lbl_dir and lbl_dir.is_dir() else []) if p.is_file()
        )
        labels_by_rel_stem = {
            p.relative_to(lbl_dir).with_suffix("").as_posix(): p for p in label_paths
        }

        class_counts: Counter[str] = Counter()
        empty_labels = 0
        polygon_rows = 0
        invalid_rows = 0
        box_outside_image_rows = 0
        corrupt_images: list[dict[str, str]] = []

        for img_path in image_paths:
            rel_from_dir = img_path.relative_to(img_dir).as_posix()
            rel = f"{canonical}/{rel_from_dir}"
            sha_to_locations[sha256_file(img_path)].append(rel)
            base_stem_to_splits[normalize_base_stem(img_path.stem)].add(canonical)
            if not skip_dhash:
                dh_hex, dh_int, err = compute_dhash(img_path)
                if err is not None:
                    corrupt_images.append({"file": rel_from_dir, "error": err})
                elif dh_hex is not None and dh_int is not None:
                    dhash_hex_to_locations[dh_hex].append(rel)
                    dhash_int_to_locations[dh_int].append(rel)

        for lbl_path in label_paths:
            lines = [
                line.strip()
                for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ]
            if not lines:
                empty_labels += 1
                continue
            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                        polygon_rows += 1
                    else:
                        invalid_rows += 1
                    continue
                try:
                    cid_f = float(parts[0])
                    x, y, w, h = map(float, parts[1:])
                    coords_valid = (
                        cid_f.is_integer()
                        and cid_f >= 0
                        and (expected_nc is None or int(cid_f) < expected_nc)
                        and all(math.isfinite(v) for v in (x, y, w, h))
                        and (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0)
                    )
                    if not coords_valid:
                        invalid_rows += 1
                    elif (
                        (x - w / 2.0) < -BBOX_EPS
                        or (y - h / 2.0) < -BBOX_EPS
                        or (x + w / 2.0) > 1.0 + BBOX_EPS
                        or (y + h / 2.0) > 1.0 + BBOX_EPS
                    ):
                        box_outside_image_rows += 1
                        invalid_rows += 1
                    else:
                        cid = int(cid_f)
                        class_counts[names.get(cid, str(cid))] += 1
                except ValueError:
                    invalid_rows += 1

        total_boxes = sum(class_counts.values())
        class_ratios = (
            {k: round(v / total_boxes, 4) for k, v in sorted(class_counts.items())}
            if total_boxes
            else {}
        )
        missing_labels = len(set(images_by_rel_stem) - set(labels_by_rel_stem))
        orphan_labels = len(set(labels_by_rel_stem) - set(images_by_rel_stem))

        total_corrupt_images += len(corrupt_images)
        total_invalid_rows += invalid_rows
        total_polygon_rows += polygon_rows
        total_missing_labels += missing_labels
        total_orphan_labels += orphan_labels
        total_dup_stem_groups += len(dup_stem_groups)

        splits_report[canonical] = {
            "exists": True,
            "folder": folder_label,
            "external_path": is_external,
            "path_warning": path_warning,
            "images_dir": str(img_dir),
            "labels_dir": str(lbl_dir) if lbl_dir is not None else None,
            "images": len(image_paths),
            "unique_image_stems": len(images_by_rel_stem),
            "duplicate_stem_groups_count": len(dup_stem_groups),
            "duplicate_stem_samples": dup_stem_groups[:25],
            "corrupt_images_count": len(corrupt_images),
            "corrupt_images": corrupt_images[:50],
            "image_decode_checked": not skip_dhash,
            "labels": len(label_paths),
            "missing_labels": missing_labels,
            "orphan_labels": orphan_labels,
            "empty_background_labels": empty_labels,
            "polygon_rows": polygon_rows,
            "box_outside_image_rows": box_outside_image_rows,
            "invalid_rows": invalid_rows,
            "valid_bbox_rows": total_boxes,
            "class_counts": dict(sorted(class_counts.items())),
            "class_ratios": class_ratios,
        }

    exact_dup_groups = [locs for locs in sha_to_locations.values() if len(locs) > 1]
    cross_split_exact_dups = [
        locs for locs in exact_dup_groups if len({loc.split("/", 1)[0] for loc in locs}) > 1
    ]
    dhash_dup_groups = [locs for locs in dhash_hex_to_locations.values() if len(locs) > 1] if not skip_dhash else []
    cross_split_dhash_dups = [
        locs for locs in dhash_dup_groups if len({loc.split("/", 1)[0] for loc in locs}) > 1
    ]
    near_dup_groups, cross_split_near_dups = (
        _cluster_near_dhashes(dhash_int_to_locations, dhash_threshold)
        if not skip_dhash
        else ([], [])
    )
    cross_split_base_stems = sorted(
        stem for stem, split_set in base_stem_to_splits.items() if len(split_set) > 1
    )

    failing_checks = []
    if total_corrupt_images > 0:
        failing_checks.append(f"corrupt_images={total_corrupt_images}")
    if total_invalid_rows > 0:
        failing_checks.append(f"invalid_rows={total_invalid_rows}")
    if total_polygon_rows > 0:
        failing_checks.append(f"polygon_rows={total_polygon_rows}")
    if total_missing_labels > 0:
        failing_checks.append(f"missing_labels={total_missing_labels}")
    if total_orphan_labels > 0:
        failing_checks.append(f"orphan_labels={total_orphan_labels}")
    if total_dup_stem_groups > 0:
        failing_checks.append(f"duplicate_stem_groups={total_dup_stem_groups}")
    if cross_split_exact_dups:
        failing_checks.append(f"exact_dup_cross_split={len(cross_split_exact_dups)}")
    if cross_split_near_dups:
        failing_checks.append(f"dhash_near_dup_cross_split={len(cross_split_near_dups)}")
    if cross_split_base_stems:
        failing_checks.append(f"base_stem_cross_split={len(cross_split_base_stems)}")

    return {
        "dataset_dir": str(dataset_dir),
        "read_only": True,
        "yaml_present": yaml_path.is_file(),
        "expected_nc": expected_nc,
        "class_names": names,
        "splits": splits_report,
        "summary": {
            "corrupt_images_total": total_corrupt_images,
            "invalid_rows_total": total_invalid_rows,
            "polygon_rows_total": total_polygon_rows,
            "missing_labels_total": total_missing_labels,
            "orphan_labels_total": total_orphan_labels,
            "duplicate_stem_groups_total": total_dup_stem_groups,
            "has_issues": bool(failing_checks),
            "failing_checks": failing_checks,
        },
        "leakage_and_duplicates": {
            "exact_duplicate_groups_total": len(exact_dup_groups),
            "exact_duplicate_groups_cross_split": len(cross_split_exact_dups),
            "exact_duplicate_samples_cross_split": cross_split_exact_dups[:25],
            "dhash_computed": not skip_dhash,
            "dhash_near_dup_threshold": dhash_threshold,
            "dhash_exact_collision_groups_total": len(dhash_dup_groups),
            "dhash_exact_collision_groups_cross_split": len(cross_split_dhash_dups),
            "dhash_collision_samples_cross_split": cross_split_dhash_dups[:25],
            "dhash_near_dup_groups_total": len(near_dup_groups),
            "dhash_near_dup_groups_cross_split": len(cross_split_near_dups),
            "dhash_near_dup_samples_cross_split": cross_split_near_dups[:25],
            "base_stem_cross_split_count": len(cross_split_base_stems),
            "base_stem_cross_split_samples": cross_split_base_stems[:50],
            "dhash_threshold_note": (
                "Default threshold 4/64 bits catches minor edits (e.g., 1-pixel edits, re-encoding) "
                "with low false-positive risk on natural scenes. Uniform/solid-color images produce "
                "similar low-gradient hashes and should always be reviewed manually before removal."
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dataset_dir.is_dir():
        print(f"ERROR: dataset directory not found: {args.dataset_dir}", file=sys.stderr)
        return 2
    if not 0 <= args.dhash_threshold <= 16:
        print(f"ERROR: --dhash-threshold must be between 0 and 16, got {args.dhash_threshold}", file=sys.stderr)
        return 2

    try:
        report = audit_dataset(
            args.dataset_dir,
            expected_nc=args.nc,
            skip_dhash=args.skip_dhash,
            dhash_threshold=args.dhash_threshold,
            allow_external_paths=args.allow_external_paths,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
        print(f"Saved dataset quality report: {args.output_json}")
    else:
        print(rendered)

    if args.fail_on_issues and report["summary"]["has_issues"]:
        print(
            "Dataset quality issues detected: " + ", ".join(report["summary"]["failing_checks"]),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
