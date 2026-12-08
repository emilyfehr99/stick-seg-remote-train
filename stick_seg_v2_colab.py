#!/usr/bin/env python3
"""Colab T4 free stick-seg v2: better teacher + filters + hard-negs + stronger student.

Automates (no Mac GPU, no Roboflow credits, no Gemini):
  1. SAM2 teacher (falls back to MobileSAM) + classical ice refine
  2. Quality filter (tiny / blob / low box-overlap masks dropped)
  3. Hard-negative backgrounds (frames with players but no stick boxes)
  4. Train yolov8s-seg @640, copy-paste, AMP, cache
  5. Stick-only detect fine-tune (yolov8s) from the same boxes

Cannot automate: human mask review / gold human val.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import SAM, YOLO

ROOT = Path("/content/stick_seg_v2")
BOX_DS = ROOT / "box_dataset"  # train|valid|test/{images,labels}
OUT = ROOT / "seg_dataset"
STICK_CLS = 3  # goalkeeper, player, puck, stick_blade
SEED = 0
random.seed(SEED)
np.random.seed(SEED)


def yolo_box_to_xyxy(cx, cy, bw, bh, w, h):
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    return [
        float(np.clip(x1, 0, w - 1)),
        float(np.clip(y1, 0, h - 1)),
        float(np.clip(x2, 0, w - 1)),
        float(np.clip(y2, 0, h - 1)),
    ]


def classical_stick_refine(bgr: np.ndarray, box_xyxy: list[float], sam_mask: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    pad = int(0.15 * max(x2 - x1, y2 - y1, 8))
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    roi = bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return sam_mask
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thr = np.percentile(gray, 35)
    dark = (gray < thr).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    full = np.zeros((h, w), dtype=np.uint8)
    full[y1:y2, x1:x2] = dark
    if sam_mask is not None and sam_mask.any():
        dil = cv2.dilate(sam_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
        fused = ((full > 0) & (dil > 0)).astype(np.uint8)
        if fused.sum() >= 0.25 * max(int(sam_mask.sum()), 1):
            return fused
        return sam_mask.astype(np.uint8)
    return full


def mask_quality_ok(mask: np.ndarray, box_xyxy: list[float], min_area: int = 40) -> bool:
    """Drop tiny, blob-like, or poorly aligned masks."""
    area = int(mask.sum())
    if area < min_area:
        return False
    ys, xs = np.where(mask > 0)
    if len(xs) < 5:
        return False
    mw, mh = float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)
    # sticks are elongated; reject near-square blobs
    aspect = max(mw, mh) / max(min(mw, mh), 1.0)
    if aspect < 1.6 and area > 800:
        return False
    x1, y1, x2, y2 = box_xyxy
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    box_area = bw * bh
    # mask should cover a meaningful fraction of the stick box, not the whole rink
    if area > 2.5 * box_area:
        return False
    if area < 0.05 * box_area:
        return False
    return True


def mask_to_yolo_seg_polys(mask: np.ndarray, min_area: int = 20) -> list[list[float]]:
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area or len(c) < 3:
            continue
        eps = 0.002 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True)
        if len(c) < 3:
            continue
        flat: list[float] = []
        for p in c.reshape(-1, 2):
            flat.append(float(p[0] / w))
            flat.append(float(p[1] / h))
        polys.append(flat)
    return polys


def parse_labels(lab_path: Path):
    sticks, others = [], []
    if not lab_path.exists() or lab_path.name.startswith("._"):
        return sticks, others
    try:
        text = lab_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return sticks, others
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            box = tuple(map(float, parts[1:5]))
        except ValueError:
            continue
        if cls == STICK_CLS:
            sticks.append(box)
        else:
            others.append((cls, box))
    return sticks, others


def load_sam():
    """Prefer SAM2-B; fall back to MobileSAM if download/load fails."""
    for name in ("sam2_b.pt", "mobile_sam.pt"):
        try:
            print(f"loading teacher {name}", flush=True)
            m = SAM(name)
            # smoke one tiny forward path by accessing model
            _ = m.model
            print(f"teacher ready: {name}", flush=True)
            return m, name
        except Exception as e:
            print(f"teacher {name} failed: {e}", flush=True)
    raise RuntimeError("No SAM teacher available")


def bootstrap_split(sam, src_img: Path, src_lab: Path, dst_img: Path, dst_lab: Path, hardneg_budget: int):
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lab.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        p
        for p in src_img.glob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and not p.name.startswith("._")
    )
    n_img = n_stick = n_drop = n_hard = 0
    hardneg_candidates = []

    for idx, img_path in enumerate(paths, 1):
        sticks, others = parse_labels(src_lab / f"{img_path.stem}.txt")
        if not sticks:
            if others:
                hardneg_candidates.append(img_path)
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        xyxy = [yolo_box_to_xyxy(cx, cy, bw, bh, w, h) for cx, cy, bw, bh in sticks]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pred = sam(rgb, bboxes=np.asarray(xyxy, dtype=np.float32), verbose=False)
        masks = None
        if pred and getattr(pred[0], "masks", None) is not None:
            masks = pred[0].masks.data.cpu().numpy()
        seg_lines: list[str] = []
        for i, box in enumerate(xyxy):
            if masks is not None and i < len(masks):
                m = (masks[i] > 0.5).astype(np.uint8)
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                m = np.zeros((h, w), dtype=np.uint8)
            m = classical_stick_refine(bgr, box, m)
            if not mask_quality_ok(m, box):
                n_drop += 1
                continue
            for poly in mask_to_yolo_seg_polys(m):
                seg_lines.append("0 " + " ".join(f"{v:.6f}" for v in poly))
                n_stick += 1
        if not seg_lines:
            continue
        shutil.copy2(img_path, dst_img / img_path.name)
        (dst_lab / f"{img_path.stem}.txt").write_text("\n".join(seg_lines) + "\n")
        n_img += 1
        if idx % 50 == 0 or idx == len(paths):
            print(
                f"  [{idx}/{len(paths)}] wrote={n_img} sticks={n_stick} dropped={n_drop} hardneg_pool={len(hardneg_candidates)}",
                flush=True,
            )

    # hard negatives: copy as empty-label backgrounds (helps false sticks)
    random.shuffle(hardneg_candidates)
    for img_path in hardneg_candidates[:hardneg_budget]:
        shutil.copy2(img_path, dst_img / img_path.name)
        (dst_lab / f"{img_path.stem}.txt").write_text("")  # background
        n_hard += 1
    return {"images": n_img, "sticks": n_stick, "dropped": n_drop, "hardneg": n_hard}


def write_seg_yaml(out: Path) -> Path:
    p = out / "data.yaml"
    p.write_text(
        f"path: {out}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names: ['stick']\n"
    )
    return p


def write_det_yaml(out: Path, box_ds: Path) -> Path:
    """Stick-only detection yaml pointing at converted labels."""
    det = out / "det_stick"
    for split_src, split_dst in (("train", "train"), ("valid", "val"), ("test", "test")):
        src_img = box_ds / split_src / "images"
        src_lab = box_ds / split_src / "labels"
        if not src_img.exists():
            continue
        di = det / "images" / split_dst
        dl = det / "labels" / split_dst
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        for img in src_img.glob("*"):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            sticks, _ = parse_labels(src_lab / f"{img.stem}.txt")
            if not sticks:
                continue
            shutil.copy2(img, di / img.name)
            lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in sticks]
            (dl / f"{img.stem}.txt").write_text("\n".join(lines) + "\n")
    p = det / "data.yaml"
    p.write_text(
        f"path: {det}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names: ['stick_blade']\n"
    )
    return p


def main():
    assert torch.cuda.is_available(), "Need Colab T4 GPU"
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    assert BOX_DS.exists(), BOX_DS

    sam, teacher_name = load_sam()
    stats = {"teacher": teacher_name}
    # hardneg budgets: ~15% of stick images per split
    budgets = {"train": 120, "valid": 30, "test": 15}
    for split in ("train", "valid", "test"):
        src_img = BOX_DS / split / "images"
        src_lab = BOX_DS / split / "labels"
        if not src_img.exists():
            continue
        dst_split = "val" if split == "valid" else split
        print("bootstrap", split, flush=True)
        s = bootstrap_split(
            sam,
            src_img,
            src_lab,
            OUT / "images" / dst_split,
            OUT / "labels" / dst_split,
            hardneg_budget=budgets.get(split, 0),
        )
        stats[split] = s
        print(split, s, flush=True)

    seg_yaml = write_seg_yaml(OUT)
    det_yaml = write_det_yaml(ROOT, BOX_DS)
    (ROOT / "v2_stats.json").write_text(json.dumps(stats, indent=2))

    # --- stronger seg student ---
    print("train yolov8s-seg", flush=True)
    seg = YOLO("yolov8s-seg.pt")
    # T4 15GB: batch 10 @640 usually fits with AMP; drop if OOM
    batch = 10
    try:
        seg.train(
            data=str(seg_yaml),
            epochs=40,
            imgsz=640,
            device=0,
            project=str(ROOT / "runs"),
            name="stick_seg_v2",
            exist_ok=True,
            patience=12,
            batch=batch,
            workers=2,
            amp=True,
            cache=True,
            plots=False,
            copy_paste=0.35,
            close_mosaic=8,
            degrees=5.0,
            shear=2.0,
            mixup=0.05,
        )
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        print("OOM at batch", batch, "retry batch=6", flush=True)
        torch.cuda.empty_cache()
        seg = YOLO("yolov8s-seg.pt")
        seg.train(
            data=str(seg_yaml),
            epochs=40,
            imgsz=640,
            device=0,
            project=str(ROOT / "runs"),
            name="stick_seg_v2",
            exist_ok=True,
            patience=12,
            batch=6,
            workers=2,
            amp=True,
            cache=True,
            plots=False,
            copy_paste=0.35,
            close_mosaic=8,
            degrees=5.0,
            shear=2.0,
            mixup=0.05,
        )

    best_seg = ROOT / "runs" / "stick_seg_v2" / "weights" / "best.pt"
    final_seg = ROOT / "stick_seg_v2.pt"
    if best_seg.exists():
        shutil.copy2(best_seg, final_seg)
        print("Wrote", final_seg, final_seg.stat().st_size, flush=True)

    # --- stick-only detect (Roboflow-side free improvement) ---
    print("train stick-only detect yolov8s", flush=True)
    det = YOLO("yolov8s.pt")
    try:
        det.train(
            data=str(det_yaml),
            epochs=30,
            imgsz=640,
            device=0,
            project=str(ROOT / "runs"),
            name="stick_det_v2",
            exist_ok=True,
            patience=10,
            batch=16,
            workers=2,
            amp=True,
            cache=True,
            plots=False,
            copy_paste=0.2,
            close_mosaic=6,
        )
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        torch.cuda.empty_cache()
        det = YOLO("yolov8s.pt")
        det.train(
            data=str(det_yaml),
            epochs=30,
            imgsz=640,
            device=0,
            project=str(ROOT / "runs"),
            name="stick_det_v2",
            exist_ok=True,
            patience=10,
            batch=8,
            workers=2,
            amp=True,
            cache=True,
            plots=False,
            copy_paste=0.2,
            close_mosaic=6,
        )
    best_det = ROOT / "runs" / "stick_det_v2" / "weights" / "best.pt"
    final_det = ROOT / "stick_det_v2.pt"
    if best_det.exists():
        shutil.copy2(best_det, final_det)
        print("Wrote", final_det, final_det.stat().st_size, flush=True)

    print("DONE", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
