# verify_yolo_seg_vs_png.py
# PNG 라벨맵 ↔ YOLO 세그 TXT 재래스터 비교: Pixel match rate + per-class IoU

import os
from pathlib import Path
import numpy as np
import cv2
import glob

# ===== 설정 =====
PNG_DIR = Path(r"C:\Users\pc\Desktop\dataset\SemanticDataset_final\labelmap\train\set2")  # 변환 입력으로 쓴 1채널 PNG
TXT_DIR = Path(r"C:\Users\pc\Desktop\dataset\SemanticDataset_final\labels\train\set2")
NUM_CLASSES = 19
IGNORE_LABEL = 255          # 없으면 None

# 0이 주행 가능(=foreground)이므로, 바이너리 GT는 0~(NUM_CLASSES-1) 모두 1로 취급
FOREGROUND_CLASSES = set(range(NUM_CLASSES))  # 필요시 제외 클래스가 있으면 이 집합에서 빼기

def rasterize_per_class(txt_path: Path, h: int, w: int, num_classes: int):
    """
    YOLO 세그 txt를 클래스별 이진 캔버스 리스트로 래스터라이즈 (각 캔버스: {0,1})
    """
    canvases = [np.zeros((h, w), np.uint8) for _ in range(num_classes)]
    if not txt_path.exists():
        return canvases

    with open(txt_path, "r", encoding="utf-8") as f:
        for ln in f:
            parts = ln.strip().split()
            if len(parts) < 3:
                continue

            # 1) 클래스 ID 파싱
            try:
                cls = int(float(parts[0]))
            except ValueError:
                continue
            if not (0 <= cls < num_classes):
                continue

            # 2) 좌표 파싱
            coords = np.array(list(map(float, parts[1:])), dtype=np.float32)
            if coords.size % 2 != 0 or coords.size < 6:
                continue
            coords = coords.reshape(-1, 2)

            # 3) 정규화 → 픽셀
            pts = np.empty_like(coords, dtype=np.int32)
            pts[:, 0] = np.clip(coords[:, 0] * w, 0, w - 1).astype(np.int32)
            pts[:, 1] = np.clip(coords[:, 1] * h, 0, h - 1).astype(np.int32)

            if len(pts) >= 3:
                cv2.fillPoly(canvases[cls], [pts], 1)

    return canvases

def compute_metrics():
    total_pixels = 0
    equal_pixels = 0

    # IoU 누적
    per_class_inter = np.zeros(NUM_CLASSES, dtype=np.int64)
    per_class_union = np.zeros(NUM_CLASSES, dtype=np.int64)

    # 예측 중첩(복수 클래스가 같은 픽셀을 칠한 경우) 카운트
    overlap_conflicts = 0
    processed_images = 0

    for fn in os.listdir(PNG_DIR):
        if not fn.lower().endswith(".png"):
            continue

        gt_path = PNG_DIR / fn
        m = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        if m is None:
            print(f"[WARN] cannot read {gt_path}")
            continue
        h, w = m.shape

        label_stem = Path(fn).stem  # ex) "city_0001_gtFine_CategoryId" or "city_0001_CategoryId"

        # 끝 접미사를 깔끔히 제거하는 헬퍼
        def strip_labelmap_suffix(stem: str) -> str:
            SUFFIXES = [
                "_gtFine_CategoryId",
                "_CategoryId",      
            ]
            for suf in SUFFIXES:
                if stem.endswith(suf):
                    return stem[:-len(suf)]
            return stem

        base = strip_labelmap_suffix(label_stem)

        # 변환기에서 IMAGE_SUFFIX="_leftImg8bit.png"를 썼다고 가정
        image_stem = base + "_leftImg8bit"
        txt_path = TXT_DIR / f"{image_stem}.txt"

        # 혹시 다른 접미사를 쓴 경우 대비: fallback으로 base_* 검색
        if not txt_path.exists():
            hits = sorted(glob.glob(str(TXT_DIR / f"{base}_*.txt")))
            if hits:
                txt_path = Path(hits[0])
                
        canvases = rasterize_per_class(txt_path, h, w, NUM_CLASSES)

        # ---- Binary 매치율 (클래스 무시, 존재/부재만 비교) ----
        # GT binary: ignore 제외 + foreground 클래스(여기선 0..C-1 모두) = 1
        valid = np.ones_like(m, dtype=bool)
        if IGNORE_LABEL is not None:
            valid &= (m != IGNORE_LABEL)

        gt_bin = np.isin(m, list(FOREGROUND_CLASSES)) & valid

        # Pred binary: 클래스 캔버스 합성 > 0
        pred_stack = np.stack(canvases, axis=0)  # (C,H,W)
        pred_sum = pred_stack.sum(axis=0)        # (H,W)
        pred_bin = (pred_sum > 0)

        equal_pixels += (gt_bin[valid] == pred_bin[valid]).sum()
        total_pixels += valid.sum()

        # 중첩 보고(동일 픽셀에 2개 이상 클래스가 칠해진 수)
        overlap_conflicts += (pred_sum > 1).sum()

        # ---- Per-class IoU ----
        # ignore 픽셀은 평가에서 제외
        if IGNORE_LABEL is not None:
            ignore_mask = (m == IGNORE_LABEL)
        else:
            ignore_mask = np.zeros_like(m, dtype=bool)

        for c in range(NUM_CLASSES):
            gt_c = (m == c)
            pred_c = (canvases[c] > 0)

            # ignore 제외
            if IGNORE_LABEL is not None:
                gt_c = gt_c & (~ignore_mask)
                pred_c = pred_c & (~ignore_mask)

            inter = np.logical_and(gt_c, pred_c).sum()
            union = np.logical_or(gt_c, pred_c).sum()

            per_class_inter[c] += inter
            per_class_union[c] += union

        processed_images += 1

    if total_pixels == 0:
        print("No valid pixels to evaluate.")
        return

    pixel_match_rate = equal_pixels / total_pixels

    # 클래스별 IoU 및 mIoU(존재한 클래스만 평균)
    ious = []
    print("\n=== Per-class IoU ===")
    for c in range(NUM_CLASSES):
        if per_class_union[c] == 0:
            print(f"Class {c}: IoU = N/A (no GT & no Pred)")
            continue
        iou_c = per_class_inter[c] / per_class_union[c]
        ious.append(iou_c)
        print(f"Class {c}: IoU = {iou_c:.4f}")

    if ious:
        miou_present = float(np.mean(ious))
        print(f"\nMean IoU (over present classes): {miou_present:.4f}")
    else:
        print("\nMean IoU: N/A (no classes present)")

    print(f"\nPixel match rate (binary, ignore excluded): {pixel_match_rate:.6f}")
    print(f"Pred overlap-conflict pixels (sum over images): {overlap_conflicts}")
    print(f"Images evaluated: {processed_images}")

if __name__ == "__main__":
    compute_metrics()
