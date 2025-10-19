

# ===== evaluation_recursive_avg_png_only.py =====
import os, argparse, math, glob
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import confusion_matrix

# ========== IO ==========
def load_index_mask_png(path):
    arr = np.array(Image.open(path))
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3 and np.all(arr[..., 0] == arr[..., 1]) and np.all(arr[..., 0] == arr[..., 2]):
        return arr[..., 0].astype(np.uint8)
    raise ValueError(f"Not an index mask PNG: {path}")

# ========== 유틸 ==========
def stem_and_bases(filename_no_ext):
    """'Daeduk_000009_leftImg8bit' → ('Daeduk_000009_leftImg8bit', 'Daeduk_000009')"""
    stem_full = filename_no_ext
    suffix = "_leftImg8bit"
    if stem_full.endswith(suffix):
        base = stem_full[:-len(suffix)]
    else:
        base = stem_full
    return stem_full, base

def infer_label_path_from_image(image_path, label_root=None, recursive=True, debug=False):
    """
    이미지 경로 → GT 라벨 PNG 경로 추정.
    - cam0~5 : <stem> + "_CategoryId.(png/PNG/jpg/JPG)" 우선
    - set1~3 : <stem_no_leftImg8bit> + "_gtFine_CategoryId.png" 우선
    """
    img_dir, img_name = os.path.split(image_path)
    stem = os.path.splitext(img_name)[0]
    parent = os.path.basename(img_dir).lower()

    if label_root is None:
        label_dir = img_dir.replace(os.sep + "images" + os.sep, os.sep + "labelmap" + os.sep) \
                           .replace(os.sep + "image"  + os.sep, os.sep + "labelmap" + os.sep)
    else:
        label_dir = label_root

    base_no_left = stem[:-len("_leftImg8bit")] if stem.endswith("_leftImg8bit") else stem

    candidates = []
    if parent.startswith("cam"):
        for ext in ("png", "PNG", "jpg", "JPG"):
            candidates.append(os.path.join(label_dir, f"{stem}_CategoryId.{ext}"))
    elif parent.startswith("set"):
        candidates.append(os.path.join(label_dir, f"{base_no_left}_gtFine_CategoryId.png"))

    candidates += [
        os.path.join(label_dir, f"{stem}.png"),
        os.path.join(label_dir, f"{base_no_left}.png"),
        os.path.join(label_dir, f"{base_no_left}_gtFine_LabelIds.png"),
        os.path.join(label_dir, f"{base_no_left}_gtFine_labelTrainIds.png"),
        os.path.join(label_dir, f"{base_no_left}_label.png"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p

    if recursive and os.path.isdir(label_dir):
        patterns = []
        if parent.startswith("cam"):
            patterns += [
                os.path.join(label_dir, "**", f"{stem}_CategoryId.*"),
                os.path.join(label_dir, "**", f"{stem}*_CategoryId.*"),
            ]
        elif parent.startswith("set"):
            patterns += [
                os.path.join(label_dir, "**", f"{base_no_left}_gtFine_CategoryId.png"),
                os.path.join(label_dir, "**", f"{base_no_left}*_gtFine_CategoryId.png"),
            ]
        patterns += [
            os.path.join(label_dir, "**", f"{base_no_left}*.png"),
            os.path.join(label_dir, "**", f"{base_no_left}*.jpg"),
        ]
        hits = []
        for pat in patterns:
            hits.extend(glob.glob(pat, recursive=True))
        if hits:
            hits = sorted(hits, key=lambda x: len(os.path.basename(x)))
            return hits[0]

    if debug:
        print(f"[DEBUG] label not found for image='{image_path}'")
        for p in candidates[:10]:
            print("  -", p)
    return None

def find_pred_png(pred_dir, stem_full, base):
    """예측 PNG만 탐색. (동일 이름 또는 *_pred 접미사 지원, 재귀 포함)"""
    png_cands = [
        os.path.join(pred_dir, f"{stem_full}.png"),
        os.path.join(pred_dir, f"{stem_full}_pred.png"),
        os.path.join(pred_dir, f"{base}.png"),
        os.path.join(pred_dir, f"{base}_pred.png"),
    ]
    for p in png_cands:
        if os.path.exists(p):
            return p

    # 하위 구조까지 탐색
    hits = []
    for name in (f"{stem_full}.png", f"{stem_full}_pred.png", f"{base}.png", f"{base}_pred.png"):
        hits.extend(glob.glob(os.path.join(pred_dir, "**", name), recursive=True))
    if hits:
        hits = sorted(hits, key=lambda x: len(os.path.basename(x)))
        return hits[0]
    return None

def collect_images_multi(image_dir, patterns=("*_leftImg8bit.png","*_leftImg8bit.jpg","*.png","*.jpg"), recursive=True):
    paths = set()
    for pat in patterns:
        if recursive:
            paths.update(glob.glob(os.path.join(image_dir, "**", pat), recursive=True))
        else:
            paths.update(glob.glob(os.path.join(image_dir, pat)))
    return sorted(paths)

# ========== metric ==========
def compute_miou_from_conf(conf, num_classes):
    ious = []
    for c in range(num_classes):
        TP = conf[c, c]
        FP = conf[:, c].sum() - TP
        FN = conf[c, :].sum() - TP
        denom = TP + FP + FN
        ious.append(float('nan') if denom == 0 else TP / denom)
    return float(np.nanmean(ious)), ious

# ========== evaluator (단일 폴더) ==========
def evaluate_folder(image_dir, label_dir, pred_dir, num_classes=19, ignore_index=255, patterns=None, recursive=False):
    if patterns is None:
        patterns = ("*_leftImg8bit.png","*_leftImg8bit.jpg","*.png","*.jpg")
    img_paths = collect_images_multi(image_dir, patterns=patterns, recursive=recursive)
    print(f"[INFO] Found {len(img_paths)} images in: {image_dir}")
    if not img_paths:
        return None

    skip_counts = {"label_missing":0, "pred_missing":0, "shape_mismatch":0, "load_failed":0, "all_ignored":0}
    skip_examples = {k: [] for k in skip_counts}
    all_conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_image_mious = []
    used = 0

    for ip in tqdm(img_paths, desc="Evaluating", leave=False):
        stem = os.path.splitext(os.path.basename(ip))[0]
        stem_full, base = stem_and_bases(stem)

        # GT
        lab_path = infer_label_path_from_image(ip, label_root=label_dir, recursive=False, debug=True)
        if lab_path is None:
            skip_counts["label_missing"] += 1
            if len(skip_examples["label_missing"]) < 3: skip_examples["label_missing"].append(ip)
            continue

        # Pred (PNG만)
        pred_path = find_pred_png(pred_dir, stem_full, base)
        if pred_path is None:
            skip_counts["pred_missing"] += 1
            if len(skip_examples["pred_missing"]) < 3: skip_examples["pred_missing"].append(ip)
            continue

        try:
            label = load_index_mask_png(lab_path)
            pred  = load_index_mask_png(pred_path)
        except Exception as e:
            skip_counts["load_failed"] += 1
            if len(skip_examples["load_failed"]) < 3: skip_examples["load_failed"].append(f"{ip} :: {e}")
            continue

        if label.shape != pred.shape:
            skip_counts["shape_mismatch"] += 1
            if len(skip_examples["shape_mismatch"]) < 3:
                skip_examples["shape_mismatch"].append(f"{ip} :: pred={pred.shape}, label={label.shape}")
            continue

        m = (label != ignore_index)
        if not np.any(m):
            skip_counts["all_ignored"] += 1
            if len(skip_examples["all_ignored"]) < 3: skip_examples["all_ignored"].append(ip)
            continue

        lab = np.clip(label[m], 0, num_classes-1)
        prd = np.clip(pred[m],  0, num_classes-1)
        conf = confusion_matrix(lab, prd, labels=list(range(num_classes))).astype(np.int64)

        all_conf += conf
        used += 1

        img_miou, _ = compute_miou_from_conf(conf, num_classes)
        per_image_mious.append(img_miou)

    ds_miou, cls_ious = compute_miou_from_conf(all_conf, num_classes)

    result = {
        "used": used,
        "skipped": sum(skip_counts.values()),
        "skip_breakdown": skip_counts,
        "dataset_miou": ds_miou,
        "avg_per_image_miou": float(np.nanmean(per_image_mious)) if per_image_mious else float('nan'),
        "class_ious": cls_ious,
        "confusion": all_conf,
        "has_valid": used > 0,
        "per_image_mious": per_image_mious
    }

    print(f"\n[RESULT] {image_dir}")
    print(f"  Used {used}, Skipped {result['skipped']}")
    for k, v in skip_counts.items():
        if v > 0:
            print(f"    - {k}: {v} (e.g., {skip_examples[k]})")
    print(f"  Folder dataset mIoU: {ds_miou:.4f}")
    if per_image_mious:
        print(f"  Folder avg per-image mIoU: {result['avg_per_image_miou']:.4f}")
    else:
        print("  Folder avg per-image mIoU: NaN")

    return result

# ========== runner (재귀 폴더 순회 + 최종 평균 mIoU 산출) ==========
def run_all_subfolders(image_root, label_root, pred_root, num_classes=19, ignore_index=255, patterns=None):
    if patterns is None:
        patterns = ("*_leftImg8bit.png","*_leftImg8bit.jpg","*.png","*.jpg")

    candidate_dirs = set(os.path.dirname(p) for p in collect_images_multi(image_root, patterns=patterns, recursive=True))
    candidate_dirs = sorted(candidate_dirs)
    print(f"\n[SCAN] Found {len(candidate_dirs)} image-containing subfolders under:\n  {image_root}\n")

    global_conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_used = 0
    folder_mious = []
    all_per_image_mious = []

    for sub in candidate_dirs:
        rel = os.path.relpath(sub, image_root)
        label_sub = os.path.join(label_root, rel)
        pred_sub  = os.path.join(pred_root,  rel)  # ★ 예측도 동일 폴더 구조를 가정

        print(f"\n===== Evaluating: {rel} =====")
        res = evaluate_folder(
            image_dir=sub,
            label_dir=label_sub,
            pred_dir=pred_sub,                 # ★ 폴더별 pred 경로 전달
            num_classes=num_classes,
            ignore_index=ignore_index,
            patterns=patterns,
            recursive=False
        )

        if res and res["has_valid"]:
            global_conf += res["confusion"]
            total_used += res["used"]
            if not math.isnan(res["dataset_miou"]):
                folder_mious.append(res["dataset_miou"])
            pim = res.get("per_image_mious", None)
            if pim:
                all_per_image_mious.extend([v for v in pim if not math.isnan(v)])

    global_miou, global_cls_ious = compute_miou_from_conf(global_conf, num_classes)
    average_of_folder_mious = float(np.nan) if not folder_mious else float(np.mean(folder_mious))
    global_avg_per_image_miou = float(np.nan) if not all_per_image_mious else float(np.mean(all_per_image_mious))

    print("\n===== FINAL SUMMARY (All folders) =====")
    print(f"Total used images: {total_used}")
    print(f"Global dataset mIoU (from combined confusion): {global_miou:.4f}")
    print(f"Average of folder dataset mIoUs:               {average_of_folder_mious:.4f}" if folder_mious else
          "Average of folder dataset mIoUs:               NaN (no valid folders)")
    print(f"Global average of per-image mIoUs (image-equal): {global_avg_per_image_miou:.4f}" if all_per_image_mious else
          "Global average of per-image mIoUs (image-equal): NaN (no valid images)")

    print("Class IoUs (global):")
    for i, v in enumerate(global_cls_ious):
        print(f"  Class {i}: IoU = {v:.4f}" if not math.isnan(v) else f"  Class {i}: IoU = NaN (ignored)")

    return {
        "global_dataset_miou": global_miou,
        "avg_folder_dataset_miou": average_of_folder_mious,
        "global_avg_per_image_miou": global_avg_per_image_miou,
        "total_used": total_used,
        "global_confusion": global_conf
    }

# ========== main ==========
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="YOLO 세그멘테이션 결과 mIoU 평가")
    ap.add_argument("--image_dir", type=str, required=True, 
                    help="테스트 이미지 디렉터리 (예: C:/Users/pc/Desktop/dataset/SemanticDataset_final/images/test)")
    ap.add_argument("--label_dir", type=str, required=True, 
                    help="정답 레이블 PNG 디렉터리 (예: C:/Users/pc/Desktop/dataset/SemanticDataset_final/labelmap/test)")
    ap.add_argument("--pred_dir", type=str, required=True, 
                    help="예측 레이블 PNG 디렉터리 (예: C:/Users/pc/Desktop/02_SemanticSeg/pred_pngs/test)")
    ap.add_argument("--num_classes", type=int, default=19, 
                    help="세그멘테이션 클래스 수 (기본값: 19)")
    ap.add_argument("--ignore_index", type=int, default=255, 
                    help="무시할 클래스 인덱스 (기본값: 255)")
    ap.add_argument("--patterns", type=str, nargs="+",
                    default=["*_leftImg8bit.png","*_leftImg8bit.jpg","*.png","*.jpg"],
                    help="이미지 파일 패턴")
    ap.add_argument("--recursive", action="store_true", default=True,
                    help="하위 디렉터리 재귀 탐색 (기본값: True)")
    ap.add_argument("--output_file", type=str, default=None,
                    help="결과를 저장할 파일 경로 (선택사항)")
    args = ap.parse_args()

    print("=" * 60)
    print("YOLO 세그멘테이션 mIoU 평가 시작")
    print("=" * 60)
    print(f"이미지 디렉터리: {args.image_dir}")
    print(f"정답 레이블 디렉터리: {args.label_dir}")
    print(f"예측 레이블 디렉터리: {args.pred_dir}")
    print(f"클래스 수: {args.num_classes}")
    print(f"무시 인덱스: {args.ignore_index}")
    print(f"재귀 탐색: {args.recursive}")
    print("=" * 60)

    # 평가 실행
    result = run_all_subfolders(
        
        image_root=args.image_dir,
        label_root=args.label_dir,
        pred_root=args.pred_dir,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        patterns=tuple(args.patterns),
    )

    # 결과를 파일로 저장 (선택사항)
    if args.output_file:
        import json
        # JSON 직렬화 가능하도록 numpy 배열을 리스트로 변환
        result_serializable = {
            "global_dataset_miou": float(result["global_dataset_miou"]),
            "avg_folder_dataset_miou": float(result["avg_folder_dataset_miou"]),
            "global_avg_per_image_miou": float(result["global_avg_per_image_miou"]),
            "total_used": int(result["total_used"]),
            "global_confusion": result["global_confusion"].tolist()
        }
        
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(result_serializable, f, indent=2, ensure_ascii=False)
        print(f"\n결과가 저장되었습니다: {args.output_file}")

    print("\n" + "=" * 60)
    print("평가 완료!")
    print("=" * 60)
