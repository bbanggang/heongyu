"""
labelmap(인덱스 PNG) -> YOLO segmentation .txt 변환기
- 폴더 구조: <BASE>/{image,labelmap,labels}/{train,val,test}/<subfolder>/*
- 이미지 파일:      {BASE}/image/<split>/<sub>/*_leftImg8bit.png (기본)
- 라벨맵 파일(우선): {BASE}/labelmap/<split>/<sub>/*_gtFine_CategoryId.png
  (없으면 base로 시작하는 *.png 후보 자동 탐색)
- 출력 라벨(.txt):  {BASE}/labels/<split>/<sub>/<image_stem>.txt  (image와 동일 stem)
"""

import os
from pathlib import Path
import glob
import numpy as np
from PIL import Image
import cv2

# ===================== 사용자 설정 =====================
BASE_DIR = r"C:\Users\pc\Desktop\dataset\SemanticDataset_final"  # image/labelmap/labels 가 있는 루트

NUM_CLASSES = 19
IGNORE_LABEL = 255           # 무시 라벨(없으면 None)
ONE_BASED_LABELS = False     # 라벨 값이 1..N이면 True (자동으로 0..N-1로 매핑)

# 파일명 규칙(필요 시 수정)
IMAGE_SUFFIX = "_leftImg8bit.png"         # 이미지 접미사
LABELMAP_PRIOR_SUFFIX = "_gtFine_CategoryId.png"   # 가장 먼저 찾는 라벨맵 파일 접미사

# 윤곽/출력 정밀도
RETR_MODE = cv2.RETR_EXTERNAL
CHAIN_MODE = cv2.CHAIN_APPROX_NONE
DECIMALS = 8  # 좌표 소수 자릿수

# ======================================================

def build_class_mapping(num_classes: int, one_based: bool) -> dict:
    if one_based:
        return {i: i - 1 for i in range(1, num_classes + 1)}  # 1..N -> 0..N-1
    else:
        return {i: i for i in range(0, num_classes)}          # 0..N-1 -> 그대로

def normalize_points_xy(points_hw: np.ndarray, w: int, h: int) -> np.ndarray:
    """OpenCV contour (x,y)를 0~1 정규화"""
    pts = points_hw.astype(np.float32)
    pts[:, 0] = np.clip(pts[:, 0] / w, 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / h, 0.0, 1.0)
    return pts

def read_gray(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    return arr

def find_labelmap_for_image(labelmap_dir: Path, base: str) -> Path | None:
    """
    base: '000001' 같은 이미지 베이스 이름
    우선순위:
      1) {base}_gtFine_CategoryId.png
      2) {base}.png
      3) {base}_label.png
      4) {base}_*.png 중 하나 (여러 개면 가장 먼저 나오는 것)
    """
    cands = [
        labelmap_dir / f"{base}{LABELMAP_PRIOR_SUFFIX}",
        labelmap_dir / f"{base}.png",
        labelmap_dir / f"{base}_label.png",
    ]
    for p in cands:
        if p.exists():
            return p
    # 여분 패턴 탐색
    hits = sorted(glob.glob(str(labelmap_dir / f"{base}_*.png")))
    return Path(hits[0]) if hits else None

def mask_to_yolo_txt_lines(mask: np.ndarray, classes: int, ignore_label: int | None,
                           one_based: bool) -> list[str]:
    """인덱스 마스크 -> YOLO seg 텍스트 라인 리스트"""
    h, w = mask.shape
    pix2cls = build_class_mapping(classes, one_based)
    lines = []

    # 클래스별 윤곽 추출
    uniq_vals = np.unique(mask)
    for val in uniq_vals:
        if ignore_label is not None and int(val) == ignore_label:
            continue
        cls = pix2cls.get(int(val), None)
        if cls is None or not (0 <= cls < classes):
            continue

        binary = (mask == val).astype(np.uint8)
        if ignore_label is not None:
            binary[mask == ignore_label] = 0
        if binary.max() == 0:
            continue

        contours, _ = cv2.findContours(binary, RETR_MODE, CHAIN_MODE)
        for cnt in contours:
            if cnt is None or len(cnt) < 3:
                continue
            cnt = cnt.squeeze(1)  # (N,1,2) -> (N,2)
            if cnt.ndim != 2 or cnt.shape[0] < 3:
                continue
            pts01 = normalize_points_xy(cnt, w, h)
            flat = " ".join(f"{v:.{DECIMALS}f}" for xy in pts01 for v in xy)
            lines.append(f"{cls} {flat}")
    return lines

def convert_split(base_dir: Path, split: str):
    """
    split: 'train' | 'val' | 'test'
    image/<split>/<sub> 의 이미지를 기준으로
    labelmap/<split>/<sub> 에서 매칭 PNG를 찾아
    labels/<split>/<sub>/<image_stem>.txt 로 저장
    """
    img_root = base_dir / "image" / split
    lm_root  = base_dir / "labelmap" / split
    out_root = base_dir / "labels" / split
    if not img_root.exists():
        print(f"[{split}] 이미지 루트가 없습니다: {img_root}")
        return

    subfolders = [d for d in img_root.iterdir() if d.is_dir()]
    if not subfolders:
        # 하위 폴더가 없다면 루트 자체를 subfolder처럼 처리
        subfolders = [img_root]

    print(f"\n=== [{split}] 변환 시작 ===")
    for sub in subfolders:
        # 상대 서브폴더 이름 (img_root 기준)
        subrel = sub.relative_to(img_root) if sub != img_root else Path(".")
        lm_dir = lm_root / subrel
        out_dir = out_root / subrel
        out_dir.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(sub.glob(f"*{IMAGE_SUFFIX}"))
        if not img_paths:
            # 다른 확장자도 탐색
            img_paths = sorted(list(sub.glob("*.png")) + list(sub.glob("*.jpg")) + list(sub.glob("*.jpeg")))
        print(f"  [{subrel}] 이미지 {len(img_paths)}개")

        used, skipped = 0, 0
        for ip in img_paths:
            stem_full = ip.stem  # 예: 000001_leftImg8bit
            base = stem_full[:-len(IMAGE_SUFFIX.replace(".png",""))] if stem_full.endswith(IMAGE_SUFFIX.replace(".png","")) else stem_full
            lm_path = find_labelmap_for_image(lm_dir, base)
            if lm_path is None or not lm_path.exists():
                # 라벨맵을 못 찾으면 빈 파일(경고)
                (out_dir / f"{stem_full}.txt").write_text("", encoding="utf-8")
                skipped += 1
                continue

            # 로드 및 크기 점검
            try:
                mask = read_gray(lm_path)
                with Image.open(ip) as im:
                    w_img, h_img = im.size
                h_m, w_m = mask.shape
                if (w_img, h_img) != (w_m, h_m):
                    # 해상도 다르면 최근접 리사이즈(semantic 손실 최소화)
                    mask = np.array(Image.fromarray(mask, mode="L").resize((w_img, h_img), resample=Image.NEAREST), dtype=np.uint8)
            except Exception as e:
                print(f"    [WARN] 읽기 실패: {ip.name} / {lm_path.name} -> {e}")
                (out_dir / f"{stem_full}.txt").write_text("", encoding="utf-8")
                skipped += 1
                continue

            lines = mask_to_yolo_txt_lines(mask, NUM_CLASSES, IGNORE_LABEL, ONE_BASED_LABELS)
            (out_path := out_dir / f"{stem_full}.txt").write_text("\n".join(lines), encoding="utf-8")
            used += 1

        print(f"    ▶ 완료: 작성 {used} / 빈파일 {skipped} (출력: {out_dir})")

def main():
    base = Path(BASE_DIR)
    for split in ["train", "val", "test"]:
        convert_split(base, split)
    print("\n✅ 모든 split 변환 완료!")

if __name__ == "__main__":
    main()
