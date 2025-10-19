"""
데이터셋에서 증강을 추가하여 변형된 영상 확인 코드
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


import argparse
import glob
import random
import cv2
import numpy as np
from PIL import Image

import albumentations as A

# ---------------------------
# 유틸: 파일 로드/저장
# ---------------------------
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def imread_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def imwrite_rgb(path, img_rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)

def imread_mask(path):
    # 단일 채널 라벨맵 (uint8)
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        # 혹시 컬러로 저장되어 있으면 첫 채널만
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return m.astype(np.uint8)

def imwrite_mask(path, mask):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, mask.astype(np.uint8))

def find_mask_for_image(img_name, mask_dir):
    """
    1) 동일 파일명 우선 매칭
    2) Cityscapes 스타일 접미사 변환도 보조로 지원:
       _leftImg8bit.png -> _gtFine_CategoryId.png
    """
    cand1 = os.path.join(mask_dir, img_name)
    if os.path.isfile(cand1):
        return cand1

    # 보조 매핑 시도
    if img_name.endswith("_leftImg8bit.png"):
        alt = img_name.replace("_leftImg8bit.png", "_gtFine_CategoryId.png")
        cand2 = os.path.join(mask_dir, alt)
        if os.path.isfile(cand2):
            return cand2

    # 다른 흔한 케이스를 더 추가하고 싶다면 여기에...
    return None

# ---------------------------
# 오버레이 시각화 (선택)
# ---------------------------
def colorize_mask(mask, num_classes=256):
    # 간단한 컬러맵 (고정 팔레트 없이 HSV 기반)
    hsv = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = (mask * (180 // max(1, num_classes))) % 180
    hsv[..., 1] = np.where(mask == 0, 0, 200)
    hsv[..., 2] = np.where(mask == 0, 0, 255)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def make_overlay(img_rgb, mask, alpha=0.5, num_classes=256):
    color = colorize_mask(mask, num_classes=num_classes)
    overlay = (img_rgb * (1 - alpha) + color * alpha).astype(np.uint8)
    return overlay

# ---------------------------
# 증강 파이프라인 (YOLO 설정 근사)
# ---------------------------
def build_transform(imgsz=None, flipud_p=0.0, fliplr_p=0.5):
    """
    YOLO 설정 근사:
      - rotate: [-10, 10]
      - scale: [0.5, 1.5]
      - shear: [-8, 8]
      - translate: 0 (미적용)
      - perspective: 0 (미적용)
      - color jitter: hue=0.1, sat=0.3, bright=0.3, contrast=0.3
      - fliplr p=0.5, flipud p=0.0
    """
    transforms = [
        A.ColorJitter(
            brightness=0.30, contrast=0.30, saturation=0.30, hue=0.10, p=1.0
        ),
        A.HorizontalFlip(p=fliplr_p),
        A.VerticalFlip(p=flipud_p),
        A.Affine(
            scale=(0.5, 1.5),
            shear={"x": (-8, 8), "y": 0},  # y-shear=0으로 고정
            translate_px=None,  # translate=0.0
            fit_output=False,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            p=1.0,
        ),
    ]
    # 필요 시 리사이즈 (예: imgsz=720으로 가장 짧은 변 맞추기)
    if imgsz is not None and imgsz > 0:
        # Letterbox가 아닌 단순 최단변 리사이즈
        transforms.append(
            A.LongestMaxSize(max_size=imgsz, interpolation=cv2.INTER_LINEAR, p=1.0)
        )
        # 패딩으로 정사각형 만들고 싶다면 아래 주석 해제
        # transforms.append(A.PadIfNeeded(min_height=imgsz, min_width=imgsz, border_mode=cv2.BORDER_CONSTANT, value=0, p=1.0))

    return A.Compose(
        transforms,
        additional_targets={"mask": "mask"},  # 이미지-마스크 동시 적용
    )

# ---------------------------
# 메인
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True, help="원본 이미지 폴더")
    parser.add_argument("--mask_dir", type=str, default=None, help="마스크 폴더(선택, 동일 파일명 또는 Cityscapes 매핑)")
    parser.add_argument("--out_dir", type=str, required=True, help="증강 결과 저장 폴더")
    parser.add_argument("--samples_per_image", type=int, default=3, help="이미지당 증강 생성 개수")
    parser.add_argument("--imgsz", type=int, default=0, help="선택: 최단변 리사이즈 크기(0이면 미적용)")
    parser.add_argument("--seed", type=int, default=2025, help="난수 시드(재현성)")
    parser.add_argument("--save_overlay", action="store_true", help="마스크 오버레이 이미지도 저장")
    parser.add_argument("--num_classes", type=int, default=256, help="마스크 시각화용 클래스 수(팔레트용)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    tfm = build_transform(imgsz=args.imgsz, flipud_p=0.0, fliplr_p=0.5)

    img_paths = []
    for ext in IMG_EXT:
        img_paths += glob.glob(os.path.join(args.image_dir, f"*{ext}"))
    img_paths = sorted(img_paths)

    print(f"[INFO] Found {len(img_paths)} images.")
    os.makedirs(args.out_dir, exist_ok=True)

    for img_path in img_paths:
        img_name = os.path.basename(img_path)
        stem, _ = os.path.splitext(img_name)

        # 이미지 로드
        img = imread_rgb(img_path)

        # 마스크(optional)
        mask = None
        mask_path = None
        if args.mask_dir:
            mask_path = find_mask_for_image(img_name, args.mask_dir)
            if mask_path is not None:
                mask = imread_mask(mask_path)

        for k in range(args.samples_per_image):
            if mask is None:
                # 이미지만 증강
                out = tfm(image=img)
                aug_img = out["image"]
                img_out_path = os.path.join(args.out_dir, f"{stem}_aug{k+1}.png")
                imwrite_rgb(img_out_path, aug_img)
            else:
                # 이미지 + 마스크 동시에 증강
                out = tfm(image=img, mask=mask)
                aug_img, aug_mask = out["image"], out["mask"]

                img_out_path = os.path.join(args.out_dir, f"{stem}_aug{k+1}.png")
                mask_out_path = os.path.join(args.out_dir, f"{stem}_aug{k+1}_mask.png")
                imwrite_rgb(img_out_path, aug_img)
                imwrite_mask(mask_out_path, aug_mask)

                if args.save_overlay:
                    overlay = make_overlay(aug_img, aug_mask, alpha=0.5, num_classes=args.num_classes)
                    overlay_out = os.path.join(args.out_dir, f"{stem}_aug{k+1}_overlay.png")
                    imwrite_rgb(overlay_out, overlay)

    print(f"[DONE] Augmented samples saved to: {args.out_dir}")

if __name__ == "__main__":
    main()
