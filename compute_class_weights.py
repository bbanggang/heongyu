"""
클래스 불균형 해결을 위해
weights.pt의 클래스별 가중치 파일 생성
"""

import os
import argparse
from glob import glob
import numpy as np
import torch
from PIL import Image


def compute_counts(mask_paths, num_classes, ignore_index):
    counts = np.zeros(num_classes, dtype=np.int64)
    for p in mask_paths:
        m = np.array(Image.open(p))
        # 무시 클래스는 제외하고 카운트
        if ignore_index is not None:
            m = m.copy()
            m[m == ignore_index] = 255  # 임시 값으로 치환해 아래 루프에서 제외
        for c in range(num_classes):
            counts[c] += np.sum(m == c)
    return counts


def weights_median_frequency(counts):
    freq = counts / (counts.sum() + 1e-12)
    valid = freq > 0
    if not np.any(valid):
        return np.ones_like(freq, dtype=np.float32)
    median_freq = np.median(freq[valid])
    w = np.where(valid, median_freq / (freq + 1e-12), 0.0)
    return w.astype(np.float32)


def weights_effective_number(counts, beta=0.999):
    counts_safe = np.maximum(counts, 1)
    w = (1.0 - beta) / (1.0 - np.power(beta, counts_safe))
    return w.astype(np.float32)


def weights_inverse_frequency(counts):
    freq = counts / (counts.sum() + 1e-12)
    w = np.where(freq > 0, 1.0 / (freq + 1e-12), 0.0)
    return w.astype(np.float32)


def normalize_weights(w, mode="mean1"):
    w = np.asarray(w, dtype=np.float32)
    if mode == "mean1":
        s = np.mean(w[w > 0]) if np.any(w > 0) else 1.0
        return w / (s + 1e-12)
    if mode == "sum1":
        s = np.sum(w)
        return w / (s + 1e-12)
    return w


def main():
    parser = argparse.ArgumentParser(description="Compute class weights for segmentation")
    parser.add_argument("--dataset_root", type=str, default=r"C:\\Users\\pc\\Desktop\\dataset\\SemanticDataset_final")
    parser.add_argument("--train_dir", type=str, default="labelmap/train")
    parser.add_argument("--val_dir", type=str, default="labelmap/val")
    parser.add_argument("--num_classes", type=int, default=19)
    parser.add_argument("--ignore_index", type=int, default=255)
    parser.add_argument("--method", type=str, default="mfb", choices=["mfb", "eff", "inv"])
    parser.add_argument("--beta", type=float, default=0.999, help="beta for Effective Number")
    parser.add_argument("--normalize", type=str, default="mean1", choices=["none", "mean1", "sum1"])
    parser.add_argument("--save_path", type=str, default="weights.pt")
    args = parser.parse_args()

    # 마스크 경로 수집
    mask_dirs = [
        os.path.join(args.dataset_root, args.train_dir),
        os.path.join(args.dataset_root, args.val_dir),
    ]
    mask_paths = []
    for md in mask_dirs:
        mask_paths.extend(glob(os.path.join(md, "**", "*.png"), recursive=True))

    if len(mask_paths) == 0:
        raise FileNotFoundError(f"No mask png found under: {mask_dirs}")

    # 카운트 계산
    counts = compute_counts(mask_paths, args.num_classes, args.ignore_index)

    # 가중치 계산 방식 선택
    if args.method == "mfb":
        w = weights_median_frequency(counts)
    elif args.method == "eff":
        w = weights_effective_number(counts, beta=args.beta)
    else:
        w = weights_inverse_frequency(counts)

    # 정규화
    w = normalize_weights(w, mode=args.normalize)

    # 텐서 변환 및 유효성 보정
    weights = torch.tensor(w, dtype=torch.float32)
    if not torch.isfinite(weights).all():
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    # 저장
    torch.save(weights, args.save_path)

    # 요약 출력
    print("[weights] method=", args.method, "normalize=", args.normalize)
    print("counts:", counts.tolist())
    print("weights(min/mean/max):", float(weights.min()), float(weights.mean()), float(weights.max()))
    print(f"Saved {args.save_path} with shape {tuple(weights.shape)}")


if __name__ == "__main__":
    main()