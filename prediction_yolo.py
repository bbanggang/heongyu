import os
import glob
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import colors, Annotator
from ultralytics.data.augment import LetterBox
from PIL import Image
import matplotlib.cm as cm

# --------------------
# 설정
# --------------------
s_mode = 0   # 0: semantic color by class, 1: instance color by track-id

# img_dir = r"C:/Users/pc/Desktop/dataset/SemanticDataset_final/images/test/set3"             # 폴더 경로 (jpg/png 등)
img_dir = r"C:/Users/pc/Desktop/dataset/SemanticDatasetTest_final/image/test/set1"             # 폴더 경로 (jpg/png 등)
save_dir = r"C:/Users/pc/Desktop/prediction_image/train4/images"         # 결과 이미지 저장 폴더
save_video_path =  r"C:/Users/pc/Desktop/prediction_image/train4/result.mp4"  # 비디오로도 저장하고 싶으면 경로 지정(원치 않으면 None)
img_patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]


# 마스크 저장 폴더
mask_idx_dir   = os.path.join(save_dir, "label")      # prediction.py와 동일
mask_color_dir = os.path.join(save_dir, "colormap")   # prediction.py와 동일

img_patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
os.makedirs(save_dir, exist_ok=True)
os.makedirs(mask_idx_dir, exist_ok=True)
os.makedirs(mask_color_dir, exist_ok=True)

# --------------------
# 모델
# --------------------
model = YOLO("C:/Users/pc/Desktop/02_SemanticSeg/runs-seg/y11sseg_minaug_rect13/weights/last.pt")  # 훈련 가중치(.pt)로 교체 가능
names = model.names             # {0:'drivable_area', 1:'sidewalk', ... 18:'other'}

# --------------------
# 입력 수집
# --------------------
img_paths = []
for pat in img_patterns:
    img_paths.extend(glob.glob(os.path.join(img_dir, pat)))
img_paths = sorted(img_paths)
if not img_paths:
    raise FileNotFoundError(f"No images found in {img_dir}")

# --------------------
# (옵션) 비디오 라이터
# --------------------
vw = None
if save_video_path:
    first = cv2.imread(img_paths[0])
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(save_video_path, fourcc, 30, (w, h))  # 임의 fps=30

# --------------------
# 세맨틱 마스크 만들기 (인스턴스 → 세맨틱)
# --------------------
def build_semantic_mask(results, H, W, num_classes=19, ignore_index=255):
    """
    Ultralytics Results -> [H, W] uint8 세맨틱 인덱스 마스크.
    - 미검출 픽셀은 ignore_index(255).
    - 겹치면 '나중 인스턴스'가 덮어씀.
    """
    sem = np.full((H, W), ignore_index, dtype=np.uint8)

    if results.masks is None or results.boxes is None or len(results.boxes) == 0:
        return sem

    # 인스턴스 마스크: Tensor [N, Hm, Wm] (보통 원본 해상도와 동일/유사)
    m = results.masks.data  # float tensor 0~1
    cls = results.boxes.cls.int().cpu().numpy()  # [N]

    m = m.detach().cpu().numpy()  # -> (N, Hm, Wm) numpy
    Hm, Wm = m.shape[1], m.shape[2]

    # 해상도 다르면 recent(최근접) 보간으로 원본 크기에 맞춤
    resize_needed = (Hm != H) or (Wm != W)

    for k, c in enumerate(cls):
        mk = m[k]
        if resize_needed:
            mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
        mk_bool = mk > 0.5
        sem[mk_bool] = int(np.clip(c, 0, num_classes - 1))

    return sem

# prediction.py와 동일한 저장 함수
def save_prediction_yolo_style(pred, save_path, colormap_root):
    """prediction.py와 동일한 방식으로 저장"""
    pred_np = pred.squeeze().astype(np.uint8)
    
    # 인덱스 마스크 저장
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, pred_np)
    
    # 컬러맵 생성 (prediction.py와 동일한 방식)
    normed = pred_np.astype(np.float32) / 20  # 19 클래스이므로 20으로 나눔
    cmap = cm.get_cmap('turbo')
    colored = cmap(normed)
    rgb = (colored[:, :, :3] * 255).astype(np.uint8)
    rgb_img = Image.fromarray(rgb)
    
    # 컬러맵 경로 생성
    rel_path = os.path.relpath(save_path, start=os.path.join(save_dir, "label"))
    cmap_path = os.path.join(colormap_root, rel_path)
    os.makedirs(os.path.dirname(cmap_path), exist_ok=True)
    rgb_img.save(cmap_path)

# 간단 팔레트(클래스색) 만들기: ultralytics colors() 이용 (기존 함수 유지)
def colorize_index_mask(mask_idx, num_classes=19):
    h, w = mask_idx.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    valid = mask_idx != 255
    if np.any(valid):
        for c in range(num_classes):
            m = mask_idx == c
            if np.any(m):
                bgr = np.array(colors(c, bgr=True), dtype=np.uint8)  # (B,G,R)
                color[m] = bgr
    return color

# --------------------
# 루프
# --------------------
for i, img_path in enumerate(img_paths, 1):
    im0 = cv2.imread(img_path)
    if im0 is None:
        print(f"[WARN] cannot read: {img_path}")
        continue
    H, W = im0.shape[:2]

    # 추론 (트래킹 유지)
    results = model.track(im0, persist=True)[0]
    annotator = Annotator(im0)

    # 시각화용
    has_boxes = results.boxes is not None and len(results.boxes) > 0
    has_ids   = has_boxes and (results.boxes.id is not None)
    has_masks = results.masks is not None

    if has_boxes and has_ids and has_masks:
        boxes = results.boxes.xyxy.tolist()
        tids  = results.boxes.id.int().tolist()
        clss  = results.boxes.cls.cpu().tolist()
        masks = results.masks

        # 마스크 표시용 레터박스 정렬
        img_lb = LetterBox(masks.shape[1:])(image=annotator.result())
        im_gpu = (torch.as_tensor(img_lb, dtype=torch.float16, device=masks.data.device)
                  .permute(2, 0, 1).flip(0).contiguous() / 255)

        annotator.masks(
            masks.data,
            colors=[colors(x, True) for x in (tids if s_mode == 1 else clss)],
            im_gpu=im_gpu
        )

        for b, t, c in zip(boxes, tids, clss):
            annotator.box_label(
                b,
                color=colors(t if s_mode == 1 else c, True),
                label=names[int(c)] if int(c) in names else str(int(c))
            )

    # === 세맨틱 마스크 저장 (prediction.py와 동일한 방식) ===
    sem_idx = build_semantic_mask(results, H, W, num_classes=19, ignore_index=255)  # uint8 [H,W]
    
    # prediction.py와 동일한 방식으로 파일 경로 생성
    rel_path = os.path.relpath(img_path, os.path.join(img_dir, ".."))  # 상위 디렉터리 기준
    save_path = os.path.join(mask_idx_dir, rel_path)
    
    # prediction.py와 동일한 방식으로 저장
    save_prediction_yolo_style(sem_idx, save_path, mask_color_dir)

    # 시각화 이미지 저장 및 비디오 기록
    out_img_path = os.path.join(save_dir, os.path.basename(img_path))
    vis = annotator.result()
    cv2.imwrite(out_img_path, vis)
    if vw is not None:
        vw.write(vis)

    cv2.imshow("image", vis)
    cv2.waitKey(5)
    

    if i % 50 == 0:
        print(f"[{i}/{len(img_paths)}] processed")

# 마무리
if vw is not None:
    vw.release()
cv2.destroyAllWindows()
print("Done.")