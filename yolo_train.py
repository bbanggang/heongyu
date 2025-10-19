from ultralytics import YOLO
import multiprocessing as mp
import torch
import os

from ultralytics.utils import SETTINGS
print("tensorboard before:", SETTINGS.get('tensorboard'))
SETTINGS['tensorboard'] = True

# 자율주행 도로 데이터셋용 커스텀 Albumentations 클래스
try:
    import albumentations as A
    from ultralytics.data.augment import Albumentations
except ImportError:
    print("[WARNING] albumentations가 설치되지 않음. 증강 기능이 제한될 수 있습니다.")
    A = None
    Albumentations = object

class RoadDrivingAugmentations(Albumentations):
    """
    자율주행 도로 데이터셋에 최적화된 증강 클래스
    
    특징:
    - 회전, 좌우반전 제거 (도로의 방향성 유지)
    - 비오는 환경 시뮬레이션 (ElasticTransform, Blur)
    - 도로 표지판 색상 정확성 유지
    - 조명 변화 시뮬레이션
    """
    
    def __init__(self, p: float = 1.0) -> None:
        self.p = p
        self.transform = None
        self.contains_spatial = False  # 공간 변형 없음
        
        if A is None:
            print("[WARNING] albumentations가 없어서 증강이 비활성화됩니다.")
            return
            
        try:
            # 자율주행 도로 데이터셋에 최적화된 증강 파이프라인
            T = [
                # === 날씨/조명 변화 시뮬레이션 ===
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,    # 밝기 변화: 낮/밤, 구름 변화
                    contrast_limit=0.2,      # 대비 변화: 안개, 비 등
                    p=0.3
                ),
                
                # === 비오는 환경 시뮬레이션 ===
                A.ElasticTransform(
                    alpha=1,                 # 변형 강도 (비에 의한 왜곡)
                    sigma=50,                # 스무딩 정도
                    p=0.2                    # 20% 확률로 적용
                ),
                
                # === 블러 효과 (비, 안개, 움직임) ===
                A.Blur(
                    blur_limit=(3, 7),       # 블러 강도: 가벼운 블러
                    p=0.15                   # 15% 확률로 적용
                ),
                A.MotionBlur(
                    blur_limit=(3, 7),       # 모션 블러: 카메라 흔들림, 움직이는 물체
                    p=0.1                    # 10% 확률로 적용
                ),
                
                # === 색상 변화 (날씨별 색상 변화) ===
                A.HueSaturationValue(
                    hue_shift_limit=10,      # 색조 변화 제한: 도로 표지판 색상 유지
                    sat_shift_limit=30,      # 채도 변화: 비오는 날의 색상 변화
                    val_shift_limit=30,      # 명도 변화: 조명 변화
                    p=0.25
                ),
                
                # === 노이즈 추가 (센서 노이즈, 압축 아티팩트) ===
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.1),  # 또는 GaussNoise

                
                # === 이미지 품질 저하 (비디오 압축, 전송 손실) ===
                A.ImageCompression(quality_range=(75, 95), p=0.1),
                
                # === 대비 제한 적응 히스토그램 균등화 (CLAHE) ===
                A.CLAHE(
                    clip_limit=2.0,          # 대비 제한
                    tile_grid_size=(8, 8),   # 타일 크기
                    p=0.1
                ),
                
                # === 그레이스케일 변환 (야간, 안개 상황) ===
                A.ToGray(p=0.05),            # 5% 확률로 그레이스케일
                
                # === 도로 환경에 맞지 않는 증강 제거 ===
                # - RandomRotate90: 회전 제거
                # - HorizontalFlip: 좌우반전 제거  
                # - VerticalFlip: 상하반전 제거
                # - RandomCrop: 크롭 제거 (도로의 연속성 유지)
            ]
            
            # 공간 변형이 없는 증강만 사용
            self.transform = A.Compose(T)
            print(f"[INFO] 자율주행 도로 데이터셋용 증강 파이프라인 로드됨: {len(T)}개 증강")
            
        except ImportError:
            print("[WARNING] albumentations가 설치되지 않음. 증강 비활성화")
        except Exception as e:
            print(f"[WARNING] 증강 초기화 실패: {e}")


def main():
    # 속도 튜닝(가변 입력에 유리)
    torch.backends.cudnn.benchmark = True

    # # 파인튜닝 시작 가중치 선택(체크포인트가 있으면 그걸로 초기화, 아니면 base 가중치)
    # ckpt = r"C:/Users/pc/Desktop/02_SemanticSeg/runs-seg/y11sseg_minaug_rect12/weights/last.pt"
    # if os.path.isfile(ckpt):
    #     model = YOLO(ckpt)
    # else:
    #     model = YOLO("yolo11m-seg.pt")
    
    model = YOLO("yolo11s-seg.pt")

    # === Load per-class weights ===
    # 1. 클래스 불균형 해결을 위한 가중치 로딩
    #    - compute_class_weights.py에서 생성된 weights.pt 파일을 로드
    #    - 각 클래스별로 드물수록 높은 가중치를 가짐 
    cls_weights = None
    try:
        project_root = os.path.dirname(__file__)
        # 2. 가중치 파일 탐색
        for cand in [os.path.join(project_root, "weights.pt"), os.path.join(os.getcwd(), "weights.pt")]:
            if os.path.isfile(cand):
                w = torch.load(cand, map_location='cpu')  # CPU로 로드 
                if isinstance(w, torch.Tensor):
                    w = w.float()  # float32로 변환
                    # 3. 가중치 안전성 검증: NaN/Inf 값이 있으면 0으로 치환
                    if not torch.isfinite(w).all():
                        w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
                    cls_weights = w
                    print(f"[INFO] 클래스 가중치 로드됨: {cand}, shape={w.shape}, min={w.min():.3f}, max={w.max():.3f}")
                    break
    except Exception as e:
        print(f"[WARNING] 가중치 로드 실패: {e}")
        cls_weights = None

    # 4. 가중치가 로드되었을 때만 콜백 등록
    if cls_weights is not None:
        cw = cls_weights.clone()  # 원본 가중치 보호를 위해 복사본 사용

        def _get_class_indices_from_batch(batch):
            # 5. 배치에서 클래스 인덱스 추출 (Ultralytics 버전별 호환성 고려)
            if isinstance(batch, dict):
                # 경로 1: 'cls' 키에서 직접 클래스 인덱스 추출
                if 'cls' in batch and isinstance(batch['cls'], torch.Tensor):
                    ci = batch['cls'].view(-1).long()
                    return ci
                # 경로 2: 'labels' 리스트에서 클래스 인덱스 추출
                # labels: [tensor(Ni, 6)] 형태, 각 행은 (img_idx, class, x, y, w, h) 또는 세그멘테이션 변형
                if 'labels' in batch and isinstance(batch['labels'], (list, tuple)) and len(batch['labels']) > 0:
                    try:
                        cls_list = []
                        for t in batch['labels']:
                            # 두 번째 컬럼이 클래스 ID
                            if t.numel() and t.shape[1] >= 2:
                                cls_list.append(t[:, 1].long())
                        if cls_list:
                            return torch.cat(cls_list, dim=0)
                    except Exception:
                        pass
                # 경로 3: 'targets' 텐서에서 클래스 인덱스 추출
                if 'targets' in batch and isinstance(batch['targets'], torch.Tensor) and batch['targets'].shape[1] >= 2:
                    return batch['targets'][:, 1].long()
            return None

        def on_train_batch_end(trainer):
            # 6. 매 배치 학습 후 호출되는 콜백 함수
            #    - 현재 배치의 클래스 분포를 분석하여 마스크 손실에 가중치 적용
            try:
                # 7. 현재 배치의 손실 정보와 데이터 가져오기
                total_loss = getattr(trainer, 'loss', None)  # 전체 손실
                li = getattr(trainer, 'loss_items', None)    # 개별 손실 성분들 (dict 또는 list)
                batch = getattr(trainer, 'batch', None)      # 현재 배치 데이터
                if total_loss is None or batch is None:
                    return

                # 8. 배치에서 클래스 인덱스 추출
                cls_idx = _get_class_indices_from_batch(batch)
                if cls_idx is None:
                    return
                cls_idx = cls_idx.cpu()  # CPU로 이동
                # 9. 유효한 클래스 인덱스만 필터링 (0 <= idx < num_classes)
                cls_idx = cls_idx[(cls_idx >= 0) & (cls_idx < cw.numel())]
                if cls_idx.numel() == 0:
                    return

                # 10. 현재 배치의 클래스별 가중치 평균 계산
                #     - cw[0], cw[1], cw[5]의 평균을 계산
                #     - 드문 클래스가 많을수록 factor가 커짐
                factor = cw[cls_idx].mean().item()
                if not (factor > 0 and torch.isfinite(torch.tensor(factor))):
                    return

                # 11. 마스크 손실에만 가중치 적용 (세그멘테이션의 핵심)
                if isinstance(li, dict):
                    # 마스크 관련 손실 키들을 찾아서 가중치 적용
                    # 버전별로 키 이름이 다를 수 있음: 'mask', 'm', 'loss_mask', 'seg' 등
                    for k in ['mask', 'm', 'loss_mask', 'seg']:
                        if k in li and isinstance(li[k], torch.Tensor):
                            # 12. 가중치 적용: delta = mask_loss * (factor - 1)
                            #     - factor > 1: 드문 클래스가 많으면 손실 증가 (더 강하게 학습)
                            #     - factor < 1: 흔한 클래스가 많으면 손실 감소 (덜 강하게 학습)
                            delta = li[k] * (float(factor) - 1.0)
                            li[k] = li[k] + delta  # 마스크 손실에 델타 추가
                            # 13. 전체 손실에도 반영
                            trainer.loss = total_loss + delta
                            return

                # 14. 마스크 손실 키를 찾지 못한 경우 조용히 패스 (안전성)
                return
            except Exception:
                # 15. 예외 발생 시 조용히 패스 (학습 중단 방지)
                return

        # 16. 콜백을 Ultralytics 모델에 등록
        #     - 매 배치 학습 후 on_train_batch_end 함수가 자동 호출됨
        try:
            model.add_callback('on_train_batch_end', on_train_batch_end)
            print("[INFO] 클래스 가중치 콜백이 등록되었습니다.")
        except Exception as e:
            print(f"[WARNING] 콜백 등록 실패: {e}")
            pass


    # 디바이스 자동 선택
    device_arg = "0" if torch.cuda.is_available() else "cpu"

    # === 커스텀 증강 클래스 등록 ===
    # 자율주행 도로 데이터셋에 최적화된 증강을 사용
    try:
        # Ultralytics의 기본 Albumentations를 커스텀 클래스로 교체
        from ultralytics.data.augment import v8_transforms
        import ultralytics.data.augment as augment_module
        
        # 커스텀 증강 클래스를 모듈에 등록
        augment_module.Albumentations = RoadDrivingAugmentations
        print("[INFO] 커스텀 도로 증강 클래스가 등록되었습니다.")
    except Exception as e:
        print(f"[WARNING] 커스텀 증강 등록 실패: {e}")

    #모델 정보 요약
    model.info(verbose=True)
    # 학습
    model.train(
        # resume=True,  # 체크포인트 가중치만 불러오고 학습 상태는 새로 시작(하이퍼파라미터 변경 반영)
        epochs=100,
        batch=16,
        data=r"C:/Users/pc/Desktop/02_SemanticSeg/data.yaml",

        # 해상도/로더
        imgsz=720,
        rect=False,          # 임의 스케일/패딩을 허용(레터박스), 크롭 근사에 조금 도움
        workers=4,
        cache="disk",
        amp=True,
        seed=2025, #난수 시드 고정하여 재현성 향상

        # === 자율주행 도로 데이터셋에 최적화된 증강 설정 ===
        # 기하 증강 (도로 환경에 맞게 제한)
        degrees=0.0,         # 회전 제거: 자율주행에서는 카메라가 고정되어 회전이 없음
        translate=0.1,       # 약간의 위치 변화만 허용 (도로의 미세한 움직임 시뮬레이션)
        scale=0.2,           # 스케일 변화 감소: 0.8~1.2 범위 (도로에서 거리 변화는 제한적)
        shear=0.0,           # 전단 변형 제거: 도로에서는 전단이 발생하지 않음
        perspective=0.0,     # 원근 변형 제거: 카메라 각도가 고정됨
        fliplr=0.0,          # 좌우 반전 제거: 도로의 좌우는 의미가 다름 (차선, 표지판 등)
        flipud=0.0,          # 상하 반전 제거: 하늘과 땅의 구분이 중요

        # 색상/픽셀 증강 (날씨 변화 시뮬레이션)
        hsv_h=0.05,          # 색조 변화 감소: 도로 표지판의 색상 정확성 유지
        hsv_s=0.2,           # 채도 변화: 비오는 날의 색상 변화 시뮬레이션
        hsv_v=0.3,           # 명도 변화: 조명 변화 (낮/밤, 구름 등) 시뮬레이션

        # 혼합형 증강 끔 (도로 데이터의 일관성 유지)
        mosaic=0.0,          # 모자이크 제거: 도로의 연속성 유지
        mixup=0.0,           # 믹스업 제거: 도로 객체의 정확한 분류 필요
        copy_paste=0.0,      # 복사-붙여넣기 제거: 도로의 물리적 일관성 유지
        
        # 하이퍼파라미터 조정(예: 파인튜닝 시 학습률을 낮춤)
        lr0=0.0020, lrf=0.01, warmup_epochs=3, cos_lr=True,
        weight_decay=0.0005,
        patience=20,

        # pretrained=True,    #사전학습 가중치에서 시작

        plots=True,
        project="runs-seg",
        name="y11sseg_minaug_rect",
        device=device_arg,
        
    )

    model.val(data=r"C:/Users/pc/Desktop/02_SemanticSeg/data.yaml", split="test")


if __name__ == "__main__":
    mp.freeze_support()
    main()
