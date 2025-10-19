"""
자율주행 도로 데이터셋용 증강 테스트 스크립트

이 스크립트는 커스텀 증강이 올바르게 작동하는지 확인하고
증강된 이미지들을 시각화합니다.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import albumentations as A

# 커스텀 증강 클래스 (yolo_train.py와 동일)
class RoadDrivingAugmentations:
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
                
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.1),

                
                # === 이미지 품질 저하 (비디오 압축, 전송 손실) ===
                A.ImageCompression(
                    quality_range=(75, 95),
                    p=0.1
                ),
                
                # === 대비 제한 적응 히스토그램 균등화 (CLAHE) ===
                A.CLAHE(
                    clip_limit=2.0,          # 대비 제한
                    tile_grid_size=(8, 8),   # 타일 크기
                    p=0.1
                ),
                
                # === 그레이스케일 변환 (야간, 안개 상황) ===
                A.ToGray(p=0.05)            # 5% 확률로 그레이스케일
            ]
            
            # 공간 변형이 없는 증강만 사용
            self.transform = A.Compose(T)
            print(f"[INFO] 자율주행 도로 데이터셋용 증강 파이프라인 로드됨: {len(T)}개 증강")
            
        except ImportError:
            print("[WARNING] albumentations가 설치되지 않음. 증강 비활성화")
        except Exception as e:
            print(f"[WARNING] 증강 초기화 실패: {e}")

    def __call__(self, image):
        """이미지에 증강 적용"""
        if self.transform is None:
            return image
        
        # BGR to RGB 변환 (OpenCV -> matplotlib)
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
            
        # 증강 적용
        augmented = self.transform(image=image_rgb)
        return augmented['image']

def test_augmentations():
    """증강 테스트 실행"""
    
    # 테스트 이미지 경로 (실제 이미지 경로로 변경)
    test_image_path = r"C:\Users\pc\Desktop\dataset\SemanticDataset_final\images\test\cam0\round(20220901140357_autocardata_100)_time(1662009789_1662010100)_camera(00)_1662009794400053506.jpg"
    
    if not os.path.exists(test_image_path):
        print(f"[ERROR] 테스트 이미지를 찾을 수 없습니다: {test_image_path}")
        print("실제 이미지 경로로 수정해주세요.")
        return
    
    # 이미지 로드
    image = cv2.imread(test_image_path)
    if image is None:
        print(f"[ERROR] 이미지를 로드할 수 없습니다: {test_image_path}")
        return
    
    # 증강 클래스 초기화
    augmenter = RoadDrivingAugmentations(p=1.0)
    
    # 원본 이미지
    original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 증강된 이미지들 생성
    augmented_images = []
    for i in range(8):  # 8개의 다른 증강 결과 생성
        aug_img = augmenter(image)
        augmented_images.append(aug_img)
    
    # 시각화
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()
    
    # 원본 이미지
    axes[0].imshow(original)
    axes[0].set_title("원본 이미지", fontsize=12)
    axes[0].axis('off')
    
    # 증강된 이미지들
    for i, aug_img in enumerate(augmented_images):
        axes[i+1].imshow(aug_img)
        axes[i+1].set_title(f"증강 {i+1}", fontsize=12)
        axes[i+1].axis('off')
    
    plt.tight_layout()
    
    # 결과 저장
    output_dir = "augmentation_test_results"
    os.makedirs(output_dir, exist_ok=True)
    
    plt.savefig(os.path.join(output_dir, "road_augmentations_test.png"), 
                dpi=150, bbox_inches='tight')
    plt.show()
    
    # 개별 증강 이미지들도 저장
    for i, aug_img in enumerate(augmented_images):
        # RGB to BGR 변환 (matplotlib -> OpenCV)
        aug_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(output_dir, f"augmented_{i+1}.png"), aug_bgr)
    
    print(f"[INFO] 증강 테스트 완료. 결과가 '{output_dir}' 폴더에 저장되었습니다.")
    
    # 증강 통계 출력
    print("\n=== 증강 설정 요약 ===")
    print("✓ 회전, 좌우반전 제거 (도로 방향성 유지)")
    print("✓ 비오는 환경 시뮬레이션 (ElasticTransform)")
    print("✓ 블러 효과 (비, 안개, 움직임)")
    print("✓ 색상 변화 (날씨별 변화)")
    print("✓ 노이즈 추가 (센서 노이즈)")
    print("✓ 이미지 품질 저하 (압축 아티팩트)")
    print("✓ CLAHE (대비 개선)")
    print("✓ 그레이스케일 (야간/안개)")

if __name__ == "__main__":
    test_augmentations()
