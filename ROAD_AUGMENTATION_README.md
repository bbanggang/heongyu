# 자율주행 도로 데이터셋용 증강 설정

## 개요

이 설정은 자율주행을 위한 도로 데이터셋에 최적화된 이미지 증강을 제공합니다. 도로 환경의 특성을 고려하여 회전이나 좌우 반전을 제거하고, 비오는 환경에서의 세그멘테이션 성능을 향상시키기 위한 증강을 포함합니다.

## 주요 특징

### ❌ 제거된 증강 (도로 환경에 부적합)
- **회전 (degrees=0.0)**: 자율주행 카메라는 고정되어 회전하지 않음
- **좌우 반전 (fliplr=0.0)**: 도로의 좌우는 의미가 다름 (차선, 표지판 등)
- **상하 반전 (flipud=0.0)**: 하늘과 땅의 구분이 중요
- **전단 변형 (shear=0.0)**: 도로에서는 전단이 발생하지 않음
- **원근 변형 (perspective=0.0)**: 카메라 각도가 고정됨
- **모자이크 (mosaic=0.0)**: 도로의 연속성 유지
- **믹스업 (mixup=0.0)**: 도로 객체의 정확한 분류 필요

### ✅ 포함된 증강 (도로 환경에 최적화)

#### 1. 날씨/조명 변화 시뮬레이션
```python
A.RandomBrightnessContrast(
    brightness_limit=0.2,    # 밝기 변화: 낮/밤, 구름 변화
    contrast_limit=0.2,      # 대비 변화: 안개, 비 등
    p=0.3
)
```

#### 2. 비오는 환경 시뮬레이션
```python
A.ElasticTransform(
    alpha=1,                 # 변형 강도 (비에 의한 왜곡)
    sigma=50,                # 스무딩 정도
    alpha_affine=50,         # 아핀 변형 강도
    p=0.2                    # 20% 확률로 적용
)
```

#### 3. 블러 효과 (비, 안개, 움직임)
```python
A.Blur(blur_limit=(3, 7), p=0.15)           # 일반 블러
A.MotionBlur(blur_limit=(3, 7), p=0.1)      # 모션 블러
```

#### 4. 색상 변화 (날씨별 색상 변화)
```python
A.HueSaturationValue(
    hue_shift_limit=10,      # 색조 변화 제한: 도로 표지판 색상 유지
    sat_shift_limit=30,      # 채도 변화: 비오는 날의 색상 변화
    val_shift_limit=30,      # 명도 변화: 조명 변화
    p=0.25
)
```

#### 5. 노이즈 및 품질 저하
```python
A.GaussNoise(var_limit=(10.0, 50.0), p=0.1)     # 센서 노이즈
A.ImageCompression(quality_lower=75, quality_upper=95, p=0.1)  # 압축 아티팩트
```

#### 6. 대비 개선
```python
A.CLAHE(
    clip_limit=2.0,          # 대비 제한
    tile_grid_size=(8, 8),   # 타일 크기
    p=0.1
)
```

#### 7. 그레이스케일 변환
```python
A.ToGray(p=0.05)            # 야간, 안개 상황 시뮬레이션
```

## 사용법

### 1. 훈련 실행
```bash
python yolo_train.py
```

### 2. 증강 테스트
```bash
python test_road_augmentations.py
```

### 3. 증강 설정 확인
`yolo_train.py`에서 다음 파라미터들이 자동으로 적용됩니다:

```python
# 기하 증강 (도로 환경에 맞게 제한)
degrees=0.0,         # 회전 제거
translate=0.1,       # 약간의 위치 변화만 허용
scale=0.2,           # 스케일 변화 감소: 0.8~1.2 범위
shear=0.0,           # 전단 변형 제거
perspective=0.0,     # 원근 변형 제거
fliplr=0.0,          # 좌우 반전 제거
flipud=0.0,          # 상하 반전 제거

# 색상/픽셀 증강 (날씨 변화 시뮬레이션)
hsv_h=0.05,          # 색조 변화 감소: 도로 표지판 색상 정확성 유지
hsv_s=0.2,           # 채도 변화: 비오는 날의 색상 변화 시뮬레이션
hsv_v=0.3,           # 명도 변화: 조명 변화 (낮/밤, 구름 등) 시뮬레이션

# 혼합형 증강 끔 (도로 데이터의 일관성 유지)
mosaic=0.0,          # 모자이크 제거
mixup=0.0,           # 믹스업 제거
copy_paste=0.0,      # 복사-붙여넣기 제거
```

## 증강 효과

### 비오는 환경 대응
- **ElasticTransform**: 비에 의한 이미지 왜곡 시뮬레이션
- **Blur/MotionBlur**: 비, 안개, 카메라 흔들림 효과
- **색상 변화**: 비오는 날의 색상 변화

### 조명 변화 대응
- **RandomBrightnessContrast**: 낮/밤, 구름 변화
- **CLAHE**: 대비 개선으로 어두운 환경에서의 가시성 향상
- **ToGray**: 야간, 안개 상황 시뮬레이션

### 센서 노이즈 대응
- **GaussNoise**: 카메라 센서 노이즈
- **ImageCompression**: 비디오 압축 아티팩트

## 주의사항

1. **albumentations 설치 필요**:
   ```bash
   pip install albumentations
   ```

2. **도로 표지판 색상 유지**: `hue_shift_limit=10`으로 제한하여 표지판의 색상 정확성 유지

3. **도로 연속성 유지**: 모자이크, 믹스업 등으로 인한 도로의 불연속성 방지

4. **물리적 일관성**: 복사-붙여넣기 제거로 도로의 물리적 일관성 유지

## 결과 확인

증강 테스트를 실행하면 `augmentation_test_results/` 폴더에 다음이 생성됩니다:
- `road_augmentations_test.png`: 8개의 증강 결과를 한 번에 보여주는 이미지
- `augmented_1.png` ~ `augmented_8.png`: 개별 증강 결과 이미지들

이를 통해 증강이 올바르게 적용되고 있는지 확인할 수 있습니다.

