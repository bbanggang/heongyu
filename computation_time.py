
"""
대회에서 준  코드 수정
"""


import torch
import time
import math
from ultralytics import YOLO
from thop import profile
import statistics as stats

# 사용자 설정
# 1) 가중치 또는 YAML 경로 (세그/디텍 다 가능)
WEIGHTS = "./yolo11m-seg.pt"      # 예: 세그 사전학습 가중치
# WEIGHTS = r"C:\Users\pc\Desktop\02_SemanticSeg\runs-seg\y11sseg_minaug_rect7\weights\last.pt"  # 본인 체크포인트

# 2) 입력 크기(원하는 실제 해상도). stride 배수로 자동 상향 보정됨.
IN_H, IN_W = 720, 720

# 3) 반복 설정
WARMUP_ITERS = 50
MEASURE_ITERS = 200
REPEATS = 9
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 유틸
def to_stride_multiple(n: int, stride: int) -> int:
    """stride의 배수로 올림."""
    return math.ceil(n / stride) * stride

# 모델 로드
yolo = YOLO(WEIGHTS)
yolo_model = yolo.model.eval().to(DEVICE)   # 순수 nn.Module
stride = int(max(yolo_model.stride)) if hasattr(yolo_model, 'stride') else 32

H = to_stride_multiple(IN_H, stride)
W = to_stride_multiple(IN_W, stride)

print(f"Model: {WEIGHTS}")
print(f"Stride: {stride}, Input requested: ({IN_H},{IN_W}) -> used: ({H},{W})")

# 파라미터 수
total_params = sum(p.numel() for p in yolo_model.parameters())
print(f"Total parameters: {total_params / (1024 ** 2):.3f} M")

# 더미 입력
x = torch.randn(1, 3, H, W, device=DEVICE)

# FLOPs (주의: 입력 해상도 의존, THOP 추정치)
with torch.no_grad():
    flops, params = profile(yolo_model, inputs=(x,), verbose=False)
print(f"Parameters(thop): {params/(1024*1024):.2f} M")
print(f"FLOPs(thop @ {H}x{W}): {flops/(1024**3):.2f} G")

# 결과 저장
with open("FLOPs.txt", "w") as f:
    f.write(f"FLOPs(thop @ {H}x{W}): {flops/(1024**3):.2f} G\n")

# 메모리 피크(rough)
torch.cuda.reset_peak_memory_stats() if DEVICE == 'cuda' else None
with torch.no_grad():
    _ = yolo_model(x)
if DEVICE == 'cuda':
    torch.cuda.synchronize()
    mem_used = torch.cuda.max_memory_allocated() / (1024**2)
    print(f"Peak GPU Memory: {mem_used:.2f} MB")

# 순수 forward 속도 측정 (전처리/패딩 제외)
# - eval + no_grad + 동기화
with torch.no_grad():
    # 워밍업
    for _ in range(WARMUP_ITERS):
        _ = yolo_model(x)
if DEVICE == 'cuda':
    torch.cuda.synchronize()

results = []
for _ in range(REPEATS):
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(MEASURE_ITERS):
            _ = yolo_model(x)
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    t1 = time.time()

    elapsed = t1 - t0
    latency_ms = (elapsed / MEASURE_ITERS) * 1000.0
    results.append(latency_ms)

mean_ms = sum(results) / len(results)
median_ms = stats.median(results)
fps_mean = 1000.0 / mean_ms
fps_median = 1000.0 / median_ms

print("\n========= Speed (per forward; no preprocessing) =========")
print(f"Per-run latencies (ms): {[round(v,3) for v in results]}")
print(f"Mean:   {mean_ms:.3f} ms   (~{fps_mean:.2f} FPS)")
print(f"Median: {median_ms:.3f} ms   (~{fps_median:.2f} FPS)")
