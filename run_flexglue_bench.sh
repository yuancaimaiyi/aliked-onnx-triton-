#!/usr/bin/env bash
# FlexGlue: 4 matcher variants + 1 descriptor → ONNX → TRT plan → benchmark
# Run from /home/yuancaimaiyi/xreal_metaloc/aliked-onnx-triton-/
# Expected total runtime: 1-2 hours (TRT builds dominate).

set -euo pipefail
cd "$(dirname "$0")"

HOST_DIR="$PWD"
W="$HOST_DIR/flexglue_weights"
SRC="$HOST_DIR/FlexGlue"
LOG="$HOST_DIR/flexglue_bench.log"
IMG="nvcr.io/nvidia/tritonserver:24.05-py3"   # 直接用 triton 镜像, 里面就有 trtexec v10.0.1, 和上线环境一致

echo "=== $(date) === bench start" | tee -a "$LOG"

# ---------- 0. 关掉 NodeMaven 代理 (对本脚本整个 shell 生效) ----------
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

# ---------- 1. 检查离线文件 ----------
[ -d "$SRC/onnx" ] || { echo "ERR: $SRC/onnx 不存在"; exit 1; }
[ -f "$W/flexglue.pth" ] || { echo "ERR: $W/flexglue.pth 不存在"; exit 1; }
echo "[1] 离线文件 OK" | tee -a "$LOG"
ls -lh "$W/flexglue.pth" | tee -a "$LOG"

# ---------- 2. 把 pth 放到 export.py 期望的位置 (官方 README 默认 onnx/models/) ----------
# export.py 用 --weights 指定; 下面命令里显式传. 如果 export.py flag 名不对,先在容器里跑 --help 确认
# (你第一次跑之前先手动看一眼 flexglue_src/onnx/export.py 的 argparse)
echo "[2] 请先确认 export.py 的 weights 参数名, 下面假定是 --weights" | tee -a "$LOG"
grep -n 'add_argument' "$SRC/onnx/export.py" | head -20 | tee -a "$LOG"

# ---------- 3. 容器里导出 4 份 matcher onnx (本机 py3.8 过老, torch.onnx.export dynamic_shapes 需 torch>=2.5 需 py>=3.9) ----------
docker run --gpus=all --rm \
  -v "$HOST_DIR:/workspace" \
  "$IMG" bash -c '
set -e
cd /workspace/FlexGlue
echo ">>> pip install torch + onnxscript (triton 容器 py3.10)"
pip install --quiet torch onnx onnxscript onnxruntime opencv-python-headless einops \
  -i https://mirrors.cloud.tencent.com/pypi/simple

W=/workspace/flexglue_weights
PTH=$W/flexglue.pth

for TAG in plain_fp32 plain_fp16 early_fp32 early_fp16; do
  EXTRA=""
  [ "$TAG" = "plain_fp16" ] && EXTRA="--fp16"
  [ "$TAG" = "early_fp32" ] && EXTRA="--early_stop_layers 2,4,6,8"
  [ "$TAG" = "early_fp16" ] && EXTRA="--early_stop_layers 2,4,6,8 --fp16"
  echo ">>> export $TAG  extra=$EXTRA"
  rm -f onnx/models/flexglue_matcher*.onnx
  python3 onnx/export.py --matcher_only --no_fused_attention $EXTRA \
      --weights "$PTH" --output_dir onnx/models
  MATCHER=$(ls onnx/models/flexglue_matcher*.onnx | head -1)
  cp "$MATCHER" "$W/flexglue_matcher_${TAG}.onnx"
  ls -lh "$W/flexglue_matcher_${TAG}.onnx"
done
echo ">>> matcher onnx exports done"
' 2>&1 | tee -a "$LOG"

# ---------- 4. trtexec 编 plan ----------
# 4a. descriptor: 固定 shape
# 4b. 4 个 matcher: dynamic kpts shape (参考用户现有 lightglue plan 的 shape 范围)
docker run --gpus=all --rm \
  -v "$HOST_DIR:/workspace" \
  "$IMG" bash -c '
set -e
W=/workspace/flexglue_weights
TRT=/usr/src/tensorrt/bin/trtexec

echo ">>> build descriptor fp16"
$TRT --onnx=$W/flexglue_descriptor.onnx \
     --saveEngine=$W/flexglue_descriptor_fp16.plan \
     --fp16 --useSpinWait 2>&1 | tail -30

for TAG in plain_fp32 plain_fp16 early_fp32 early_fp16; do
  FP16=""
  [[ "$TAG" == *fp16* ]] && FP16="--fp16"
  echo ">>> build matcher $TAG"
  $TRT --onnx=$W/flexglue_matcher_${TAG}.onnx \
       --saveEngine=$W/flexglue_matcher_${TAG}.plan \
       --minShapes=kpts0:1x1x2,kpts1:1x1x2 \
       --optShapes=kpts0:1x1024x2,kpts1:1x1024x2 \
       --maxShapes=kpts0:1x2048x2,kpts1:1x2048x2 \
       $FP16 --useSpinWait 2>&1 | tail -30
  ls -lh $W/flexglue_matcher_${TAG}.plan
done
echo ">>> all plans built"
' 2>&1 | tee -a "$LOG"

# ---------- 5. benchmark ----------
docker run --gpus=all --rm \
  -v "$HOST_DIR:/workspace" \
  "$IMG" bash -c '
set -e
W=/workspace/flexglue_weights
TRT=/usr/src/tensorrt/bin/trtexec

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo ""

echo "========== descriptor bench =========="
$TRT --loadEngine=$W/flexglue_descriptor_fp16.plan \
     --iterations=100 --warmUp=500 --duration=0 --useSpinWait 2>&1 \
     | grep -E "GPU Compute Time|Latency|Throughput|mean|median|99%" | head -20

for TAG in plain_fp32 plain_fp16 early_fp32 early_fp16; do
  echo ""
  echo "========== matcher $TAG  (1000x1000 kpts) =========="
  $TRT --loadEngine=$W/flexglue_matcher_${TAG}.plan \
       --shapes=kpts0:1x1000x2,kpts1:1x1000x2 \
       --iterations=100 --warmUp=500 --duration=0 --useSpinWait 2>&1 \
       | grep -E "GPU Compute Time|Latency|Throughput|mean|median|99%" | head -20
done
' 2>&1 | tee -a "$LOG"

echo "=== $(date) === bench done. 完整 log 在 $LOG" | tee -a "$LOG"
