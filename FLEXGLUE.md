# ALIKED + FlexGlue ONNX 推理

## 环境要求

**必须 `onnxruntime-gpu >= 1.19`**。老版本（1.15.x）`com.microsoft::MultiHeadAttention` kernel 有 bug，CPU 结果静默错（自匹配只有 ~16%），CUDA 直接 `cudaErrorIllegalAddress` 崩。

```bash
pip install --upgrade onnxruntime-gpu -i https://mirrors.cloud.tencent.com/pypi/simple
```

## 模型下载

```bash
mkdir -p flexglue_weights && cd flexglue_weights
# NodeMaven 代理下大文件慢，临时 unset
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
for f in flexglue_descriptor.onnx flexglue_matcher.onnx; do
  curl -L -o "$f" "https://ghfast.top/https://github.com/cvg/FlexGlue/releases/download/v0.1/$f"
done
```

两个文件大小：
- `flexglue_descriptor.onnx` 344M (DINOv3 ConvNeXt-B)
- `flexglue_matcher.onnx` 5.3M

## 运行

```bash
# 默认 CUDA EP
python3 infer_flexglue.py \
  --img0 assets/762.397700_left.jpg \
  --img1 assets/frame_001035_perspective_00000006.jpg \
  --aliked ./aliked_n16rot_480x640.onnx \
  --fg_descriptor ./flexglue_weights/flexglue_descriptor.onnx \
  --fg_matcher ./flexglue_weights/flexglue_matcher.onnx \
  --viz_path match_result_flexglue.jpg

# 强制 CPU
python3 infer_flexglue.py --img0 ... --img1 ... --cpu

# 调参
#   --filter_threshold   默认 0.1 (match confidence 下限)
#   --max_distance_px    默认 3.0 (在 512x512 坐标系, inf 关闭)
#   --min_covisibility   默认 0.0 (0 关闭 covisibility 门)
```

## 对比结果 (filter_threshold=0.1, ALIKED 1000 keypoints)

| Pair | LightGlue | FlexGlue | covisibility |
|---|---|---|---|
| 762 vs frame_001035 | 48 | 224 | 1.000 |
| sacre_coeur1 vs 2 | lightglue onnx crash | 250 | 0.982 |
| DSC_0410 vs 0411 | — | 501 | 0.994 |

自匹配健康检查（image0 == image1）: 990/1000 matches, covisibility 0.918。

## Triton 部署

### descriptor
纯标准 ONNX op，输入固定 `1x3x512x512`，trtexec 直接出 .plan：
```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=/models/flexglue_descriptor.onnx \
  --saveEngine=/models/flexglue_descriptor.plan \
  --fp16 --useSpinWait
```

### matcher
用了 `com.microsoft::MultiHeadAttention`，trtexec **不支持**。两条路：

1. **推荐** Triton `onnxruntime_onnx` backend 直接吃 onnx（ORT 原生支持该 op）。
2. 用 FlexGlue 仓库 `onnx/export.py` 重新导出一版去掉 fused MHA（拆成 MatMul+Softmax）再 trtexec。dynamic shape 配法类似 LightGlue：
   ```bash
   /usr/src/tensorrt/bin/trtexec \
     --onnx=/models/flexglue_matcher_nofused.onnx \
     --saveEngine=/models/flexglue_matcher.plan \
     --minShapes=kpts0:1x1x2,kpts1:1x1x2 \
     --optShapes=kpts0:1x1024x2,kpts1:1x1024x2 \
     --maxShapes=kpts0:1x2048x2,kpts1:1x2048x2 \
     --useSpinWait
   ```
   (features0/features1 固定 1x256x64x64, image_size0/1 固定 1x2, 三个 threshold 是 scalar)
