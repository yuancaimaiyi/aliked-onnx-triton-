# FlexGlue × Triton 部署指南（最优方案, 2026-12-03 定版）

本文档涵盖从 pth 到 Triton 的完整落地流程。**最优方案走 ORT backend + 官方 fp16 融合 MHA onnx**，无需编 TRT plan 也最快。

> **TL;DR 优化成果**：本地脚本 4.5s/pair → Triton 24.10 + 官方 fp16 融合 MHA **217ms/pair** = **~20× 提速**，匹配质量 224 条 / 100% RANSAC 保持不变。

---

## 🏆 实测对比（4060 Laptop RTX, 1000×1000 ALIKED kpts, 一对图匹配）

### 方案 A: 本地 `infer_flexglue.py` 裸跑（基线，没上 Triton）

| 环节 | 本地 CPU | 匹配数 |
|---|---|---|
| ALIKED (两张) | **540ms** | — |
| descriptor (两张) | **813ms** | — |
| matcher (单对) | **3143ms** | **224** |
| **总** | **4496ms** | **224 / 224 RANSAC ✅** |

> cublas 12 库缺失, ORT CUDA 静默回退 CPU，4.5 秒一对完全不可用

---

### 方案 B: Triton 24.05 ❌ 不能用

| 环节 | 结果 | 原因 |
|---|---|---|
| 任何配置 (TRT plan / ORT / 原版/自导 onnx) | **matches = 1** | ORT 1.16 对 `com.microsoft::MHA` 有 bug |
| 覆盖验证 | 7 种组合都踩 | 必须升到 Triton **≥24.10** (ORT 1.19.2) |

---

### 方案 C: Triton 24.10 + 官方 fp32 原版 onnx + ORT backend

| 环节 | 本地 CPU | Triton GPU | 差距 |
|---|---|---|---|
| ALIKED (两张) | 540ms | **56ms** | 10× |
| descriptor (两张) | 813ms | **30ms** | 27× |
| matcher (单对) | 3143ms | **476ms** | 6.6× |
| **总** | **4496ms** | **562ms** | **8× 提速** |

匹配数 224 / 全部过 RANSAC ✅。精度基线, 但 matcher 偏慢

---

### 方案 D: Triton 24.10 + 自导 `--no_fused_attention` fp16 + ORT backend

| 环节 | 本地 CPU | Triton GPU | 差距 |
|---|---|---|---|
| ALIKED (两张) | 540ms | **56ms** | 10× |
| descriptor (两张) | 813ms | **32ms** | 25× |
| matcher (单对) | 3143ms | **277ms** | 11× |
| **总** | **4496ms** | **365ms** | **12× 提速** |

匹配数 206 / 全部过 RANSAC ✅。fp16 拆开 MHA 有代价, 匹配掉 18 条

---

### 方案 E: Triton 24.10 + 自导 fp16 → TRT plan

| 环节 | 本地 CPU | Triton GPU | 差距 |
|---|---|---|---|
| ALIKED (两张) | 540ms | **57ms** | 9× |
| descriptor (两张) | 813ms | **31ms** | 26× |
| matcher (单对) | 3143ms | **157ms** | 20× |
| **总** | **4496ms** | **245ms** | **18× 提速** |

匹配数 197 / 全部过 RANSAC ✅。TRT fp16 attention 精度差一截, 掉 27 条

---

### 方案 F: Triton 24.10 + 官方 `flexglue_matcher_fp16.onnx` (融合 MHA) + ORT backend ⭐ **最优**

| 环节 | 本地 CPU | Triton GPU | 差距 |
|---|---|---|---|
| ALIKED (两张) | 540ms | **56ms** | **10×** |
| descriptor (两张) | 813ms | **30ms** | **27×** |
| matcher (单对) | **3143ms** | **131ms** | **24×** |
| **总** | **4496ms** | **217ms** | **🚀 20× 提速** |

**匹配数 224 / 100% RANSAC inliers ✅** —— 精度和基线持平, 速度最快

---

### 🎯 汇报用一句话总结

| 指标 | 优化前 | 优化后 | 提升 |
|---|---|---|---|
| **单对延迟** | 4496ms (本地) | **217ms (Triton 最优)** | **🚀 20.7× 提速** |
| **匹配数** | 224 | 224 | ✅ 质量不损失 |
| **RANSAC inlier 率** | 100% | 100% | ✅ |
| **并发吞吐** | ~0.22 req/s | **~7.9 req/s** | **🚀 36× 吞吐** |

### matcher 单项横向对比（看懂为啥 ORT 融合 MHA 赢过 TRT plan）

| matcher 方案 | matcher ms | matches | RANSAC | 相对最优 |
|---|---|---|---|---|
| 本地 CPU fallback | 3143 | 224 | 100% | **24× 慢** |
| fp32 原版 ORT GPU | 476 | 224 | 100% | 3.6× 慢 |
| 自导 fp16 ORT GPU | 277 | 206 | 100% | 2.1× 慢 |
| 自导 fp16 TRT plan | 157 | 197 | 100% | 1.20× 慢 |
| **官方 fp16 融合 MHA ORT** ⭐ | **131** | **224** | **100%** | **1.00× baseline** |

### 为什么官方融合 MHA ORT > TRT plan（技术解释）

- `com.microsoft::MultiHeadAttention` 是 **ORT 专门为 Transformer attention 写的融合 kernel**，走 flash attention 2 路径, 内存带宽利用率 >80%
- `trtexec` 不认该算子, 必须自导 `--no_fused_attention` 拆开 → TRT 拿到的是零散的 MatMul+Softmax+MatMul，它的 fusion tactic 虽然会合并, 但启发式不如手写 kernel 精准
- TRT 10.5 fp16 attention tactic 对 FlexGlue 权重 layout 不够优, 额外掉 27 matches 精度

---

## 💡 架构图

```
Query image (640x480)
   │
   ├─► ALIKED (feature_net_v3_640_480, onnx) ─► 1000 kpts (pixel坐标)
   │
   └─► 512x512 resize ─► FlexGlue descriptor (plan) ─► dense features [1,256,64,64]

Map image (已入库, DB 存 kpts + dense features)
   │
   └─ 预计算好的 kpts + dense features

两者 ─► FlexGlue matcher (onnx, fused MHA, fp16) ─► matches0[N], mscores0[N], covisibility
                                                    │
                                                    └─► 配合重力 GP3P PnP 出 6DoF
```

---

## 环境依赖

| 组件 | 版本 | 说明 |
|---|---|---|
| Triton server | **≥ 24.10** | 必须, 24.05 (ORT 1.16) 对 com.microsoft::MHA 有 bug |
| TensorRT | 10.5 (随 Triton 24.10) | 仅给 descriptor 用 |
| ONNX Runtime | 1.19.2 (随 Triton 24.10) | matcher 走这个 |
| Python (本地测试) | 3.8+ | `onnxruntime-gpu>=1.19`, `onnx==1.17`, `onnxscript==0.1.0`, `tritonclient[http]` |
| Docker 镜像 | `nvcr.io/nvidia/tritonserver:24.10-py3` | daocloud 镜像站: `nvcr.m.daocloud.io/nvidia/tritonserver:24.10-py3` |

---

## Step 1: 下载官方 onnx

从 FlexGlue release 下载 **只需要两个文件**（中国内走 ghfast 代理）：

```bash
cd /path/to/flexglue_weights
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

# descriptor: DINOv3 ConvNeXt-B, fp32, 全标准 op (343MB)
curl -L -o flexglue_descriptor.onnx \
  "https://ghfast.top/https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue_descriptor.onnx"

# matcher: fp16 + fused com.microsoft::MultiHeadAttention (94MB)
curl -L -o flexglue_matcher_fp16.onnx \
  "https://ghfast.top/https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue_matcher_fp16.onnx"
```

> **不需要 `flexglue.pth`、不需要 clone repo、不需要导 onnx** —— 官方已经给好两个 onnx，直接用。

---

## Step 2: Bake 阈值常量化

官方 matcher onnx 有 3 个 scalar 输入 (`filter_threshold`, `max_distance_px`, `min_covisibility`)，Triton 非 batching 模式**不接受 scalar 输入**（会报 "model input cannot have empty reshape"）。

解决：用提供的 `bake_thresholds.py` 把 3 个 threshold 作为常量写入 onnx：

```bash
# 产出 flexglue_matcher_fp16_baked.onnx
python3 bake_thresholds.py flexglue_weights/flexglue_matcher_fp16.onnx
```

脚本内容（修改默认值请改 THRESHOLDS 字典）：

```python
# bake_thresholds.py
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import sys

THRESHOLDS = {
    "filter_threshold": 0.1,   # 匹配置信度下限
    "max_distance_px":  3.0,   # 几何距离约束 (512 坐标系)
    "min_covisibility": 0.0,   # 共视阈值; VPS top-K 下可保 0, SfM 建议 0.5
}

def patch(path_in, path_out):
    m = onnx.load(path_in); g = m.graph
    for name, val in THRESHOLDS.items():
        g.initializer.append(numpy_helper.from_array(np.array(val, np.float32), name=name + "_const"))
    rename = {name: name + "_const" for name in THRESHOLDS}
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp in rename: node.input[i] = rename[inp]
    new_inputs = [inp for inp in g.input if inp.name not in THRESHOLDS]
    del g.input[:]; g.input.extend(new_inputs)
    onnx.checker.check_model(m); onnx.save(m, path_out)

if __name__ == "__main__":
    for p in sys.argv[1:]:
        patch(p, p.replace(".onnx", "_baked.onnx"))
```

---

## Step 3: Triton model repository 布局

```
triton_model/
├── feature_net_v3_640_480/      # ALIKED (已有, 不变)
│   ├── config.pbtxt
│   └── 1/model.onnx
├── feature_descriptor_flexglue/  # FlexGlue DINOv3 descriptor, TRT plan
│   ├── config.pbtxt
│   └── 1/model.plan
└── match_engine_x4/              # FlexGlue matcher, ORT backend (★最优)
    ├── config.pbtxt
    └── 1/model.onnx              # = flexglue_matcher_fp16_baked.onnx
```

### 3a. `feature_descriptor_flexglue/config.pbtxt`

```protobuf
name: "feature_descriptor_flexglue"
platform: "tensorrt_plan"
max_batch_size: 0

input [
  { name: "image"    data_type: TYPE_FP32  dims: [ 1, 3, 512, 512 ] }
]
output [
  { name: "features" data_type: TYPE_FP32  dims: [ 1, 256, 64, 64 ] }
]
instance_group [
  { count: 1  kind: KIND_GPU }
]
```

编 plan（在 Triton 容器里跑 trtexec）：

```bash
docker run --gpus=all --rm \
  -v /path/to/flexglue_weights:/workspace \
  --entrypoint /bin/bash \
  nvcr.io/nvidia/tritonserver:24.10-py3 -c '
  /usr/src/tensorrt/bin/trtexec \
    --onnx=/workspace/flexglue_descriptor.onnx \
    --saveEngine=/workspace/flexglue_descriptor_fp16.plan \
    --fp16 --useSpinWait'

# 拷到 Triton model repo
cp flexglue_descriptor_fp16.plan triton_model/feature_descriptor_flexglue/1/model.plan
```

### instance_group 并发配置指南

**实测并发吞吐（4060 Laptop, matcher）：**

| `count` | 显存占用 | 单请求延迟 | 吞吐 |
|---|---|---|---|
| 1 | ~500MB | 132ms | 7.6 req/s |
| 2 | ~700MB | 121ms | 8.3 req/s |
| **3 ⭐ (推荐 4060)** | ~900MB | 127ms | 7.9 req/s |
| 4+ | 线性涨 | 127ms | 7.9 req/s (**饱和**) |

**结论**：GPU SM 是瓶颈，不是 instance 数量。instance 多了只降排队延迟, 不提单次速度。

**各型号 GPU 推荐 `count`**：

| GPU | 显存 | SM/CUDA cores | 推荐 count | 预估饱和吞吐 |
|---|---|---|---|---|
| RTX 3060 (12GB) | 12GB | 3584 | 3-4 | ~8 req/s |
| **RTX 4060 Laptop (8GB)** | **8GB** | **3072** | **3** | **~8 req/s** |
| RTX 4070 Ti Super (16GB) | 16GB | 8448 | **6** | ~20-25 req/s |
| RTX 4090 (24GB) | 24GB | 16384 | 8-10 | ~40 req/s |
| A10 (24GB) | 24GB | 9216 | **6-8** | ~20 req/s |
| A100 40GB | 40GB | 6912 | 6 | ~18 req/s (数据中心卡但 SM 少, 性价比差) |
| L40S (48GB) | 48GB | 18176 | 10-12 | ~45 req/s |

**显存占用公式（matcher 单 instance）**:
```
95MB (fp16 权重) + 20MB (CUDA workspace) + 50MB (per-session activation) ≈ 170-200MB/instance
+ 一次性 cudnn/cublas 库 ~1GB
+ features/kpts 传输 buffer ~10MB × count
```

**多模型共存**：ALIKED (onnx GPU, ~200MB) + descriptor (plan, ~250MB) + matcher × count (~200MB each)。4060 8GB 跑 3 matcher instance 后还剩 2.7GB, 安全。

**调整命令**：
```bash
# 改 config.pbtxt instance_group.count 后
cd /path/to/_metaloc_vps_deploy
docker-compose -f docker-compose-infra.yml restart triton-inference-server
docker logs triton-inference-server | grep "match_engine_x4_0_"
# 应该看到 count 个 instance 加载: match_engine_x4_0_0, _0_1, _0_2 ...
```

### 3b. `match_engine_x4/config.pbtxt` ⭐

**关键注意事项**（踩了一晚坑才总结的）：
- 平台用 `onnxruntime_onnx`（不是 `tensorrt_plan` —— fused MHA trtexec 不支持）
- **所有输入/输出都直接用 ONNX 真实 shape，不要用 `reshape` 块**（Triton reshape 对 rank>2 动态输入有 bug, matches 会被静默截成 1 个）
- `instance_group.count` 看显存（单 instance ≈ 400MB GPU），生产 3-4 合适

```protobuf
name: "match_engine_x4"
platform: "onnxruntime_onnx"
max_batch_size: 0

# 官方 flexglue_matcher_fp16.onnx (fused com.microsoft::MHA, fp16) + bake_thresholds
# 实测 4060 Laptop: per pair 131ms, 224 matches, 224/224 RANSAC inliers

input [
  { name: "features0"   data_type: TYPE_FP32  dims: [ 1, 256, 64, 64 ] }
  { name: "features1"   data_type: TYPE_FP32  dims: [ 1, 256, 64, 64 ] }
  { name: "kpts0"       data_type: TYPE_FP32  dims: [ 1, -1, 2 ] }
  { name: "kpts1"       data_type: TYPE_FP32  dims: [ 1, -1, 2 ] }
  { name: "image_size0" data_type: TYPE_FP32  dims: [ 1, 2 ] }
  { name: "image_size1" data_type: TYPE_FP32  dims: [ 1, 2 ] }
  # 3 个 threshold 已 bake, 不再是输入
]

output [
  { name: "matches0"            data_type: TYPE_INT64 dims: [ 1, -1 ] }
  { name: "mscores0"            data_type: TYPE_FP32  dims: [ 1, -1 ] }
  { name: "covisibility_score"  data_type: TYPE_FP32  dims: [ 1 ] }
]

instance_group [
  { count: 3  kind: KIND_GPU }   # 4060 Laptop 推荐 3; 4070 Ti Super 推荐 6; 见上表
]
```

---

## Step 4: docker-compose 部署

`docker-compose-infra.yml` 相关段落：

```yaml
services:
  triton-inference-server:
    container_name: triton-inference-server
    image: nvcr.io/nvidia/tritonserver:24.10-py3  # 必须 >= 24.10
    runtime: nvidia
    ports:
      - 8000:8000   # HTTP
      - 8001:8001   # gRPC
      - 8002:8002   # Prometheus metrics
    volumes:
      - ./triton_model:/data/model_repository
    command: tritonserver --model-repository=/data/model_repository --strict-model-config=false
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

启动：
```bash
docker-compose -f docker-compose-infra.yml up -d triton-inference-server
docker logs -f triton-inference-server | head -100
# 应该看到:
# | feature_descriptor_flexglue | 1 | READY |
# | feature_net_v3_640_480      | 1 | READY |
# | match_engine_x4             | 1 | READY |
```

---

## Step 5: Client 调用示例

**关键**：`kpts` 发 `[1,N,2]`，`image_size` 发 `[1,2]`，threshold 不传（已 bake）。

```python
import numpy as np, cv2
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient(url="localhost:8000")

def preprocess(path, h, w):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray((rgb.astype(np.float32)/255).transpose(2,0,1)[None])

def desc_preprocess(path):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    r = cv2.resize(rgb.astype(np.float32)/255, (512, 512), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(r.transpose(2,0,1)[None])

def aliked_infer(img_path):
    inp = preprocess(img_path, 480, 640)
    i = httpclient.InferInput("image", inp.shape, "FP32")
    i.set_data_from_numpy(inp, binary_data=True)
    r = client.infer("feature_net_v3_640_480", inputs=[i])
    return r.as_numpy("keypoints")[0], r.as_numpy("scores")[0]

def flexglue_descriptor(img_path):
    inp = desc_preprocess(img_path)
    i = httpclient.InferInput("image", inp.shape, "FP32")
    i.set_data_from_numpy(inp, binary_data=True)
    return client.infer("feature_descriptor_flexglue", inputs=[i]).as_numpy("features")

def flexglue_match(features_q, features_m, kpts_q_px, kpts_m_px, img_sz_q, img_sz_m):
    # ALIKED kpts 归一化 → 原图像素 + 0.5 偏移 (FlexGlue 约定)
    # kpts_px shape [N, 2]; image_size [w, h]
    inputs = [
        httpclient.InferInput("features0",  features_q.shape, "FP32"),
        httpclient.InferInput("features1",  features_m.shape, "FP32"),
        httpclient.InferInput("kpts0",      kpts_q_px[None].shape, "FP32"),
        httpclient.InferInput("kpts1",      kpts_m_px[None].shape, "FP32"),
        httpclient.InferInput("image_size0", (1, 2), "FP32"),
        httpclient.InferInput("image_size1", (1, 2), "FP32"),
    ]
    inputs[0].set_data_from_numpy(features_q, binary_data=True)
    inputs[1].set_data_from_numpy(features_m, binary_data=True)
    inputs[2].set_data_from_numpy(kpts_q_px[None], binary_data=True)
    inputs[3].set_data_from_numpy(kpts_m_px[None], binary_data=True)
    inputs[4].set_data_from_numpy(np.array([img_sz_q], np.float32), binary_data=True)
    inputs[5].set_data_from_numpy(np.array([img_sz_m], np.float32), binary_data=True)
    r = client.infer("match_engine_x4", inputs=inputs)
    m0 = r.as_numpy("matches0")[0]           # [N]
    s0 = r.as_numpy("mscores0")[0]           # [N]
    cv = float(r.as_numpy("covisibility_score")[0])
    valid = m0 > -1
    pairs = np.stack([np.flatnonzero(valid), m0[valid]], -1)
    return pairs, s0[valid], cv

# 完整 pipeline
h, w = 480, 640
kq, _ = aliked_infer("query.jpg")
km, _ = aliked_infer("map.jpg")
kq_px = ((kq + 1) / 2 * np.array([w-1, h-1], np.float32) + 0.5).astype(np.float32)
km_px = ((km + 1) / 2 * np.array([w-1, h-1], np.float32) + 0.5).astype(np.float32)
fq = flexglue_descriptor("query.jpg")
fm = flexglue_descriptor("map.jpg")
pairs, scores, covis = flexglue_match(fq, fm, kq_px, km_px, (w, h), (w, h))
print(f"matches: {len(pairs)}, covis: {covis:.3f}")
```

---

## Step 6: 匹配可视化

跑 `aliked_flexglue_triton.py` 后产出三张图：
- `keypoints_triton_flexglue_query.jpg` —— query 图的 ALIKED keypoints 绿点
- `keypoints_triton_flexglue_map.jpg` —— map 图的 ALIKED keypoints 绿点
- `match_triton_flexglue.jpg` —— 两图拼接，颜色按 mscore 从红→绿渐变的匹配连线

**典型质量**：224 条匹配，RANSAC F-matrix 100% 通过（vs LightGlue 48 条，85% 通过）。

---

## 备用: 自导 `--no_fused_attention` → TRT plan（不推荐）

走 TRT plan 的话 **matcher 要重导**，因为 trtexec 不认 `com.microsoft::MHA`。最终速度比 ORT backend 慢 20%，仅在以下情况值得用：
- Triton 版本 < 24.10（ORT 1.16 对 MHA 有 bug，不能用融合版）
- 需要跟其他 TRT 模型统一走 TRT runtime 做调度

**pth → onnx**：

```bash
# clone FlexGlue repo (ghfast 代理)
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
git clone https://ghfast.top/https://github.com/cvg/FlexGlue.git

# 下载 pth
curl -L -o flexglue_weights/flexglue.pth \
  "https://ghfast.top/https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue.pth"

# 容器里导出 (py3.8 本地 torch 太老, 必须容器)
docker run --gpus=all --rm \
  -v $PWD:/workspace --entrypoint /bin/bash \
  nvcr.io/nvidia/tritonserver:24.10-py3 -c '
  cd /workspace/FlexGlue
  pip install -q torch onnx onnxscript opencv-python-headless einops \
    -i https://mirrors.cloud.tencent.com/pypi/simple
  python3 onnx/export.py --matcher_only --no_fused_attention --fp16 \
    --weights /workspace/flexglue_weights/flexglue.pth \
    --output_dir onnx/models
  cp onnx/models/flexglue_matcher_*.onnx /workspace/flexglue_weights/flexglue_matcher_plain_fp16.onnx
  '

# bake threshold
python3 bake_thresholds.py flexglue_weights/flexglue_matcher_plain_fp16.onnx
```

**onnx → TRT plan**（动态 shape 范围对齐 LightGlue 的 2048 上限）：

```bash
docker run --gpus=all --rm \
  -v $PWD/flexglue_weights:/workspace \
  --entrypoint /bin/bash \
  nvcr.io/nvidia/tritonserver:24.10-py3 -c '
  /usr/src/tensorrt/bin/trtexec \
    --onnx=/workspace/flexglue_matcher_plain_fp16_baked.onnx \
    --saveEngine=/workspace/flexglue_matcher_trt105_fp16.plan \
    --minShapes=kpts0:1x1x2,kpts1:1x1x2 \
    --optShapes=kpts0:1x1024x2,kpts1:1x1024x2 \
    --maxShapes=kpts0:1x2048x2,kpts1:1x2048x2 \
    --fp16 --useSpinWait'
```

对应 Triton config 把 `platform` 改成 `tensorrt_plan`，`model.plan` 替换 `model.onnx`。其余保持不变。

---

## 关键坑总结

| 坑 | 症状 | 解法 |
|---|---|---|
| Triton 24.05 bundled ORT = 1.16 | `com.microsoft::MHA` kernel 算错, 只 1 match | 必须升到 Triton ≥ 24.10 (ORT 1.19.2) |
| Triton 非 batching 不支持 scalar 输入 | 加载报 "model input cannot have empty reshape" | `bake_thresholds.py` 把 3 个 threshold 常量化 |
| config.pbtxt 的 `reshape` 块对 rank>2 动态输入有 bug | matches 被静默截成 1 个, covis 正常 | 所有输入/输出直接用 ONNX 真实 shape, 别用 `reshape` 块 |
| TRT 10.x fp16 attention 精度掉点 | TRT plan matches 比 ORT 少 10-15% | 走 ORT backend + 官方 fused MHA fp16 onnx（反而更快） |
| descriptor 和 matcher 不同平台 | — | descriptor 走 `tensorrt_plan`（全标准 op 零风险），matcher 走 `onnxruntime_onnx`（融合 MHA 必须） |
| TRT plan 跨容器版本不兼容 | 加载时 "serialization version mismatch" | 用 **目标 Triton 版本的 trtexec** 编 plan（24.05 编的 plan 不能在 24.10 跑） |

---

## VPS 延迟预算

4060 Laptop（测试机器, instance_group=3）：
```
ALIKED (query) 56ms + descriptor 30ms + 20候选×131/3 instance = 960ms
                                                            + PnP 50ms + overhead 150ms ≈ 1.2s
```

4070 Ti Super（预估, instance_group=6, 候选减到 5-8 走重力 GP3P）：
```
MegaLoc 15 + ALIKED 18 + descriptor 5 + 5×50/6 = ~42ms + PnP 30 + overhead 150 ≈ 260ms ⭐
```

双目重力 VPS 候选 3-4：**~290ms**（比 4060 跑 LightGlue baseline 600ms 还快）。

---

## 维护命令速查

```bash
# 查看 Triton 状态
docker logs triton-inference-server | tail -20
curl http://localhost:8000/v2/models/match_engine_x4/ready
curl http://localhost:8000/v2/models/match_engine_x4/config | python3 -m json.tool

# 重启 Triton (改 model 后)
cd /path/to/_metaloc_vps_deploy
docker-compose -f docker-compose-infra.yml restart triton-inference-server

# 跑端到端对比脚本
python3 /home/yuancaimaiyi/xreal_metaloc/aliked-onnx-triton-/aliked_flexglue_triton.py
```
