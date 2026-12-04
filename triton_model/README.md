# Triton model repository (生产配置)

Metaloc VPS 线上 Triton 模型仓目录结构。只提交 `config.pbtxt`，**真实权重文件（.plan / .onnx）不入 git**（单个 >94MB，超 GitHub 50MB 警告 / 100MB 硬上限；且 TRT plan 绑 TensorRT/Triton 版本，塞进 git 实用价值低）。

## 目录布局

```
triton_model/
├── feature_descriptor/              # FlexGlue DINOv3 descriptor
│   ├── config.pbtxt                 # ✅ 入 git
│   └── 1/
│       └── model.plan               # ❌ 本地生成 (见下)
└── match_engine_x4/                 # FlexGlue matcher (早停版, 2026-12-03 上线)
    ├── config.pbtxt                 # ✅ 入 git
    └── 1/
        └── model.onnx               # ❌ 本地生成 (见下)
```

> `feature_net_v3_640_480` (ALIKED) 配置不在本仓, 走另一条链路。

---

## 一键重建权重

```bash
# 前置: 下载官方 FlexGlue 权重到 flexglue_weights/
cd /home/yuancaimaiyi/xreal_metaloc/aliked-onnx-triton-
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
curl -L -o flexglue_weights/flexglue_descriptor.onnx \
  "https://ghfast.top/https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue_descriptor.onnx"
curl -L -o flexglue_weights/flexglue_matcher_early_stop_fp16.onnx \
  "https://ghfast.top/https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue_matcher_early_stop_fp16.onnx"

# 1. descriptor: onnx → fp16 TRT plan (必须用目标 Triton 版本的 trtexec 编)
docker run --gpus=all --rm \
  -v $PWD/flexglue_weights:/workspace \
  --entrypoint /bin/bash \
  nvcr.io/nvidia/tritonserver:24.10-py3 -c '
  /usr/src/tensorrt/bin/trtexec \
    --onnx=/workspace/flexglue_descriptor.onnx \
    --saveEngine=/workspace/flexglue_descriptor_fp16.plan \
    --fp16 --useSpinWait'
cp flexglue_weights/flexglue_descriptor_fp16.plan triton_model/feature_descriptor/1/model.plan

# 2. matcher: 早停版 onnx + 中庸 bake (min_covis=0.2, decay=0.3)
python3 bake_thresholds_early.py flexglue_weights/flexglue_matcher_early_stop_fp16.onnx
cp flexglue_weights/flexglue_matcher_early_stop_fp16_baked.onnx triton_model/match_engine_x4/1/model.onnx
```

---

## 部署到线上 Triton model repo

```bash
# 目标: _metaloc_vps_deploy/triton_model/{feature_descriptor,match_engine_x4}
DEPLOY=/home/yuancaimaiyi/文档/wayz/vps-res/all-in-one/metaloc-saas/_metaloc_vps_deploy/triton_model
cp triton_model/feature_descriptor/config.pbtxt     $DEPLOY/feature_descriptor/config.pbtxt
cp triton_model/match_engine_x4/config.pbtxt        $DEPLOY/match_engine_x4/config.pbtxt
cp triton_model/feature_descriptor/1/model.plan     $DEPLOY/feature_descriptor/1/model.plan
cp triton_model/match_engine_x4/1/model.onnx        $DEPLOY/match_engine_x4/1/model.onnx

cd /home/yuancaimaiyi/文档/wayz/vps-res/all-in-one/metaloc-saas/_metaloc_vps_deploy
docker-compose -f docker-compose-infra.yml restart triton-inference-server
curl -sf http://localhost:8000/v2/models/match_engine_x4/ready && echo READY
```

---

## 回滚 matcher 为 baseline (非早停版)

如果早停版出问题, 本地保留了 baseline onnx 备份:
```bash
# baseline (无早停) 的生成命令:
curl -L -o flexglue_weights/flexglue_matcher_fp16.onnx \
  "https://ghfast.top/https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue_matcher_fp16.onnx"
python3 bake_thresholds.py flexglue_weights/flexglue_matcher_fp16.onnx
cp flexglue_weights/flexglue_matcher_fp16_baked.onnx \
   $DEPLOY/match_engine_x4/1/model.onnx
```

---

## 当前 match_engine_x4 配置要点 (2026-12-03 升级)

- **模型**: `flexglue_matcher_early_stop_fp16_baked.onnx` (早停版)
- **Bake preset**: `filter=0.1 / max_dist=3.0 / min_covis=0.2 / early_stop_decay=0.3`
- **实测 4060 Laptop**:
  - 高共视 pair : 128 ms, 224 matches, 224/224 RANSAC (无损)
  - 极弱共视 (covis≈0.13): 105 ms, layer 8 触发早停, 墙钟 -17%
- **VPS 零改动**: 接口、输出字段完全兼容 baseline

详见 `FLEXGLUE_TRITON_DEPLOY.md`。
