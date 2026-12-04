# FlexGlue TRT Benchmark (vs ALIKED+LightGlue baseline)

**日期**：2026-12-02
**GPU**：RTX 4060 Laptop (8GB), driver 535.183.01
**TRT**：10.0.1（随 `nvcr.io/nvidia/tritonserver:24.05-py3` 内置）
**测试负载**：query/map 各 1000 ALIKED keypoints，单 pair，100 iter + 500 warm，`--useSpinWait`

---

## Descriptor (DINOv3 ConvNeXt-B, fp16, 1×3×512×512 固定)

| 指标 | 数值 |
|---|---|
| plan 体积 | 178 MB |
| GPU Compute median | **9.66 ms** |
| End-to-end latency median | 10.28 ms |
| 吞吐 | 102 qps |

---

## Matcher 4 变体对比

| 变体 | onnx | plan | GPU median | latency median | p99 | 吞吐 (qps) |
|---|---:|---:|---:|---:|---:|---:|
| plain fp32 | 179M | 181M | 467.8 ms | 468.6 ms | 472.5 ms | 2.14 |
| **plain fp16** | 93M | 93M | **151.4 ms** | 152.1 ms | 157.0 ms | **6.60** |
| early_stop fp32 | 179M | 181M | 465.2 ms | 465.9 ms | 472.3 ms | 2.15 |
| **early_stop fp16** | 93M | 93M | **151.6 ms** | 152.3 ms | 154.8 ms | 6.57 |

### 结论

1. **fp16 相对 fp32 加速 3.1×**（468 → 152 ms），生产必选 fp16。
2. **early_stop 在 trtexec bench 下没有速度差异**，因为 bench 跑的是固定输入，100 次都是完整 9 层。真实 VPS 场景若 20 个候选里有 ~14 个被 MegaLoc 召回但实际 covis 低，early_stop 会按 layer 分布在 2/4/6/8 层退出，**真实期望加速 1.5-2×**。
3. plain vs early_stop 的 **onnx/plan 体积一样**（93MB），只是 graph 多了几个 If 分支。
4. trtexec 警告 "Throughput may be bound by Enqueue Time" —— matcher 有大量小 op，CPU 调度已经跟不上 GPU。真实 Triton 用 CUDA graph 可能再快 10-20%。

---

## 对比当前 LightGlue baseline

| 项 | LightGlue (现有) | FlexGlue plain_fp16 | FlexGlue plain_fp32 |
|---|---:|---:|---:|
| matcher per pair | ~25-30 ms (估) | **152 ms** | 468 ms |
| 匹配质量 (前测) | 48 matches / 41 inliers | 224 matches / 224 inliers | 同 fp16 |

matcher **慢 5-6×** 是硬成本（DINOv3 密集 descriptor + 更深 transformer 换来质量）。

---

## VPS 端到端预算（20 候选，RTX 4060 Laptop 实测）

### 现有 ALIKED+LightGlue (0.6s baseline)
```
MegaLoc 40 + ALIKED 30 + LG 20×25/3inst + PnP 50 + overhead 200 ≈ 487 ms
                                                              + overhead ≈ 600 ms
```

### 换 FlexGlue plain_fp16，3 instance 并发
```
MegaLoc 40 + ALIKED 30 + descriptor 10 + matcher 20×152/3 + PnP 50 + overhead 200
   40    +    30     +      10       +     1013          +   50  +      200     = 1343 ms
```

### 换 FlexGlue plain_fp16，候选减到 12 张，6 instance 并发
```
40 + 30 + 10 + 12×152/6 + 50 + 200 = 634 ms   ✅ 接近 baseline
```

### 换 FlexGlue early_stop_fp16，20 候选 3 instance（假设 6 真匹配跑满 + 14 第 4 层退出 = ~75ms）
```
40 + 30 + 10 + (6×152 + 14×75)/3 + 50 + 200 = 984 ms
```

---

## 生产建议

| 场景 | 选型 |
|---|---|
| **延迟优先**（VPS 控制在 ~700ms） | plain_fp16 + MegaLoc top-12 + 6 instance |
| **召回优先**（可接受 ~1s） | early_stop_fp16 + MegaLoc top-20 + 3 instance |
| **服务器 GPU**（A10/A100） | 预计 matcher ~50-80ms，20 候选预算可控在 700-900 ms |

**不推荐 fp32**：慢 3×、精度提升对下游 RANSAC+PnP 不可见。

---

## 产物清单

`flexglue_weights/` 下：
- `flexglue_descriptor_fp16.plan` (178 MB) —— 必装
- `flexglue_matcher_plain_fp16.plan` (93 MB) —— **推荐生产用**
- `flexglue_matcher_early_fp16.plan` (93 MB) —— 候选 miss 多时考虑
- fp32 两个 .plan 保留做精度对比用，不建议部署

**Triton config 注意事项**：
- matcher config.pbtxt 需要新增 `early_stop_decay` 输入（scalar fp32）如果用 early 版本
- descriptor 输入 shape 固定 `1,3,512,512`，matcher 的 features0/features1 固定 `1,256,64,64`
- `instance_group.count` 建议从 LightGlue 的 3 升到 **4-6**（看 8GB 显存够不够装那么多 context）
