"""Bake flexglue_matcher_early_stop_fp16.onnx 的 4 个 scalar 阈值为图内常量。

中庸 preset (2026-12-03):
  filter_threshold = 0.1   匹配置信度下限 (与 baseline 一致)
  max_distance_px  = 3.0   几何距离约束, 512 坐标系
  min_covisibility = 0.2   早停触发基线 (baseline=0.0 不触发早停)
  early_stop_decay = 0.3   每层衰减系数, 越低越早停, 1=永不早停

在 2/4/6/8 层处判定 covisibility_score_layer_k < 0.2 * 0.7 ** (9 - k):
  k=2: 0.0165   k=4: 0.0336   k=6: 0.0686   k=8: 0.14
"""
import onnx
from onnx import numpy_helper
import numpy as np
import sys

THRESHOLDS = {
    "filter_threshold": 0.1,
    "max_distance_px":  3.0,
    "min_covisibility": 0.2,
    "early_stop_decay": 0.3,
}

def _replace_in_graph(g, rename):
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp in rename:
                node.input[i] = rename[inp]
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _replace_in_graph(attr.g, rename)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub in attr.graphs:
                    _replace_in_graph(sub, rename)

def patch(path_in, path_out):
    m = onnx.load(path_in)
    g = m.graph

    for name, val in THRESHOLDS.items():
        init = numpy_helper.from_array(np.array(val, np.float32), name=name + "_const")
        g.initializer.append(init)

    rename = {name: name + "_const" for name in THRESHOLDS}
    _replace_in_graph(g, rename)

    new_inputs = [inp for inp in g.input if inp.name not in THRESHOLDS]
    del g.input[:]
    g.input.extend(new_inputs)

    onnx.checker.check_model(m)
    onnx.save(m, path_out)
    print(f"baked -> {path_out}")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        patch(p, p.replace(".onnx", "_baked.onnx"))
