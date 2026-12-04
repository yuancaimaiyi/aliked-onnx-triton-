"""把 3 个 threshold 替换为图内常量, 移除 scalar 输入."""
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import sys

THRESHOLDS = {
    "filter_threshold": 0.1,
    "max_distance_px":  3.0,
    "min_covisibility": 0.0,
}

def patch(path_in, path_out):
    m = onnx.load(path_in)
    g = m.graph

    # 1. 对每个 threshold 名字, 创建 scalar 常量 initializer; 用 rename 把下游指向 initializer
    for name, val in THRESHOLDS.items():
        init = numpy_helper.from_array(np.array(val, np.float32), name=name + "_const")
        g.initializer.append(init)

    rename = {name: name + "_const" for name in THRESHOLDS}
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp in rename:
                node.input[i] = rename[inp]

    # 2. 去掉 threshold 的 graph input
    new_inputs = [inp for inp in g.input if inp.name not in THRESHOLDS]
    del g.input[:]
    g.input.extend(new_inputs)

    onnx.checker.check_model(m)
    onnx.save(m, path_out)
    print(f"baked -> {path_out}")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        patch(p, p.replace(".onnx", "_baked.onnx"))
