"""把 FlexGlue matcher onnx 的 3 个 scalar threshold 输入改成 shape [1],
内部用 Squeeze 还原, 这样 Triton 非 batching 模式能加载."""
import onnx
from onnx import helper, TensorProto
import sys

SCALAR_INPUTS = ["filter_threshold", "max_distance_px", "min_covisibility"]

def patch(path_in, path_out):
    m = onnx.load(path_in)
    g = m.graph

    # 1. 把 scalar 输入改成 shape [1], 并在前面加 Squeeze 节点输出到 *_scalar_v2
    squeeze_nodes = []
    rename_consumer = {}   # old_name -> new_internal_name
    new_inputs = []
    for inp in g.input:
        if inp.name in SCALAR_INPUTS:
            ext = inp.name
            internal = ext + "_scalar"
            new_inp = helper.make_tensor_value_info(
                ext, inp.type.tensor_type.elem_type, [1]
            )
            new_inputs.append(new_inp)
            axes_init = helper.make_tensor(
                f"{ext}_sq_axes", TensorProto.INT64, [1], [0]
            )
            g.initializer.append(axes_init)
            sq = helper.make_node(
                "Squeeze",
                inputs=[ext, f"{ext}_sq_axes"],
                outputs=[internal],
                name=f"Squeeze_{ext}",
            )
            squeeze_nodes.append(sq)
            rename_consumer[ext] = internal
        else:
            new_inputs.append(inp)

    # 2. 所有消费 old scalar name 的 node 改成消费 internal name
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp in rename_consumer:
                node.input[i] = rename_consumer[inp]

    # 3. 更新 graph input, 并把 Squeeze 节点插到最前
    del g.input[:]
    g.input.extend(new_inputs)
    for i, sq in enumerate(squeeze_nodes):
        g.node.insert(i, sq)

    onnx.checker.check_model(m)
    onnx.save(m, path_out)
    print(f"patched -> {path_out}")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        out = p.replace(".onnx", "_triton.onnx")
        patch(p, out)
