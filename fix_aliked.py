import onnx
import onnx_graphsurgeon as gs
import numpy as np

def precision_surgical_fix(onnx_path, out_path):
    print(f"开始对 ALIKED 进行精准手术...")
    model = onnx.load(onnx_path)
    graph = gs.import_onnx(model)

    # 1. 修复所有的 INT64 常量，这是精度崩溃的根源
    for tensor in graph.tensors().values():
        if isinstance(tensor, gs.Constant) and (tensor.dtype == np.int64 or tensor.dtype == "int64"):
            arr = np.array(tensor.values)
            # 关键：检查并修复那些会导致 TensorRT 自动截断报错的极大数
            # 只要数值在 Int32 范围内，逻辑就不会乱
            if np.any(arr > 2147483647) or np.any(arr < -2147483648):
                print(f"修正溢出常量: {tensor.name}")
                arr = np.clip(arr, -2147483648, 2147483647)
            tensor.values = arr.astype(np.int32)
            tensor.dtype = np.int32

    # 2. 修复所有的 Cast 节点：消除 TensorRT 的自动强制转换警告
    for node in graph.nodes:
        if node.op == "Cast":
            if node.attrs.get("to") == 7: # 7 代表 INT64
                node.attrs["to"] = 6      # 6 代表 INT32
    
    # 3. 核心：修复由于类型不一致导致的加载失败 (针对 Sub, Where 等)
    # 我们遍历所有节点，如果发现输入类型不匹配，强制插入转换
    for node in graph.nodes:
        if len(node.inputs) >= 2:
            # 排除非计算类节点
            if node.op in ["Sub", "Add", "Mul", "Div", "Where"]:
                dtypes = [inp.dtype for inp in node.inputs if hasattr(inp, 'dtype')]
                if len(set(dtypes)) > 1: # 存在类型冲突
                    print(f"正在修复节点类型冲突: {node.name} ({node.op})")
                    target_dtype = dtypes[0] # 以第一个输入的类型为准
                    for i, inp in enumerate(node.inputs):
                        if inp.dtype != target_dtype:
                            # 插入一个内部 Cast
                            cast_res = gs.Variable(name=f"{inp.name}_autofix", dtype=target_dtype)
                            cast_node = gs.Node(op="Cast", attrs={"to": 6 if target_dtype == np.int32 else 1}, 
                                                inputs=[inp], outputs=[cast_res])
                            graph.nodes.append(cast_node)
                            node.inputs[i] = cast_res

    graph.cleanup().toposort()
    onnx.save(gs.export_onnx(graph), out_path)
    print(f"手术成功！已生成修复模型: {out_path}")

precision_surgical_fix("aliked_n16rot_480x640.onnx", "aliked_fixed_final.onnx")
