import pickle, numpy as np
import onnxruntime as ort
ort.set_default_logger_severity(3)
print("ORT", ort.__version__, "providers:", ort.get_available_providers())

with open("/workspace/trt_test_inputs.pkl","rb") as f:
    inputs = pickle.load(f)

ONNX = "/workspace/flexglue_weights/flexglue_matcher_baked.onnx"  # 原版 release + baked threshold
for prov in (["CUDAExecutionProvider","CPUExecutionProvider"], ["CPUExecutionProvider"]):
    s = ort.InferenceSession(ONNX, providers=prov)
    actual = s.get_providers()
    feeds = {k: v for k, v in inputs.items() if k in [i.name for i in s.get_inputs()]}
    # fix image_size shape to (1,2) for original onnx expectation
    for k in ("image_size0","image_size1"):
        if k in feeds and feeds[k].ndim == 1:
            feeds[k] = feeds[k][None]
    m0, mscores0, cv = s.run(None, feeds)
    valid = m0[0] > -1
    print(f"providers={actual}  matches={int(valid.sum())}  covis={float(cv[0]):.4f}")
