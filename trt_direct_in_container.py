"""在 triton 容器里直接调 TRT plan 排查. 把 inputs 从 host 预先 pickle 好然后读入."""
import pickle, numpy as np, time
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

print(f"TRT {trt.__version__}")

with open("/workspace/trt_test_inputs.pkl", "rb") as f:
    inputs_np = pickle.load(f)

PLAN = "/workspace/flexglue_weights/flexglue_matcher_plain_fp16_triton.plan"
logger = trt.Logger(trt.Logger.WARNING)
with open(PLAN, "rb") as f:
    engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context()

print("--- engine IO ---")
in_names, out_names = [], []
for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    mode = engine.get_tensor_mode(name)
    shape = engine.get_tensor_shape(name)
    dtype = engine.get_tensor_dtype(name)
    print(f"  {name:>22} {'IN ' if mode==trt.TensorIOMode.INPUT else 'OUT'} shape={tuple(shape)} dtype={dtype}")
    (in_names if mode==trt.TensorIOMode.INPUT else out_names).append(name)

# set dynamic input shapes & upload
d_bufs = {}
for name in in_names:
    arr = inputs_np[name]
    ctx.set_input_shape(name, arr.shape)
    d = cuda.mem_alloc(arr.nbytes)
    cuda.memcpy_htod(d, np.ascontiguousarray(arr))
    d_bufs[name] = d
    ctx.set_tensor_address(name, int(d))

h_outs = {}
for name in out_names:
    shape = tuple(ctx.get_tensor_shape(name))
    dt_map = {trt.DataType.INT64: np.int64, trt.DataType.FLOAT: np.float32, trt.DataType.HALF: np.float16}
    hbuf = np.empty(shape, dtype=dt_map[engine.get_tensor_dtype(name)])
    dbuf = cuda.mem_alloc(hbuf.nbytes)
    ctx.set_tensor_address(name, int(dbuf))
    h_outs[name] = (hbuf, dbuf)

stream = cuda.Stream()
# warmup
ctx.execute_async_v3(stream.handle); stream.synchronize()
t = time.time()
for _ in range(5): ctx.execute_async_v3(stream.handle)
stream.synchronize()
print(f"\nmean latency: {(time.time()-t)/5*1000:.1f}ms")

for name,(h,d) in h_outs.items():
    cuda.memcpy_dtoh_async(h, d, stream)
stream.synchronize()

m0 = h_outs['matches0'][0][0]
sc = h_outs['mscores0'][0][0]
cv = h_outs['covisibility_score'][0][0]
valid = m0 > -1
print(f"\n== DIRECT TRT 结果 ==")
print(f"  matches:     {int(valid.sum())}  / {len(m0)}")
print(f"  covis:       {float(cv):.4f}")
print(f"  mscores range: {sc.min():.4f} ~ {sc.max():.4f}, mean={sc.mean():.4f}")
print(f"  how many mscores > 0: {(sc>0).sum()}")
print(f"  how many mscores == 0: {(sc==0).sum()}")
print(f"  top 10 mscores: {sorted(sc.tolist(), reverse=True)[:10]}")
print(f"  matches0 unique values (first 30): {np.unique(m0)[:30].tolist()}")
