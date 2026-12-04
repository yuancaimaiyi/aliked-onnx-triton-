"""Triton 版 ALIKED + FlexGlue 端到端推理.

需要 Triton 已加载:
  - feature_net_v3_640_480      (ALIKED, onnxruntime_onnx)
  - feature_descriptor_flexglue (FlexGlue descriptor, tensorrt_plan)
  - match_engine_x4             (FlexGlue matcher, tensorrt_plan)
"""
import os
import time

import cv2
import numpy as np
import tritonclient.http as httpclient

from infer import draw_matches, visualize_keypoints

# ---------------- config ----------------
TRITON_URL = "localhost:8000"
QUERY = "assets/762.397700_left.jpg"
MAP   = "assets/frame_001035_perspective_00000006.jpg"

ALIKED_TRITON = "feature_net_v3_640_480"
DESC_TRITON   = "feature_descriptor_flexglue"
MATCH_TRITON  = "match_engine_x4"

FILTER_THRESHOLD = 0.1
MAX_DISTANCE_PX  = 3.0
MIN_COVISIBILITY = 0.0

ALIKED_H, ALIKED_W = 480, 640
DESC_SIZE = 512


# ---------------- utils ----------------
def read_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return bgr, rgb


def aliked_preprocess(rgb):
    if rgb.shape[:2] != (ALIKED_H, ALIKED_W):
        rgb = cv2.resize(rgb, (ALIKED_W, ALIKED_H), interpolation=cv2.INTER_LINEAR)
    t = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(t.transpose(2, 0, 1)[None])


def desc_preprocess(rgb):
    img = rgb.astype(np.float32) / 255.0
    r = cv2.resize(img, (DESC_SIZE, DESC_SIZE), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(r.transpose(2, 0, 1)[None])


def recover_kpts(k_norm, w, h):
    # ALIKED kpts in [-1,1] → pixel coords of original image; +0.5 for FlexGlue center convention
    return ((k_norm + 1) / 2 * np.array([w - 1, h - 1], np.float32) + 0.5).astype(np.float32)


# ---------------- Triton pipeline ----------------
def run_triton(client, query_bgr, query_rgb, map_bgr, map_rgb):
    t_total = time.time()
    h_q, w_q = query_bgr.shape[:2]
    h_m, w_m = map_bgr.shape[:2]

    # --- ALIKED query ---
    q_in = aliked_preprocess(query_rgb)
    inp = httpclient.InferInput("image", q_in.shape, "FP32")
    inp.set_data_from_numpy(q_in, binary_data=True)
    t0 = time.time()
    r = client.infer(ALIKED_TRITON, inputs=[inp])
    t_aliked_q = time.time() - t0
    k_q = r.as_numpy("keypoints")[0]
    s_q = r.as_numpy("scores")[0]

    # --- ALIKED map ---
    m_in = aliked_preprocess(map_rgb)
    inp = httpclient.InferInput("image", m_in.shape, "FP32")
    inp.set_data_from_numpy(m_in, binary_data=True)
    t0 = time.time()
    r = client.infer(ALIKED_TRITON, inputs=[inp])
    t_aliked_m = time.time() - t0
    k_m = r.as_numpy("keypoints")[0]
    s_m = r.as_numpy("scores")[0]

    kpts_q_px = recover_kpts(k_q, w_q, h_q)
    kpts_m_px = recover_kpts(k_m, w_m, h_m)

    # --- FlexGlue descriptor (生产中 map 侧离线算好) ---
    q_dinp = desc_preprocess(query_rgb)
    inp = httpclient.InferInput("image", q_dinp.shape, "FP32")
    inp.set_data_from_numpy(q_dinp, binary_data=True)
    t0 = time.time()
    r = client.infer(DESC_TRITON, inputs=[inp])
    t_desc_q = time.time() - t0
    feats_q = r.as_numpy("features")

    m_dinp = desc_preprocess(map_rgb)
    inp = httpclient.InferInput("image", m_dinp.shape, "FP32")
    inp.set_data_from_numpy(m_dinp, binary_data=True)
    t0 = time.time()
    r = client.infer(DESC_TRITON, inputs=[inp])
    t_desc_m = time.time() - t0
    feats_m = r.as_numpy("features")

    # --- FlexGlue matcher ---
    img_size_q = np.array([[w_q, h_q]], np.float32)
    img_size_m = np.array([[w_m, h_m]], np.float32)
    kpts_q_in = kpts_q_px[None]
    kpts_m_in = kpts_m_px[None]

    inputs = [
        httpclient.InferInput("features0", feats_q.shape, "FP32"),
        httpclient.InferInput("features1", feats_m.shape, "FP32"),
        httpclient.InferInput("kpts0", kpts_q_in.shape, "FP32"),
        httpclient.InferInput("kpts1", kpts_m_in.shape, "FP32"),
        httpclient.InferInput("image_size0", img_size_q.shape, "FP32"),
        httpclient.InferInput("image_size1", img_size_m.shape, "FP32"),
    ]
    inputs[0].set_data_from_numpy(feats_q, binary_data=True)
    inputs[1].set_data_from_numpy(feats_m, binary_data=True)
    inputs[2].set_data_from_numpy(kpts_q_in, binary_data=True)
    inputs[3].set_data_from_numpy(kpts_m_in, binary_data=True)
    inputs[4].set_data_from_numpy(img_size_q, binary_data=True)
    inputs[5].set_data_from_numpy(img_size_m, binary_data=True)
    t0 = time.time()
    r = client.infer(MATCH_TRITON, inputs=inputs)
    t_match = time.time() - t0

    matches0 = r.as_numpy("matches0")[0]
    mscores0 = r.as_numpy("mscores0")[0]
    covis = float(r.as_numpy("covisibility_score")[0])

    valid = matches0 > -1
    pairs = np.stack([np.flatnonzero(valid), matches0[valid]], -1)
    scores_v = mscores0[valid]

    t_all = time.time() - t_total
    return {
        "pairs": pairs,
        "scores": scores_v,
        "covis": covis,
        "kpts_q_px": kpts_q_px,
        "kpts_m_px": kpts_m_px,
        "scores_q": s_q,
        "scores_m": s_m,
        "t_aliked": (t_aliked_q + t_aliked_m) * 1000,
        "t_desc":   (t_desc_q + t_desc_m) * 1000,
        "t_match":  t_match * 1000,
        "t_all":    t_all * 1000,
    }


# ---------------- RANSAC ----------------
def ransac(pairs, kpts_q, kpts_m):
    if len(pairs) < 8:
        return 0
    pts0 = kpts_q[pairs[:, 0]]
    pts1 = kpts_m[pairs[:, 1]]
    _, mask = cv2.findFundamentalMat(pts0, pts1, cv2.USAC_MAGSAC, 3.0, 0.999, 10000)
    return 0 if mask is None else int(mask.ravel().sum())


# ---------------- main ----------------
def main():
    client = httpclient.InferenceServerClient(url=TRITON_URL)
    if not client.is_server_live():
        print("Triton server not live")
        return
    print("Triton ok, models:")
    for m in (ALIKED_TRITON, DESC_TRITON, MATCH_TRITON):
        ready = client.is_model_ready(m)
        print(f"  {m}: {'READY' if ready else 'MISSING'}")
        if not ready:
            return

    query_bgr, query_rgb = read_image(QUERY)
    map_bgr,   map_rgb   = read_image(MAP)

    print("\n[warmup]")
    _ = run_triton(client, query_bgr, query_rgb, map_bgr, map_rgb)

    print("[run]")
    res = run_triton(client, query_bgr, query_rgb, map_bgr, map_rgb)
    inl = ransac(res["pairs"], res["kpts_q_px"], res["kpts_m_px"])
    visualize_keypoints(query_bgr, res["kpts_q_px"], res["scores_q"],
                        "keypoints_triton_flexglue_query.jpg")
    visualize_keypoints(map_bgr,   res["kpts_m_px"], res["scores_m"],
                        "keypoints_triton_flexglue_map.jpg")
    draw_matches(query_bgr, res["kpts_q_px"], map_bgr, res["kpts_m_px"],
                 res["pairs"], "match_triton_flexglue.jpg")

    print("\n==================  Triton  ==================")
    print(f"aliked : {res['t_aliked']:>7.1f} ms  (query + map)")
    print(f"desc   : {res['t_desc']:>7.1f} ms  (query + map)")
    print(f"match  : {res['t_match']:>7.1f} ms")
    print(f"total  : {res['t_all']:>7.1f} ms")
    print(f"matches: {len(res['pairs'])}   inliers: {inl}   covis: {res['covis']:.3f}")


if __name__ == "__main__":
    main()
