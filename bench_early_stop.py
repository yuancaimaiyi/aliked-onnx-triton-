"""Benchmark FlexGlue matcher: baseline vs early-stop, on high-covis & low-covis pairs.

Runs 10 iterations each, reports min/median/matches/covis/RANSAC inliers.
"""
import time
import cv2
import numpy as np
import tritonclient.http as httpclient

TRITON_URL    = "localhost:8000"
ALIKED_TRITON = "feature_net_v3_640_480"
DESC_TRITON   = "feature_descriptor"

ALIKED_H, ALIKED_W = 480, 640
DESC_SIZE = 512

PAIRS = {
    "HIGH-COVIS (asset default)": (
        "assets/762.397700_left.jpg",
        "assets/frame_001035_perspective_00000006.jpg",
    ),
    "LOW-COVIS  (unrelated scenes)": (
        "assets/762.397700_left.jpg",
        "assets/sacre_coeur1.jpg",
    ),
    "LOW-COVIS  (unrelated #2)": (
        "assets/DSC_0410.JPG",
        "assets/sacre_coeur2.jpg",
    ),
}
MATCHERS = ["match_engine_x4", "match_engine_x4_early"]
ITERS = 10


def aliked_pre(rgb):
    if rgb.shape[:2] != (ALIKED_H, ALIKED_W):
        rgb = cv2.resize(rgb, (ALIKED_W, ALIKED_H), interpolation=cv2.INTER_LINEAR)
    t = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(t.transpose(2, 0, 1)[None])


def desc_pre(rgb):
    r = cv2.resize(rgb.astype(np.float32) / 255.0, (DESC_SIZE, DESC_SIZE),
                   interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(r.transpose(2, 0, 1)[None])


def recover_kpts(k_norm, w, h):
    return ((k_norm + 1) / 2 * np.array([w - 1, h - 1], np.float32) + 0.5).astype(np.float32)


def aliked(client, rgb):
    inp = httpclient.InferInput("image", aliked_pre(rgb).shape, "FP32")
    inp.set_data_from_numpy(aliked_pre(rgb), binary_data=True)
    r = client.infer(ALIKED_TRITON, inputs=[inp])
    return r.as_numpy("keypoints")[0]


def desc(client, rgb):
    x = desc_pre(rgb)
    inp = httpclient.InferInput("image", x.shape, "FP32")
    inp.set_data_from_numpy(x, binary_data=True)
    return client.infer(DESC_TRITON, inputs=[inp]).as_numpy("features")


def match(client, model, feats_q, feats_m, kq, km, wq, hq, wm, hm):
    img_q = np.array([[wq, hq]], np.float32)
    img_m = np.array([[wm, hm]], np.float32)
    kq_in = kq[None]; km_in = km[None]
    inputs = [
        httpclient.InferInput("features0", feats_q.shape, "FP32"),
        httpclient.InferInput("features1", feats_m.shape, "FP32"),
        httpclient.InferInput("kpts0", kq_in.shape, "FP32"),
        httpclient.InferInput("kpts1", km_in.shape, "FP32"),
        httpclient.InferInput("image_size0", img_q.shape, "FP32"),
        httpclient.InferInput("image_size1", img_m.shape, "FP32"),
    ]
    inputs[0].set_data_from_numpy(feats_q, binary_data=True)
    inputs[1].set_data_from_numpy(feats_m, binary_data=True)
    inputs[2].set_data_from_numpy(kq_in, binary_data=True)
    inputs[3].set_data_from_numpy(km_in, binary_data=True)
    inputs[4].set_data_from_numpy(img_q, binary_data=True)
    inputs[5].set_data_from_numpy(img_m, binary_data=True)
    t0 = time.time()
    r = client.infer(model, inputs=inputs)
    dt = (time.time() - t0) * 1000
    m0 = r.as_numpy("matches0")[0]
    s0 = r.as_numpy("mscores0")[0]
    cv_ = float(r.as_numpy("covisibility_score")[0])
    valid = m0 > -1
    pairs = np.stack([np.flatnonzero(valid), m0[valid]], -1)
    return dt, pairs, s0[valid], cv_


def ransac(pairs, kq, km):
    if len(pairs) < 8:
        return 0
    _, mask = cv2.findFundamentalMat(kq[pairs[:, 0]], km[pairs[:, 1]],
                                     cv2.USAC_MAGSAC, 3.0, 0.999, 10000)
    return 0 if mask is None else int(mask.ravel().sum())


def main():
    client = httpclient.InferenceServerClient(url=TRITON_URL)
    assert client.is_server_live()
    for m in MATCHERS:
        assert client.is_model_ready(m), f"model {m} not ready"

    print(f"{'='*78}\nFlexGlue matcher: baseline vs early-stop (bake min_covis=0.2, decay=0.3)\n{'='*78}")

    for label, (pq, pm) in PAIRS.items():
        q = cv2.cvtColor(cv2.imread(pq), cv2.COLOR_BGR2RGB)
        mp = cv2.cvtColor(cv2.imread(pm), cv2.COLOR_BGR2RGB)
        hq, wq = q.shape[:2]; hm, wm = mp.shape[:2]

        kq = recover_kpts(aliked(client, q), wq, hq)
        km = recover_kpts(aliked(client, mp), wm, hm)
        fq = desc(client, q); fm = desc(client, mp)

        print(f"\n### {label}")
        print(f"    q={pq}  ({wq}x{hq}, {len(kq)} kpts)")
        print(f"    m={pm}  ({wm}x{hm}, {len(km)} kpts)")

        for model in MATCHERS:
            _ = match(client, model, fq, fm, kq, km, wq, hq, wm, hm)  # warmup
            ts = []; last = None
            for _ in range(ITERS):
                dt, pairs, scv, cvis = match(client, model, fq, fm, kq, km, wq, hq, wm, hm)
                ts.append(dt); last = (pairs, cvis)
            pairs, cvis = last
            inl = ransac(pairs, kq, km)
            tag = "BASE " if model.endswith("_x4") else "EARLY"
            print(f"    [{tag}] min={min(ts):6.1f}ms  med={sorted(ts)[len(ts)//2]:6.1f}ms  "
                  f"max={max(ts):6.1f}ms  matches={len(pairs):>4d}  inliers={inl:>4d}  covis={cvis:.3f}")

    print(f"\n{'='*78}\n完成。关注 LOW-COVIS 行的 EARLY min/med 是否显著低于 BASE；HIGH-COVIS 行 matches 应持平\n{'='*78}")


if __name__ == "__main__":
    main()
