"""ALIKED (keypoints) + FlexGlue (matcher) ONNX inference.

FlexGlue uses a DINOv3 dense descriptor + its own matcher. ALIKED is only
used as a keypoint detector here; its descriptors are discarded.
"""
import argparse
import os
import time

import cv2
import numpy as np
import onnxruntime as ort


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--img0", required=True)
    p.add_argument("--img1", required=True)
    p.add_argument("--aliked", default="aliked_n16rot_480x640.onnx")
    p.add_argument("--fg_descriptor", default="flexglue_weights/flexglue_descriptor.onnx")
    p.add_argument("--fg_matcher", default="flexglue_weights/flexglue_matcher.onnx")
    p.add_argument("--filter_threshold", type=float, default=0.1)
    p.add_argument("--max_distance_px", type=float, default=3.0)
    p.add_argument("--min_covisibility", type=float, default=0.0)
    p.add_argument("--viz_path", default="match_result_flexglue.jpg")
    p.add_argument("--kpts_viz_prefix", default="keypoints_visualization_flexglue")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return bgr, rgb


def aliked_preprocess(rgb, size_hw):
    # ALIKED exported at fixed H x W (here 480x640). Resize if needed.
    h, w = size_hw
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    t = rgb.astype(np.float32) / 255.0
    return t.transpose(2, 0, 1)[None]


def flexglue_describe(sess, rgb_image):
    # FlexGlue descriptor squashes to 512x512, bilinear w/o antialias.
    img = rgb_image.astype(np.float32) / 255.0
    resized = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR)
    (features,) = sess.run(None, {"image": resized.transpose(2, 0, 1)[None]})
    return features


def draw_keypoints(bgr, kpts_px, scores, out):
    kps = [cv2.KeyPoint(float(x), float(y), 3, response=float(s))
           for (x, y), s in zip(kpts_px, scores)]
    img = cv2.drawKeypoints(bgr, kps, None, color=(0, 255, 0))
    cv2.imwrite(out, img)
    print(f"keypoints saved: {out}")


def draw_matches(img0, img1, kpts0, kpts1, matches, scores, path):
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:] = img1
    for (i, j), s in zip(matches, scores):
        color = (0, int(255 * s), int(255 * (1 - s)))
        p0 = tuple(np.round(kpts0[i] - 0.5).astype(int))
        p1 = tuple(np.round(kpts1[j] - 0.5 + [w0, 0]).astype(int))
        cv2.line(canvas, p0, p1, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p0, 2, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, color, -1, cv2.LINE_AA)
    cv2.imwrite(path, canvas)
    print(f"match viz saved: {path}")


def main():
    args = parse_args()
    ort.set_default_logger_severity(3)
    avail = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if not args.cpu and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    print(f"providers: {providers}")

    print(f"Loading: {args.aliked}")
    sess_aliked = ort.InferenceSession(args.aliked, providers=providers)
    aliked_in_shape = sess_aliked.get_inputs()[0].shape  # [1,3,H,W]
    H_in, W_in = int(aliked_in_shape[2]), int(aliked_in_shape[3])

    print(f"Loading: {args.fg_descriptor}")
    sess_desc = ort.InferenceSession(args.fg_descriptor, providers=providers)
    print(f"Loading: {args.fg_matcher}")
    sess_match = ort.InferenceSession(args.fg_matcher, providers=providers)

    bgr0, rgb0 = load_image(args.img0)
    bgr1, rgb1 = load_image(args.img1)
    h0, w0 = bgr0.shape[:2]
    h1, w1 = bgr1.shape[:2]
    print(f"img0: {w0}x{h0}   img1: {w1}x{h1}   ALIKED expects {W_in}x{H_in}")

    # ---- ALIKED keypoints ----
    t0 = time.time()
    k0, s0, _ = sess_aliked.run(
        ["keypoints", "scores", "descriptors"],
        {"image": aliked_preprocess(rgb0, (H_in, W_in))},
    )
    t_a0 = time.time() - t0
    t0 = time.time()
    k1, s1, _ = sess_aliked.run(
        ["keypoints", "scores", "descriptors"],
        {"image": aliked_preprocess(rgb1, (H_in, W_in))},
    )
    t_a1 = time.time() - t0

    # ALIKED kpts are in normalized [-1,1] for the ALIKED input resolution.
    # Map to original image pixels, then shift +0.5 for FlexGlue's convention
    # (center of top-left pixel at (0.5, 0.5)).
    k0 = np.squeeze(k0, 0)
    s0 = np.squeeze(s0, 0)
    k1 = np.squeeze(k1, 0)
    s1 = np.squeeze(s1, 0)
    kpts0_px = (k0 + 1) / 2 * np.array([w0 - 1, h0 - 1], np.float32)
    kpts1_px = (k1 + 1) / 2 * np.array([w1 - 1, h1 - 1], np.float32)

    draw_keypoints(bgr0, kpts0_px, s0, f"{args.kpts_viz_prefix}_query.jpg")
    draw_keypoints(bgr1, kpts1_px, s1, f"{args.kpts_viz_prefix}_map.jpg")
    print(f"ALIKED kpts: img0={len(kpts0_px)}  img1={len(kpts1_px)}  "
          f"infer t: {t_a0*1000:.1f}ms / {t_a1*1000:.1f}ms")

    # ---- FlexGlue dense features ----
    t0 = time.time()
    f0 = flexglue_describe(sess_desc, rgb0)
    t_d0 = time.time() - t0
    t0 = time.time()
    f1 = flexglue_describe(sess_desc, rgb1)
    t_d1 = time.time() - t0
    print(f"FlexGlue descriptor t: {t_d0*1000:.1f}ms / {t_d1*1000:.1f}ms   "
          f"feature shape: {f0.shape}")

    # ---- FlexGlue matcher ----
    kpts0_fg = (kpts0_px + 0.5)[None].astype(np.float32)
    kpts1_fg = (kpts1_px + 0.5)[None].astype(np.float32)
    feeds = {
        "features0": f0,
        "features1": f1,
        "kpts0": kpts0_fg,
        "kpts1": kpts1_fg,
        "image_size0": np.array([[w0, h0]], np.float32),
        "image_size1": np.array([[w1, h1]], np.float32),
        "filter_threshold": np.array(args.filter_threshold, np.float32),
        "max_distance_px": np.array(args.max_distance_px, np.float32),
        "min_covisibility": np.array(args.min_covisibility, np.float32),
    }
    t0 = time.time()
    matches0, mscores0, covis = sess_match.run(None, feeds)
    t_m = time.time() - t0
    matches0 = matches0[0]
    mscores0 = mscores0[0]
    valid = matches0 > -1
    pairs = np.stack([np.flatnonzero(valid), matches0[valid]], -1)
    scores_v = mscores0[valid]
    print(f"FlexGlue matcher t: {t_m*1000:.1f}ms   "
          f"matches: {len(pairs)}   covisibility: {float(covis[0]):.3f}")

    # ---- RANSAC geometric verification ----
    inliers = np.zeros(0, dtype=bool)
    if len(pairs) >= 8:
        pts0 = kpts0_px[pairs[:, 0]]
        pts1 = kpts1_px[pairs[:, 1]]
        F, mask = cv2.findFundamentalMat(
            pts0, pts1, cv2.USAC_MAGSAC, 3.0, 0.999, 10000
        )
        if mask is not None:
            inliers = mask.ravel().astype(bool)
    n_in = int(inliers.sum())
    inlier_ratio = n_in / max(len(pairs), 1)
    print(f"RANSAC (MAGSAC F-mat, 3px): inliers={n_in}/{len(pairs)}  "
          f"ratio={inlier_ratio:.2%}")

    draw_matches(bgr0, bgr1, kpts0_px, kpts1_px, pairs, scores_v, args.viz_path)
    if n_in > 0:
        inlier_pairs = pairs[inliers]
        inlier_scores = scores_v[inliers]
        viz_in = args.viz_path.replace(".jpg", "_inliers.jpg")
        draw_matches(bgr0, bgr1, kpts0_px, kpts1_px, inlier_pairs, inlier_scores, viz_in)

    t_aliked_ms = (t_a0 + t_a1) * 1000
    t_desc_ms   = (t_d0 + t_d1) * 1000
    t_match_ms  = t_m * 1000
    t_total_ms  = t_aliked_ms + t_desc_ms + t_match_ms

    print("\n==================  ONNX  ==================")
    print(f"aliked : {t_aliked_ms:>7.1f} ms  (query + map)")
    print(f"desc   : {t_desc_ms:>7.1f} ms  (query + map)")
    print(f"match  : {t_match_ms:>7.1f} ms")
    print(f"total  : {t_total_ms:>7.1f} ms")
    print(f"matches: {len(pairs)}   inliers: {n_in}   covis: {float(covis[0]):.3f}")


if __name__ == "__main__":
    main()
