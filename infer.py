import argparse
import numpy as np
import onnxruntime as ort
import cv2
import os

def parse_args():
    parser = argparse.ArgumentParser(description="Test ALIKED + LightGlue ONNX models")
    parser.add_argument("--img0", type=str, required=True, help="Path to image 0")
    parser.add_argument("--img1", type=str, required=True, help="Path to image 1")
    parser.add_argument("--aliked", type=str, default="aliked_n16rot.onnx", help="Path to ALIKED ONNX model")
    parser.add_argument("--lightglue", type=str, default="lightglue.onnx", help="Path to LightGlue ONNX model")
    parser.add_argument("--resize", type=int, default=640, help="Resize long edge of the image (default: 640)")
    parser.add_argument("--viz_path", type=str, default="match_result.jpg", help="Path to save visualization")
    return parser.parse_args()

def preprocess_image(image_path):
    """
    读取、缩放、转RGB、转Tensor
    返回: 
      original_image: 用于可视化的 OpenCV BGR 图片
      image_tensor: 用于 ONNX 推理的 (1, 3, H, W) float32 数据
      scale_factor: 缩放比例 (用于如果需要映射回原图，这里暂时不需要)
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path)
    # BGR -> RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # aliked input is RGB format

    # img_bgr = img
    # img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # img_rgb = img_gray[None ,None,:,:]
    # img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    # 归一化 [0, 1] + Transpose (HWC -> CHW) + Add Batch (1CHW)

    img_tensor = img_rgb.astype(np.float32) / 255.0
    img_tensor = img_tensor.transpose(2, 0, 1)[None, :, :, :] # [batch,C,H,W]
    return img, img_tensor

def normalize_keypoints(kpts, h, w):
    """
    【关键修正】
    根据 export.py 源码逻辑：
    size = [w, h]
    shift = size / 2
    scale = size.max() / 2  <-- 注意这里取的是最大边的一半，保持长宽比
    kpts = (kpts - shift) / scale
    """
    size = np.array([w, h], dtype=np.float32)
    shift = size / 2
    scale = size.max() / 2
    
    kpts_norm = (kpts - shift) / scale
    return kpts_norm.astype(np.float32)
def visualize_keypoints(img_bgr, keypoints_data, scores_data, output_filename="keypoints_visualization.jpg"):

    cv_keypoints = []

    for (x, y), score in zip(keypoints_data, scores_data):
        cv_keypoints.append(cv2.KeyPoint(
            x=x,
            y=y,
            size=3,
            response=score
        ))

    img_out = cv2.drawKeypoints(
        image=img_bgr,
        keypoints=cv_keypoints,
        outImage=None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT
    )
    cv2.imwrite(output_filename, img_out)
    print(f"✅ keypoints save : {output_filename}")
def draw_matches(img0, kpts0, img1, kpts1, matches, save_path):
    """
    可视化匹配结果
    """
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    
    # 创建画布
    max_h = max(h0, h1)
    combined = np.zeros((max_h, w0 + w1, 3), dtype=np.uint8)
    combined[:h0, :w0] = img0
    combined[:h1, w0:] = img1
    
    # 绘制匹配线
    # matches 格式通常是 [[idx0, idx1], ...]
    for idx_pair in matches:
        idx0, idx1 = idx_pair
        
        # 获取像素坐标
        pt0 = (int(kpts0[idx0][0]), int(kpts0[idx0][1]))
        pt1 = (int(kpts1[idx1][0]) + w0, int(kpts1[idx1][1])) # 右图x坐标偏移 w0
        
        # 随机颜色
        color = np.random.randint(0, 255, (3,)).tolist()
        
        cv2.line(combined, pt0, pt1, color, 1, cv2.LINE_AA)
        cv2.circle(combined, pt0, 3, color, -1)
        cv2.circle(combined, pt1, 3, color, -1)
        
    cv2.imwrite(save_path, combined)
    print(f"Visualization saved to: {save_path}")

def main():
    import time
    args = parse_args()

    # 1. 初始化 ONNX Runtime 会话
    # 如果有 GPU，可以将 providers 改为 ['CUDAExecutionProvider', 'CPUExecutionProvider']
    print(f"Loading models:\n  Extractor: {args.aliked}\n  Matcher:   {args.lightglue}")
    sess_aliked = ort.InferenceSession(args.aliked, providers=['CPUExecutionProvider'])
    sess_lg = ort.InferenceSession(args.lightglue, providers=['CPUExecutionProvider'])

    # 2. 预处理图像
    img0_viz, img0_tensor = preprocess_image(args.img0)
    img1_viz, img1_tensor = preprocess_image(args.img1)
    
    h0, w0 = img0_viz.shape[:2]
    h1, w1 = img1_viz.shape[:2]
    print(f"Image 0 resized to: {w0}x{h0}")
    # print(f"Image 1 resized to: {w1}x{h1}")

    # 3. 运行 ALIKED 提取特征
    print("Running ALIKED extractor...")
    # 注意：ALIKED 输出名称必须与导出时一致
    t1  =time.time()
    out0 = sess_aliked.run(["keypoints", "scores", "descriptors"], {"image": img0_tensor}) # ONNX 输出天生就是归一化的
    print(f'onnx infer query :{time.time() - t1}')
    out1 = sess_aliked.run(["keypoints", "scores", "descriptors"], {"image": img1_tensor})
    
    kpts0, scores0, desc0 = out0
    # print(kpts0.shape)
    # print(scores0.shape)
    # print(desc0.shape)
    kpts0_sq = np.squeeze(kpts0, axis=0)    # 移除第0维
    scores0 = np.squeeze(scores0, axis=0) # 移除第0维
    kpts0_pixel = (kpts0_sq+ 1) / 2 * np.array([w0 - 1, h0 - 1])   # soft_detect.py 里面做了特征点的归一化操作，所以这里要recover

    kpts1, scores1, desc1 = out1

    visualize_keypoints(img0_viz , kpts0_pixel , scores0 ,"keypoints_visualization_infer_query.jpg")


    kpts1_sq = np.squeeze(kpts1, axis=0) 
    kpts1_pixel = (kpts1_sq+ 1) / 2 * np.array([w1 - 1, h1 - 1])
    scores1 = np.squeeze(scores1, axis=0) # 移除第0维
    visualize_keypoints(img1_viz , kpts1_pixel , scores1 ,"keypoints_visualization_infer_map.jpg")
    # print(kpts1.shape)
    # print(f"Features extracted: Img0={kpts0.shape[1]}, Img1={kpts1.shape[1]}")

    # # 4. 归一化关键点 (用于 LightGlue 输入)
    # # ALIKED 输出的 kpts 是像素坐标 (1, N, 2)
    # kpts0_norm = normalize_keypoints(kpts0, h0, w0)
    # kpts1_norm = normalize_keypoints(kpts1, h1, w1)

    # # 5. 运行 LightGlue 匹配
    print("Running LightGlue matcher...")
    lg_inputs = {
        "kpts0": kpts0,
        "kpts1": kpts1,
        "desc0": desc0,
        "desc1": desc1
    }
    
    # # 输出通常是 matches0 (N, 2) 和 mscores0 (N,)
    matches_out, m_scores_out = sess_lg.run(["matches0", "mscores0"], lg_inputs)
    
    # # 6. 结果处理与可视化
    # # matches_out 是直接的索引对 [[idx_img0, idx_img1], ...]
    print(f"Matches found: {len(matches_out)}")
    draw_matches(img0_viz, kpts0_pixel, img1_viz, kpts1_pixel, matches_out, args.viz_path)

    # RANSAC geometric verification (F-matrix MAGSAC, 3px)
    n_in = 0
    if len(matches_out) >= 8:
        pts0 = np.array([kpts0_pixel[i] for i, _ in matches_out], np.float32)
        pts1 = np.array([kpts1_pixel[j] for _, j in matches_out], np.float32)
        _, mask = cv2.findFundamentalMat(pts0, pts1, cv2.USAC_MAGSAC, 3.0, 0.999, 10000)
        if mask is not None:
            mask = mask.ravel().astype(bool)
            n_in = int(mask.sum())
            inlier_pairs = [m for m, k in zip(matches_out, mask) if k]
            draw_matches(img0_viz, kpts0_pixel, img1_viz, kpts1_pixel,
                         inlier_pairs, args.viz_path.replace(".jpg", "_inliers.jpg"))
    print(f"RANSAC (MAGSAC F-mat, 3px): inliers={n_in}/{len(matches_out)}")

if __name__ == "__main__":
    main()