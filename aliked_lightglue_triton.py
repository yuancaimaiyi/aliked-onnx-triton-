import numpy as np
import cv2
import tritonclient.http as httpclient
from tritonclient.utils import triton_to_np_dtype
from infer import visualize_keypoints ,draw_matches
import os
import time
import onnxruntime as ort
# === 配置参数 ===
TRITON_URL = "localhost:8000"  # Triton HTTP 默认端口
query = "assets/762.397700_left.jpg" # 替换你的测试图片路径
map = "assets/frame_001035_perspective_00000006.jpg"
MAP_KPTS_NUM = 2000  # 模拟 Map 端的点数 (在 0~2048 之间)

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

    # img_rgb = img
    # img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # img_rgb = img_gray[None ,None,:,:]
    # img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    # 归一化 [0, 1] + Transpose (HWC -> CHW) + Add Batch (1CHW)

    img_tensor = img_rgb.astype(np.float32) / 255.
    img_tensor = img_tensor.transpose(2, 0, 1)[None, :, :, :] # [batch,C,H,W]
    
    img_tensor = np.ascontiguousarray(img_tensor)
    return img, img_tensor
def main():
    # 1. 连接 Triton Server
    try:
        client = httpclient.InferenceServerClient(url=TRITON_URL)
        if not client.is_server_live():
            print("FAILED: Server is not live.")
            return
        print("Connected to Triton Server!")
    except Exception as e:
        print(f"FAILED: Could not connect to Triton Server: {e}")
        return

    # ==========================================
    # Step 1: 运行 ALIKED 提取特征 (Query)
    # ==========================================
    print("\n[Step 1] Running ALIKED...")
    
    # 预处理
    img_viz, img_input = preprocess_image(query)
    img_viz1 , img_input1 = preprocess_image(map)


    # # triton aliked infer query 
    sess = ort.InferenceSession("aliked_n16rot_480x640.onnx")
    for out in sess.get_outputs():
        print(f"输出名称: {out.name}, 形状: {out.shape}")
    t1 = time.time()
    input_aliked = httpclient.InferInput("image", img_input.shape, "FP32")
    input_aliked.set_data_from_numpy(img_input ,binary_data=True)
    resp_aliked = client.infer(model_name="aliked", inputs=[input_aliked])
    print(f'query triton infer : {time.time() - t1}')
    # 获取输出 (转为 Numpy)
    # names 必须与 aliked/config.pbtxt 中的 output name 一致
    kpts0 = resp_aliked.as_numpy("keypoints")   # (1, 1000, 2)
    scores0 = resp_aliked.as_numpy("scores")    # (1, 1000)
    desc0 = resp_aliked.as_numpy("descriptors") # (1, 1000, 128)
    query_kpts = np.squeeze(kpts0, axis=0) # (1000, 2)
    query_desc = np.squeeze(desc0, axis=0) # (1000, 128)
    query_scores = np.squeeze(scores0, axis=0) # (1000,)
    w0, h0 = img_viz.shape[1] , img_viz.shape[0]
    query_pixel = (query_kpts+ 1) / 2 * np.array([w0 - 1, h0 - 1]) 
    visualize_keypoints(img_viz,query_pixel ,query_scores ,"keypoints_visualization_triton_query.jpg")

    #   triton aliked infer map
    input_aliked1 = httpclient.InferInput("image", img_input1.shape, "FP32")
    input_aliked1.set_data_from_numpy(img_input1 , binary_data=True)
    resp_aliked1 = client.infer(model_name="aliked", inputs=[input_aliked1])
    kpts1 = resp_aliked1.as_numpy("keypoints")   # (1, 1000, 2)
    scores1 = resp_aliked1.as_numpy("scores")    # (1, 1000)
    desc1 = resp_aliked1.as_numpy("descriptors") # (1, 1000, 128)
    map_kpts = np.squeeze(kpts1, axis=0) # (1000, 2)
    map_desc = np.squeeze(desc1, axis=0) # (1000, 128)
    map_scores = np.squeeze(scores1, axis=0) # (1000,)
    w1, h1 = img_viz1.shape[1] , img_viz1.shape[0]
    map_pixel = (map_kpts+ 1) / 2 * np.array([w1 - 1, h1 - 1]) 
    visualize_keypoints(img_viz1,map_pixel ,map_scores ,"keypoints_visualization_triton_map.jpg")



    # # # # onnx 推理+ triton lightglue 匹配

    # sess_aliked = ort.InferenceSession("aliked_n16rot_480x640.onnx", providers=['CPUExecutionProvider'])
    # # query 
    # out0 = sess_aliked.run(["keypoints", "scores", "descriptors"], {"image": img_input}) # ONNX 输出天生就是归一化的
    # kpts0 , scores0 , desc0 = out0 
    # query_kpts = np.squeeze(kpts0, axis=0) # (1000, 2)
    # query_desc = np.squeeze(desc0, axis=0) # (1000, 128)
    # query_scores = np.squeeze(scores0, axis=0) # (1000,)
    # w0, h0 = img_viz.shape[1] , img_viz.shape[0]
    # query_pixel = (query_kpts+ 1) / 2 * np.array([w0 - 1, h0 - 1]) 
    # visualize_keypoints(img_viz,query_pixel ,query_scores ,"keypoints_visualization_onnx_query.jpg")

    # # map 
    # out1 = sess_aliked.run(["keypoints", "scores", "descriptors"], {"image": img_input1}) # ONNX 输出天生就是归一化的
    # kpts1 , scores1 , desc1 = out1

    # map_kpts = np.squeeze(kpts1, axis=0) # (1000, 2)
    # map_desc = np.squeeze(desc1, axis=0) # (1000, 128)
    # map_scores = np.squeeze(scores1, axis=0) # (1000,)
    # w1, h1 = img_viz1.shape[1] , img_viz1.shape[0]
    # map_pixel = (map_kpts+ 1) / 2 * np.array([w1 - 1, h1 - 1]) 
    # visualize_keypoints(img_viz1,map_pixel ,map_scores ,"keypoints_visualization_onnx_map.jpg")



    # # ==========================================
    # # Step 3: 运行 LightGlue 进行匹配
    # # ==========================================
    print("\n[Step 3] Running LightGlue...")

    # 构造输入
    # 注意：我们的 config.pbtxt 中 reshape 负责加 batch，所以这里直接传 2D 数组即可
    inputs_lg = [
        httpclient.InferInput("kpts0", query_kpts.shape, "FP32"),
        httpclient.InferInput("desc0", query_desc.shape, "FP32"),
        httpclient.InferInput("kpts1", map_kpts.shape, "FP32"),
        httpclient.InferInput("desc1", map_desc.shape, "FP32"),
    ]

    inputs_lg[0].set_data_from_numpy(query_kpts)
    inputs_lg[1].set_data_from_numpy(query_desc)
    inputs_lg[2].set_data_from_numpy(map_kpts)
    inputs_lg[3].set_data_from_numpy(map_desc)

    # # 发送请求
    # # 这一步可能会稍慢，因为涉及到 LightGlue 的 Transformer 计算
    resp_lg = client.infer(model_name="lightglue", inputs=inputs_lg)

    # # 获取输出
    matches = resp_lg.as_numpy("matches0") # (M, 2)
    m_scores = resp_lg.as_numpy("mscores0") # (M,)

    print(f"  Matches Found: {matches.shape[0]}")
    draw_matches(img_viz, query_pixel, img_viz1,map_pixel,matches, "match_result_triton.jpg")

if __name__ == "__main__":
    main()