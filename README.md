# aliked-onnx-triton-
aliked转onnx +triton 部署
## run   
<details>
<summary>🟣 ONNX  Inference demo </summary>
<pre>
python3 infer.py --img0 assets/762.397700_left.jpg --img1 assets/frame_001035_perspective_00000006.jpg --aliked ./aliked_n16rot_480x640.onnx --lightglue ./lightglue.onnx
</pre>
</details> 

<details>
<summary>🟣 triton Inference demo </summary>
<pre>
python3 aliked_lightglue_triton.py  
</pre>
</details> 
主要对特征点提取的点分布是否一致，最后匹配的点数是否一致。   
onnx infer aliked 时间：0.3091702461242676 秒   
triton infer aliked 时间: 0.05024981498718262 秒   
