import argparse
from argparse import Namespace
import time
import tensorrt as trt
import sys

# 设置 Logger
LOGGER_DICT = {
    "warning": trt.Logger(trt.Logger.WARNING),
    "info": trt.Logger(trt.Logger.INFO),
    "verbose": trt.Logger(trt.Logger.VERBOSE),
}

def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert ONNX model to TensorRT engine (compatible with TensorRT 10.x)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--model_onnx_path", type=str, required=True)
    parser.add_argument("--model_trt_path", type=str, required=True)
    # 建议默认级别设为 3，有时候 5 级优化过于激进会导致构建失败
    parser.add_argument("--optimization_level", type=int, choices=[0,1,2,3,4,5], default=3)
    parser.add_argument("--precision_mode", type=str, choices=["FP16", "FP32"], default="FP32")
    parser.add_argument("--max_workspace_size", type=int, default=4096)

    args, _ = parser.parse_known_args()
    return args

def create_profile_with_shapes(builder: trt.Builder):
    """
    设置动态尺寸 Profile。
    注意：即使是静态尺寸，显式设置 Profile 也是个好习惯，或者用于检查维度。
    """
    profile = builder.create_optimization_profile()
    # 你的模型输入是 image: [1, 3, 480, 640]
    profile.set_shape(
        "image",
        (1, 3, 480, 640),  # min
        (1, 3, 480, 640),  # opt
        (1, 3, 480, 640),  # max
    )
    return profile

def prepare_config(
    args: Namespace, config: trt.IBuilderConfig
) -> trt.IBuilderConfig:
    """
    配置构建参数，关键修复在这里
    """
    # 1. 【核心修复】显式禁用 TF32 !!!
    # 对应 trtexec 的 --noTF32 参数。
    # 如果不加这行，TensorRT 默认开启 TF32，会导致 ALIKED 模型在 Conv1DOptimization 阶段崩溃。
    config.clear_flag(trt.BuilderFlag.TF32)

    # 2. 设置显存池限制 (TensorRT 8.6+ / 10.x API)
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        args.max_workspace_size * (1024 * 1024)
    )

    # 3. 精度设置
    if args.precision_mode == "FP16":
        print("Enable FP16 Precision")
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        # 确保 FP16 关闭 (虽然默认是关闭的，为了保险)
        config.clear_flag(trt.BuilderFlag.FP16)

    # 4. 优化等级
    config.builder_optimization_level = args.optimization_level
    
    return config

def build_engine(
    builder: trt.Builder,
    network: trt.INetworkDefinition,
    config: trt.IBuilderConfig,
) -> trt.IHostMemory:
    print(f"Building engine with Optimization Level {config.builder_optimization_level}...")
    print("This might take a while ...")
    start_time = time.time()
    
    # 构建序列化引擎
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        raise RuntimeError("Building TensorRT Engine failed! (Result is None)")
        
    end_time = time.time()
    print(f"Engine built successfully. Time taken: {end_time - start_time:.2f}s.")
    return serialized_engine

def build_tensorrt_network(
    args: Namespace,
    trt_logger: trt.Logger,
    explicit_batch: int,
):
    with trt.Builder(trt_logger) as builder, builder.create_builder_config() as config:
        # 创建网络定义
        with builder.create_network(explicit_batch) as network, trt.OnnxParser(network, trt_logger) as parser:
            
            # 读取并解析 ONNX
            with open(args.model_onnx_path, "rb") as model:
                if not parser.parse(model.read()):
                    print("ERROR: Failed to parse the ONNX file.")
                    for error in range(parser.num_errors):
                        print(parser.get_error(error))
                    sys.exit(1)

            print("ONNX parsed successfully.")

            # 添加 Profile (必须步骤，哪怕是静态输入)
            profile = create_profile_with_shapes(builder)
            config.add_optimization_profile(profile)

            # 配置参数 (禁用 TF32)
            config = prepare_config(args, config)
            
            # 开始构建
            serialized_engine = build_engine(builder, network, config)

            # 保存文件
            with open(args.model_trt_path, "wb") as output_file:
                output_file.write(serialized_engine)
            print(f"Engine saved to {args.model_trt_path}")

def main():
    args = parse_args()
    # 如果还是崩溃，可以将日志级别改为 INFO 或 WARNING 减少刷屏
    trt_logger = LOGGER_DICT["verbose"] 
    
    # 显式 Batch 标志
    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

    build_tensorrt_network(args, trt_logger, explicit_batch)

if __name__ == "__main__":
    main()