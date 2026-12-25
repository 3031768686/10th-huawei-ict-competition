import torch
import time
from solution import AscendFusedSampler

def main():
    print("="*60)
    print("🚀 启动性能测试 (Ascend NPU)")
    print("="*60)

    try:
        import torch_npu
        device = torch.device("npu:0")
        print(f"检测到设备: {torch.npu.get_device_name(0)}")
    except:
        device = torch.device("cpu")
        print("⚠️ 未检测到 NPU，使用 CPU 模式")

    # 配置 Llama-3-8B 场景
    B, V = 32, 128256
    print(f"配置: Batch={B}, Vocab={V}")
    
    torch.manual_seed(42)
    # 模拟 float16 输入
    logits = torch.randn(B, V, device=device, dtype=torch.float16)
    
    print("正在初始化 Sampler...")
    sampler = AscendFusedSampler(vocab_size=V)

    print("正在预热 (Warmup)...")
    for _ in range(10):
        sampler.sample(logits, temperature=0.7)
    
    print("开始测速 (运行 100 次)...")
    if device.type == 'npu': torch.npu.synchronize()
    
    start_time = time.time()
    for i in range(100):
        # 模拟完整参数调用
        sampler.sample(logits, temperature=0.7, top_p=0.9, top_k=50)
        
    if device.type == 'npu': torch.npu.synchronize()
    end_time = time.time()
    
    avg_latency = (end_time - start_time) * 1000 / 100
    
    print("-" * 40)
    print(f"✅ 测试完成!")
    print(f"🏆 最终平均延迟: {avg_latency:.3f} ms")
    print("-" * 40)

if __name__ == "__main__":
    main()
