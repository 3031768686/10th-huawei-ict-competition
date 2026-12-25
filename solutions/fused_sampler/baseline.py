import torch
import time

def pytorch_reference_sampler(logits, prev_tokens=None, temperature=1.0, 
                              repetition_penalty=1.0, top_p=0.9, top_k=50):
    """
    基于 PyTorch 原生算子的标准 Sampler 实现
    """
    # 1. Repetition Penalty
    if repetition_penalty != 1.0 and prev_tokens is not None:
        score = torch.gather(logits, 1, prev_tokens)
        score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
        logits.scatter_(1, prev_tokens, score)

    # 2. Temperature
    if temperature != 1.0:
        logits = logits / temperature

    # 3. Softmax
    probs = torch.softmax(logits, dim=-1)

    # 4. Top-K
    topk_probs, topk_indices = torch.topk(probs, top_k, dim=-1)

    # 5. Top-P
    sorted_probs, sorted_indices_local = torch.sort(topk_probs, descending=True, dim=-1)
    sorted_indices_global = torch.gather(topk_indices, 1, sorted_indices_local)

    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    
    sorted_probs[sorted_indices_to_remove] = 0.0
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

    # 6. Sample
    next_token_idx_local = torch.multinomial(sorted_probs, num_samples=1)
    next_token = torch.gather(sorted_indices_global, 1, next_token_idx_local)
    
    return next_token.squeeze(-1)

if __name__ == "__main__":
    try:
        import torch_npu
        device = torch.device("npu:0")
    except:
        device = torch.device("cpu")
        
    B, V = 32, 128256
    logits = torch.randn(B, V, device=device, dtype=torch.float16)
    
    print("🚀 Running PyTorch Baseline Benchmark...")
    torch.npu.synchronize() if device.type == 'npu' else None
    start = time.time()
    for _ in range(100):
        pytorch_reference_sampler(logits.clone(), None, 0.7)
    torch.npu.synchronize() if device.type == 'npu' else None
    
    avg = (time.time()-start)*1000/100
    print(f"🐢 Baseline Latency: {avg:.3f} ms")
