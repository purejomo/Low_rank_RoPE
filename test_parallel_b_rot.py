#!/usr/bin/env python3
"""
Test script for parallel B_rot computation using CUDA streams
"""

import torch
import time
from gpt_conf import GPTConfig
from model_apccas_lora_roped_kernel_overlapped import GPT

def test_parallel_b_rot():
    """Test the parallel B_rot computation performance"""
    
    # Create config with parallel B_rot enabled
    config = GPTConfig(
        block_size=512,
        vocab_size=50304,
        n_layer=6,
        n_head=8,
        n_embd=512,
        use_rotary_embeddings=True,
        use_parallel_b_rot=True,  # Enable parallel computation
        dropout=0.0
    )
    
    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cpu':
        print("Warning: CUDA not available, parallel B_rot will not be effective")
        return
    
    model = GPT(config).to(device)
    model.eval()
    
    # Create test input
    batch_size = 4
    seq_len = 256
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    
    print(f"Testing with batch_size={batch_size}, seq_len={seq_len}")
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(x)
    
    # Test with parallel B_rot enabled
    torch.cuda.synchronize()
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(10):
            logits, _ = model(x)
    
    torch.cuda.synchronize()
    parallel_time = time.time() - start_time
    
    print(f"Parallel B_rot time: {parallel_time:.4f}s")
    
    # Test with parallel B_rot disabled
    for block in model.transformer.h:
        if hasattr(block.attn, 'use_parallel_b_rot'):
            block.attn.use_parallel_b_rot = False
            block.attn.b_rot_stream = None
    
    torch.cuda.synchronize()
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(10):
            logits, _ = model(x)
    
    torch.cuda.synchronize()
    sequential_time = time.time() - start_time
    
    print(f"Sequential B_rot time: {sequential_time:.4f}s")
    print(f"Speedup: {sequential_time/parallel_time:.2f}x")
    
    # Test correctness
    print("\nTesting correctness...")
    
    # Reset to parallel mode
    for block in model.transformer.h:
        if hasattr(block.attn, 'use_parallel_b_rot'):
            block.attn.use_parallel_b_rot = True
            if torch.cuda.is_available():
                block.attn.b_rot_stream = torch.cuda.Stream()
    
    with torch.no_grad():
        parallel_output, _ = model(x)
    
    # Sequential mode
    for block in model.transformer.h:
        if hasattr(block.attn, 'use_parallel_b_rot'):
            block.attn.use_parallel_b_rot = False
            block.attn.b_rot_stream = None
    
    with torch.no_grad():
        sequential_output, _ = model(x)
    
    # Check if outputs are close
    max_diff = torch.max(torch.abs(parallel_output - sequential_output)).item()
    print(f"Maximum difference between parallel and sequential: {max_diff:.8f}")
    
    if max_diff < 1e-5:
        print("✅ Correctness test passed!")
    else:
        print("❌ Correctness test failed!")
    
    return parallel_time, sequential_time

def profile_memory_usage():
    """Profile memory usage of parallel vs sequential B_rot computation"""
    
    config = GPTConfig(
        block_size=1024,
        vocab_size=50304,
        n_layer=12,
        n_head=12,
        n_embd=768,
        use_rotary_embeddings=True,
        use_parallel_b_rot=True,
        dropout=0.0
    )
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("CUDA not available, skipping memory profiling")
        return
    
    model = GPT(config).to(device)
    model.eval()
    
    batch_size = 2
    seq_len = 512
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    
    # Measure memory with parallel B_rot
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = model(x)
    
    parallel_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
    
    # Measure memory with sequential B_rot
    for block in model.transformer.h:
        if hasattr(block.attn, 'use_parallel_b_rot'):
            block.attn.use_parallel_b_rot = False
            block.attn.b_rot_stream = None
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = model(x)
    
    sequential_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
    
    print(f"\nMemory Usage:")
    print(f"Parallel B_rot: {parallel_memory:.2f} MB")
    print(f"Sequential B_rot: {sequential_memory:.2f} MB")
    print(f"Memory overhead: {parallel_memory - sequential_memory:.2f} MB")

if __name__ == "__main__":
    print("Testing Parallel B_rot Computation")
    print("=" * 50)
    
    try:
        parallel_time, sequential_time = test_parallel_b_rot()
        profile_memory_usage()
        
        print("\n" + "=" * 50)
        print("Test completed successfully!")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc() 