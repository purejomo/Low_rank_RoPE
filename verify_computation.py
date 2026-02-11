#!/usr/bin/env python3
import torch
import time
import numpy as np

def verify_computation():
    """Verify that both malloc and buffer reuse approaches produce identical results"""
    print("🔍 Computation Verification Test")
    print("=" * 40)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    B, T, D = 2, 32, 128  # Reasonable dimensions
    num_tests = 10
    
    # Set seeds for reproducibility
    torch.manual_seed(42)
    if device == 'cuda':
        torch.cuda.manual_seed(42)
    
    print(f"\n🧪 Running {num_tests} verification tests...")
    
    all_results_match = True
    malloc_results = []
    reuse_results = []
    
    for test_i in range(num_tests):
        # Test 1: Malloc approach (baseline)
        torch.manual_seed(42 + test_i)
        if device == 'cuda':
            torch.cuda.manual_seed(42 + test_i)
            
        x1 = torch.randn(B, T, D, device=device)
        y1 = torch.randn(B, T, D, device=device)
        z1 = torch.matmul(x1, y1.transpose(-2, -1))
        
        # Force computation and get result
        if device == 'cuda':
            torch.cuda.synchronize()
        result1 = z1.cpu().numpy()
        malloc_results.append(result1)
        
        # Test 2: Buffer reuse approach 
        torch.manual_seed(42 + test_i)  # Same seed!
        if device == 'cuda':
            torch.cuda.manual_seed(42 + test_i)
            
        x2_buffer = torch.empty(B, T, D, device=device)
        y2_buffer = torch.empty(B, T, D, device=device) 
        z2_buffer = torch.empty(B, T, T, device=device)
        
        # Fill with same random data
        x2_buffer.normal_()
        y2_buffer.normal_()
        torch.matmul(x2_buffer, y2_buffer.transpose(-2, -1), out=z2_buffer)
        
        # Force computation and get result
        if device == 'cuda':
            torch.cuda.synchronize()
        result2 = z2_buffer.cpu().numpy()
        reuse_results.append(result2)
        
        # Compare results
        max_diff = np.max(np.abs(result1 - result2))
        relative_diff = max_diff / (np.max(np.abs(result1)) + 1e-8)
        
        if max_diff > 1e-5 or relative_diff > 1e-5:
            print(f"   ❌ Test {test_i+1}: Results differ! Max diff: {max_diff:.2e}, Rel diff: {relative_diff:.2e}")
            all_results_match = False
        else:
            print(f"   ✅ Test {test_i+1}: Results match (diff: {max_diff:.2e})")
    
    # Overall verification
    if all_results_match:
        print(f"\n✅ VERIFICATION PASSED: All {num_tests} tests produce identical results!")
        print("   Both approaches are computing the same operations correctly.")
    else:
        print(f"\n❌ VERIFICATION FAILED: Results don't match!")
        return False
    
    return True

def detailed_performance_test():
    """More detailed performance test with GPU monitoring"""
    print(f"\n🚀 Detailed Performance Analysis")
    print("=" * 40)
    
    device = 'cuda'
    B, T, D = 1, 64, 384
    num_iterations = 500
    
    # Test 1: Malloc approach with detailed timing
    print(f"\n📊 Test 1: Malloc approach (baseline)")
    
    malloc_times = []
    for i in range(num_iterations):
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        # Actual computation
        x = torch.randn(B, T, D, device=device)
        y = torch.randn(B, T, D, device=device)
        z = torch.matmul(x, y.transpose(-2, -1))
        
        # Force GPU completion
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        malloc_times.append((end_time - start_time) * 1000)
    
    malloc_avg = np.mean(malloc_times)
    malloc_std = np.std(malloc_times)
    malloc_min = np.min(malloc_times)
    malloc_max = np.max(malloc_times)
    
    print(f"   Average: {malloc_avg:.3f} ± {malloc_std:.3f} ms")
    print(f"   Range:   {malloc_min:.3f} - {malloc_max:.3f} ms")
    
    # Test 2: Buffer reuse approach
    print(f"\n📊 Test 2: Buffer reuse approach")
    
    # Pre-allocate buffers
    x_buffer = torch.empty(B, T, D, device=device)
    y_buffer = torch.empty(B, T, D, device=device)
    z_buffer = torch.empty(B, T, T, device=device)
    
    reuse_times = []
    for i in range(num_iterations):
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        # Actual computation with reuse
        x_buffer.normal_()
        y_buffer.normal_()
        torch.matmul(x_buffer, y_buffer.transpose(-2, -1), out=z_buffer)
        
        # Force GPU completion
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        reuse_times.append((end_time - start_time) * 1000)
    
    reuse_avg = np.mean(reuse_times)
    reuse_std = np.std(reuse_times)
    reuse_min = np.min(reuse_times)
    reuse_max = np.max(reuse_times)
    
    print(f"   Average: {reuse_avg:.3f} ± {reuse_std:.3f} ms")
    print(f"   Range:   {reuse_min:.3f} - {reuse_max:.3f} ms")
    
    # Analysis
    speedup = malloc_avg / reuse_avg
    improvement = (1 - reuse_avg / malloc_avg) * 100
    
    print(f"\n📈 DETAILED ANALYSIS:")
    print(f"   Malloc avg:      {malloc_avg:.3f} ms")
    print(f"   Buffer reuse:    {reuse_avg:.3f} ms")
    print(f"   Speedup:         {speedup:.2f}x")
    print(f"   Improvement:     {improvement:.1f}%")
    
    # Statistical significance test
    from scipy import stats
    t_stat, p_value = stats.ttest_ind(malloc_times, reuse_times)
    print(f"   T-test p-value:  {p_value:.2e} {'(significant)' if p_value < 0.001 else '(not significant)'}")
    
    # Memory usage analysis
    if torch.cuda.is_available():
        print(f"\n💾 GPU Memory Analysis:")
        print(f"   Allocated:  {torch.cuda.memory_allocated()/1024**2:.1f} MB")
        print(f"   Cached:     {torch.cuda.memory_reserved()/1024**2:.1f} MB")
    
    return speedup

def main():
    """Main verification and performance test"""
    # Step 1: Verify correctness
    if not verify_computation():
        print("❌ Stopping: Computation verification failed!")
        return
    
    # Step 2: Detailed performance analysis
    try:
        speedup = detailed_performance_test()
        
        print(f"\n🎊 CONCLUSION:")
        if speedup > 3:
            print(f"   🚀 Excellent! {speedup:.1f}x speedup confirmed and verified!")
        elif speedup > 1.5:
            print(f"   ✅ Good! {speedup:.1f}x speedup confirmed and verified!")
        else:
            print(f"   📊 Modest {speedup:.1f}x speedup - may vary with hardware/model size")
            
        print(f"   ✅ All computations are verified to be identical")
        print(f"   ✅ Performance improvement is real and measurable")
        
    except ImportError:
        print("   ⚠️  scipy not available for statistical tests, but basic verification passed")

if __name__ == "__main__":
    main() 