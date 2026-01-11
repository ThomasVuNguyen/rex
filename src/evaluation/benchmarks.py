"""
Performance benchmarks (speed, memory)
"""

import torch
import time
import numpy as np
from typing import Dict


def benchmark_inference_speed(model, context_length: int = 512, num_tokens: int = 100, device: str = "cuda") -> Dict:
    """
    Benchmark inference speed
    
    Args:
        model: Language model
        context_length: Starting context length
        num_tokens: Number of tokens to generate
        device: Device to use
        
    Returns:
        Dictionary with timing metrics
    """
    model.eval()
    model.to(device)
    
    # Create random input
    inputs = torch.randint(0, model.config["model"]["vocab_size"], (1, context_length)).to(device)
    
    # Warmup
    with torch.no_grad():
        _ = model.generate(inputs, max_new_tokens=10)
    
    # Benchmark
    torch.cuda.synchronize() if device == "cuda" else None
    start_time = time.time()
    
    with torch.no_grad():
        _ = model.generate(inputs, max_new_tokens=num_tokens)
    
    torch.cuda.synchronize() if device == "cuda" else None
    end_time = time.time()
    
    elapsed = end_time - start_time
    tokens_per_sec = num_tokens / elapsed
    
    return {
        'tokens_per_second': tokens_per_sec,
        'time_per_token_ms': (elapsed / num_tokens) * 1000,
        'total_time_sec': elapsed
    }


def benchmark_memory_usage(model, batch_size: int = 16, seq_len: int = 512, device: str = "cuda") -> Dict:
    """
    Benchmark memory usage during training
    
    Returns:
        Dictionary with memory metrics (in MB)
    """
    if device != "cuda":
        return {'error': 'Memory benchmarking only supported on CUDA'}
    
    model.train()
    model.to(device)
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    # Create random batch
    inputs = torch.randint(0, model.config["model"]["vocab_size"], (batch_size, seq_len)).to(device)
    targets = torch.randint(0, model.config["model"]["vocab_size"], (batch_size, seq_len)).to(device)
    
    # Forward pass
    outputs = model(inputs, targets)
    loss = outputs['loss']
    
    # Backward pass
    loss.backward()
    
    # Get memory stats
    memory_allocated = torch.cuda.memory_allocated() / 1024**2  # MB
    memory_reserved = torch.cuda.memory_reserved() / 1024**2
    max_memory_allocated = torch.cuda.max_memory_allocated() / 1024**2
    
    return {
        'memory_allocated_mb': memory_allocated,
        'memory_reserved_mb': memory_reserved,
        'max_memory_allocated_mb': max_memory_allocated
    }


def run_all_benchmarks(model, device: str = "cuda") -> Dict:
    """Run all performance benchmarks"""
    print("\nRunning performance benchmarks...")
    
    results = {}
    
    # Inference speed
    print("- Inference speed...")
    results['inference'] = benchmark_inference_speed(model, device=device)
    
    # Memory usage
    if device == "cuda":
        print("- Memory usage...")
        results['memory'] = benchmark_memory_usage(model, device=device)
    
    return results
