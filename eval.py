"""
Evaluation script
"""

import torch
import yaml
import argparse
import os

from src.data.dataset import get_dataloaders
from src.model.local_learning import LocalLearningLM
from src.model.baseline import NanoGPT
from src.evaluation.metrics import evaluate_all_metrics
from src.evaluation.benchmarks import run_all_benchmarks


def load_model(config, checkpoint_path, device="cuda"):
    """Load model from checkpoint"""
    # Create model
    if config['model']['name'] == "LocalLearningLM":
        model = LocalLearningLM(config)
    else:
        model = NanoGPT(config)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Evaluate language model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use"
    )
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"\n{'='*60}")
    print(f"Evaluating {config['model']['name']}")
    print(f"{'='*60}\n")
    
    # Load data
    print("Loading data...")
    _, _, test_loader, vocab_size = get_dataloaders(config)
    config['model']['vocab_size'] = vocab_size
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(config, args.checkpoint, args.device)
    
    # Evaluate metrics
    print("\nComputing evaluation metrics...")
    metrics = evaluate_all_metrics(model, test_loader, args.device)
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Perplexity: {metrics['perplexity']:.2f}")
    print(f"Bits per char: {metrics['bits_per_char']:.4f}")
    
    # Run benchmarks
    benchmarks = run_all_benchmarks(model, args.device)
    
    print("\n" + "="*60)
    print("PERFORMANCE BENCHMARKS")
    print("="*60)
    print(f"Inference speed: {benchmarks['inference']['tokens_per_second']:.1f} tokens/sec")
    print(f"Time per token: {benchmarks['inference']['time_per_token_ms']:.2f} ms")
    
    if 'memory' in benchmarks:
        print(f"\nMemory usage:")
        print(f"  Allocated: {benchmarks['memory']['memory_allocated_mb']:.1f} MB")
        print(f"  Peak: {benchmarks['memory']['max_memory_allocated_mb']:.1f} MB")
    
    print("\n")


if __name__ == "__main__":
    main()
