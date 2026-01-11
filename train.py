"""
Main training script
"""

import torch
import yaml
import argparse
import os
import random
import numpy as np

from src.data.dataset import get_dataloaders
from src.model.local_learning import LocalLearningLM
from src.model.baseline import NanoGPT
from src.training.trainer import Trainer


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train language model")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["local_learning", "baseline"],
        required=True,
        help="Model type to train"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda/cpu)"
    )
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override device if specified
    if args.device:
        config['device'] = args.device
    
    # Set seed
    set_seed(config['seed'])
    
    print(f"\n{'='*60}")
    print(f"Training {config['model']['name']}")
    print(f"{'='*60}\n")
    
    # Get dataloaders
    print("Loading data...")
    train_loader, val_loader, test_loader, vocab_size = get_dataloaders(config)
    config['model']['vocab_size'] = vocab_size
    print(f"Vocabulary size: {vocab_size}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    print(f"\nInitializing {args.model_type} model...")
    if args.model_type == "local_learning":
        model = LocalLearningLM(config)
    else:
        model = NanoGPT(config)
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params/1e6:.2f}M")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=config['device']
    )
    
    # Train
    trainer.train()
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
