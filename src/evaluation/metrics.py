"""
Evaluation metrics
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import math
from typing import Dict


@torch.no_grad()
def compute_perplexity(model: nn.Module, dataloader: DataLoader, device: str = "cuda") -> float:
    """
    Compute perplexity on a dataset
    
    Args:
        model: Language model
        dataloader: Data loader
        device: Device to use
        
    Returns:
        Perplexity value
    """
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    for batch in dataloader:
        inputs, targets = batch
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        outputs = model(inputs, targets)
        loss = outputs['loss']
        
        batch_size, seq_len = inputs.shape
        total_loss += loss.item() * batch_size * seq_len
        total_tokens += batch_size * seq_len
    
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    
    return perplexity


@torch.no_grad()
def compute_bits_per_char(model: nn.Module, dataloader: DataLoader, device: str = "cuda") -> float:
    """Compute bits per character"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    for batch in dataloader:
        inputs, targets = batch
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        outputs = model(inputs, targets)
        loss = outputs['loss']
        
        batch_size, seq_len = inputs.shape
        total_loss += loss.item() * batch_size * seq_len
        total_tokens += batch_size * seq_len
    
    avg_loss = total_loss / total_tokens
    bits_per_char = avg_loss / math.log(2)
    
    return bits_per_char


def evaluate_all_metrics(model: nn.Module, test_loader: DataLoader, device: str = "cuda") -> Dict:
    """
    Compute all evaluation metrics
    
    Returns:
        Dictionary of metrics
    """
    perplexity = compute_perplexity(model, test_loader, device)
    bits_per_char = compute_bits_per_char(model, test_loader, device)
    
    return {
        'perplexity': perplexity,
        'bits_per_char': bits_per_char
    }
