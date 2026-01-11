"""
Dataset loader for WikiText-2
"""

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from typing import Dict, Tuple


class WikiTextDataset(Dataset):
    """WikiText-2 dataset wrapper"""
    
    def __init__(self, split: str, context_length: int = 512):
        """
        Args:
            split: 'train', 'validation', or 'test'
            context_length: Maximum sequence length
        """
        self.context_length = context_length
        
        # Load dataset from HuggingFace
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        
        # Concatenate all text
        text = "\n\n".join(dataset["text"])
        
        # Simple character-level tokenization for now
        # (You can upgrade to BPE later)
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        
        # Encode entire dataset
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        
    def __len__(self):
        return len(self.data) - self.context_length
    
    def __getitem__(self, idx):
        """Returns input and target sequences"""
        x = self.data[idx:idx + self.context_length]
        y = self.data[idx + 1:idx + self.context_length + 1]
        return x, y
    
    def encode(self, text: str) -> torch.Tensor:
        """Encode text to token IDs"""
        return torch.tensor([self.stoi.get(c, 0) for c in text], dtype=torch.long)
    
    def decode(self, tokens: torch.Tensor) -> str:
        """Decode token IDs to text"""
        return "".join([self.itos[int(t)] for t in tokens])


def get_dataloaders(config: Dict) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """
    Create train, val, test dataloaders
    
    Returns:
        train_loader, val_loader, test_loader, vocab_size
    """
    context_length = config["data"]["context_length"]
    batch_size = config["training"]["batch_size"]
    
    # Create datasets
    train_dataset = WikiTextDataset("train", context_length)
    val_dataset = WikiTextDataset("validation", context_length)
    test_dataset = WikiTextDataset("test", context_length)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    vocab_size = train_dataset.vocab_size
    
    return train_loader, val_loader, test_loader, vocab_size
