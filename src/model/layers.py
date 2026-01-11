"""
Custom layers for local learning architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class SparseActivation(nn.Module):
    """Applies sparsity constraint to activations"""
    
    def __init__(self, sparsity: float = 0.05):
        """
        Args:
            sparsity: Fraction of neurons to keep active (0.05 = 5%)
        """
        super().__init__()
        self.sparsity = sparsity
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply top-k sparsity
        
        Args:
            x: Input tensor [batch, seq_len, d_model]
            
        Returns:
            sparse_x: Sparsified activations
            mask: Binary mask of active neurons
        """
        batch_size, seq_len, d_model = x.shape
        k = max(1, int(d_model * self.sparsity))
        
        # Get top-k values along feature dimension
        topk_values, topk_indices = torch.topk(x, k, dim=-1)
        
        # Create sparse tensor
        sparse_x = torch.zeros_like(x)
        sparse_x.scatter_(-1, topk_indices, topk_values)
        
        # Create binary mask
        mask = (sparse_x != 0).float()
        
        return sparse_x, mask


class LocalLearningLayer(nn.Module):
    """Single layer with local prediction and reconstruction"""
    
    def __init__(self, d_model: int, sparsity: float = 0.05, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        
        # Bottom-up prediction (encode)
        self.predict_up = nn.Linear(d_model, d_model, bias=True)
        
        # Top-down reconstruction (decode)
        self.reconstruct_down = nn.Linear(d_model, d_model, bias=True)
        
        # Sparse activation
        self.sparse = SparseActivation(sparsity)
        
        # Layer norm for stability
        self.norm_up = nn.LayerNorm(d_model)
        self.norm_down = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, target_from_above: torch.Tensor = None) -> Dict:
        """
        Forward pass with local learning
        
        Args:
            x: Input from below [batch, seq_len, d_model]
            target_from_above: Target from layer above (for reconstruction)
            
        Returns:
            Dictionary with outputs and local errors
        """
        # Bottom-up prediction
        predicted_up = self.predict_up(x)
        predicted_up = self.norm_up(predicted_up)
        predicted_up = F.relu(predicted_up)
        sparse_up, mask_up = self.sparse(predicted_up)
        sparse_up = self.dropout(sparse_up)
        
        # Compute prediction error (if we have target from above)
        error_up = None
        if target_from_above is not None:
            error_up = target_from_above - sparse_up
        
        # Top-down reconstruction (if applicable)
        reconstructed_down = None
        error_down = None
        if target_from_above is not None:
            reconstructed_down = self.reconstruct_down(target_from_above)
            reconstructed_down = self.norm_down(reconstructed_down)
            reconstructed_down = F.relu(reconstructed_down)
            error_down = x - reconstructed_down
        
        return {
            'output': sparse_up,
            'mask': mask_up,
            'error_up': error_up,
            'error_down': error_down,
            'reconstructed': reconstructed_down
        }


class SparseBindingLayer(nn.Module):
    """Sparse outer product binding for associative memory"""
    
    def __init__(self, d_model: int, sparsity: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.sparsity = sparsity
        
        # Fast weights (will be updated on-the-fly)
        self.register_buffer('fast_weights', torch.zeros(d_model, d_model))
        
        # Slow weights (learned via gradient)
        self.slow_weights = nn.Linear(d_model, d_model, bias=False)
        
        self.sparse = SparseActivation(sparsity)
        
    def forward(self, x: torch.Tensor, y: torch.Tensor = None, update: bool = True) -> torch.Tensor:
        """
        Bind two patterns via outer product
        
        Args:
            x: First pattern [batch, seq_len, d_model]
            y: Second pattern (if None, binds x with itself)
            update: Whether to update fast weights
            
        Returns:
            output: Combined slow + fast weight output
        """
        if y is None:
            y = x
        
        # Apply sparsity
        sparse_x, mask_x = self.sparse(x)
        sparse_y, mask_y = self.sparse(y)
        
        # Update fast weights with outer product (if training)
        if update and self.training:
            # Get active indices
            batch_size, seq_len, d_model = sparse_x.shape
            
            # Reshape for batch outer product
            x_flat = sparse_x.view(-1, d_model)  # [batch*seq, d_model]
            y_flat = sparse_y.view(-1, d_model)
            
            # Compute batch outer products and average
            outer_products = torch.bmm(
                x_flat.unsqueeze(-1),  # [batch*seq, d_model, 1]
                y_flat.unsqueeze(1)    # [batch*seq, 1, d_model]
            )  # [batch*seq, d_model, d_model]
            
            # Average and update (with momentum-like update)
            update_matrix = outer_products.mean(dim=0)
            self.fast_weights = 0.9 * self.fast_weights + 0.1 * update_matrix.detach()
        
        # Compute output using both slow and fast weights
        slow_output = self.slow_weights(x)
        fast_output = F.linear(x, self.fast_weights)
        
        # Combine
        output = slow_output + 0.5 * fast_output
        
        return output
