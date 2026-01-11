"""
Main local learning language model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from .layers import LocalLearningLayer, SparseBindingLayer


class LocalLearningLM(nn.Module):
    """
    Local Learning Language Model
    
    Architecture:
    - Input embeddings
    - N encoder layers (bottom-up prediction)
    - Sparse binding layer (associative memory)
    - N decoder layers (top-down reconstruction)
    - Output projection
    """
    
    def __init__(self, config: Dict):
        super().__init__()
        
        vocab_size = config["model"]["vocab_size"]
        d_model = config["model"]["d_model"]
        n_encoder = config["model"]["n_encoder_layers"]
        n_decoder = config["model"]["n_decoder_layers"]
        sparsity = config["model"]["sparsity"]
        dropout = config["model"]["dropout"]
        max_seq_len = config["model"]["max_seq_length"]
        
        self.d_model = d_model
        self.config = config
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional embeddings
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Encoder layers (bottom-up)
        self.encoders = nn.ModuleList([
            LocalLearningLayer(d_model, sparsity, dropout)
            for _ in range(n_encoder)
        ])
        
        # Binding layer (associative memory)
        self.binding = SparseBindingLayer(d_model, sparsity)
        
        # Decoder layers (top-down)
        self.decoders = nn.ModuleList([
            LocalLearningLayer(d_model, sparsity, dropout)
            for _ in range(n_decoder)
        ])
        
        # Output projection
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Tie weights (common practice)
        self.lm_head.weight = self.token_embedding.weight
        
        # Loss weights
        self.pred_weight = config["training"]["prediction_weight"]
        self.recon_weight = config["training"]["reconstruction_weight"]
        self.bind_weight = config["training"]["binding_weight"]
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Dict:
        """
        Forward pass
        
        Args:
            idx: Input token indices [batch, seq_len]
            targets: Target token indices [batch, seq_len] (for training)
            
        Returns:
            Dictionary with logits and losses
        """
        batch_size, seq_len = idx.shape
        device = idx.device
        
        # Embeddings
        tok_emb = self.token_embedding(idx)  # [batch, seq_len, d_model]
        pos = torch.arange(0, seq_len, dtype=torch.long, device=device)
        pos_emb = self.pos_embedding(pos)  # [seq_len, d_model]
        
        x = tok_emb + pos_emb  # [batch, seq_len, d_model]
        
        # Bottom-up encoding
        encoder_outputs = []
        for encoder in self.encoders:
            result = encoder(x)
            x = result['output']
            encoder_outputs.append(result)
        
        # Binding layer
        bound = self.binding(x, update=self.training)
        
        # Top-down decoding (reconstruction)
        decoder_outputs = []
        for i, decoder in enumerate(self.decoders):
            # Target for reconstruction is the corresponding encoder output
            encoder_idx = len(self.encoders) - 1 - i
            target_from_encoder = encoder_outputs[encoder_idx]['output'] if encoder_idx >= 0 else None
            
            result = decoder(bound, target_from_above=target_from_encoder)
            bound = result.get('reconstructed', result['output'])
            decoder_outputs.append(result)
        
        # Output logits
        logits = self.lm_head(bound)  # [batch, seq_len, vocab_size]
        
        # Compute losses if targets provided
        loss = None
        loss_dict = {}
        
        if targets is not None:
            # Language modeling loss
            lm_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            loss_dict['lm_loss'] = lm_loss
            
            # Local prediction errors
            pred_loss = 0
            for result in encoder_outputs:
                if result['error_up'] is not None:
                    pred_loss += (result['error_up'] ** 2).mean()
            pred_loss /= len(encoder_outputs)
            loss_dict['pred_loss'] = pred_loss
            
            # Reconstruction errors
            recon_loss = 0
            for result in decoder_outputs:
                if result['error_down'] is not None:
                    recon_loss += (result['error_down'] ** 2).mean()
            recon_loss /= max(1, len(decoder_outputs))
            loss_dict['recon_loss'] = recon_loss
            
            # Combined loss
            loss = (
                lm_loss + 
                self.pred_weight * pred_loss + 
                self.recon_weight * recon_loss
            )
            loss_dict['total_loss'] = loss
        
        return {
            'logits': logits,
            'loss': loss,
            'loss_dict': loss_dict,
            'encoder_outputs': encoder_outputs,
            'decoder_outputs': decoder_outputs
        }
    
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0):
        """
        Generate text autoregressively
        
        Args:
            idx: Starting token indices [batch, seq_len]
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Generated token indices [batch, seq_len + max_new_tokens]
        """
        for _ in range(max_new_tokens):
            # Crop to max sequence length
            idx_cond = idx if idx.size(1) <= self.config["model"]["max_seq_length"] else idx[:, -self.config["model"]["max_seq_length"]:]
            
            # Forward pass
            outputs = self(idx_cond)
            logits = outputs['logits']
            
            # Get logits for last position
            logits = logits[:, -1, :] / temperature
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # Append
            idx = torch.cat([idx, idx_next], dim=1)
        
        return idx
