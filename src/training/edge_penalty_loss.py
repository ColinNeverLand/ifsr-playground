"""
Edge Penalty Loss Module

This module implements the core IFSR loss component that penalizes 
activation of identified error edges in the feature space.
"""

import torch
import torch.nn as nn
from typing import Dict, Any


class EdgePenaltyLoss(nn.Module):
    """
    Edge Penalty Loss for IFSR training.
    
    Penalizes the activation product of feature pairs (edges) that
    are frequently activated in incorrect predictions.
    
    Args:
        clt: Cross-Layer Transcoder for encoding activations to features
        error_edges: Dict containing 'error_edges' (Nx2 tensor) and 
                     'edge_weights' (N tensor)
        penalty_type: Type of penalty ('l1' or 'l2')
    """
    
    def __init__(
        self,
        clt,
        error_edges: Dict[str, torch.Tensor],
        penalty_type: str = "l1"
    ):
        super().__init__()
        self.clt = clt
        self.penalty_type = penalty_type
        
        # Register error edges as buffers (non-trainable, device-aware)
        edge_list = error_edges["error_edges"]  # [N, 2]
        edge_weights = error_edges["edge_weights"]  # [N]
        
        self.register_buffer("edge_src", edge_list[:, 0])
        self.register_buffer("edge_dst", edge_list[:, 1])
        self.register_buffer("edge_weights", edge_weights)
        
        print(f"EdgePenaltyLoss initialized with {len(edge_list)} error edges")
    
    def compute_feature_activations(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute feature activations using CLT encoding.
        
        Args:
            model: The language model
            input_ids: Input token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            
        Returns:
            features: [batch, n_layers * d_transcoder]
        """
        # Collect activations using hooks
        activations = {}
        hooks = []
        
        def get_hook(layer_idx):
            def hook(module, input, output):
                # Get last token activation
                activations[layer_idx] = output[:, -1, :]  # [batch, hidden]
            return hook
        
        # Register hooks on post_attention_layernorm
        for i, layer in enumerate(model.model.layers):
            hook = layer.post_attention_layernorm.register_forward_hook(
                get_hook(i)
            )
            hooks.append(hook)
        
        # Forward pass (no gradient for CLT)
        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        # Encode activations to features using CLT
        features_list = []
        with torch.no_grad():
            for layer_idx in range(len(model.model.layers)):
                if layer_idx in activations:
                    act = activations[layer_idx]  # [batch, hidden]
                    feat = self.clt.encode(act, layer_idx)  # [batch, d_transcoder]
                    features_list.append(feat)
        
        # Stack features: [batch, n_layers, d_transcoder]
        features = torch.stack(features_list, dim=1)
        
        # Flatten: [batch, n_layers * d_transcoder]
        batch_size = features.shape[0]
        features_flat = features.reshape(batch_size, -1)
        
        return features_flat
    
    def forward(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute edge penalty loss.
        
        Args:
            model: The language model
            input_ids: Input token IDs
            attention_mask: Attention mask
            
        Returns:
            penalty: Scalar penalty value
        """
        # Compute feature activations
        features = self.compute_feature_activations(
            model, input_ids, attention_mask
        )
        
        # Compute edge activations: src_feature * dst_feature
        src_activations = features[:, self.edge_src]  # [batch, n_edges]
        dst_activations = features[:, self.edge_dst]  # [batch, n_edges]
        edge_activations = src_activations * dst_activations  # [batch, n_edges]
        
        # Weighted penalty
        if self.penalty_type == "l1":
            penalty = (edge_activations.abs() * self.edge_weights[None, :]).sum(dim=1).mean()
        elif self.penalty_type == "l2":
            penalty = (edge_activations.pow(2) * self.edge_weights[None, :]).sum(dim=1).mean()
        else:
            raise ValueError(f"Unknown penalty type: {self.penalty_type}")
        
        return penalty
    
    def get_edge_info(self) -> Dict[str, Any]:
        """Return information about error edges."""
        return {
            "num_edges": len(self.edge_src),
            "edge_src": self.edge_src.cpu(),
            "edge_dst": self.edge_dst.cpu(),
            "edge_weights": self.edge_weights.cpu(),
        }
