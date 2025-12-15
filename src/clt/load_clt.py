"""
CLT loading utilities.

Provides functions to load Cross-Layer Transcoders from disk.
"""

import torch
from pathlib import Path
from typing import Optional


def load_clt(
    clt_path: str,
    feature_input_hook: str = "hook_resid_mid",
    feature_output_hook: str = "hook_mlp_out",
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    lazy_decoder: bool = True,
    lazy_encoder: bool = False,
):
    """
    Load Cross-Layer Transcoder from disk.
    
    Args:
        clt_path: Path to CLT directory
        feature_input_hook: Input hook name (default: "hook_resid_mid")
        feature_output_hook: Output hook name (default: "hook_mlp_out")
        device: Device to load CLT to
        dtype: Data type for CLT
        lazy_decoder: Whether to use lazy decoding
        lazy_encoder: Whether to use lazy encoding
        
    Returns:
        clt: Loaded CLT module
    """
    # Import sparsify package
    try:
        from sparsify.transcoder_model import CrossLayerTranscoder
    except ImportError:
        raise ImportError(
            "Please install sparsify package: "
            "pip install -e /path/to/clt-training"
        )
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if dtype is None:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    
    clt_path = Path(clt_path)
    
    # Load CLT
    clt = CrossLayerTranscoder.from_pretrained(
        str(clt_path),
        feature_input_hook=feature_input_hook,
        feature_output_hook=feature_output_hook,
        device=device,
        dtype=dtype,
        lazy_decoder=lazy_decoder,
        lazy_encoder=lazy_encoder,
    )
    
    print(f"✓ CLT loaded from {clt_path}")
    print(f"  - Device: {device}")
    print(f"  - Dtype: {dtype}")
    print(f"  - Input hook: {feature_input_hook}")
    print(f"  - Output hook: {feature_output_hook}")
    
    return clt


def get_clt_info(clt) -> dict:
    """
    Get information about a loaded CLT.
    
    Args:
        clt: Loaded CLT module
        
    Returns:
        info: Dictionary containing CLT information
    """
    info = {
        "num_layers": len(clt.layers) if hasattr(clt, 'layers') else None,
        "num_latents": None,
        "n_targets": None,
        "d_in": None,
    }
    
    # Try to extract dimensions from first layer
    if hasattr(clt, 'layers') and len(clt.layers) > 0:
        first_layer = clt.layers[0]
        if hasattr(first_layer, 'W_enc'):
            info["d_in"] = first_layer.W_enc.shape[0]
            info["num_latents"] = first_layer.W_enc.shape[1]
        if hasattr(first_layer, 'W_decs'):
            info["n_targets"] = len(first_layer.W_decs)
    
    return info
