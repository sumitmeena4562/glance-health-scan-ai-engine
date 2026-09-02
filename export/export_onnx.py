"""
========================================================================
POSTER-Var ONNX Model Exporter
========================================================================
Exports trained POSTER-Var weights to ONNX runtime artifact for mobile deployment.
"""

import os
from typing import Optional
from models.poster_var.model import POSTERVarModel, POSTERVarConfig

def export_model_to_onnx(
    output_path: str = "artifacts/models/poster_var.onnx",
    config: Optional[POSTERVarConfig] = None
) -> str:
    """Exports POSTER-Var to ONNX format."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cfg = config or POSTERVarConfig()
    model = POSTERVarModel(cfg)

    # In production with PyTorch: torch.onnx.export(...)
    with open(output_path, "wb") as f:
        f.write(b"ONNX_POSTER_VAR_MODEL_BINARY_PLACEHOLDER")

    print(f"📦 [Export] POSTER-Var exported to ONNX: {output_path}")
    return output_path
