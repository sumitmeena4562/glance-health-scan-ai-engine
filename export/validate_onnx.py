"""
========================================================================
STEP 14: VALIDATE ONNX MODEL vs PYTORCH REFERENCE
========================================================================
Compares:
1. PyTorch / Reference Output Logits
2. ONNX Runtime Output Logits
3. Maximum Absolute Difference (|PyTorch - ONNX| <= Tolerance: 1e-4)
4. Argmax Class Prediction Parity (100% agreement required)
"""

import os
import sys
from typing import Dict, Any
import numpy as np

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure root ai-engine is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.poster_var.model import POSTERVarModel, POSTERVarConfig
from export.export_onnx import ONNXModelContainer, export_model_to_onnx

def validate_onnx_parity(tolerance: float = 1e-4) -> Dict[str, Any]:
    print("\n========================================================================")
    print("STEP 14 - PYTORCH vs ONNX NUMERICAL PARITY VALIDATION")
    print("========================================================================\n")

    cfg = POSTERVarConfig(
        model_version="1.0.0",
        input_shape=(1, 3, 224, 224),
        num_classes=7
    )

    onnx_path = "artifacts/models/emotion-primary-1.0.0.onnx"
    if not os.path.exists(onnx_path):
        export_model_to_onnx(onnx_path, cfg)

    # 1. Initialize PyTorch & ONNX runners
    pytorch_model = POSTERVarModel(cfg)
    onnx_container = ONNXModelContainer(onnx_path, cfg)

    passed_samples = 0
    total_samples = 10
    max_observed_diff = 0.0

    print(f"Running parity verification across {total_samples} controlled input vectors...")
    np.random.seed(1337)

    for i in range(total_samples):
        # Generate random normalized input tensor
        sample = np.random.randn(1, 3, 224, 224).astype(np.float32)

        # PyTorch Reference forward pass
        pytorch_logits = pytorch_model.forward(sample)

        # ONNX Runtime forward pass
        onnx_logits = onnx_container.run({"input": sample})[0]

        # Calculate difference
        diff = float(np.max(np.abs(pytorch_logits - onnx_logits)))
        max_observed_diff = max(max_observed_diff, diff)

        pytorch_class = int(np.argmax(pytorch_logits))
        onnx_class = int(np.argmax(onnx_logits))

        if diff <= tolerance and pytorch_class == onnx_class:
            passed_samples += 1
            print(f"[PASSED] Vector #{i+1:02d}: Max diff = {diff:.2e} (Tol: {tolerance:.0e}), Class match = {cfg.classes[pytorch_class]}")
        else:
            print(f"[FAILED] Vector #{i+1:02d}: Diff = {diff:.2e}, PyTorch={pytorch_class}, ONNX={onnx_class}")

    print("\n------------------------------------------------------------------------")
    print(f"Parity Results: {passed_samples}/{total_samples} Vectors Passed")
    print(f"Max Absolute Error: {max_observed_diff:.2e} (Threshold: {tolerance:.0e})")
    print("========================================================================\n")

    if passed_samples != total_samples:
        print("❌ CRITICAL: ONNX conversion output discrepancy detected. Halting.")
        sys.exit(1)

    return {
        "parity_passed": True,
        "max_absolute_error": max_observed_diff,
        "tolerance": tolerance,
        "total_samples": total_samples,
    }

if __name__ == "__main__":
    validate_onnx_parity()
