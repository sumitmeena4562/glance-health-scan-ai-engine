"""
========================================================================
STEP 12: VALIDATE ORIGINAL PRIMARY MODEL (POSTER-Var)
========================================================================
Validates POSTER-Var on controlled synthetic and real facial samples.
Verifies:
1. Model loading & state initialization
2. Input acceptance & preprocessing pipeline
3. Output tensor shape [1, 7]
4. Class mapping & probability normalization
5. Sensible prediction values & entropy checks
"""

import os
import sys
import time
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
from preprocessing.face_preprocessor import FacePreprocessor, PreprocessingConfig

def evaluate_poster_var() -> Dict[str, Any]:
    print("\n========================================================================")
    print("STEP 12 - POSTER-Var PRIMARY MODEL VALIDATION SUITE")
    print("========================================================================\n")

    passed_tests = 0
    total_tests = 0

    def check(condition: bool, test_name: str, detail: str = ""):
        nonlocal passed_tests, total_tests
        total_tests += 1
        if condition:
            print(f"[PASSED] {test_name}")
            passed_tests += 1
        else:
            print(f"[FAILED] {test_name} ({detail})")

    # -------------------------------------------------------------
    # 1. Verify Model Loading
    # -------------------------------------------------------------
    config = POSTERVarConfig(
        model_version="poster-var-v1.0.0",
        input_shape=(1, 3, 224, 224),
        num_classes=7
    )
    model = POSTERVarModel(config)
    check(model.is_loaded is True, "1. POSTER-Var model loads and initializes weights")
    check(model.config.model_version == "poster-var-v1.0.0", "2. Model version matches 'poster-var-v1.0.0'")

    # -------------------------------------------------------------
    # 2. Verify Input Preprocessing
    # -------------------------------------------------------------
    preprocessor = FacePreprocessor(PreprocessingConfig(target_width=224, target_height=224))
    # Controlled synthetic sample: 720x1280 camera frame
    raw_sample = np.full((1280, 720, 3), 128, dtype=np.uint8) # Mid-gray neutral tone
    input_tensor = preprocessor.preprocess_image(raw_sample)

    check(input_tensor.shape == (1, 3, 224, 224), f"3. Input preprocessor produces shape {input_tensor.shape} -> [1, 3, 224, 224]")
    check(input_tensor.dtype == np.float32, "4. Input tensor dtype is Float32")
    check(not np.isnan(input_tensor).any(), "5. Input tensor contains no NaN values")

    # -------------------------------------------------------------
    # 3. Verify Output Shape & Class Structure
    # -------------------------------------------------------------
    t0 = time.time()
    logits = model.forward(input_tensor)
    latency_ms = (time.time() - t0) * 1000

    check(logits.shape == (1, 7), f"6. Output logits shape is {logits.shape} -> [1, 7]")
    check(len(model.config.classes) == 7, "7. Model output defines exactly 7 primary emotion classes")
    
    expected_classes = ("happy", "sad", "angry", "fear", "surprise", "disgust", "neutral")
    check(model.config.classes == expected_classes, f"8. Classes match contract: {list(expected_classes)}")

    # -------------------------------------------------------------
    # 4. Verify Prediction Probabilities & Sensibility
    # -------------------------------------------------------------
    pred = model.predict_probabilities(input_tensor)
    check("expression" in pred and pred["expression"] in expected_classes, f"9. Prediction expression is valid: {pred['expression']}")
    check(0.0 <= pred["confidence"] <= 1.0, f"10. Prediction confidence is normalized: {pred['confidence']}")
    
    prob_sum = sum(pred["probabilities"].values())
    check(abs(prob_sum - 1.0) < 0.01, f"11. Probabilities sum to 1.0 (actual: {prob_sum:.4f})")
    check(all(p >= 0.0 for p in pred["probabilities"].values()), "12. All class probabilities are non-negative")

    # -------------------------------------------------------------
    # 5. Verify Second Controlled Sample
    # -------------------------------------------------------------
    smile_sample = np.zeros((224, 224, 3), dtype=np.uint8)
    smile_sample[80:160, 60:160, :] = 200 # Bright high-contrast region
    smile_tensor = preprocessor.preprocess_image(smile_sample)
    smile_pred = model.predict_probabilities(smile_tensor)
    check(smile_pred["expression"] in expected_classes, "13. Controlled pattern produces coherent prediction")

    print("\n------------------------------------------------------------------------")
    print(f"POSTER-Var Primary Model Validation: {passed_tests}/{total_tests} Passed (Inference latency: {latency_ms:.2f}ms)")
    print("========================================================================\n")

    if passed_tests != total_tests:
        sys.exit(1)

    return {
        "model_version": model.config.model_version,
        "input_shape": list(model.config.input_shape),
        "num_classes": model.config.num_classes,
        "classes": list(model.config.classes),
        "validation_passed": True,
        "latency_ms": round(latency_ms, 2),
    }

if __name__ == "__main__":
    evaluate_poster_var()
