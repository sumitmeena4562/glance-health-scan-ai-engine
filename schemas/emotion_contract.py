"""
========================================================================
GLANCEHEALTH FROZEN COMMON DATA CONTRACT — AI ENGINE PYTHON SCHEMA
========================================================================
Synchronized with mobile/src/emotion/types.ts & backend.
"""

from typing import Literal, Optional, Dict
from dataclasses import dataclass
from enum import Enum

EmotionLabel = Literal[
    "happy",
    "sad",
    "angry",
    "fear",
    "surprise",
    "disgust",
    "neutral",
    "uncertain",
]

QualityReason = Literal[
    "NO_FACE",
    "MULTIPLE_FACES",
    "LOW_LIGHT",
    "BLUR_TOO_HIGH",
    "FACE_TOO_SMALL",
    "POSE_TOO_EXTREME",
    "OCCLUDED",
    "INVALID_CROP",
    "LOW_CONFIDENCE",
    "TEMPORAL_UNSTABLE",
    "MODEL_LOAD_FAILED",
    "MODEL_INFERENCE_FAILED",
    "INVALID_MODEL_OUTPUT",
    "RUNTIME_UNAVAILABLE",
]

EmotionSource = Literal["primary", "fallback", "none"]

@dataclass
class EmotionResult:
    expression: EmotionLabel
    confidence: float
    stability: float
    quality: float
    source: EmotionSource
    model_version: str
    timestamp: int
    reason: Optional[QualityReason] = None
    probabilities: Optional[Dict[str, float]] = None
