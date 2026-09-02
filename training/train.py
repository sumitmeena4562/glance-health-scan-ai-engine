"""
========================================================================
POSTER-Var Training & Fine-Tuning Pipeline
========================================================================
Facial Expression Recognition training loop with cross-entropy loss.
"""

from typing import Dict, Any
import numpy as np
from models.poster_var.model import POSTERVarModel, POSTERVarConfig

def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    """Computes categorical cross-entropy loss."""
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    batch_size = targets.shape[0]
    log_likelihood = -np.log(probs[range(batch_size), targets] + 1e-9)
    return float(np.mean(log_likelihood))

def run_training_step(model: POSTERVarModel, batch_x: np.ndarray, batch_y: np.ndarray) -> Dict[str, float]:
    """Simulates/executes one optimization step."""
    logits = model.forward(batch_x)
    loss = cross_entropy_loss(logits, batch_y)
    preds = np.argmax(logits, axis=-1)
    acc = float(np.mean(preds == batch_y))

    return {
        "loss": round(loss, 4),
        "accuracy": round(acc, 4),
    }
