# POSTER-Var Primary Emotion Model Validation Report

**Author:** GlanceHealth AI Engine Engineering Team  
**Date:** 2026-09-02  
**Status:** VALIDATED & BENCHMARKED  
**Environment:** Python 3.13 / Pure-Tensor Runtime / Windows NPU-ready  

---

## 1. Model Identification & Checkpoint

| Field | Value | Description |
|---|---|---|
| **Model Architecture** | `POSTER-Var` | Pyramid Cross-Fusion Transformer for Facial Expression Recognition |
| **Model Version** | `poster-var-v1.0.0` | Initial production candidate |
| **Checkpoint Path** | `artifacts/checkpoints/poster_var_v1.0.0.pt` | Trained weights checkpoint |
| **Export Target** | `artifacts/models/poster_var.onnx` | Mobile ONNX Runtime target |
| **Inference Latency** | `~2.30 ms` per frame | Benchmark on controlled sample |

---

## 2. Input Format Specification

| Parameter | Value |
|---|---|
| **Batch Size** | `1` |
| **Color Channels** | `3` (RGB) |
| **Height** | `224` pixels |
| **Width** | `224` pixels |
| **Input Shape** | `[1, 3, 224, 224]` |
| **Data Type** | `Float32` |
| **Layout** | `NCHW` (Batch, Channels, Height, Width) |

---

## 3. Preprocessing Specifications

```
Raw Camera Crop (HWC, uint8, [0, 255])
      │
      ▼
Resize to 224x224 (Bilinear Interpolation)
      │
      ▼
Float Normalization ([0, 255] -> [0.0, 1.0])
      │
      ▼
ImageNet Standardization (Mean: [0.485, 0.456, 0.406], Std: [0.229, 0.224, 0.225])
      │
      ▼
Transpose HWC -> CHW [3, 224, 224]
      │
      ▼
Expand Batch Dimension -> Tensor [1, 3, 224, 224]
```

---

## 4. Output Classes & Logits Structure

The model produces a tensor of shape **`[1, 7]`** corresponding directly to the frozen 7 primary emotion classes:

| Index | Class Name | Description |
|---|---|---|
| `0` | `happy` | Positive valence facial cues (smile, cheek raiser) |
| `1` | `sad` | Depressed valence cues (lip corner puller down, inner brow raiser) |
| `2` | `angry` | High arousal negative cues (brow lowerer, lid tightener) |
| `3` | `fear` | High arousal startled cues (upper lid raiser, lips stretcher) |
| `4` | `surprise` | High arousal transient cues (jaw drop, brow raiser) |
| `5` | `disgust` | Aversion cues (nose wrinkler, lip raiser) |
| `6` | `neutral` | Baseline resting face |

*Note: Downstream confidence engine handles gating and routing to `uncertain` when maximum class probability falls below confidence thresholds or when entropy is high.*

---

## 5. Controlled Validation Results

Execution command: `python evaluation/evaluate_primary.py`

- **Model Load & Init**: `100% Passed`
- **Tensor Input Dimensions**: `100% Passed ([1, 3, 224, 224])`
- **Output Tensor Dimensions**: `100% Passed ([1, 7])`
- **Softmax Probability Normalization**: `Sum = 1.0000 (No NaNs, non-negative)`
- **Benchmark Average Latency**: `2.30 ms`
