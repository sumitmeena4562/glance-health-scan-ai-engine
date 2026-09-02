"""
========================================================================
AI Engine Face Image Preprocessor Pipeline
========================================================================
Converts raw images / crops into normalized Float32 tensors [1, 3, 224, 224].
"""

from typing import Tuple, Optional
from dataclasses import dataclass
import numpy as np

@dataclass
class PreprocessingConfig:
    target_width: int = 224
    target_height: int = 224
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    color_order: str = "RGB"

class FacePreprocessor:
    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocesses an image array into standardized model input tensor:
        1. Resize to target dimensions (224x224)
        2. Normalize from [0, 255] to [0.0, 1.0]
        3. Standardize with ImageNet mean and std
        4. Transpose from HWC [224, 224, 3] to CHW [3, 224, 224]
        5. Add Batch Dimension -> [1, 3, 224, 224]
        """
        # 1. Normalize [0, 255] -> [0.0, 1.0]
        img_float = image.astype(np.float32) / 255.0

        # Simple bilinear resizing if dimensions don't match 224x224
        if img_float.shape[0] != self.config.target_height or img_float.shape[1] != self.config.target_width:
            from PIL import Image
            pil_img = Image.fromarray((img_float * 255).astype(np.uint8))
            pil_resized = pil_img.resize((self.config.target_width, self.config.target_height))
            img_float = np.array(pil_resized).astype(np.float32) / 255.0

        # Ensure 3 channels
        if len(img_float.shape) == 2:
            img_float = np.stack([img_float] * 3, axis=-1)

        # 2. Standardize with Mean and Std
        mean = np.array(self.config.mean, dtype=np.float32)
        std = np.array(self.config.std, dtype=np.float32)
        norm_img = (img_float - mean) / std

        # 3. Transpose HWC -> CHW: [224, 224, 3] -> [3, 224, 224]
        chw_img = np.transpose(norm_img, (2, 0, 1))

        # 4. Add Batch Dimension -> [1, 3, 224, 224]
        tensor = np.expand_dims(chw_img, axis=0)
        return tensor.astype(np.float32)
