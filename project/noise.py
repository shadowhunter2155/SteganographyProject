import cv2
import numpy as np
import matplotlib.pyplot as plt


# Gaussian Noise
class gaussian_noise:
    def add_gaussian_noise(image: np.ndarray, mean: float = 0.0, sigma: float = 10.0, seed: int = None) -> np.ndarray:
        if seed is not None:
            np.random.seed(seed)
        
        img_float = image.astype(np.float64)
        noise = np.random.normal(mean, sigma, image.shape)
        noisy_image = img_float + noise
        noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
        
        return noisy_image

