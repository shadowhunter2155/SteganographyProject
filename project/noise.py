import numpy as np
import cv2
# import matplotlib.pyplot as plt

# Gaussian Noise

def AddGaussianNoise(img_path: str, output_path: str, mean: float=0.0, sigma: float=10.0, seed: int=42):
	if seed is not None:
		np.random.seed(seed)
	img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
	img_float = img.astype(np.float64)
	noise = np.random.normal(mean, sigma, img.shape)
	noisy_image = img_float + noise
	noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
	cv2.imwrite(output_path, noisy_image)
	# stat
	diff = np.abs(img.astype(np.int16) - noisy_image.astype(np.int16))
	return diff

# SAP Noise
def AddSAPNoise(img_path: str, output_path: str, prob=0.05, seed: int=42):
	if seed is not None:
		np.random.seed(seed)
	img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
	noisy = img.copy()
	rand = np.random.rand(*img.shape)
	noisy[rand < prob/2] = 0
	noisy[rand > 1 - prob/2] = 255
	cv2.imwrite(output_path, noisy)
	# stat
	diff = np.abs(img.astype(np.int16) - noisy.astype(np.int16))
	return diff