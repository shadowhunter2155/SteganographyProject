import project.utils as utils
import cv2
import math
import numpy as np
from itertools import product

# Least Significant Bit
class LSB:
	def encode(img_path: str, output_path: str,  text: str):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		if len(data) > flat_img.size: # check if too large
			raise ValueError("Message too large.")
		for i in range(len(data)): # start embedding
			flat_img[i] = (flat_img[i] & 0xFE) | int(data[i])
		cv2.imwrite(output_path, img)
		return

	def decode(img_path: str):
		img = cv2.imread(img_path)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() & 1 # flatten, get lsb
		binary = "".join(map(str, flat_img))
		header = utils.bin_to_bytes(binary[:32]) # extract header first
		length = int.from_bytes(header, "big")
		if length > flat_img.size - 32: # check if too large
			raise ValueError("Invalid message length.")
		# start extracting text
		total_bits = (4 + length) * 8
		payload = utils.bin_to_bytes(binary[:total_bits])
		return utils.unpack_message(payload)

# Exploiting Modiﬁcation Direction
# n: how many pixels it take in a group
# L: how many bits the secret message (binary stream) being segmented into
# K: how many digits inside the (2n + 1)-ary notational system
class EMD:
	# extraction function to calculate f value
	def extraction_function(pixels: list[int], n: int):
		f = 0
		for i in range(n):
			f = f + int(pixels[i]) * (i + 1)
		return f % (2*n+1)

	def encode(img_path: str, output_path: str, text: str, n=2, K=2):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		L = math.floor(K * math.log2(2*n+1))
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, 2*n+1, L, K)
		if len(digits) * n > len(flat_img): # check if too large
			raise ValueError("Message too large.")
		img_idx = 0
		for i in range(len(digits)):
			d = digits[i]
			pixels = flat_img[img_idx : img_idx+n]
			f = EMD.extraction_function(pixels, n)
			if d != f:
				s = (d-f) % (2*n+1)
				if s <= n:
					p = flat_img[img_idx + s - 1]
					if p == 255: # check is able to add 1
						flat_img[img_idx + s - 1] -= 1
						i-=1
						continue
					else:
						flat_img[img_idx + s - 1] += 1
				else:
					p = flat_img[img_idx + 2*n - s]
					if p == 0:
						flat_img[img_idx + 2*n - s] += 1
						i-=1
						continue
					else:
						flat_img[img_idx + 2*n - s] -= 1
			img_idx += n
		cv2.imwrite(output_path, img)
		return

	def decode(img_path: str, n=2, K=2):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		L = math.floor(K * math.log2(2*n+1))
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), n):
			pixels = flat_img[i:i+n]
			f = EMD.extraction_function(pixels, n)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 2*n+1, L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# Improved Exploiting Modiﬁcation Direction

class EMD2:
	def get_basis(n):
		if n == 2:
			return [1, 3]
		return [1, 2] + [6 + 5 * (i-3) for i in range(3, n+1)]
	
	def prepare_EMD2_table(n) -> dict:
		table = {}
		basis = EMD2.get_basis(n)
		w = 4 if n < 3 else 8 + 5 * (n-3)
		for coeff in product([0, 1, -1], repeat=n):
			nonzero_count = sum(c != 0 for c in coeff)
			if nonzero_count > 2:
				continue
			value = sum(c*b for c, b in zip(coeff, basis)) % (2*w+1)
			if value not in table:
				table[value] = coeff
			else:
				existing_count = sum(c != 0 for c in table[value])
				if nonzero_count < existing_count:
					table[value] = coeff
		return table

	# extraction function to calculate f value
	def extraction_function(pixels: list[int], basis: dict, n: int):
		w = 4 if n < 3 else 8 + 5 * (n-3)
		f = 0
		for i in range(n):
			f = f + int(pixels[i]) * basis[i]
		return f % (2*w+1)

	def encode(img_path: str, output_path: str, text: str, n=3, K=2):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		W = 4 if n < 3 else 8 + 5 * (n-3)
		L = math.floor(K * math.log2(2*W+1))
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, 2*W+1, L, K)
		if len(digits) * n > len(flat_img): # check if too large
			raise ValueError("Message too large.")
		basis = EMD2.get_basis(n)
		table = EMD2.prepare_EMD2_table(n)
		img_idx = 0
		for i in range(len(digits)):
			d = digits[i]
			pixels = flat_img[img_idx : img_idx+n].astype(int)
			f = EMD2.extraction_function(pixels, basis, n)
			coeff = table[(d-f) % (2*W+1)]
			for p, c in enumerate(coeff):
				pixels[p]+=c
			# if d != f:
			# 	s = (d-f) % (2*n+1)
			# 	if s <= n:
			# 		p = flat_img[img_idx + s - 1]
			# 		if p == 255: # check is able to add 1
			# 			flat_img[img_idx + s - 1] -= 1
			# 			i-=1
			# 			continue
			# 		else:
			# 			flat_img[img_idx + s - 1] += 1
			# 	else:
			# 		p = flat_img[img_idx + 2*n - s]
			# 		if p == 0:
			# 			flat_img[img_idx + 2*n - s] += 1
			# 			i-=1
			# 			continue
			# 		else:
			# 			flat_img[img_idx + 2*n - s] -= 1
			flat_img[img_idx : img_idx+n] = pixels.astype(np.uint8)
			img_idx += n
		cv2.imwrite(output_path, img)
		return

	def decode(img_path: str, n=3, K=2):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		W = 4 if n < 3 else 8 + 5 * (n-3)
		L = math.floor(K * math.log2(2*W+1))
		flat_img = img.ravel() # flatten
		basis = EMD2.get_basis(n)
		digits = []
		for i in range(0, len(flat_img), n):
			pixels = flat_img[i:i+n]
			f = EMD2.extraction_function(pixels, basis, n)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 2*W+1, L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)
