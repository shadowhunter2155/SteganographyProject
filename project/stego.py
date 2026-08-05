import cv2
import math
import project.utils as utils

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
			f = utils.extraction_function(pixels, n)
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
			f = utils.extraction_function(pixels, n)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 2*n+1, L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# Improved Exploiting Modiﬁcation Direction
class EMD2:
	def encode(img_path: str, output_path: str, text: str, n=3, K=2):
		table = utils.prepare_EMD2_table(n)
		print(table)
		return

	def decode(img_path: str, n=3, K=2):
		return
