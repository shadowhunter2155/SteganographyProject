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
	def __init__(self, n: int, K: int):
		self.n = n
		self.K = K
		self.L = math.floor(K * math.log2(2*n+1))
		return

	# extraction function to calculate f value
	def extraction_function(pixels: list[int], n: int) -> int:
		f = 0
		for i in range(n):
			f = f + int(pixels[i]) * (i + 1)
		return f % (2*n+1)

	def EMD_embed(n: int, pixels: list[int], d: int) -> list[int]:
		f = EMD.extraction_function(pixels, n)
		if d != f:
			s = (d-f) % (2*n+1)
			if s <= n:
				p = pixels[s - 1]
				if p == 255: # check is able to add 1
					pixels[s - 1] -= 1
					pixels = EMD.EMD_enbed(n, pixels, d)
				else:
					pixels[s - 1] += 1
			else:
				p = pixels[2*n - s]
				if p == 0: # check is able to minus 1
					pixels[2*n - s] += 1
					pixels = EMD.EMD_enbed(n, pixels, d)
				else:
					pixels[2*n - s] -= 1
		return pixels

	def encode(self, img_path: str, output_path: str, text: str):
		n = self.n
		K = self.K
		L = self.L
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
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
			flat_img[img_idx : img_idx+n] = EMD.EMD_embed(n, pixels, d)
			img_idx += n
		cv2.imwrite(output_path, img)
		return

	def decode(self, img_path: str):
		n = self.n
		K = self.K
		L = self.L
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), n):
			pixels = flat_img[i:i+n]
			if len(pixels) < n:
				break
			f = EMD.extraction_function(pixels, n)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 2*n+1, L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# Improved Exploiting Modiﬁcation Direction
class EMD2:
	def __init__(self, n: int, K: int):
			self.n = n
			self.K = K
			self.L = math.floor(K * math.log2(2*n+1))
			self.W = 4 if n < 3 else 8 + 5 * (n-3)
			return
	
	def get_basis(self):
		if self.n == 2:
			return [1, 3]
		return [1, 2] + [6 + 5 * (i-3) for i in range(3, self.n+1)]
	
	def prepare_EMD2_table(self) -> dict:
		table = {}
		basis = self.get_basis()
		w = 4 if self.n < 3 else 8 + 5 * (self.n-3)
		for coeff in product([0, 1, -1], repeat=self.n):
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

	def encode(self, img_path: str, output_path: str, text: str):
		n = self.n
		K = self.K
		L = self.L
		W = self.W
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, 2*W+1, L, K)
		if len(digits) * n > len(flat_img): # check if too large
			raise ValueError("Message too large.")
		basis = self.get_basis()
		table = self.prepare_EMD2_table()
		img_idx = 0
		for i in range(len(digits)):
			d = digits[i]
			pixels = flat_img[img_idx : img_idx+n].astype(int)
			f = EMD2.extraction_function(pixels, basis, n)
			coeff = table[(d-f) % (2*W+1)]
			for p, c in enumerate(coeff):
				pixels[p]+=c
			flat_img[img_idx : img_idx+n] = pixels.astype(np.uint8)
			img_idx += n
		cv2.imwrite(output_path, img)
		return

	def decode(self, img_path: str):
		n = self.n
		K = self.K
		L = self.L
		W = self.W
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		basis = self.get_basis()
		digits = []
		for i in range(0, len(flat_img), n):
			pixels = flat_img[i:i+n]
			if len(pixels) < n:
				break
			f = EMD2.extraction_function(pixels, basis, n)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 2*W+1, L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

class TwoEMD:
	def __init__(self, n_list: list[int], K: int):
		self.n1 = n_list[0]
		self.n2 = n_list[1]
		self.n = self.n1 + self.n2
		self.base = (2*self.n1 + 1) * (2*self.n2 + 1)
		self.K = K
		self.L = math.floor(K * math.log2(self.base))
		return

	def encode(self, img_path: str, output_path: str, text: str):
		n = self.n
		n1 = self.n1
		n2 = self.n2
		base = self.base
		K = self.K
		L = self.L
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, base, L, K)
		if len(digits) * n > len(flat_img): # check if too large
			raise ValueError("Message too large.")
		img_idx = 0
		for i in range(len(digits)):
			d = digits[i]
			d1 = d // (2*n2+1)
			d2 = d % (2*n2+1)
			p1 = flat_img[img_idx : img_idx+n1]
			p2 = flat_img[img_idx+n1 : img_idx+n]
			flat_img[img_idx : img_idx+n1] = EMD.EMD_embed(n1, p1, d1)
			flat_img[img_idx+n1 : img_idx+n] = EMD.EMD_embed(n2, p2, d2)
			img_idx += n
		cv2.imwrite(output_path, img)
		return
	
	def decode(self, img_path: str):
		n = self.n
		n1 = self.n1
		n2 = self.n2
		base = self.base
		K = self.K
		L = self.L
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), n):
			pixels = flat_img[i:i+n]
			if len(pixels) < n:
				break
			f1 = EMD.extraction_function(pixels[0:n1], n1)
			f2 = EMD.extraction_function(pixels[n1:n], n2)
			f = f1 * (2*n2+1) + f2
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, base, L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# Turtle Shell Based data hiding
class TurtleShell:
	def __init__(self):
		self.table = TurtleShell.prepare_matrix()
		self.shells = TurtleShell.prepare_shells()
		return

	def prepare_matrix():
		table = [[0 for _ in range(256)] for _ in range(256)]
		for i in range(256):
			for j in range(256):
				if j==0 and i>0:
					table[i][j] = (table[i-1][j] + (2 if i%2==1 else 3)) % 8
				elif j>0:
					table[i][j] = (table[i][j-1] + 1) % 8
		return table

	def prepare_shells():
		shell_list = []
		for i in range(127):
			for j in range(127):
				ci = 2 * (i+1) - (1 if j%2 else 0)
				cj = 2 * j
				shell_list.append([(cj,ci), (cj+1,ci-1), (cj+1,ci), (cj+1,ci+1), (cj+2,ci-1), (cj+2,ci), (cj+2,ci+1), (cj+3,ci)])
		return shell_list

	def TS_embed(self, pixels, digit):
		p1, p2 = pixels[1], pixels[0]
		G = [sublist for sublist in self.shells if (p1, p2) in sublist]
		if not G:
			i = (p1 // 3) * 3
			j = (p2 // 3) * 3
			G = [[(x, y) for y in range(i, i+3) for x in range(j, j+3)]]
		G_set = set.union(*map(set,G))
		candidates = [(x, y) for x, y in G_set if self.table[x][y] == digit]
		return min(candidates, key=lambda p: math.dist((p1, p2), p))
	
	def encode(self, img_path: str, output_path: str, text: str):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, 8, 3, 1)
		if len(digits) * 2 > len(flat_img): # check if too large
			raise ValueError("Message too large.")
		img_idx = 0
		for i in range(len(digits)):
			d = digits[i]
			pixels = flat_img[img_idx : img_idx+2]
			flat_img[img_idx : img_idx+2] = self.TS_embed(pixels, d)
			img_idx += 2
		cv2.imwrite(output_path, img)
		return

	def decode(self, img_path: str):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), 2):
			pixels = flat_img[i:i+2]
			if len(pixels) < 2:
				break
			f = self.table[pixels[0]][pixels[1]]
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 8, 3, 1)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# GEMD
class GEMD:
	def __init__(self, n: int, K: int):
		self.n = n
		self.K = K
		self.L = math.floor(K * math.log2(2*n+1))
		return

	# extraction function to calculate f value
	def extraction_function(pixels: list[int], n: int) -> int:
		f = 0
		for i in range(n):
			f = f + int(pixels[i]) * (2^i - 1)
		return f % (2^(n+1))

	def GEMD_embed(n: int, pixels: list[int], d: int) -> list[int]:
		f = EMD.extraction_function(pixels, n)
		if d != f:
			s = (d-f) % (2*n+1)
			if s <= n:
				p = pixels[s - 1]
				if p == 255: # check is able to add 1
					pixels[s - 1] -= 1
					pixels = EMD.EMD_enbed(n, pixels, d)
				else:
					pixels[s - 1] += 1
			else:
				p = pixels[2*n - s]
				if p == 0: # check is able to minus 1
					pixels[2*n - s] += 1
					pixels = EMD.EMD_enbed(n, pixels, d)
				else:
					pixels[2*n - s] -= 1
		return pixels

	def encode(self, img_path: str, output_path: str, text: str):
		n = self.n
		K = self.K
		L = self.L
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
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
			flat_img[img_idx : img_idx+n] = GEMD.GEMD_embed(n, pixels, d)
			img_idx += n
		cv2.imwrite(output_path, img)
		return

	def decode(self, img_path: str):
		n = self.n
		K = self.K
		L = self.L
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), n):
			pixels = flat_img[i:i+n]
			if len(pixels) < n:
				break
			f = EMD.extraction_function(pixels, n)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 2*n+1, L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)