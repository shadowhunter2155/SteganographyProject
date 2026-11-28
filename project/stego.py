import project.utils as utils
import cv2
import math
import numpy as np
from itertools import product

# Least Significant Bit
class LSB:
	def encode(img_path: str, output_path: str,  text: str):
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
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
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() & 1 # flatten, get lsb
		binary = "".join(map(str, flat_img))
		header = utils.bin_to_bytes(binary[:32]) # extract header first
		length = int.from_bytes(header, "big")
		if length > (flat_img.size - 32) // 8: # check if too large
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
		pixels = pixels.astype(np.int16)
		f = EMD.extraction_function(pixels, n)
		if d == f:
			return pixels.astype(np.uint8)
		s = (d-f) % (2*n+1)
		if s <= n:
			idx = s - 1
			delta = 1
		else:
			idx = 2*n - s
			delta = -1
		if pixels[idx]+delta < 0 or pixels[idx]+delta > 255:
			pixels[idx] -= delta
			return EMD.EMD_embed(n, pixels, d)
		pixels[idx] += delta
		return pixels.astype(np.uint8)

	def encode(self, img_path: str, output_path: str, text: str):
		n, K, L = self.n, self.K, self.L
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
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
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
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

# Improved Exploiting Modiﬁcation Direction (EMD-2 and 2-EMD)
class EMD2:
	def __init__(self, n: int, K: int):
		if n < 2:
			raise ValueError("EMD-2 requires n >= 2.")
		self.n = n
		self.K = K
		self.L = math.floor(K * math.log2(2*n+1))
		self.W = 4 if n < 3 else 8 + 5 * (n-3)
		self.basis = self.get_basis()
		self.table = self.prepare_EMD2_table()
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
	def extraction_function(self, pixels: list[int], n: int):
		f = 0
		for i in range(n):
			f = f + int(pixels[i]) * self.basis[i]
		return f % (2*self.W+1)

	def EMD_2_embed(self, n: int, pixels: list[int], d: int) -> list[int]:
		pixels = pixels.astype(np.int16)
		f = self.extraction_function(pixels, n)
		coeff = self.table[(d-f) % (2*self.W+1)]
		new_pixels = pixels + np.array(coeff)
		if np.any(new_pixels < 0) or np.any(new_pixels > 255):
			return self.EMD_2_embed(n, pixels - np.array(coeff), d)
		return new_pixels.astype(np.uint8)

	def encode(self, img_path: str, output_path: str, text: str):
		n = self.n
		K = self.K
		L = self.L
		W = self.W
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, 2*W+1, L, K)
		if len(digits) * n > len(flat_img): # check if too large
			raise ValueError("Message too large.")
		
		img_idx = 0
		for i in range(len(digits)):
			d = digits[i]
			pixels = flat_img[img_idx : img_idx+n]
			flat_img[img_idx : img_idx+n] = self.EMD_2_embed(n, pixels, d)
			img_idx += n
		cv2.imwrite(output_path, img)
		return

	def decode(self, img_path: str):
		n = self.n
		K = self.K
		L = self.L
		W = self.W
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), n):
			pixels = flat_img[i:i+n]
			if len(pixels) < n:
				break
			f = self.extraction_function(pixels, n)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 2*W+1, L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

class TwoEMD:
	def __init__(self, n_list: list[int], K: int):
		if len(n_list) != 2 or any(n <= 0 for n in n_list):
			raise ValueError("n_list must contain two positive integers.")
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
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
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
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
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

# Turtle Shell Based data hiding (TS Matrix)
class TurtleShell:
	def __init__(self):
		self.table = TurtleShell.prepare_matrix()
		# stored in sets, so easier to brute force for later
		self.shells = [set(shell) for shell in TurtleShell.prepare_shells()]
		return

	def prepare_matrix() -> list[list[int]]:
		table = [[0 for _ in range(256)] for _ in range(256)]
		for i in range(256):
			for j in range(256):
				if j==0 and i>0:
					table[i][j] = (table[i-1][j] + (2 if i%2==1 else 3)) % 8
				elif j>0:
					table[i][j] = (table[i][j-1] + 1) % 8
		return table

	def prepare_shells() -> list[list[tuple]]:
		shell_list = []
		for i in range(127):
			for j in range(127):
				ci = 2 * (i+1) - (1 if j%2 else 0)
				cj = 2 * j
				shell_list.append([(cj,ci), (cj+1,ci-1), (cj+1,ci), (cj+1,ci+1), (cj+2,ci-1), (cj+2,ci), (cj+2,ci+1), (cj+3,ci)])
		return shell_list

	def TS_embed(self, pixels: list[int], d: int) -> list[int]:
		pixels = pixels.astype(np.int16)
		p1, p2 = pixels[1], pixels[0]
		G = [shell for shell in self.shells if (p1, p2) in shell]
		if not G:
			i = (p1 // 3) * 3
			j = (p2 // 3) * 3
			G = [[(x, y) for y in range(i, i+3) for x in range(j, j+3)]]
		G_set = set.union(*map(set,G))
		# brute force find all candidates
		candidates = [(x, y) for x, y in G_set if self.table[x][y] == d]
		best = min(candidates, key=lambda p: (p[0] - p1)**2 + (p[1] - p2)**2)
		return np.array([best[1], best[0]], dtype=np.uint8)
	
	def encode(self, img_path: str, output_path: str, text: str):
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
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
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), 2):
			pixels = flat_img[i:i+2]
			if len(pixels) < 2:
				break
			f = self.table[pixels[1]][pixels[0]]
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 8, 3, 1)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# N-Dimensional Mini-Sudoku Matrix
class NMSM:
	DELTA = [
		[0, -1, -2, 1],
		[-2, 1, 0, -1]
	]

	def __init__(self, n: int, seed=42):
		self.n = n
		self.rng = np.random.default_rng(seed)
		self.M = self.prepare_matrix()

	def prepare_matrix(self):
		matrix = np.zeros((16,) * self.n, dtype=np.uint32)
		for anchor in product(range(0, 16, 2), repeat=self.n):
			values = self.rng.permutation(2**self.n)
			slices = tuple(slice(x, x + 2) for x in anchor)
			matrix[slices] = values.reshape((2,) * self.n)
		return matrix

	# Extract LSB
	def lookup(self, pixels: list[int]) -> int:
		index = tuple(p % 16 for p in pixels)
		return self.M[index]
	
	def range_locator(self, p: int, d: int) -> list[int]:
		p = np.int16(p)
		if p == 0:
			start = 0 if d == 0 else 2
		elif p == 255:
			start = 252 if d == 0 else 254
		else:
			start = p + self.DELTA[d][p % 4]
		return [start, start + 1]

	def NMSM_embed(self, pixels: list[int], secret_digit: int) -> list[int]:
		pixels = pixels.astype(np.int16)
		# MSB and LSB
		s_M = secret_digit >> self.n
		s_L = secret_digit & ((1 << self.n) - 1)
		ranges = [
			self.range_locator(pixels[i], (s_M >> i) & 1)
			for i in range(self.n)
		]
		for candidate in product(*ranges):
			if self.lookup(candidate) == s_L:
				return np.array(candidate, dtype=np.uint8)
		raise RuntimeError("No matching element found.")

	def extract(self, pixels: list[int]) -> int:
		pixels = pixels.astype(np.int16)
		s_L = self.lookup(pixels)
		s_M = sum(
			(((p % 4) // 2) << i)
			for i, p in enumerate(pixels)
		)
		return (s_M << self.n) | s_L

	def encode(self, img_path, output_path, text):
		n = self.n
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, 4**n, 2*n, 1)
		if len(digits) > len(flat_img) // n: # check if too large
			raise ValueError("Message too large.")
		img_idx = 0
		for d in digits:
			pixels = flat_img[img_idx : img_idx+n]
			flat_img[img_idx : img_idx+n] = self.NMSM_embed(pixels, d)
			img_idx += n
		cv2.imwrite(output_path, img)
		return

	def decode(self, img_path):
		n = self.n
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img)-n+1, n):
			pixels = flat_img[i:i+n]
			f = self.extract(pixels)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 4**n, 2*n, 1)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# Extended Squared Magic Matrix
class ESMM:
	def __init__(self):
		self.table = ESMM.prepare_matrix()
		return

	def prepare_matrix() -> list[int]:
		r = np.arange(256)[:, None]
		c = np.arange(256)[None, :]
		block = (r // 3) * 3 + (c // 3)
		position = (r % 3) * 3 + (c % 3)
		matrix = (block * 9 + position) % 81
		return matrix.astype(np.uint8)

	def get_center(pixel: np.uint8):
		if pixel < 4:
			return 4
		elif pixel < 251:
			return pixel
		return 251

	def ESMM_embed(self, pixels: list[int], d: int) -> list[int]:
		pixels = pixels.astype(np.int16)
		p1, p2 = pixels[1], pixels[0]
		ch = ESMM.get_center(p1)
		cv = ESMM.get_center(p2)
		for i in range(cv-4, cv+5):
			for j in range(ch-4, ch+5):
				if self.table[j][i] == d:
					return np.array([i, j], dtype=np.uint8)
		raise RuntimeError("No matching element found.")

	def encode(self, img_path: str, output_path: str, text: str):
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, 8, 3, 1)
		if len(digits) > len(flat_img): # check if too large
			raise ValueError("Message too large.")
		img_idx = 0
		for d in digits:
			pixels = flat_img[img_idx : img_idx+2]
			flat_img[img_idx : img_idx+2] = self.ESMM_embed(pixels, d)
			img_idx += 2
		cv2.imwrite(output_path, img)
		return

	def decode(self, img_path: str):
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), 2):
			pixels = flat_img[i:i+2]
			if len(pixels) < 2:
				break
			f = self.table[pixels[1]][pixels[0]]
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 8, 3, 1)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# Generalized EMD (EMD-n)
class GEMD:
	def __init__(self, n: int, K: int):
		self.n = n
		self.K = K
		self.L = math.floor(K * (n+1))
		return

	# extraction function to calculate f value
	def extraction_function(pixels: list[int], n: int) -> int:
		f = 0
		for i in range(n):
			f = f + int(pixels[i]) * (2**(i+1) - 1)
		return f % (2**(n+1))

	def GEMD_embed(n: int, pixels: list[int], d: int) -> list[int]:
		pixels = pixels.astype(np.int16)
		f = GEMD.extraction_function(pixels, n)
		if d == f:
			return pixels.astype(np.uint8)
		s = (d-f) % (2**(n+1))
		delta = [0 for _ in pixels]

		if s == 2**n:
			delta[0] += 1
			delta[n-1] += 1
		elif s < 2**n:
			for i in range(n, 0, -1):
				bit_i = (s>>i) & 1
				bit_prev = (s>>(i-1)) & 1
				if bit_i == 0 and bit_prev == 1:
					delta[i-1] += 1
				elif bit_i == 1 and bit_prev == 0:
					delta[i-1] -= 1
		else:
			inverse_s = (2**(n+1)) - s
			for i in range(n, 0, -1):
				bit_i = (inverse_s>>i) & 1
				bit_prev = (inverse_s>>(i-1)) & 1
				if bit_i == 0 and bit_prev == 1:
					delta[i-1] -= 1
				elif bit_i == 1 and bit_prev == 0:
					delta[i-1] += 1

		new_pixels = pixels + delta # Check pixel range
		if np.any(new_pixels < 0) or np.any(new_pixels > 255):
			return GEMD.GEMD_embed(n, pixels - delta, d)
		return new_pixels.astype(np.uint8)

	def encode(self, img_path: str, output_path: str, text: str):
		n = self.n
		K = self.K
		L = self.L
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		payload = utils.pack_message(text) # prepare data
		data = utils.bytes_to_bin(payload)
		digits = utils.bits_to_digits(data, 2**(n+1), L, K)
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
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		digits = []
		for i in range(0, len(flat_img), n):
			pixels = flat_img[i:i+n]
			if len(pixels) < n:
				break
			f = GEMD.extraction_function(pixels, n)
			digits.append(f)
		bitstream = utils.digits_to_bits(digits, 2**(n+1), L, K)
		payload = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)

# Enhanced GEMD (K-GEMD / K-EMD-n)
# split pixels into K groups, then GEMD each group
class Enhanced_GEMD:
	def __init__(self, n_list: list[int], K: int):
		self.n_list = n_list
		self.n = sum(n_list)
		self.k = len(n_list)
		self.K = K
		self.bases = [2**(n_i+1) for n_i in self.n_list]
		self.base = 1
		for b in self.bases:
			self.base *= b
		self.L = math.floor(K * math.log2(self.base))
		pass

	def _split(self, d: int) -> list[int]:
		f = [0] * self.k
		rem = int(d)
		for i in range(self.k - 1, 0, -1):
			f[i] = rem % self.bases[i]
			rem //= self.bases[i]
		f[0] = rem
		return f
	
	def _merge(self, f: list[int]) -> int:
		d = f[0]
		for i in range(1, self.k):
			d = d * self.bases[i] + f[i]
		return d

	def encode(self, img_path: str, output_path: str, text: str):
		n, K, L = self.n, self.K, self.L
		base, n_list = self.base, self.n_list
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel()
		payload = utils.pack_message(text)
		data    = utils.bytes_to_bin(payload)
		digits  = utils.bits_to_digits(data, base, L, K)
		if len(digits) * n > len(flat_img):
			raise ValueError("Message too large.")
		img_idx = 0
		for d in digits:
			f = self._split(d)
			offset = 0
			for i, n_i in enumerate(n_list):
				pixels = flat_img[img_idx + offset : img_idx + offset + n_i]
				flat_img[img_idx + offset : img_idx + offset + n_i] = \
					GEMD.GEMD_embed(n_i, pixels, f[i])
				offset += n_i
			img_idx += n
		cv2.imwrite(output_path, img)

	def decode(self, img_path: str):
		n, K, L = self.n, self.K, self.L
		base, n_list = self.base, self.n_list
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel()
		digits = []
		for i in range(0, len(flat_img) - n + 1, n):
			pixels = flat_img[i:i + n]
			f, offset = [], 0
			for n_i in n_list:
				f.append(GEMD.extraction_function(pixels[offset:offset + n_i], n_i))
				offset += n_i
			digits.append(self._merge(f))
		bitstream = utils.digits_to_bits(digits, base, L, K)
		payload   = utils.bin_to_bytes(bitstream)
		return utils.unpack_message(payload)