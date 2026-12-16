from . import utils, RScode
import cv2
import math
import numpy as np
from itertools import product
from abc import ABC, abstractmethod

class StegoBase(ABC):
	@property
	@abstractmethod
	def group_size(self) -> int: pass

	@property
	@abstractmethod
	def radix(self) -> int: pass

	@property
	@abstractmethod
	def L(self) -> int: pass

	@property
	@abstractmethod
	def K(self) -> int: pass

	@abstractmethod
	def embed_group(self, pixels: np.ndarray, d: int) -> np.ndarray: pass

	@abstractmethod
	def extract_group(self, pixels: np.ndarray) -> int: pass

	def encode(self, img_path, output_path, text, rs_codec=None):
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None: raise FileNotFoundError(img_path)
		flat_img = img.ravel()
		payload = utils.pack_message(text)
		data    = utils.bytes_to_bin(payload)
		digits  = utils.bits_to_digits(data, self.radix, self.L, self.K)

		# RS encoding
		if rs_codec is not None:
			if rs_codec.radix != self.radix:
				raise ValueError("RS radix mismatch.")
			digits = rs_codec.encode_frame(digits)

		n = self.group_size
		if len(digits) * n > flat_img.size:
			raise ValueError("Message too large.")
		for i, d in enumerate(digits):
			s = i * n
			flat_img[s:s+n] = self.embed_group(flat_img[s:s+n], int(d))
		cv2.imwrite(output_path, img)

	def decode(self, img_path, rs_codec: RScode.RSCodec=None):
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		if img is None: raise FileNotFoundError(img_path)
		flat_img = img.ravel()
		n = self.group_size
		digits = [self.extract_group(flat_img[i:i+n])
				for i in range(0, len(flat_img) - n + 1, n)]

		# RS decode
		if rs_codec is not None:
			if rs_codec.radix != self.radix:
				raise ValueError("RS radix mismatch.")
			digits = rs_codec.decode_frame(digits)

		bits = utils.digits_to_bits(digits, self.radix, self.L, self.K)
		return utils.unpack_message(utils.bin_to_bytes(bits))


# Least Significant Bit
class LSB(StegoBase):
	@property
	def group_size(self) -> int: return 1
	@property
	def radix(self) -> int: return 2
	@property
	def L(self) -> int:	return 1
	@property
	def K(self) -> int: return 1

	def embed_group(self, pixels, d):
		out = pixels.copy()
		out[0] = (out[0] & 0xFE) | d
		return out
		
	def extract_group(self, pixels):
		return int(pixels[0] & 1)

# Exploiting Modiﬁcation Direction
# n: how many pixels it take in a group
# L: how many bits the secret message (binary stream) being segmented into
# K: how many digits inside the (2n + 1)-ary notational system
class EMD(StegoBase):
	def __init__(self, n: int, K: int):
		self.n = n
		self._K = K

	@property
	def group_size(self) -> int: return self.n
	@property
	def radix(self) -> int: return 2 * self.n + 1
	@property
	def L(self) -> int:	return math.floor(self._K * math.log2(self.radix))
	@property
	def K(self) -> int: return self._K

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
	
	def embed_group(self, pixels, d):
		return EMD.EMD_embed(self.n, pixels, d)

	def extract_group(self, pixels):
		return EMD.extraction_function(pixels, self.n)

# Improved Exploiting Modiﬁcation Direction (EMD-2 and 2-EMD)
class EMD2(StegoBase):
	def __init__(self, n: int, K: int):
		if n < 2: raise ValueError("EMD-2 requires n >= 2.")
		self.n = n
		self._K = K
		self.W = 4 if n < 3 else 8 + 5 * (n-3)
		self.basis = EMD2._get_basis(n)
		self.table = self.prepare_EMD2_table()
		return

	@property
	def group_size(self) -> int: return self.n
	@property
	def radix(self) -> int: return 2 * self.W + 1
	@property
	def L(self) -> int:	return math.floor(self._K * math.log2(self.radix))
	@property
	def K(self) -> int: return self._K
	
	def _get_basis(n):
		if n == 2:
			return [1, 3]
		return [1, 2] + [6 + 5 * (i-3) for i in range(3, n+1)]
	
	def prepare_EMD2_table(self) -> dict:
		table = {}
		basis = EMD2._get_basis(self.n)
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

	def EMD2_embed(self, n: int, pixels: list[int], d: int) -> list[int]:
		pixels = pixels.astype(np.int16)
		f = self.extraction_function(pixels, n)
		coeff = self.table[(d-f) % (2*self.W+1)]
		new_pixels = pixels + np.array(coeff)
		if np.any(new_pixels < 0) or np.any(new_pixels > 255):
			return self.EMD2_embed(n, pixels - np.array(coeff), d)
		return new_pixels.astype(np.uint8)

	def embed_group(self, pixels, d):
			return EMD2.EMD2_embed(self, self.n, pixels, d)
	
	def extract_group(self, pixels):
		return EMD2.extraction_function(self, pixels, self.n)

class TwoEMD(StegoBase):
	def __init__(self, n_list: list[int], K: int):
		if len(n_list) != 2 or any(n <= 0 for n in n_list):
			raise ValueError("n_list must contain two positive integers.")
		self.n1 = n_list[0]
		self.n2 = n_list[1]
		self._K = K
		return

	@property
	def group_size(self) -> int: return self.n1 + self.n2
	@property
	def radix(self) -> int: return (2*self.n1 + 1) * (2*self.n2 + 1)
	@property
	def L(self) -> int:	return math.floor(self._K * math.log2(self.radix))
	@property
	def K(self) -> int: return self._K

	def embed_group(self, pixels: np.ndarray, d: int) -> np.ndarray:
		n1, n2 = self.n1, self.n2
		out = pixels.copy()
		d1, d2 = divmod(int(d), 2*n2 + 1)
		out[:n1] = EMD.EMD_embed(n1, pixels[:n1], d1)
		out[n1:] = EMD.EMD_embed(n2, pixels[n1:], d2)
		return out

	def extract_group(self, pixels: np.ndarray) -> int:
		f1 = EMD.extraction_function(pixels[:self.n1], self.n1)
		f2 = EMD.extraction_function(pixels[self.n1:], self.n2)
		return f1 * (2*self.n2 + 1) + f2

# Turtle Shell Based data hiding (TS Matrix)
class TurtleShell(StegoBase):
	def __init__(self):
		self.table = TurtleShell.prepare_matrix()
		# stored in sets, so easier to brute force for later
		self.shells = [set(shell) for shell in TurtleShell.prepare_shells()]
		return

	@property
	def group_size(self) -> int: return 2
	@property
	def radix(self) -> int: return 8
	@property
	def L(self) -> int:	return 3
	@property
	def K(self) -> int: return 1
	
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
	
	def embed_group(self, pixels, d):
		return self.TS_embed(pixels, d)

	def extract_group(self, pixels):
		return int(self.table[pixels[1]][pixels[0]])

# N-Dimensional Mini-Sudoku Matrix
class NMSM(StegoBase):
	DELTA = [
		[0, -1, -2, 1],
		[-2, 1, 0, -1]
	]

	def __init__(self, n: int, seed=42):
		self.n = n
		self.rng = np.random.default_rng(seed)
		self.M = self.prepare_matrix()

	@property
	def group_size(self) -> int: return self.n
	@property
	def radix(self) -> int: return 4**self.n
	@property
	def L(self) -> int:	return 2*self.n
	@property
	def K(self) -> int: return 1

	def prepare_matrix(self):
		matrix = np.zeros((16,) * self.n, dtype=np.uint32)
		for anchor in product(range(0, 16, 2), repeat=self.n):
			values = self.rng.permutation(2**self.n)
			slices = tuple(slice(x, x + 2) for x in anchor)
			matrix[slices] = values.reshape((2,) * self.n)
		return matrix

	# Extract LSB
	def _lookup(self, pixels: list[int]) -> int:
		index = tuple(p % 16 for p in pixels)
		return self.M[index]
	
	def _range_locator(self, p: int, d: int) -> list[int]:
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
			self._range_locator(pixels[i], (s_M >> i) & 1)
			for i in range(self.n)
		]
		for candidate in product(*ranges):
			if self._lookup(candidate) == s_L:
				return np.array(candidate, dtype=np.uint8)
		raise RuntimeError("No matching element found.")

	def extract(self, pixels: list[int]) -> int:
		pixels = pixels.astype(np.int16)
		s_L = self._lookup(pixels)
		s_M = sum(
			(((p % 4) // 2) << i)
			for i, p in enumerate(pixels)
		)
		return (s_M << self.n) | s_L

	def embed_group(self, pixels, d):
		return self.NMSM_embed(pixels, d)

	def extract_group(self, pixels):
		return self.extract(pixels)

# Extended Squared Magic Matrix
class ESMM(StegoBase):
	def __init__(self):
		self.table = ESMM.prepare_matrix()
		return

	@property
	def group_size(self) -> int: return 2
	@property
	def radix(self) -> int: return 8
	@property
	def L(self) -> int:	return 3
	@property
	def K(self) -> int: return 1

	def prepare_matrix() -> list[int]:
		r = np.arange(256)[:, None]
		c = np.arange(256)[None, :]
		block = (r // 3) * 3 + (c // 3)
		position = (r % 3) * 3 + (c % 3)
		matrix = (block * 9 + position) % 81
		return matrix.astype(np.uint8)

	def _get_center(pixel: np.uint8):
		if pixel < 4: return 4
		elif pixel < 251: return pixel
		return 251

	def ESMM_embed(self, pixels: list[int], d: int) -> list[int]:
		pixels = pixels.astype(np.int16)
		p1, p2 = pixels[1], pixels[0]
		ch = ESMM._get_center(p1)
		cv = ESMM._get_center(p2)
		for i in range(cv-4, cv+5):
			for j in range(ch-4, ch+5):
				if self.table[j][i] == d:
					return np.array([i, j], dtype=np.uint8)
		raise RuntimeError("No matching element found.")

	def embed_group(self, pixels, d):
		return self.ESMM_embed(pixels, d)

	def extract_group(self, pixels):
		return int(self.table[pixels[1]][pixels[0]])

# Generalized EMD (EMD-n)
class GEMD(StegoBase):
	def __init__(self, n: int, K: int):
		self.n = n
		self._K = K
		return

	@property
	def group_size(self) -> int: return self.n

	@property
	def radix(self) -> int: return 2 ** (self.n + 1)

	@property
	def L(self) -> int:	return math.floor(self._K * (self.n + 1))

	@property
	def K(self) -> int: return self._K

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

	def embed_group(self, pixels, d):
		return GEMD.GEMD_embed(self.n, pixels, d)

	def extract_group(self, pixels):
		return GEMD.extraction_function(pixels, self.n)

# Enhanced GEMD (K-GEMD / K-EMD-n)
# split pixels into K groups, then GEMD each group
class Enhanced_GEMD(StegoBase):
	def __init__(self, n_list: list[int], K: int):
		if any(ni <= 0 for ni in n_list):
			raise ValueError("n_list must contain positive integers.")
		self.n_list = n_list
		self.k = len(n_list)
		self.bases = [2**(n_i+1) for n_i in self.n_list]
		self.base = 1
		for b in self.bases:
			self.base *= b
		self._K = K

	@property
	def group_size(self) -> int: return sum(self.n_list)
	@property
	def radix(self) -> int: return self.base
	@property
	def L(self) -> int:	return math.floor(self._K * math.log2(self.radix))
	@property
	def K(self) -> int: return self._K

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

	def embed_group(self, pixels: np.ndarray, d: int) -> np.ndarray:
		out = pixels.copy()
		f = self._split(d)
		offset = 0
		for i, ni in enumerate(self.n_list):
			group = pixels[offset:offset + ni]
			out[offset:offset + ni] = GEMD.GEMD_embed(ni, group, f[i])
			offset += ni
		return out

	def extract_group(self, pixels: np.ndarray) -> int:
		f = []
		offset = 0
		for ni in self.n_list:
			value = GEMD.extraction_function(pixels[offset:offset + ni], ni)
			f.append(value)
			offset += ni
		return self._merge(f)