from . import utils, stego
# from reedsolo import RSCodec, ReedSolomonError
import numpy as np
import galois
import math

# RScode
# class ReedSolomonCoder:
# 	def __init__(self, nsym: int = 64):
# 		self.nsym = nsym
# 		self.rsc = RSCodec(nsym)
# 	# encode
# 	def encode_text(self, text: str) -> bytes:
# 		data_bytes = text.encode('utf-8')
# 		encoded_bytes = self.rsc.encode(data_bytes)
# 		return bytes(encoded_bytes)
# 	# decode
# 	def decode_to_text(self, encoded_bytes: bytes) -> str:
# 		try:
# 			decoded_bytes, _, _ = self.rsc.decode(encoded_bytes)
# 			return decoded_bytes.decode('utf-8')
# 		except ReedSolomonError as e:
# 			raise ReedSolomonError(f"解碼失敗，錯誤數量超出糾錯上限 ({self.nsym // 2} bytes)。詳細錯誤: {e}")

class RSCodec:
	def __init__(self, radix: int, n_code: int, k_data: int):
		q = int(math.log2(radix)) # radix must be a power of 2

		if 2 ** q != radix:
			raise ValueError("radix must be a power of 2.")
		if not (1 <= k_data < n_code <= 2**q - 1):
			raise ValueError("Invalid RS parameters.")
		
		self.radix = radix
		self.q = q
		self.n = n_code
		self.k = k_data

		self.GF = galois.GF(2**q) # GF(2^q)
		self.rs = galois.ReedSolomon(self.n, self.k, field=self.GF) # Reed-Solomon code

	@property
	def parity_symbols(self): return self.n - self.k
	@property
	def correction_capacity(self): return self.parity_symbols // 2

	# encode a sequence of digits into RS codewords
	# return encoded digits and original digit length
	def encode(self, digits):
		digits = np.asarray(digits, dtype=np.int64)

		if np.any(digits < 0) or np.any(digits >= self.radix):
			raise ValueError("digit out of range.")

		original_length = len(digits)

		# Padding to complete the last data block
		padding = (-original_length) % self.k
		padded = np.pad(digits, (0, padding))

		encoded = []
		for i in range(0, len(padded), self.k):
			message = self.GF(padded[i:i+self.k])
			codeword = self.rs.encode(message)
			encoded.extend(np.asarray(codeword, dtype=np.int64))
		return np.array(encoded, dtype=np.int64), original_length

	# decode RS codewords and correct symbol errors
	def decode(self, encoded_digits, original_length):
		encoded_digits = np.asarray(encoded_digits, dtype=np.int64)
		expected_length = (math.ceil(original_length / self.k) * self.n)

		if len(encoded_digits) < expected_length:
			raise ValueError("Incomplete RS codeword.")

		encoded_digits = encoded_digits[:expected_length]

		decoded = []
		for i in range(0, expected_length, self.n):
			codeword = self.GF(encoded_digits[i:i+self.n])
			message = self.rs.decode(codeword)
			decoded.extend(np.asarray(message, dtype=np.int64))
		return np.array(decoded[:original_length], dtype=np.int64)


	# encode header + payload. 
	# header stores original digit count (32 bits)
	def encode_frame(self, digits):
		digits = np.asarray(digits, dtype=np.int64)

		if len(digits) >= 2**32:
			raise ValueError("Payload is too large.")

		# Convert original digit count into q-bit symbols
		header_bits = format(len(digits), "032b")
		h = math.ceil(32 / self.q)

		header_bits = header_bits.zfill(h * self.q)

		header_symbols = [
			int(header_bits[i:i+self.q], 2)
			for i in range(0, len(header_bits), self.q)
		]

		# separately encode header and payload
		header_encoded, _ = self.encode(header_symbols)
		payload_encoded, _ = self.encode(digits)

		return np.concatenate([header_encoded, payload_encoded])

	# decode header first, then payload
	def decode_frame(self, encoded_digits):
		encoded_digits = np.asarray(encoded_digits, dtype=np.int64)

		h = math.ceil(32 / self.q)

		# Header's encoded length is fixed
		header_length = math.ceil(h / self.k) * self.n

		header_symbols = self.decode(
			encoded_digits[:header_length], h
		)

		# Recover original digit count
		header_bits = ''.join(
			format(int(x), f'0{self.q}b')
			for x in header_symbols
		)

		original_length = int(header_bits[-32:], 2)

		# Calculate payload's encoded length
		payload_length = math.ceil(original_length / self.k) * self.n

		payload = self.decode(encoded_digits[header_length:header_length + payload_length], original_length)

		return payload


# import cv2
# from array import array

# class GEMDWithRS_RSCodec(stego.GEMD):
# 	def __init__(self, n: int, K: int, nsym: int):
# 		super().__init__(n, K)
# 		self.m = n + 1 # GF(2^m)
# 		self.nsym = nsym
# 		self._k = (1 << self.m) - 1 - nsym
# 		self._cw_len = (1 << self.m) - 1

# 		if self.m == 8:
# 			self.rs = RSCodec(nsym, c_exp=8)
# 			self._wrap = bytearray
# 		else:
# 			prim = {4: 0x13, 16: 0x1100B}.get(self.m)
# 			if prim is None:
# 				raise ValueError(f"m={self.m} prim has not defined.")
# 			self.rs = RSCodec(nsym, c_exp=self.m, prim=prim)
# 			self._wrap = lambda lst: array('i', lst)

# 	def _rs_encode_digits(self, digits):
# 		orig_len = len(digits)
# 		q = (32 + self.m - 1) // self.m
# 		header = [(orig_len >> (self.m * i)) & ((1 << self.m) - 1) for i in range(q)]
# 		data = header + list(digits)

# 		n_blocks = (len(data) + self._k - 1) // self._k
# 		padded = data + [0] * (n_blocks * self._k - len(data))

# 		out = []
# 		for i in range(n_blocks):
# 			block = padded[i * self._k:(i + 1) * self._k]
# 			out.extend(self.rs.encode(self._wrap(block)))
# 		return out

# 	def _rs_decode_digits(self, encoded):
# 		if len(encoded) < self._cw_len:
# 			raise ValueError("not enough digit")

# 		dec0, _, _ = self.rs.decode(self._wrap(encoded[:self._cw_len]))
# 		dec0 = list(dec0)
# 		q = (32 + self.m - 1) // self.m
# 		orig_len = sum(dec0[i] << (self.m * i) for i in range(q))
# 		total = q + orig_len
# 		n_blocks = (total + self._k - 1) // self._k

# 		decoded = dec0
# 		for i in range(1, n_blocks):
# 			start = i * self._cw_len
# 			end = start + self._cw_len
# 			if end > len(encoded):
# 				raise ValueError(f"not enough digit: need {end}")
# 			dec, _, _ = self.rs.decode(self._wrap(encoded[start:end]))
# 			decoded.extend(list(dec))

# 		return decoded[q:q + orig_len]

# 	def encode(self, img_path, output_path, text):
# 		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
# 		if img is None: raise FileNotFoundError(img_path)
# 		flat_img = img.ravel()
# 		payload = utils.pack_message(text)
# 		data = utils.bytes_to_bin(payload)
# 		digits = utils.bits_to_digits(data, self.radix, self.L, self.K)

# 		digits = self._rs_encode_digits(digits)

# 		n = self.group_size
# 		if len(digits) * n > flat_img.size:
# 			raise ValueError(
# 				f"Message too large after RS: need {len(digits)*n} pixels, "
# 				f"have {flat_img.size}. Increase nsym or use a larger image."
# 			)
# 		for i, d in enumerate(digits):
# 			s = i * n
# 			flat_img[s:s+n] = self.embed_group(flat_img[s:s+n], int(d))
# 		cv2.imwrite(output_path, img)

# 	def decode(self, img_path):
# 		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
# 		if img is None: raise FileNotFoundError(img_path)
# 		flat_img = img.ravel()
# 		n = self.group_size

# 		def extract_block(block_idx):
# 			start = block_idx * self._cw_len * n
# 			end = start + self._cw_len * n
# 			if end > flat_img.size:
# 				raise ValueError(f"not enough pixels: need {end}")
# 			seg = flat_img[start:end]
# 			return [self.extract_group(seg[i*n:(i+1)*n]) for i in range(self._cw_len)]

# 		block0 = extract_block(0)
# 		dec0 = list(self.rs.decode(self._wrap(block0))[0])
# 		q = (32 + self.m - 1) // self.m
# 		orig_len = sum(dec0[i] << (self.m * i) for i in range(q))
# 		total = q + orig_len
# 		n_blocks = (total + self._k - 1) // self._k

# 		decoded = dec0
# 		for i in range(1, n_blocks):
# 			dec = list(self.rs.decode(self._wrap(extract_block(i)))[0])
# 			decoded.extend(dec)

# 		digits = decoded[q:q + orig_len]
# 		bits = utils.digits_to_bits(digits, self.radix, self.L, self.K)
# 		return utils.unpack_message(utils.bin_to_bytes(bits))