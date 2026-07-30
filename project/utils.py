import numpy as np

# text <-> bytes
def pack_message(text: str) -> bytes:
	data = text.encode("utf-8")
	length = len(data).to_bytes(4, "big")
	return length + data

def unpack_message(payload: bytes) -> str:
	length = int.from_bytes(payload[:4], "big")
	return payload[4:4+length].decode("utf-8")


# bytes <-> bitstream
def bytes_to_bin(data: bytes) -> str:
	return ''.join(format(b, '08b') for b in data)

def bin_to_bytes(binary: str) -> bytes:
	return bytes(int(binary[i:i+8], 2) for i in range(0, len(binary), 8))


# bitstream <-> m-ary digits
def bits_to_digits(bitstream: str, m: int, L: int, K: int) -> list[int]:
	if not bitstream: # empty
		return [] 
	digits = []
	for i in range(0, len(bitstream), L):
		chunk = bitstream[i:i+L]
		chunk = chunk.ljust(L, '0')
		dec_value = int(chunk, 2)
		m_digit = []
		while dec_value > 0:
			m_digit.append(dec_value % m)
			dec_value //= m
		m_digit.reverse()
		m_digit = [0] * (K - len(m_digit)) + m_digit
		digits.append(m_digit)
	return np.array(digits).flatten()

def digits_to_bits(digits: list[int], m: int, L: int, K: int) -> str:
    bitstream = ""
    for i in range(0, len(digits), K):
        group = digits[i:i+K]
        value = 0
        for d in group:
            value = value * m + d
        bitstream += format(value, f'0{L}b')
    return bitstream


# extraction function to calculate f value
def extraction_function(pixels: list[int], n: int):
	f = 0
	for i in range(n):
		f = f + int(pixels[i]) * (i + 1)
	return f % (2*n+1)


#init the table for emd-2
from itertools import product
def prepare_EMD2_table(n):
	table = {}
	basis = []
	w = 0
	if n < 3:
		basis = [1, 3]
		w = 4
	else:
		basis = [get_sequence(i) for i in range(1, n + 1)]
		w = 8 + 5 * (n-3)
	
	for coeff in product([0, 1, -1], repeat=n):
		nonzero_count = sum(c != 0 for c in coeff)
		if nonzero_count > 2:
			continue
		value = sum(c * b for c, b in zip(coeff, basis)) % (2*w+1)
		if value not in table:
			table[value] = coeff
		else:
			existing_count = sum(c != 0 for c in table[value])
			if nonzero_count < existing_count:
				table[value] = coeff
	print(table)

def get_sequence(n):
	if n == 1:
		return 1
	elif n == 2:
		return 2
	elif n >= 3:
		return 6 + 5 * (n - 3)