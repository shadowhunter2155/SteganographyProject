import numpy as np

# text <-> bytes
def pack_message(text: str) -> bytes:
	data = text.encode("utf-8")
	length = len(data).to_bytes(4, "big")
	return length + data

def unpack_message(payload: bytes) -> str:
	if len(payload) < 4:
		raise ValueError("Payload is too short.")
	length = int.from_bytes(payload[:4], "big")
	if len(payload) < 4 + length:
		raise ValueError("Incomplete payload.")
	return payload[4:4+length].decode("utf-8")


# bytes <-> bitstream
def bytes_to_bin(data: bytes) -> str:
	return ''.join(format(b, '08b') for b in data)

def bin_to_bytes(binary: str) -> bytes:
	return bytes(int(binary[i:i+8], 2) for i in range(0, len(binary), 8))


# bitstream <-> m-ary digits
# L bits, K digits
def bits_to_digits(bitstream: str, base: int, L: int, K: int) -> list[int]:
	if not bitstream: # empty
		return [] 
	digits = []
	for i in range(0, len(bitstream), L):
		chunk = bitstream[i:i+L]
		chunk = chunk.ljust(L, '0')
		dec_value = int(chunk, 2)
		m_digit = []
		while dec_value > 0:
			m_digit.append(dec_value % base)
			dec_value //= base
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


#TODO: globalize the repeated lines for all encode and decode functions

# Turn text string into m-ary digit list, with every L bits into K digits
def text_to_digitstream(text: str, m_ary: int, L: int, K: int) -> list[int]:
	payload = pack_message(text)
	data = bytes_to_bin(payload)
	if m_ary == 2:
		return data
	return bits_to_digits(data, m_ary, L, K)