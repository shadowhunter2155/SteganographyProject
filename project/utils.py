import cv2

def str_to_bin(text) -> str:
	return ''.join(format(byte, '08b') for byte in text.encode('utf-8'))
def bin_to_str(binary) -> str:
	byte_list = [int(binary[i:i+8], 2) for i in range(0, len(binary), 8)]
	return bytes(byte_list).decode('utf-8')

def binary_to_m_ary(bin_str: str, m: int) -> list[int]:
	if not bin_str:
		return []
	dec_value = int(bin_str, 2) # to decimal
	if dec_value == 0:
		return [0]
	# m-ary
	m_ary_digits = []
	while dec_value > 0:
		m_ary_digits.append(dec_value % m)
		dec_value //= m
	m_ary_digits.reverse()
	return m_ary_digits



# Least Significant Bit
class LSB:
	def encode(img_path: str, output_path: str,  text: str):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		# calculate size
		msg = str_to_bin(text)
		length = format(len(msg), '032b')
		data = length + msg
		# check if too large
		if len(data) > flat_img.size:
			raise ValueError("Message too large.")
		# start embedding
		
		for i in range(len(data)):
			flat_img[i] = (flat_img[i] & 0xFE) | int(data[i])
		cv2.imwrite(output_path, img)
		return

	def decode(img_path: str):
		img = cv2.imread(img_path)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() & 1 # flatten
		# calculate size
		msg_len = int("".join(map(str, flat_img[:32])), 2) # the first 32 bits for length
		# check if too large
		if msg_len > flat_img.size - 32: 
			raise ValueError("Invalid message length.")
		# start extracting
		message_bits = "".join(map(str, flat_img[32:32+msg_len]))
		return bin_to_str(message_bits)

# Exploiting Modiﬁcation Direction
class EMD:
	def encode(img_path: str, output_path: str, text: str, n=2):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		flat_img = img.ravel() # flatten
		text_bin = str_to_bin(text)
		text_digits = binary_to_m_ary(text_bin, 2*n+1)
		
		return

	def decode(img_path: str):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		return