import cv2

def str_to_bin(text):
	return ''.join(format(byte, '08b') for byte in text.encode('utf-8'))
def bin_to_str(binary):
	byte_list = [int(binary[i:i+8], 2) for i in range(0, len(binary), 8)]
	return bytes(byte_list).decode('utf-8')

# Least Significant Bit
class LSB:
	def encode(img_path: str, text: str, output_path: str):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		# calculate size
		msg = str_to_bin(text)
		length = format(len(msg), '032b')
		data = length + msg
		# check if too large
		if len(data) > img.shape[0] * img.shape[1] * img.shape[2]:
			raise ValueError("Message too large.")
		# start embedding
		idx = 0
		for row in img:
			for pixel in row:
				for channel in range(3):
					if idx >= len(data):
						cv2.imwrite(output_path, img)
						return
					pixel[channel] = (pixel[channel] & 0xFE) | int(data[idx])
					idx += 1

	def decode(img_path: str):
		img = cv2.imread(img_path)
		if img is None:
			raise FileNotFoundError(img_path)
		# get bits
		bits = []
		for row in img:
			for pixel in row:
				for channel in range(3):
					bits.append(str(pixel[channel] & 1))
		bits = "".join(bits)
		msg_len = int(bits[:32], 2) # the first 32 bits for length
		# check if too large
		capacity = img.shape[0] * img.shape[1] * img.shape[2]
		if msg_len > capacity - 32:
			raise ValueError("Invalid message length.")
		# decode
		message_bits = bits[32:32+msg_len]
		return bin_to_str(message_bits)

# Exploiting Modiﬁcation Direction
class EMD:
	def encode(img_path: str, text: str, n: int, output_path: str):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		
		
		return

	def decode(img_path: str):
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		if img is None:
			raise FileNotFoundError(img_path)
		return