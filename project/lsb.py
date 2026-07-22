import cv2

def str_to_bin(text):
	return ''.join(format(byte, '08b') for byte in text.encode('utf-8'))

def bin_to_str(binary):
	byte_list = [int(binary[i:i+8], 2) for i in range(0, len(binary), 8)]
	return bytes(byte_list).decode('utf-8')

def encode(img_path: str, text: str, output_path: str):
	img = cv2.imread(img_path, cv2.IMREAD_COLOR)
	if img is None:
		raise FileNotFoundError(img_path)
	msg = str_to_bin(text)
	length = format(len(msg), '032b')
	data = length + msg

	if len(data) > img.shape[0] * img.shape[1] * img.shape[2]:
		raise ValueError("Message too large.")

	idx = 0
	for row in img:
		for pixel in row:
			for channel in range(3):
				if idx < len(data):
					bit = int(data[idx])
					pixel[channel] = (pixel[channel] & 0xFE) | bit
					idx += 1
	cv2.imwrite(output_path, img)

def decode(img_path: str):
	img = cv2.imread(img_path)
	if img is None:
		raise FileNotFoundError(img_path)
	bits = ""
	for row in img:
		for pixel in row:
			for channel in range(3):
				bits += str(pixel[channel] & 1)
	text = ""
	for i in range(0, len(bits), 8):
		text += chr(int( bits[i:i+8], 2))
	length_bits = bits[:32]
	msg_len = int(length_bits, 2)
	message_bits = bits[32:32+msg_len]
	return bin_to_str(message_bits)