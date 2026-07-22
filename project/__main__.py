import project.utils as utils
src = "project/test_image/"
text = "The quick brown fox jumps over the lazy dog. 這是一個測試。"
input_img = "image2.bmp"
output_img = "out.bmp"

utils.LSB.encode(src + input_img, text, src + output_img)
print(utils.LSB.decode(src + output_img))
