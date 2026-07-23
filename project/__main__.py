import project.utils as utils
src = "project/test_image/"
text = "The quick brown fox jumps over the lazy dog. 機會稍縱即逝。機會稍縱即逝。機會稍縱即逝。"
input_img = "image2.bmp"
output_img = "out.bmp"

utils.LSB.encode(src+input_img, src+output_img, text)
print(utils.LSB.decode(src+output_img))

# utils.EMD.encode(src+input_img, src+output_img, text)
# print(utils.EMD.decode(src+output_img))