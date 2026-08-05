import project.stego as stego
src = "project/test_image/"
text = "The quick brown fox jumps over the lazy dog. 機會稍縱即逝。機會稍縱即逝。機會稍縱即逝。"
input_img = "test-image-500x500.png"
output_img = "out.png"

# stego.LSB.encode(src+input_img, src+output_img, text)
# print(stego.LSB.decode(src+output_img))

# stego.EMD.encode(src+input_img, src+output_img, text)
# print(stego.EMD.decode(src+output_img))

stego.EMD2.encode(src+input_img, src+output_img, text)
print(stego.EMD2.decode(src+output_img))