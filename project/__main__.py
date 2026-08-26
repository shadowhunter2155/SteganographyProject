import project.stego as stego
src = "project/test_image/"
text = "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. 機會稍縱即逝。機會稍縱即逝。機會稍縱即逝。"
input_img = "image2.png"
output_img = "out.png"

# stego.LSB.encode(src+input_img, src+output_img, text)
# print(stego.LSB.decode(src+output_img))

# test = stego.EMD(n=3, K=2)
# test = stego.EMD2(3, 2)
# test = stego.TwoEMD([2, 3], 2)
test = stego.TurtleShell()

test.encode(src+input_img, src+output_img, text)
print(test.decode(src+output_img))