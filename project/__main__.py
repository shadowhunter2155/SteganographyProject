from . import stego, RScode, noise
import numpy as np

src = "project/test_image/"
text = "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. 機會稍縱即逝。機會稍縱即逝。機會稍縱即逝。"
input_img = "image1.png"
output_img = "out.png"
noised_img = "out_noised.png"

rs = RScode.RSCodec(radix=32, n_code=31, k_data=15)

# test = stego.LSB()
# test = stego.EMD(n=3, K=2)
# test = stego.EMD2(3, 2)
# test = stego.TwoEMD([2, 3], 2)
# test = stego.TurtleShell()
# test = stego.NMSM(n=4)
# test = stego.ESMM()
test = stego.GEMD(n=4, K=2)
# test = stego.Enhanced_GEMD([2, 2, 3], 2)

test.encode(src+input_img, src+output_img, text, rs_codec=rs)
print(test.decode(src+output_img, rs_codec=rs))

diff = noise.AddSAPNoise(src+output_img, src+noised_img, prob=0.05, seed=42)


print("Changed pixels:", np.count_nonzero(diff))
print("Maximum difference:", np.max(diff))
print("Mean difference:", np.mean(diff))

print(test.decode(src+noised_img, rs_codec=rs))