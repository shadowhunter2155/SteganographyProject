import project.lsb as lsb
src = "project/test_image/"

lsb.encode(src + "image1.png", "this is a test. 這是一個測試。", src + "out.png")
print(lsb.decode(src + "out.png"))
