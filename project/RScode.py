from reedsolo import RSCodec, ReedSolomonError


# RScode
class ReedSolomonCoder:
    def __init__(self, nsym: int = 64):
        self.nsym = nsym
        self.rsc = RSCodec(nsym)
    # encode
    def encode_text(self, text: str) -> bytes:
        data_bytes = text.encode('utf-8')
        encoded_bytes = self.rsc.encode(data_bytes)
        return bytes(encoded_bytes)
    # decode
    def decode_to_text(self, encoded_bytes: bytes) -> str:
        try:
            decoded_bytes, _, _ = self.rsc.decode(encoded_bytes)
            return decoded_bytes.decode('utf-8')
        except ReedSolomonError as e:
            raise ReedSolomonError(f"解碼失敗，錯誤數量超出糾錯上限 ({self.nsym // 2} bytes)。詳細錯誤: {e}")