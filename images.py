from PIL import Image, ImageOps
from io import BytesIO
import base64

def read(source):
    with Image.open(source) as im:
        if im.width*im.height > 32000000:
            raise ValueError("Use an image below 32 megapixels")
        im.thumbnail((1024,1024))
        return ImageOps.exif_transpose(im).convert("RGB")

def encode(im):
    buf=BytesIO()
    im.convert("RGB").save(buf,"JPEG",quality=95,exif=b"")
    return base64.b64encode(buf.getvalue()).decode()

def decode(data):
    return read(BytesIO(base64.b64decode(data,validate=True)))
