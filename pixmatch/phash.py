from functools import lru_cache

import numpy as np

from PIL import Image

HASH_SIZE = 8  # Hashes are HASH_SIZE x HASH_SIZE = 64 bits
HASH_IMG_SIZE = HASH_SIZE * 4  # Images are shrunk to this many pixels square to be hashed

# An image whose pixels vary less than this (on a 0-255 scale, after resizing) is faint: it's blank or close to it, like
#   a photo of a dark room, or the first frame of a GIF that fades in. See grayscale_pixels
FAINT_STD = 2.0

# An image that varies less than this is a single color, as far as can be told: saving an image rounds it to whole
#   levels, which can change it by as much. It has no detail for phash to describe, only noise. See solid_hash
SOLID_STD = 0.5

EXIF_ORIENTATION_TAG = 0x0112

# The numpy equivalent of the transpose that ImageOps.exif_transpose applies for each EXIF orientation
EXIF_ORIENTATIONS = {
    2: np.fliplr,  # FLIP_LEFT_RIGHT
    3: lambda px: np.rot90(px, 2),  # ROTATE_180
    4: np.flipud,  # FLIP_TOP_BOTTOM
    5: np.transpose,  # TRANSPOSE
    6: lambda px: np.rot90(px, 3),  # ROTATE_270
    7: lambda px: np.rot90(px, 2).T,  # TRANSVERSE
    8: lambda px: np.rot90(px, 1),  # ROTATE_90
}
EXIF_SIDEWAYS = {5, 6, 7, 8}  # The orientations of images that are stored on their side


@lru_cache
def _dct_basis(img_size: int, hash_size: int) -> np.ndarray:
    """The lowest hash_size frequency rows of an (unnormalized) DCT-II matrix for img_size samples"""
    n = np.arange(img_size)
    k = np.arange(hash_size)[:, None]
    return 2 * np.cos(np.pi * (2 * n + 1) * k / (2 * img_size))


def grayscale_pixels(im: Image.Image, img_size: int) -> np.ndarray:
    """Convert an image (or the current frame of an animation) to an img_size x img_size grayscale array"""
    if im.mode in {"RGBA", "RGBa", "LA", "La", "PA"} or "transparency" in im.info:
        # Converting straight to grayscale throws away alpha and hashes whatever colors hide under transparent pixels.
        #   So put the image on a white background first, the same as a copy of it that was flattened would be
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    elif im.mode.startswith("I;16"):
        # Pillow clips 16-bit values to 0-255 when converting to grayscale, which turns nearly everything white
        im = Image.fromarray((np.asarray(im) >> 8).astype(np.uint8))

    im = im.convert("L")
    px = np.asarray(im.resize((img_size, img_size), Image.Resampling.LANCZOS), dtype=np.float64)
    if is_faint(px):
        # That rounded the pixels to whole levels of brightness, which loses most of what there is in a faint image.
        #   Each one is the average of many, so fractions of a level do mean something. This takes ~8x as long for a
        #   large image, so it's only for the ones that need it
        px = np.asarray(im.convert("F").resize((img_size, img_size), Image.Resampling.LANCZOS), dtype=np.float64)

    return px


def is_faint(px: np.ndarray) -> bool:
    """Is there little to see in this grayscale array, or nothing at all?"""
    return px.std() < FAINT_STD


def orientations(px: np.ndarray):
    """Yield the 8 rotations and mirrors of px, starting with px itself"""
    for k in range(4):
        rotated = np.rot90(px, k)
        yield rotated
        yield np.fliplr(rotated)


def phash(px: np.ndarray) -> int:
    """
    Perceptual hash of an already resized grayscale array.

    This takes the 2D DCT of the array and keeps its lowest HASH_SIZE x HASH_SIZE frequencies,
        and each bit is whether that frequency's coefficient is above the median of them all.

    Returns:
        int: The 64 hash bits, in row-major order with the first bit being the most significant.
    """
    basis = _dct_basis(px.shape[0], HASH_SIZE)
    dct = basis @ px @ basis.T
    bits = (dct > np.median(dct)).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def solid_hash(px: np.ndarray) -> int:
    """
    The hash to use instead of phash for an array of a single color, which only goes by how bright it is.

    Returns:
        int: A bit for every 16 levels of brightness, so the closer two colors are, the fewer bits they differ by.
            That's at most 16 bits, while phash sets 32 of them. So a single color never matches anything else.
    """
    return (1 << round(px.mean() / 16)) - 1
