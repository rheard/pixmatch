import os

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Iterable
from zipfile import BadZipFile, ZipFile

from pixmatch import ZipPath

# How many files are looked up at once, see look_up
LOOK_UP_THREADS = 16


def look_up(images: Iterable[ZipPath]) -> dict[ZipPath, os.stat_result]:
    """
    Look up images on disk, to see which ones are still there.

    Nearly all of the time this takes is spent waiting for the disk or the network (a NAS took 3-30ms per file), so
        many files are looked up at once.

    Returns:
        dict[ZipPath, os.stat_result]: The details of each image's file (for an image in a zip, that's the zip).
            Images that are gone, or can't be looked up (like on a network drive that's offline), aren't in it.
    """
    files = {}  # The path of each file -> the images that are in it (just the one, unless it's a zip)
    for image in images:
        files.setdefault(image.path, []).append(image)

    def look_up_file(path: str, images: list[ZipPath]) -> dict[ZipPath, os.stat_result]:
        with suppress(OSError, BadZipFile):
            details = Path(path).stat()
            if images[0].is_zip:
                with ZipFile(path) as zf:
                    names = set(zf.namelist())
                images = [image for image in images if image.subpath in names]
            return dict.fromkeys(images, details)

        return {}

    found = {}
    with ThreadPoolExecutor(LOOK_UP_THREADS) as pool:
        for in_file in pool.map(look_up_file, files.keys(), files.values()):
            found.update(in_file)

    return found


def file_id(details: os.stat_result) -> tuple:
    """
    What tells a file apart from any other, whichever path leads to it.

    A file's number (st_ino) is only unique on its volume. The volume has an id too, but that can't be relied on: each
        share of a server can have its own, and a folder can be in two shares. So this has the file's size and times
        along with its number: two files that happen to have the same number won't have the same times too.

    Returns:
        tuple: The id. Hard links to a file have the same one, since they are the same file.
    """
    return details.st_ino, details.st_size, details.st_mtime_ns, details.st_ctime_ns


def human_bytes(
        n: int,
        *,
        base: int = 1000,
        decimals: int = 1,
        units: Iterable[str] = ("b", "kb", "mb", "gb", "tb", "pb", "eb", "zb", "yb"),
) -> str:
    """
    Convert a byte count to a human-readable string.

    Args:
        n: Byte count (e.g., from os.stat().st_size).
        base: 1000 for SI (kb, mb, ...), 1024 for IEC-like step size.
        decimals: Decimal places for non-byte units (0 -> '66kb', 1 -> '1.5gb').
        units: Unit suffixes to use. Defaults to lowercase ('kb'); swap for ('B','kB','MB',...) if preferred.

    Returns:
        A compact string like '66kb', '1mb', '1.5gb', or '999b'.

    Raises:
        ValueError: If n < 0
    """
    if n < 0:
        raise ValueError("Byte size cannot be negative")

    units = tuple(units)  # Read just once, so any iterable works (a generator can only be read once)
    i = 0
    max_i = len(units) - 1
    while n >= base and i < max_i:
        n /= base
        i += 1

    if i == 0 or decimals == 0:
        # Bytes or integer formatting requested
        return f"{int(n)}{units[i]}"

    return f"{f'{n:.{decimals}f}'.rstrip('0').rstrip('.')}{units[i]}"
