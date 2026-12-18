"""Reference readers for movie frames and gain references.

These readers reproduce the image orientation Warp works in, which is what its
coordinates and motion grids refer to:

* MRC frames are used as stored.
* TIFF images (frames and ``.gain`` references) are flipped vertically: Warp's
  row 0 is the last row of the file.
* EER electrons are placed by their row-major position in the file, without a
  flip. Each electron carries a 2-bit sub-pixel offset per axis, so positions
  live on a 16384 x 16384 grid.

A gain reference is normalized to mean one (zero pixels become one), then
flipped in X, flipped in Y and transposed, in that order, as the settings ask.
Frames are multiplied by it; EER electrons are multiplied by the gain pixel
that contains them at the gain's own size.

The EER decoder here is a plain Python oracle for tests. Production code should
use an accelerated reader.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

EER_SIZE = 4096
EER_SUPER_SIZE = 16384
EER_COMPRESSION_8BIT = 65000
EER_COMPRESSION_7BIT = 65001

_TIFF_TYPES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8, 17: 8, 18: 8}
_TAG_WIDTH, _TAG_HEIGHT, _TAG_BITS, _TAG_COMPRESSION = 256, 257, 258, 259
_TAG_STRIP_OFFSETS, _TAG_SAMPLES, _TAG_ROWS, _TAG_STRIP_BYTES = 273, 277, 278, 279
_TAG_PLANAR, _TAG_PREDICTOR, _TAG_SAMPLE_FORMAT = 284, 317, 339
_TAGS = (
    _TAG_WIDTH, _TAG_HEIGHT, _TAG_BITS, _TAG_COMPRESSION, _TAG_STRIP_OFFSETS, _TAG_SAMPLES,
    _TAG_ROWS, _TAG_STRIP_BYTES, _TAG_PLANAR, _TAG_PREDICTOR, _TAG_SAMPLE_FORMAT,
)


def movie_kind(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in (".mrc", ".mrcs"):
        return "mrc"
    if suffix in (".tif", ".tiff"):
        return "tiff"
    if suffix == ".eer":
        return "eer"
    raise ValueError(f"{path}: unsupported movie format {suffix!r}")


# ---------------------------------------------------------------- TIFF structure


@dataclass(frozen=True)
class TiffDirectory:
    """The fields of one TIFF image directory that frame readers need."""

    width: int
    height: int
    compression: int
    strip_offsets: Tuple[int, ...]
    strip_bytes: Tuple[int, ...]
    bits_per_sample: int = 1
    sample_format: int = 1  # 1 unsigned, 2 signed, 3 IEEE float
    samples_per_pixel: int = 1
    rows_per_strip: int = 0  # 0: the whole image is one strip
    planar: int = 1
    predictor: int = 1
    big_endian: bool = False


def read_tiff_directories(data) -> List[TiffDirectory]:
    """Walk every image directory of a classic or BigTIFF file held in memory.

    ``data`` is any buffer: bytes, a memoryview or a uint8 numpy array.
    """
    if len(data) < 8:
        raise ValueError("file too short for TIFF")
    order = {b"II": "<", b"MM": ">"}.get(bytes(data[:2]))
    if order is None:
        raise ValueError("not a TIFF file")
    magic = struct.unpack_from(order + "H", data, 2)[0]
    if magic == 42:
        big = False
        offset = struct.unpack_from(order + "I", data, 4)[0]
    elif magic == 43:
        big = True
        offset = struct.unpack_from(order + "Q", data, 8)[0]
    else:
        raise ValueError("not a TIFF file")

    count_fmt, entry_size, next_fmt = ("Q", 20, "Q") if big else ("H", 12, "I")
    value_size = 8 if big else 4
    directories = []
    seen = set()
    while offset:
        if offset in seen or offset >= len(data):
            raise ValueError("corrupt TIFF directory chain")
        seen.add(offset)
        n = struct.unpack_from(order + count_fmt, data, offset)[0]
        base = offset + (8 if big else 2)
        fields = {}
        for i in range(n):
            entry = base + i * entry_size
            tag, typ = struct.unpack_from(order + "HH", data, entry)
            count = struct.unpack_from(order + ("Q" if big else "I"), data, entry + 4)[0]
            if typ not in _TIFF_TYPES or tag not in _TAGS:
                continue
            size = _TIFF_TYPES[typ]
            where = entry + (12 if big else 8)
            if size * count > value_size:
                where = struct.unpack_from(order + ("Q" if big else "I"), data, where)[0]
            code = {1: "B", 3: "H", 4: "I", 16: "Q"}.get(typ)
            if code is None:
                continue
            fields[tag] = struct.unpack_from(order + code * count, data, where)
        offset = struct.unpack_from(order + next_fmt, data, base + n * entry_size)[0]
        height = int(fields.get(_TAG_HEIGHT, (0,))[0])
        directories.append(
            TiffDirectory(
                width=int(fields.get(_TAG_WIDTH, (0,))[0]),
                height=height,
                compression=int(fields.get(_TAG_COMPRESSION, (1,))[0]),
                strip_offsets=tuple(int(v) for v in fields.get(_TAG_STRIP_OFFSETS, ())),
                strip_bytes=tuple(int(v) for v in fields.get(_TAG_STRIP_BYTES, ())),
                bits_per_sample=int(fields.get(_TAG_BITS, (1,))[0]),
                sample_format=int(fields.get(_TAG_SAMPLE_FORMAT, (1,))[0]),
                samples_per_pixel=int(fields.get(_TAG_SAMPLES, (1,))[0]),
                rows_per_strip=min(int(fields.get(_TAG_ROWS, (height,))[0]), height),
                planar=int(fields.get(_TAG_PLANAR, (1,))[0]),
                predictor=int(fields.get(_TAG_PREDICTOR, (1,))[0]),
                big_endian=order == ">",
            )
        )
    return directories


# ---------------------------------------------------------------- EER


@dataclass(frozen=True)
class EerIndex:
    """Where each raw EER frame's compressed bit stream sits in the file."""

    compression: int
    offsets: Tuple[int, ...]
    sizes: Tuple[int, ...]

    @property
    def n_frames(self) -> int:
        return len(self.offsets)


def index_eer(data) -> EerIndex:
    """Index an EER movie held in memory. Each frame's strips must be contiguous."""
    offsets, sizes = [], []
    compression = None
    for directory in read_tiff_directories(data):
        if directory.width != EER_SIZE or directory.height != EER_SIZE:
            raise ValueError("EER frames must be 4096 x 4096")
        if directory.compression not in (EER_COMPRESSION_8BIT, EER_COMPRESSION_7BIT):
            raise ValueError(f"unsupported EER compression {directory.compression}")
        if compression is None:
            compression = directory.compression
        elif compression != directory.compression:
            raise ValueError("EER frames use different compressions")
        start = directory.strip_offsets[0]
        position = start
        for strip_offset, strip_size in zip(directory.strip_offsets, directory.strip_bytes):
            if strip_offset != position:
                raise ValueError("EER frame strips are not stored back to back")
            position += strip_size
        offsets.append(start)
        sizes.append(position - start)
    if compression is None:
        raise ValueError("EER movie has no frames")
    return EerIndex(compression, tuple(offsets), tuple(sizes))


def _position_16k(pixel: int, symbol: int) -> int:
    x = ((pixel & 4095) << 2) | (symbol & 3)
    y = ((pixel >> 12) << 2) | ((symbol & 12) >> 2)
    return (y << 14) | x


def decode_eer_frame(data: bytes, offset: int, size: int, compression: int) -> np.ndarray:
    """Electron positions of one raw frame on the 16K grid, as ``(y << 14) | x``."""
    frame = data[offset : offset + size]
    total = EER_SIZE * EER_SIZE
    positions: List[int] = []
    n_pix = 0
    if compression == EER_COMPRESSION_7BIT:
        bits = int.from_bytes(frame, "little")
        n_bits = 8 * len(frame)
        bit = 0
        while True:
            if bit + 7 > n_bits:
                raise ValueError("EER frame ends inside a run length")
            run = (bits >> bit) & 127
            bit += 7
            n_pix += run
            if n_pix == total:
                break
            if n_pix > total:
                raise ValueError("EER frame runs past the image")
            if run == 127:
                continue
            symbol = ((bits >> bit) & 15) ^ 0x0A
            bit += 4
            positions.append(_position_16k(n_pix, symbol))
            n_pix += 1
    elif compression == EER_COMPRESSION_8BIT:
        b = 0
        while b + 2 < len(frame):
            p1 = frame[b]
            s1 = (frame[b + 1] & 0x0F) ^ 0x0A
            p2 = ((frame[b + 1] >> 4) | (frame[b + 2] << 4)) & 255
            s2 = (frame[b + 2] >> 4) ^ 0x0A
            b += 3
            n_pix += p1
            if n_pix == total:
                break
            if n_pix > total:
                raise ValueError("EER frame runs past the image")
            if p1 < 255:
                positions.append(_position_16k(n_pix, s1))
                n_pix += 1
            n_pix += p2
            if n_pix == total:
                break
            if n_pix > total:
                raise ValueError("EER frame runs past the image")
            if p2 < 255:
                positions.append(_position_16k(n_pix, s2))
                n_pix += 1
    else:
        raise ValueError(f"unsupported EER compression {compression}")
    if n_pix != total:
        raise ValueError("EER frame does not cover the image")
    return np.asarray(positions, dtype=np.uint32)


def electron_weights(positions: np.ndarray, gain: Optional[np.ndarray]) -> np.ndarray:
    """Gain value of each electron, read at the gain's own size (4K, 8K or 16K)."""
    if gain is None:
        return np.ones(len(positions), dtype=np.float32)
    size = gain.shape[0]
    if gain.shape != (size, size) or EER_SUPER_SIZE % size or size < EER_SIZE:
        raise ValueError("an EER gain reference must be square and 4K, 8K or 16K")
    shift = int(np.log2(EER_SUPER_SIZE // size))
    x = (positions & 16383) >> shift
    y = (positions >> 14) >> shift
    return gain[y, x].astype(np.float32)


def render_eer_counts(
    positions: Sequence[np.ndarray], gain: Optional[np.ndarray] = None, size: int = EER_SIZE
) -> np.ndarray:
    """Sum frames into a ``size``-pixel image by binning electrons into whole pixels."""
    if EER_SUPER_SIZE % size:
        raise ValueError("size must divide 16384")
    shift = int(np.log2(EER_SUPER_SIZE // size))
    image = np.zeros(size * size, dtype=np.float64)
    for frame in positions:
        x = (frame & 16383) >> shift
        y = (frame >> 14) >> shift
        np.add.at(image, y.astype(np.int64) * size + x, electron_weights(frame, gain))
    return image.reshape(size, size).astype(np.float32)


def render_eer_fourier(
    positions: np.ndarray, size: int, gain: Optional[np.ndarray] = None
) -> np.ndarray:
    """Band-limited render of electrons at ``size`` pixels (direct non-uniform DFT).

    Equivalent to rendering at 16K and Fourier cropping to ``size`` with the
    Nyquist row and column cleared, scaled so every output pixel holds electron
    counts (the image sums to the total weight). Electron ``e`` at 16K index
    ``p`` contributes ``w_e * exp(-2 pi i k p / 16384)`` to output frequency
    ``k``. This is an oracle for small images only.
    """
    if size % 2:
        raise ValueError("size must be even")
    weights = electron_weights(positions, gain).astype(np.float64)
    x = (positions & 16383).astype(np.float64)
    y = (positions >> 14).astype(np.float64)
    ky = np.fft.fftfreq(size, d=1.0 / size)
    kx = np.arange(size // 2 + 1, dtype=np.float64)
    phase_y = np.exp(-2j * np.pi * np.outer(ky, y) / EER_SUPER_SIZE)
    phase_x = np.exp(-2j * np.pi * np.outer(x, kx) / EER_SUPER_SIZE)
    spectrum = phase_y @ (weights[:, None] * phase_x)
    spectrum[size // 2, :] = 0
    spectrum[:, size // 2] = 0
    return np.fft.irfft2(spectrum, s=(size, size)).astype(np.float32)


# ---------------------------------------------------------------- frames


@dataclass(frozen=True)
class MovieHeader:
    path: str
    kind: str
    width: int
    height: int
    n_frames: int  # raw frames for EER


def read_header(path: str) -> MovieHeader:
    kind = movie_kind(path)
    if kind == "mrc":
        import mrcfile

        with mrcfile.mmap(path, permissive=True, mode="r") as mrc:
            shape = mrc.data.shape
        n, h, w = (1,) + shape if len(shape) == 2 else shape
        return MovieHeader(path, kind, int(w), int(h), int(n))
    if kind == "tiff":
        directories = read_tiff_directories(Path(path).read_bytes())
        return MovieHeader(path, kind, directories[0].width, directories[0].height, len(directories))
    index = index_eer(Path(path).read_bytes())
    return MovieHeader(path, kind, EER_SIZE, EER_SIZE, index.n_frames)


# Pillow applies a TIFF's Orientation tag (274) when it loads the pixels; Warp
# reads strips in file order. Each entry undoes the transpose Pillow applies.
_UNDO_PILLOW_ORIENTATION = {
    2: lambda a: a[:, ::-1],
    3: lambda a: a[::-1, ::-1],
    4: lambda a: a[::-1],
    5: lambda a: a.T,
    6: lambda a: np.rot90(a, 1),
    7: lambda a: a[::-1, ::-1].T,
    8: lambda a: np.rot90(a, -1),
}


def _tiff_pixels(image) -> np.ndarray:
    """The current TIFF directory's samples as float32, rows in file order."""
    orientation = int(image.tag_v2.get(274, 1))  # Pillow drops the tag once applied
    data = np.asarray(image, dtype=np.float32)
    undo = _UNDO_PILLOW_ORIENTATION.get(orientation)
    return data if undo is None else undo(data)


def read_image(path: str) -> np.ndarray:
    """A single 2-D image (e.g. a gain reference) in Warp's orientation."""
    kind = movie_kind(path) if Path(path).suffix.lower() != ".gain" else "tiff"
    if kind == "mrc":
        import mrcfile

        with mrcfile.open(path, permissive=True) as mrc:
            data = np.asarray(mrc.data, dtype=np.float32)
        return data[0] if data.ndim == 3 else data
    if kind == "tiff":
        from PIL import Image

        with Image.open(path) as image:
            return np.ascontiguousarray(_tiff_pixels(image)[::-1])
    raise ValueError(f"{path}: not a 2-D image format")


def load_gain(path: str, flip_x: bool = False, flip_y: bool = False, transpose: bool = False) -> np.ndarray:
    gain = read_image(path).astype(np.float32)
    mean = float(gain.mean(dtype=np.float64))
    gain = np.where(gain == 0, 1.0, gain / mean).astype(np.float32)
    if flip_x:
        gain = gain[:, ::-1]
    if flip_y:
        gain = gain[::-1, :]
    if transpose:
        gain = gain.T
    return np.ascontiguousarray(gain)


def read_frames(
    path: str,
    indices: Optional[Sequence[int]] = None,
    gain: Optional[np.ndarray] = None,
) -> np.ndarray:
    """MRC or TIFF frames as ``[F, H, W]`` float32 in Warp's orientation, gain applied."""
    kind = movie_kind(path)
    if kind == "mrc":
        import mrcfile

        with mrcfile.mmap(path, permissive=True, mode="r") as mrc:
            data = mrc.data if mrc.data.ndim == 3 else mrc.data[None]
            selected = range(data.shape[0]) if indices is None else indices
            frames = np.stack([np.asarray(data[i], dtype=np.float32) for i in selected])
    elif kind == "tiff":
        from PIL import Image

        with Image.open(path) as image:
            n = getattr(image, "n_frames", 1)
            selected = range(n) if indices is None else indices
            stack = []
            for i in selected:
                image.seek(i)
                stack.append(_tiff_pixels(image)[::-1])
            frames = np.ascontiguousarray(np.stack(stack))
    else:
        raise ValueError("use read_eer_groups for EER movies")
    if gain is not None:
        if gain.shape != frames.shape[1:]:
            raise ValueError(f"gain {gain.shape} does not match frames {frames.shape[1:]}")
        frames *= gain
    return frames


def read_eer_groups(
    path: str,
    frames_per_group: int,
    n_groups: int,
    gain: Optional[np.ndarray] = None,
    size: int = EER_SIZE,
) -> np.ndarray:
    """Sum raw EER frames into ``n_groups`` groups, binning electrons into ``size`` pixels.

    Group ``g`` holds raw frames ``[g * frames_per_group, (g + 1) * frames_per_group)``;
    later raw frames are discarded, as Warp does.
    """
    data = Path(path).read_bytes()
    index = index_eer(data)
    if frames_per_group * n_groups > index.n_frames:
        raise ValueError(f"{n_groups} groups of {frames_per_group} exceed {index.n_frames} frames")
    groups = np.empty((n_groups, size, size), dtype=np.float32)
    for g in range(n_groups):
        frames = [
            decode_eer_frame(data, index.offsets[f], index.sizes[f], index.compression)
            for f in range(g * frames_per_group, (g + 1) * frames_per_group)
        ]
        groups[g] = render_eer_counts(frames, gain, size)
    return groups
