"""Reference frame readers: TIFF orientation, gain conventions, EER decoding and rendering."""

import struct

import numpy as np
import pytest
from PIL import Image

from warpylib.movie import frames

TOTAL = 4096 * 4096


def _encode_7bit(pixels, symbols):
    bits, n_bits = 0, 0

    def put(value, width):
        nonlocal bits, n_bits
        bits |= int(value) << n_bits
        n_bits += width

    current = 0
    for pixel, symbol in zip(pixels, symbols):
        run = pixel - current
        while run >= 127:
            put(127, 7)
            run -= 127
        put(run, 7)
        put(symbol ^ 0x0A, 4)
        current = pixel + 1
    remaining = TOTAL - current
    while remaining >= 127:
        put(127, 7)
        remaining -= 127
    put(remaining, 7)
    return bits.to_bytes((n_bits + 7) // 8 + 4, "little")


def _encode_8bit(pixels, symbols):
    chunks = []
    current = 0
    for pixel, symbol in zip(pixels, symbols):
        run = pixel - current
        while run >= 255:
            chunks.append((255, 0))
            run -= 255
        chunks.append((run, symbol ^ 0x0A))
        current = pixel + 1
    remaining = TOTAL - current
    while remaining >= 255:
        chunks.append((255, 0))
        remaining -= 255
    chunks.append((remaining, 0))
    if len(chunks) % 2:
        chunks.append((0, 0))
    out = bytearray()
    for (p1, s1), (p2, s2) in zip(chunks[0::2], chunks[1::2]):
        out += bytes([p1, (s1 & 15) | ((p2 & 15) << 4), (p2 >> 4) | ((s2 & 15) << 4)])
    return bytes(out)


def _write_eer(path, streams, compression):
    """A minimal little-endian classic TIFF with one strip per 4096x4096 frame."""
    header = 8
    data_offset = header
    blobs = b"".join(streams)
    ifd_offset = data_offset + len(blobs)
    ifd_offset += ifd_offset % 2
    out = bytearray(b"II" + struct.pack("<HI", 42, ifd_offset))
    out += blobs
    out += b"\0" * (ifd_offset - len(out))
    offset = data_offset
    entries_per_ifd = 5
    ifd_size = 2 + entries_per_ifd * 12 + 4
    for i, stream in enumerate(streams):
        next_ifd = ifd_offset + (i + 1) * ifd_size if i + 1 < len(streams) else 0
        out += struct.pack("<H", entries_per_ifd)
        out += struct.pack("<HHII", 256, 4, 1, 4096)
        out += struct.pack("<HHII", 257, 4, 1, 4096)
        out += struct.pack("<HHIHH", 259, 3, 1, compression, 0)
        out += struct.pack("<HHII", 273, 4, 1, offset)
        out += struct.pack("<HHII", 279, 4, 1, len(stream))
        out += struct.pack("<I", next_ifd)
        offset += len(stream)
    path.write_bytes(bytes(out))


def _random_electrons(rng, n, spread=TOTAL):
    pixels = np.sort(rng.choice(spread, size=n, replace=False))
    symbols = rng.integers(0, 16, size=n)
    return pixels, symbols


@pytest.mark.parametrize("compression", [frames.EER_COMPRESSION_7BIT, frames.EER_COMPRESSION_8BIT])
def test_eer_index_decode_and_count_render(tmp_path, compression):
    rng = np.random.default_rng(1)
    encode = _encode_7bit if compression == frames.EER_COMPRESSION_7BIT else _encode_8bit
    electron_sets = [_random_electrons(rng, n) for n in (300, 2000)]
    # Long empty runs exercise the escape codes; an electron in the last pixel ends a frame.
    electron_sets.append((np.array([5, 900, TOTAL - 1]), np.array([3, 12, 15])))
    path = tmp_path / "movie.eer"
    _write_eer(path, [encode(p, s) for p, s in electron_sets], compression)

    data = path.read_bytes()
    index = frames.index_eer(data)
    assert index.n_frames == 3 and index.compression == compression
    decoded = [frames.decode_eer_frame(data, o, s, compression) for o, s in zip(index.offsets, index.sizes)]
    for (pixels, symbols), positions in zip(electron_sets, decoded):
        x = ((pixels & 4095) << 2) | (symbols & 3)
        y = ((pixels >> 12) << 2) | ((symbols & 12) >> 2)
        np.testing.assert_array_equal(positions, ((y << 14) | x).astype(np.uint32))

    counts = frames.render_eer_counts(decoded)
    assert counts.sum() == sum(len(p) for p, _ in electron_sets)
    pixels = electron_sets[2][0]
    assert counts[pixels[1] >> 12, pixels[1] & 4095] >= 1


def test_eer_gain_is_read_at_its_own_size():
    gain = np.arange(8192 * 8192, dtype=np.float32).reshape(8192, 8192)
    # 16K position (y=5, x=9) falls in 8K pixel (2, 4).
    positions = np.array([(5 << 14) | 9], dtype=np.uint32)
    assert frames.electron_weights(positions, gain)[0] == gain[2, 4]


def test_fourier_render_matches_fourier_cropped_binning():
    rng = np.random.default_rng(2)
    # Electrons on multiples of 64 on the 16K grid lie exactly on a 256-pixel grid.
    y = rng.integers(0, 256, 500) * 64
    x = rng.integers(0, 256, 500) * 64
    positions = ((y << 14) | x).astype(np.uint32)
    rendered = frames.render_eer_fourier(positions, 64)
    assert rendered.sum() == pytest.approx(500, rel=1e-5)

    binned = np.zeros((256, 256))
    np.add.at(binned, (y // 64, x // 64), 1.0)
    spectrum = np.fft.rfft2(binned)
    rows = np.r_[0:32, 256 - 32:256]
    cropped = spectrum[rows][:, :33]
    cropped[32, :] = 0
    cropped[:, 32] = 0
    expected = np.fft.irfft2(cropped, s=(64, 64))
    np.testing.assert_allclose(rendered, expected, atol=1e-3)


def test_tiff_frames_and_gain_use_warp_orientation(tmp_path):
    rng = np.random.default_rng(3)
    stack = rng.integers(0, 50, size=(3, 6, 10)).astype(np.uint8)
    path = tmp_path / "movie.tif"
    images = [Image.fromarray(frame) for frame in stack]
    images[0].save(path, save_all=True, append_images=images[1:], compression="tiff_lzw")

    header = frames.read_header(str(path))
    assert (header.kind, header.width, header.height, header.n_frames) == ("tiff", 10, 6, 3)
    loaded = frames.read_frames(str(path))
    np.testing.assert_array_equal(loaded, stack[:, ::-1, :].astype(np.float32))

    gain_values = rng.uniform(0.5, 1.5, size=(6, 10)).astype(np.float32)
    gain_values[0, 0] = 0
    gain_path = tmp_path / "gain.gain"
    Image.fromarray(gain_values).save(gain_path, format="TIFF")
    gain = frames.load_gain(str(gain_path), flip_x=True, flip_y=True, transpose=True)
    expected = gain_values[::-1]
    expected = np.where(expected == 0, 1.0, expected / gain_values.mean())
    expected = expected[:, ::-1][::-1, :].T
    np.testing.assert_allclose(gain, expected, rtol=1e-6)

    flipped = frames.load_gain(str(gain_path))
    corrected = frames.read_frames(str(path), indices=[1], gain=flipped)
    np.testing.assert_allclose(corrected[0], stack[1, ::-1].astype(np.float32) * flipped, rtol=1e-6)


@pytest.mark.parametrize("orientation", [2, 6, 8])
@pytest.mark.parametrize("compression", [None, "tiff_lzw"])
def test_tiff_orientation_tag_is_ignored_as_warp_does(tmp_path, orientation, compression):
    # Falcon .gain files carry Orientation = 2; Warp reads their strips in file order.
    rng = np.random.default_rng(orientation)
    stored = rng.uniform(0.5, 1.5, size=(6, 10)).astype(np.float32)
    path = tmp_path / "gain.gain"
    Image.fromarray(stored).save(
        path, format="TIFF", tiffinfo={274: orientation}, compression=compression
    )
    np.testing.assert_array_equal(frames.read_image(str(path)), stored[::-1])
