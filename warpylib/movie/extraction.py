"""Particle boxes from movie frames.

Each particle-frame box is cut at an integer origin and then moved by its
residual sub-pixel offset with a Fourier phase, so the particle centre lands
exactly on pixel ``box // 2`` (RELION's convention for extracted particles).
Positions follow Warp: pixel ``i`` sits at coordinate ``i * pixel_size``, so a
position in Angstrom divided by the frame pixel size is a pixel coordinate.
Pixels outside the frame read as zero, and the fraction of each box that lies
inside the frame is returned so callers can reject edge particles.
"""

from __future__ import annotations

from typing import Tuple

import torch


def extract_boxes(
    frames: torch.Tensor,
    positions_px: torch.Tensor,
    box: int,
    chunk: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cut ``[P, F, box, box]`` particle boxes from ``[F, H, W]`` frames.

    Args:
        frames: ``[F, H, W]`` real frames.
        positions_px: ``[P, F, 2]`` particle centres (x, y) in frame pixels.
        box: Even box size.
        chunk: Particle-frames processed together, bounding peak memory.

    Returns:
        boxes ``[P, F, box, box]`` with each particle centred on ``box // 2``,
        and ``[P, F]`` fraction of each box inside its frame.
    """
    if frames.ndim != 3:
        raise ValueError("frames must be [F, H, W]")
    if positions_px.ndim != 3 or positions_px.shape[-1] != 2:
        raise ValueError("positions_px must be [P, F, 2]")
    if box < 2 or box % 2:
        raise ValueError("box must be even")
    n_frames, height, width = frames.shape
    n_particles = positions_px.shape[0]
    if positions_px.shape[1] != n_frames:
        raise ValueError("positions_px must have one entry per frame")

    device = frames.device
    positions = positions_px.to(device=device, dtype=torch.float32).reshape(-1, 2)
    frame_ids = torch.arange(n_frames, device=device).repeat(n_particles)
    flat = frames.reshape(n_frames, height * width)
    steps = torch.arange(box, device=device)
    ky = torch.fft.fftfreq(box, device=device)[:, None]
    kx = torch.fft.rfftfreq(box, device=device)[None, :]

    out = torch.empty((positions.shape[0], box, box), dtype=frames.dtype, device=device)
    inside = torch.empty(positions.shape[0], dtype=torch.float32, device=device)
    for start in range(0, positions.shape[0], chunk):
        stop = min(start + chunk, positions.shape[0])
        p = positions[start:stop]
        whole = torch.floor(p)
        residual = p - whole
        origin = whole.to(torch.int64) - box // 2
        rows = origin[:, 1:2] + steps[None]
        cols = origin[:, 0:1] + steps[None]
        row_ok = (rows >= 0) & (rows < height)
        col_ok = (cols >= 0) & (cols < width)
        index = rows.clamp(0, height - 1)[:, :, None] * width + cols.clamp(0, width - 1)[:, None, :]
        mask = row_ok[:, :, None] & col_ok[:, None, :]
        cut = flat[frame_ids[start:stop, None, None], index] * mask
        inside[start:stop] = mask.to(torch.float32).mean(dim=(1, 2))
        spectrum = torch.fft.rfft2(cut.to(torch.float32))
        phase = torch.exp(
            2j * torch.pi * (kx * residual[:, 0, None, None] + ky * residual[:, 1, None, None])
        )
        out[start:stop] = torch.fft.irfft2(spectrum * phase, s=(box, box)).to(frames.dtype)
    return (
        out.reshape(n_particles, n_frames, box, box),
        inside.reshape(n_particles, n_frames),
    )
