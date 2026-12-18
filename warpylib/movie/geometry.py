"""Warp's frame-series motion model.

A particle at ``(X, Y)`` Angstrom sits, in a frame with Warp time ``t``, at

    u = X / W_phys,  v = Y / H_phys
    X_t = X - GridMovementX(u, v, t*F) - GridLocalX(u, v, t*F) - sum_l PyramidShiftX[l](u, v, t)

and likewise for Y, where ``F`` is ``fraction_frames`` (the share of the file's
frames in use; Warp's global and local grids span the whole file) and
``W_phys, H_phys`` are the frame dimensions in Angstrom. The defocus at that
position is ``Z * 1e-4 + GridCTF(u, v, t) + GridCTFDoming(u, v, t)`` in
micrometres. Warp time is frame-index based: frame ``f`` of ``N`` sits at
``t = f / max(1, N - 1)``.

Grid time can also be expressed in accumulated dose. With ``N`` frame groups of
equal dose, group ``f`` is centred at normalized dose ``tau = (f + 1/2) / N``,
and the Warp time of a normalized dose for an ``N``-frame grouping is
``t = (tau * N - 1/2) / (N - 1)``. This converts a motion model between EER
groupings.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import torch

from ..cubic_grid import CubicGrid

if TYPE_CHECKING:
    from .core import Movie


def frame_times(n_frames: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Warp time of each frame: ``f / max(1, N - 1)``."""
    if n_frames < 1:
        raise ValueError("n_frames must be positive")
    return torch.arange(n_frames, dtype=torch.float32, device=device) / max(1, n_frames - 1)


def dose_centers(n_frames: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Normalized accumulated dose at the centre of each of ``N`` equal-dose groups."""
    if n_frames < 1:
        raise ValueError("n_frames must be positive")
    return (torch.arange(n_frames, dtype=torch.float32, device=device) + 0.5) / n_frames


def warp_time_from_dose(tau: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Warp time, for an ``N``-frame grouping, of a normalized accumulated dose."""
    if n_frames < 2:
        return torch.zeros_like(tau)
    return (tau * n_frames - 0.5) / (n_frames - 1)


def dose_from_warp_time(t: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Inverse of :func:`warp_time_from_dose`."""
    if n_frames < 2:
        return torch.full_like(t, 0.5)
    return (t * (n_frames - 1) + 0.5) / n_frames


def _evaluate(grid: CubicGrid, coords: torch.Tensor) -> torch.Tensor:
    if grid.values.device != coords.device:
        grid = grid.to(coords.device)
    return grid.get_interpolated(coords)


def _sum_grids(grids: Sequence[CubicGrid], coords: torch.Tensor) -> torch.Tensor:
    total = torch.zeros(coords.shape[0], dtype=torch.float32, device=coords.device)
    for grid in grids:
        total = total + _evaluate(grid, coords)
    return total


def get_positions(
    movie: "Movie",
    coords: torch.Tensor,
    times: torch.Tensor,
    fraction_frames: Optional[float] = None,
) -> torch.Tensor:
    """Particle positions in every frame.

    Args:
        movie: Movie with motion grids and ``image_dimensions_physical`` set.
        coords: ``[P, 2]`` or ``[P, 3]`` positions in Angstrom; the optional
            third column is the particle's defocus offset in Angstrom.
        times: ``[F]`` Warp times (see :func:`frame_times`).
        fraction_frames: Share of the file's frames in use; defaults to
            ``movie.fraction_frames``.

    Returns:
        ``[P, F, 3]``: X and Y in Angstrom and defocus in micrometres.
        Gradients flow to grid values that require them.
    """
    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError("coords must be [P, 2] or [P, 3]")
    if times.ndim != 1:
        raise ValueError("times must be one-dimensional")
    dims = movie.image_dimensions_physical.to(device=coords.device, dtype=torch.float32)
    if bool((dims <= 0).any()):
        raise ValueError("movie.image_dimensions_physical must be set before evaluating motion")
    fraction = movie.fraction_frames if fraction_frames is None else fraction_frames

    coords = coords.to(torch.float32)
    times = times.to(device=coords.device, dtype=torch.float32)
    n_particles, n_frames = coords.shape[0], times.shape[0]

    uv = (coords[:, :2] / dims).repeat_interleave(n_frames, dim=0)
    t = times.repeat(n_particles)[:, None]
    grid_coords = torch.cat((uv, t), dim=1)
    fractional = torch.cat((uv, t * fraction), dim=1)

    shift_x = (
        _evaluate(movie.grid_movement_x, fractional)
        + _evaluate(movie.grid_local_x, fractional)
        + _sum_grids(movie.pyramid_shift_x, grid_coords)
    )
    shift_y = (
        _evaluate(movie.grid_movement_y, fractional)
        + _evaluate(movie.grid_local_y, fractional)
        + _sum_grids(movie.pyramid_shift_y, grid_coords)
    )
    z = coords[:, 2] if coords.shape[1] == 3 else torch.zeros_like(coords[:, 0])
    defocus = (
        z.repeat_interleave(n_frames) * 1e-4
        + _evaluate(movie.grid_ctf_defocus, grid_coords)
        + _evaluate(movie.grid_ctf_doming, grid_coords)
    )
    x = coords[:, 0].repeat_interleave(n_frames) - shift_x
    y = coords[:, 1].repeat_interleave(n_frames) - shift_y
    return torch.stack((x, y, defocus), dim=1).reshape(n_particles, n_frames, 3)


def get_shifts(
    movie: "Movie",
    coords: torch.Tensor,
    times: torch.Tensor,
    fraction_frames: Optional[float] = None,
) -> torch.Tensor:
    """``[P, F, 2]`` displacement (Angstrom) subtracted from each position in each frame."""
    positions = get_positions(movie, coords[:, :2], times, fraction_frames)
    return coords[:, None, :2].to(positions.dtype) - positions[..., :2]


def get_positions_in_all_frames(movie: "Movie", coords: torch.Tensor) -> torch.Tensor:
    """Warp's ``GetPositionInAllFrames`` for ``movie.n_frames`` frames: ``[P, N, 3]``."""
    return get_positions(movie, coords, frame_times(movie.n_frames, device=coords.device))
