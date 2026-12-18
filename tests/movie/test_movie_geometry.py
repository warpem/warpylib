"""Warp's frame-series motion model: signs, units, time axes and pyramid levels."""

import torch

from warpylib import CubicGrid, Movie
from warpylib.movie import geometry


def _movie(n_frames=5, width=4000.0, height=3000.0):
    movie = Movie()
    movie.n_frames = n_frames
    movie.image_dimensions_physical = torch.tensor([width, height])
    return movie


def test_global_shift_is_subtracted_at_frame_nodes():
    movie = _movie()
    values = torch.tensor([3.0, 1.0, 0.0, -2.0, -5.0])
    movie.grid_movement_x = CubicGrid((1, 1, 5), values)
    coords = torch.tensor([[1000.0, 2000.0], [3500.0, 100.0]])
    positions = movie.get_positions_in_all_frames(coords)
    assert positions.shape == (2, 5, 3)
    # An interpolating grid with one node per frame reproduces the node values.
    torch.testing.assert_close(positions[:, :, 0], coords[:, None, 0] - values[None])
    torch.testing.assert_close(positions[:, :, 1], coords[:, None, 1].expand(2, 5))


def test_fraction_frames_scales_global_and_local_time_but_not_the_pyramid():
    movie = _movie(n_frames=5)
    movie.fraction_frames = 0.5
    # Nine global nodes: frame f at time f/4 * 0.5 lands exactly on node f.
    global_values = torch.arange(9, dtype=torch.float32)
    movie.grid_movement_y = CubicGrid((1, 1, 9), global_values)
    pyramid_values = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    movie.pyramid_shift_y = [CubicGrid((1, 1, 5), pyramid_values)]
    positions = movie.get_positions_in_all_frames(torch.tensor([[0.0, 0.0]]))
    torch.testing.assert_close(positions[0, :, 1], -(global_values[:5] + pyramid_values))


def test_spatial_variation_uses_physical_dimensions_on_unequal_axes():
    movie = _movie(n_frames=2, width=4000.0, height=1000.0)
    # Two nodes along X interpolate linearly: shift = 2 + 8 u, constant in Y and time.
    movie.grid_local_x = CubicGrid((2, 1, 1), torch.tensor([2.0, 10.0]))
    coords = torch.tensor([[1000.0, 900.0], [3000.0, 100.0]])
    shifts = movie.get_shifts(coords, geometry.frame_times(2))
    expected_x = torch.tensor([2.0 + 8 * 0.25, 2.0 + 8 * 0.75])
    torch.testing.assert_close(shifts[..., 0], expected_x[:, None].expand(2, 2))
    torch.testing.assert_close(shifts[..., 1], torch.zeros(2, 2))


def test_defocus_combines_particle_offset_and_grids_in_micrometres():
    movie = _movie(n_frames=3)
    movie.grid_ctf_defocus = CubicGrid((1, 1, 1), torch.tensor([1.5]))
    movie.grid_ctf_doming = CubicGrid((1, 1, 3), torch.tensor([0.0, 0.01, 0.02]))
    positions = movie.get_positions_in_all_frames(torch.tensor([[10.0, 10.0, 2000.0]]))
    torch.testing.assert_close(positions[0, :, 2], torch.tensor([1.7, 1.71, 1.72]))


def test_dose_and_warp_time_axes_agree():
    for n in (2, 7, 40):
        tau = geometry.dose_centers(n)
        torch.testing.assert_close(geometry.warp_time_from_dose(tau, n), geometry.frame_times(n))
        torch.testing.assert_close(geometry.dose_from_warp_time(geometry.frame_times(n), n), tau)
    # Regrouping 40 -> 80 frames: the first new group lies before the first old node.
    t_old = geometry.warp_time_from_dose(geometry.dose_centers(80), 40)
    assert float(t_old[0]) < 0 and float(t_old[-1]) > 1


def test_gradients_reach_pyramid_values():
    movie = _movie(n_frames=4)
    values = torch.zeros(2 * 2 * 4, requires_grad=True)
    movie.pyramid_shift_x = [CubicGrid((2, 2, 4), values)]
    positions = movie.get_positions_in_all_frames(torch.tensor([[1000.0, 1500.0]]))
    positions[..., 0].sum().backward()
    assert values.grad is not None
    # Each frame's spatial weights sum to one, so every frame contributes -1.
    torch.testing.assert_close(values.grad.sum(), torch.tensor(-4.0))
