"""Particle boxes land on box // 2 with sub-pixel accuracy on non-square frames."""

import torch

from warpylib.movie.extraction import extract_boxes


def _blob(height, width, x0, y0, sigma=2.0):
    y = torch.arange(height, dtype=torch.float64)[:, None]
    x = torch.arange(width, dtype=torch.float64)[None, :]
    return torch.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))


def _centroid(image):
    box = image.shape[-1]
    grid = torch.arange(box, dtype=torch.float64)
    total = image.sum()
    return float((image.sum(0) * grid).sum() / total), float((image.sum(1) * grid).sum() / total)


def test_boxes_are_centred_with_subpixel_accuracy():
    # Unequal frame axes and a displacement along X only expose axis swaps.
    height, width = 70, 130
    positions = torch.tensor([[[40.3, 30.0], [47.8, 30.0], [55.55, 30.0]]], dtype=torch.float64)
    stack = torch.stack([_blob(height, width, float(p[0]), float(p[1])) for p in positions[0]])
    boxes, inside = extract_boxes(stack, positions, box=32)
    assert boxes.shape == (1, 3, 32, 32)
    torch.testing.assert_close(inside, torch.ones(1, 3))
    for f in range(3):
        cx, cy = _centroid(boxes[0, f])
        assert abs(cx - 16) < 1e-3 and abs(cy - 16) < 1e-3, (f, cx, cy)


def test_edge_boxes_report_inside_fraction():
    stack = torch.ones(1, 40, 60)
    boxes, inside = extract_boxes(stack, torch.tensor([[[2.0, 20.0]]]), box=16)
    # Columns -6..9: ten of sixteen lie inside.
    torch.testing.assert_close(inside, torch.tensor([[10 / 16]]))
    assert float(boxes[0, 0, :, :6].abs().max()) < 1e-6
