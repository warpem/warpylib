"""
Movie I/O - XML operations

Warp's movie metadata holds many elements that warpylib does not model
(``OptionsCTF``, ``PS1D``, ``SimulatedBackground``, ``OptionsMovement``,
export options, picking thresholds, ...). Warp uses some of them to decide
whether a movie needs reprocessing. Saving therefore starts from the document
that was loaded and replaces only the modeled attributes and elements, keeping
everything else, including namespaced extensions, in place.
"""

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

import torch
from lxml import etree

from ..ctf import CTF
from ..cubic_grid import CubicGrid
from ..metadata_extensions import (
    BEAM_REFINEMENT,
    read_beam_refinement,
    write_beam_refinement,
)

if TYPE_CHECKING:
    from .core import Movie

# Single-valued grids: (XML element, Movie attribute).
_GRIDS = (
    ("GridCTF", "grid_ctf_defocus"),
    ("GridCTFDefocusDelta", "grid_ctf_defocus_delta"),
    ("GridCTFDefocusAngle", "grid_ctf_defocus_angle"),
    ("GridCTFCs", "grid_ctf_cs"),
    ("GridCTFPhase", "grid_ctf_phase"),
    ("GridCTFDoming", "grid_ctf_doming"),
    ("GridMovementX", "grid_movement_x"),
    ("GridMovementY", "grid_movement_y"),
    ("GridLocalMovementX", "grid_local_x"),
    ("GridLocalMovementY", "grid_local_y"),
    ("GridAngleX", "grid_angle_x"),
    ("GridAngleY", "grid_angle_y"),
    ("GridAngleZ", "grid_angle_z"),
    ("GridDoseBfacs", "grid_dose_bfacs"),
    ("GridDoseBfacsDelta", "grid_dose_bfacs_delta"),
    ("GridDoseBfacsAngle", "grid_dose_bfacs_angle"),
    ("GridDoseWeights", "grid_dose_weights"),
    ("GridLocationBfacs", "grid_location_bfacs"),
    ("GridLocationWeights", "grid_location_weights"),
)


def _parse(movie: "Movie", root: etree._Element) -> None:
    data_dir = root.get("DataDirectory")
    if data_dir:
        movie.data_directory_name = data_dir

    unselect_manual = root.get("UnselectManual")
    if unselect_manual and unselect_manual != "null":
        movie.unselect_manual = unselect_manual == "True"
    else:
        movie.unselect_manual = None

    unselect_filter = root.get("UnselectFilter")
    if unselect_filter:
        movie.unselect_filter = unselect_filter == "True"

    for attribute, field in (
        ("CTFResolutionEstimate", "ctf_resolution_estimate"),
        ("MeanFrameMovement", "mean_frame_movement"),
        ("MaskPercentage", "mask_percentage"),
        ("Bfactor", "global_bfactor"),
        ("Weight", "global_weight"),
    ):
        value = root.get(attribute)
        if value:
            setattr(movie, field, float(value))

    mag_correction = root.get("MagnificationCorrection")
    if mag_correction:
        # Warp Matrix2 serializes columns: M11, M21, M12, M22.
        values = [float(x.strip()) for x in mag_correction.strip("()").split(",")]
        if len(values) == 4:
            movie.magnification_correction = torch.tensor(
                [[values[0], values[2]], [values[1], values[3]]], dtype=torch.float32
            )

    ctf_elem = root.find("CTF")
    if ctf_elem is not None:
        movie.ctf = CTF.load_from_xml(ctf_elem)

    for tag, field in _GRIDS:
        element = root.find(tag)
        if element is not None:
            setattr(movie, field, CubicGrid.load_from_xml(element))

    movie.pyramid_shift_x = [CubicGrid.load_from_xml(e) for e in root.findall("PyramidShiftX")]
    movie.pyramid_shift_y = [CubicGrid.load_from_xml(e) for e in root.findall("PyramidShiftY")]

    movie.beam_refinement = read_beam_refinement(root, "movie")


def load_meta(movie: "Movie", xml_path: str, strict: bool = False) -> None:
    """
    Load metadata from XML file.

    Args:
        movie: Movie instance to load into
        xml_path: Path to XML file
        strict: Raise on a missing or malformed file instead of leaving the
            movie unchanged.
    """
    if not Path(xml_path).exists():
        if strict:
            raise FileNotFoundError(xml_path)
        return

    try:
        root = etree.parse(xml_path).getroot()
        _parse(movie, root)
        movie._xml_document = etree.tostring(root)
    except Exception as e:
        if strict:
            raise
        print(f"Error loading metadata: {e}")
        return


def _replace(root: etree._Element, tag: str, replacements: List[etree._Element]) -> None:
    """Put ``replacements`` where the first ``tag`` element was, removing all of them."""
    existing = root.findall(tag)
    if existing:
        index = list(root).index(existing[0])
        for element in existing:
            root.remove(element)
    else:
        index = len(root)
    for offset, element in enumerate(replacements):
        root.insert(index + offset, element)


def _grid_element(tag: str, grid: CubicGrid) -> etree._Element:
    element = etree.Element(tag)
    grid.save_to_xml(element)
    return element


def _merge_ctf(root: etree._Element, ctf: CTF) -> None:
    """Update the modeled CTF parameters, keeping parameters warpylib does not know."""
    fresh = etree.Element("CTF")
    ctf.save_to_xml(fresh)
    target = root.find("CTF")
    if target is None:
        _replace(root, "CTF", [fresh])
        return
    for param in fresh.findall("Param"):
        name = param.get("Name")
        current = target.find(f"Param[@Name='{name}']")
        if current is None:
            target.append(param)
        else:
            current.set("Value", param.get("Value", ""))


def save_meta(movie: "Movie", xml_path: str) -> None:
    """
    Save metadata to XML file.

    Args:
        movie: Movie instance to save
        xml_path: Path to XML file
    """
    Path(xml_path).parent.mkdir(parents=True, exist_ok=True)

    document: Optional[bytes] = getattr(movie, "_xml_document", None)
    root = etree.fromstring(document) if document else etree.Element("Movie")

    root.set("DataDirectory", movie.data_directory_name if movie.data_directory_name else "")
    root.set("UnselectFilter", str(movie.unselect_filter))
    root.set("UnselectManual", "null" if movie.unselect_manual is None else str(movie.unselect_manual))
    root.set("CTFResolutionEstimate", f"{movie.ctf_resolution_estimate:.9g}")
    root.set("MeanFrameMovement", f"{movie.mean_frame_movement:.9g}")
    root.set("MaskPercentage", f"{movie.mask_percentage:.9g}")
    root.set("Bfactor", f"{movie.global_bfactor:.9g}")
    root.set("Weight", f"{movie.global_weight:.9g}")

    # Warp Matrix2 serializes columns: M11, M21, M12, M22.
    mag = movie.magnification_correction
    root.set("MagnificationCorrection", f"{mag[0,0]:.9g}, {mag[1,0]:.9g}, {mag[0,1]:.9g}, {mag[1,1]:.9g}")

    _merge_ctf(root, movie.ctf)

    for tag, field in _GRIDS:
        _replace(root, tag, [_grid_element(tag, getattr(movie, field))])

    _replace(root, "PyramidShiftX", [_grid_element("PyramidShiftX", g) for g in movie.pyramid_shift_x])
    _replace(root, "PyramidShiftY", [_grid_element("PyramidShiftY", g) for g in movie.pyramid_shift_y])

    beam_nodes = root.findall(BEAM_REFINEMENT)
    if len(beam_nodes) > 1:
        raise ValueError("multiple Beam Refinement extensions in one movie metadata file")
    if movie.beam_refinement is None:
        for node in beam_nodes:
            root.remove(node)
    else:
        node = write_beam_refinement(beam_nodes[0] if beam_nodes else None, movie.beam_refinement)
        if not beam_nodes:
            root.append(node)

    etree.indent(root, space="  ")
    etree.ElementTree(root).write(
        xml_path,
        pretty_print=True,
        xml_declaration=True,
        encoding="utf-8",
    )
    movie._xml_document = etree.tostring(root)
