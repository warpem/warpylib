"""Warp frame-series ``.settings`` files.

Only the parameters that determine how raw movies are read and interpreted are
parsed: data and processing locations, pixel size, gain and defect handling,
dose and EER grouping, and the microscope constants. Warp stores two of them
with sign conventions that change their meaning:

* ``DosePerAngstromFrame`` is the dose per frame when positive and minus the
  total exposure when negative (WarpTools always writes the negative form).
* ``EERGroupFrames`` is the number of raw EER frames per group when positive and
  minus the number of groups when negative (WarpTools writes the negative form).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from lxml import etree


def _params(section: Optional[etree._Element]) -> Dict[str, str]:
    if section is None:
        return {}
    return {
        node.get("Name"): node.get("Value", "")
        for node in section.findall("Param")
        if node.get("Name") is not None
    }


def _bool(value: Optional[str], default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() == "true"


def _float(value: Optional[str], default: float) -> float:
    return default if value is None or value == "" else float(value)


def _int(value: Optional[str], default: int) -> int:
    return default if value is None or value == "" else int(float(value))


@dataclass(frozen=True)
class FrameSeriesSettings:
    """Movie import parameters from a Warp ``.settings`` file."""

    path: str
    data_folder: str
    processing_folder: str
    extension: str
    pixel_size: float
    bin_times: float
    dose_per_angstrom_frame: float
    eer_group_frames: int
    correct_gain: bool
    gain_path: str
    gain_flip_x: bool
    gain_flip_y: bool
    gain_transpose: bool
    correct_defects: bool
    defects_path: str
    voltage_kv: float
    cs_mm: float
    amplitude_contrast: float

    @classmethod
    def load(cls, path: str) -> "FrameSeriesSettings":
        root = etree.parse(str(path)).getroot()
        if root.tag != "Settings":
            raise ValueError(f"{path}: not a Warp settings file (root element {root.tag!r})")
        imp = _params(root.find("Import"))
        ctf = _params(root.find("CTF"))
        if "PixelSize" not in imp:
            raise ValueError(f"{path}: the Import section has no PixelSize")
        base = Path(path).resolve().parent

        def resolve(value: str) -> str:
            if not value:
                return ""
            candidate = Path(value)
            return str(candidate if candidate.is_absolute() else (base / candidate))

        return cls(
            path=str(Path(path).resolve()),
            data_folder=resolve(imp.get("DataFolder", "")),
            processing_folder=resolve(imp.get("ProcessingFolder", "")),
            extension=imp.get("Extension", ""),
            pixel_size=_float(imp.get("PixelSize"), 1.0),
            bin_times=_float(imp.get("BinTimes"), 0.0),
            dose_per_angstrom_frame=_float(imp.get("DosePerAngstromFrame"), 0.0),
            eer_group_frames=_int(imp.get("EERGroupFrames"), 10),
            correct_gain=_bool(imp.get("CorrectGain"), default=bool(imp.get("GainPath"))),
            gain_path=resolve(imp.get("GainPath", "")),
            gain_flip_x=_bool(imp.get("GainFlipX")),
            gain_flip_y=_bool(imp.get("GainFlipY")),
            gain_transpose=_bool(imp.get("GainTranspose")),
            correct_defects=_bool(imp.get("CorrectDefects"), default=bool(imp.get("DefectsPath"))),
            defects_path=resolve(imp.get("DefectsPath", "")),
            voltage_kv=_float(ctf.get("Voltage"), 300.0),
            cs_mm=_float(ctf.get("Cs"), 2.7),
            amplitude_contrast=_float(ctf.get("Amplitude"), 0.07),
        )

    def total_exposure(self, n_frames: int) -> float:
        """Total exposure in e-/A^2 for a movie of ``n_frames`` (grouped) frames."""
        if self.dose_per_angstrom_frame < 0:
            return -self.dose_per_angstrom_frame
        return self.dose_per_angstrom_frame * n_frames

    def dose_per_frame(self, n_frames: int) -> float:
        """Exposure per (grouped) frame in e-/A^2."""
        if n_frames < 1:
            raise ValueError("n_frames must be positive")
        return self.total_exposure(n_frames) / n_frames

    def eer_grouping(self, n_raw_frames: int, n_groups: Optional[int] = None) -> Tuple[int, int]:
        """Raw frames per group and number of groups, as Warp groups an EER movie.

        A requested number of groups ``N`` (``n_groups``, which overrides the
        settings, or a negative ``EERGroupFrames``) sets ``n_raw // N`` frames
        per group. Warp then forms ``n_raw // frames_per_group`` groups, which
        can exceed ``N``, and discards the remaining raw frames at the end of
        the exposure.
        """
        if n_raw_frames < 1:
            raise ValueError("an EER movie needs at least one raw frame")
        if n_groups is not None:
            if n_groups < 1:
                raise ValueError("the number of EER groups must be positive")
            per_group = n_raw_frames // n_groups
        elif self.eer_group_frames > 0:
            per_group = self.eer_group_frames
            n_groups = n_raw_frames // per_group
        elif self.eer_group_frames < 0:
            n_groups = -self.eer_group_frames
            per_group = n_raw_frames // n_groups
        else:
            raise ValueError("EERGroupFrames of 0 does not define a grouping")
        if per_group < 1 or n_groups < 1:
            raise ValueError(
                f"{n_raw_frames} raw EER frames cannot form {n_groups} groups"
            )
        return per_group, n_raw_frames // per_group

    def xml_path(self, movie_path: str, metadata_dir: Optional[str] = None) -> str:
        """Warp's metadata file for a movie: ``<processing>/<root>.xml``."""
        folder = metadata_dir if metadata_dir is not None else self.processing_folder
        return str(Path(folder) / (Path(movie_path).stem + ".xml"))
