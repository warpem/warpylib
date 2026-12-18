"""Movie XML keeps everything warpylib does not model; settings follow Warp's sign rules."""

import json

import pytest
import torch
from lxml import etree

from warpylib import CubicGrid, FrameSeriesSettings, Movie

NS = "urn:beam:refinement:1"

WARP_XML = """<?xml version="1.0" encoding="utf-8"?>
<Movie DataDirectory="" UnselectFilter="False" UnselectManual="null" CTFResolutionEstimate="3.5"
       MeanFrameMovement="1.2" MaskPercentage="-1" Bfactor="0" Weight="1"
       MagnificationCorrection="1, 0, 0, 1" ProcessingStatus="Processed">
  <OptionsCTF><Param Name="Window" Value="512" /></OptionsCTF>
  <PS1D>0|1;0.5|2</PS1D>
  <CTF>
    <Param Name="Defocus" Value="1.5" />
    <Param Name="Voltage" Value="300" />
    <Param Name="FutureParam" Value="keep me" />
  </CTF>
  <GridCTF Width="1" Height="1" Depth="1" MarginX="0" MarginY="0" MarginZ="0">
    <Node X="0" Y="0" Z="0" Value="1.5" />
  </GridCTF>
  <OptionsMovement><Param Name="Bfactor" Value="-500" /></OptionsMovement>
  <GridMovementX Width="1" Height="1" Depth="3" MarginX="0" MarginY="0" MarginZ="0">
    <Node X="0" Y="0" Z="0" Value="1" /><Node X="0" Y="0" Z="1" Value="0" /><Node X="0" Y="0" Z="2" Value="-1" />
  </GridMovementX>
  <PyramidShiftX Width="2" Height="2" Depth="2" MarginX="0" MarginY="0" MarginZ="0" />
  <PyramidShiftX Width="4" Height="4" Depth="1" MarginX="0" MarginY="0" MarginZ="0" />
  <OptionsMovieExport><Param Name="DoAverage" Value="True" /></OptionsMovieExport>
  <other:Record xmlns:other="urn:other:metadata" keep="yes">opaque</other:Record>
</Movie>
"""


def test_movie_save_keeps_unmodeled_warp_content(tmp_path):
    path = tmp_path / "movie.xml"
    path.write_text(WARP_XML)
    movie = Movie()
    movie.load_meta(str(path), strict=True)
    assert movie.ctf.defocus == pytest.approx(1.5)
    assert [g.dimensions for g in movie.pyramid_shift_x] == [(2, 2, 2), (4, 4, 1)]
    torch.testing.assert_close(movie.grid_movement_x.values, torch.tensor([1.0, 0.0, -1.0]))

    movie.pyramid_shift_x = [CubicGrid((3, 2, 4), torch.arange(24, dtype=torch.float32))]
    movie.pyramid_shift_y = [CubicGrid((3, 2, 4))]
    movie.grid_dose_weights = CubicGrid((1, 1, 3), torch.tensor([1.0, 0.9, 0.8]))
    movie.ctf.defocus = 2.0
    movie.beam_refinement = {"attributes": {"schemaVersion": "1"}, "calibration": {"groups": 3}}
    out = tmp_path / "out" / "movie.xml"
    movie.save_meta(str(out))

    root = etree.parse(str(out)).getroot()
    assert root.get("ProcessingStatus") == "Processed"
    for tag in ("OptionsCTF", "PS1D", "OptionsMovement", "OptionsMovieExport"):
        assert root.find(tag) is not None, tag
    assert root.find("PS1D").text == "0|1;0.5|2"
    assert root.find("CTF/Param[@Name='FutureParam']").get("Value") == "keep me"
    assert float(root.find("CTF/Param[@Name='Defocus']").get("Value")) == pytest.approx(2.0)
    assert root.find("{urn:other:metadata}Record").get("keep") == "yes"
    pyramids = root.findall("PyramidShiftX")
    assert len(pyramids) == 1 and pyramids[0].get("Width") == "3"
    # Replaced elements stay where Warp put them.
    tags = [child.tag for child in root if isinstance(child.tag, str)]
    assert tags.index("PyramidShiftX") < tags.index("OptionsMovieExport")

    again = Movie()
    again.load_meta(str(out), strict=True)
    torch.testing.assert_close(again.pyramid_shift_x[0].values, torch.arange(24, dtype=torch.float32))
    torch.testing.assert_close(again.grid_dose_weights.values, torch.tensor([1.0, 0.9, 0.8]))
    assert again.beam_refinement == movie.beam_refinement

    again.beam_refinement = None
    again.save_meta(str(out))
    assert etree.parse(str(out)).getroot().find(f"{{{NS}}}Refinement") is None


def test_strict_movie_loading_raises():
    with pytest.raises(FileNotFoundError):
        Movie().load_meta("/nonexistent/movie.xml", strict=True)


def test_invalid_movie_calibration_fails_strict_loading(tmp_path):
    path = tmp_path / "bad.xml"
    path.write_text(f'<Movie xmlns:beam="{NS}"><beam:Refinement>'
                    "<beam:Calibration>[1, 2]</beam:Calibration></beam:Refinement></Movie>")
    with pytest.raises(ValueError, match="Calibration JSON must be an object"):
        Movie().load_meta(str(path), strict=True)


SETTINGS = """<?xml version="1.0" encoding="utf-8"?>
<Settings>
  <Import>
    <Param Name="DataFolder" Value="raw" />
    <Param Name="ProcessingFolder" Value="/abs/warp" />
    <Param Name="CorrectGain" Value="True" />
    <Param Name="GainPath" Value="gain.gain" />
    <Param Name="GainFlipX" Value="True" />
    <Param Name="GainFlipY" Value="False" />
    <Param Name="GainTranspose" Value="True" />
    <Param Name="DosePerAngstromFrame" Value="-44" />
    <Param Name="PixelSize" Value="0.731" />
    <Param Name="EERGroupFrames" Value="-40" />
    <Param Name="Extension" Value="*.eer" />
  </Import>
  <CTF><Param Name="Voltage" Value="300" /><Param Name="Cs" Value="2.7" /></CTF>
</Settings>
"""


def test_settings_follow_warp_sign_conventions(tmp_path):
    path = tmp_path / "fs.settings"
    path.write_text(SETTINGS)
    settings = FrameSeriesSettings.load(str(path))
    assert settings.data_folder == str((tmp_path / "raw").resolve())
    assert settings.processing_folder == "/abs/warp"
    assert settings.gain_path == str((tmp_path / "gain.gain").resolve())
    assert (settings.gain_flip_x, settings.gain_flip_y, settings.gain_transpose) == (True, False, True)
    assert settings.pixel_size == pytest.approx(0.731)
    # Negative dose is total exposure, whatever the frame count.
    assert settings.total_exposure(40) == pytest.approx(44)
    assert settings.dose_per_frame(80) == pytest.approx(0.55)
    # Negative EER grouping is the group count; Warp drops the remainder.
    assert settings.eer_grouping(1001) == (25, 40)
    assert settings.eer_grouping(1001, n_groups=80) == (12, 83)
    # Warp's integer arithmetic can yield more groups than requested.
    assert settings.eer_grouping(1199) == (29, 41)
    assert settings.xml_path("/data/raw/movie_EER.eer") == "/abs/warp/movie_EER.xml"


def test_positive_warp_conventions(tmp_path):
    path = tmp_path / "fs.settings"
    path.write_text(SETTINGS.replace('"-44"', '"1.1"').replace('"-40"', '"20"'))
    settings = FrameSeriesSettings.load(str(path))
    assert settings.total_exposure(40) == pytest.approx(44)
    assert settings.eer_grouping(1001) == (20, 50)
