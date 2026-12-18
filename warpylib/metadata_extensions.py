"""Beam's namespaced extension inside Warp metadata files.

Warp ignores elements it does not know, so Beam stores its own calibration in a
``{urn:beam:refinement:1}Refinement`` element: free-form attributes plus one
``Calibration`` child holding a JSON object. Movies and tilt series share these
rules.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from lxml import etree

BEAM_NAMESPACE = "urn:beam:refinement:1"
BEAM_REFINEMENT = f"{{{BEAM_NAMESPACE}}}Refinement"
BEAM_CALIBRATION = f"{{{BEAM_NAMESPACE}}}Calibration"


def namespaced_children(root: etree._Element) -> List[etree._Element]:
    """Direct children that carry an XML namespace (extensions, not Warp elements)."""
    return [
        child
        for child in root
        if isinstance(child.tag, str) and etree.QName(child).namespace is not None
    ]


def read_beam_refinement(root: etree._Element, kind: str) -> Optional[Dict[str, Any]]:
    """Parse the Beam extension of a metadata root, or None when absent."""
    nodes = root.findall(BEAM_REFINEMENT)
    if len(nodes) > 1:
        raise ValueError(f"multiple Beam Refinement extensions in one {kind} metadata file")
    if not nodes:
        return None
    node = nodes[0]
    calibration_nodes = node.findall(BEAM_CALIBRATION)
    if len(calibration_nodes) > 1:
        raise ValueError("multiple Beam Calibration elements in one refinement extension")
    calibration = None
    if calibration_nodes and calibration_nodes[0].text:
        calibration = json.loads(calibration_nodes[0].text)
        if not isinstance(calibration, dict):
            raise ValueError("Beam Calibration JSON must be an object")
        # Reject NaN/Infinity, which json.loads otherwise accepts as extensions.
        json.dumps(calibration, allow_nan=False)
    return {"attributes": dict(node.attrib), "calibration": calibration}


def write_beam_refinement(
    node: Optional[etree._Element], value: Dict[str, Any]
) -> etree._Element:
    """Update (or create) a Refinement node from parsed Beam fields.

    Children other than ``Calibration`` are kept, so newer Beam content survives
    an older reader's round trip.
    """
    if node is None:
        node = etree.Element(BEAM_REFINEMENT, nsmap={"beam": BEAM_NAMESPACE})
    node.attrib.clear()
    node.attrib.update({str(k): str(v) for k, v in value["attributes"].items()})
    calibration_nodes = node.findall(BEAM_CALIBRATION)
    if len(calibration_nodes) > 1:
        raise ValueError("multiple Beam Calibration elements in one refinement extension")
    calibration = value.get("calibration")
    if calibration is not None:
        if not isinstance(calibration, dict):
            raise ValueError("Beam Calibration JSON must be an object")
        calibration_node = (
            calibration_nodes[0]
            if calibration_nodes
            else etree.SubElement(node, BEAM_CALIBRATION)
        )
        calibration_node.text = json.dumps(calibration, sort_keys=True, allow_nan=False)
    elif calibration_nodes:
        node.remove(calibration_nodes[0])
    return node
