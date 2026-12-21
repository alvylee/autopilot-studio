"""Android UIAutomator XML hierarchy parser and element locator."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Iterable

from autopilot.models import MatchResult, Rect, UIElement

_BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


def parse_bounds(bounds_str: str) -> Rect:
    """Parse Android bounds string like '[60,140][280,220]' into a Rect."""
    match = _BOUNDS_RE.search(bounds_str or "")
    if not match:
        return Rect(0, 0, 0, 0)
    x1, y1, x2, y2 = (int(g) for g in match.groups())
    return Rect.from_bounds(x1, y1, x2, y2)


def parse_ui_hierarchy(xml_str: str) -> list[UIElement]:
    """Parse Android UIAutomator XML string into a flat list of UIElement objects."""
    if not xml_str or not xml_str.strip():
        return []
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return []

    elements: list[UIElement] = []
    for node in root.iter("node"):
        attrib = node.attrib
        bounds = parse_bounds(attrib.get("bounds", ""))
        if bounds.w <= 0 or bounds.h <= 0:
            continue
        elements.append(
            UIElement(
                text=attrib.get("text", ""),
                resource_id=attrib.get("resource-id", ""),
                content_desc=attrib.get("content-desc", ""),
                class_name=attrib.get("class", ""),
                package=attrib.get("package", ""),
                bounds=bounds,
                clickable=attrib.get("clickable", "false").lower() == "true",
                enabled=attrib.get("enabled", "true").lower() == "true",
                checked=attrib.get("checked", "false").lower() == "true",
                index=int(attrib.get("index", "0") or 0),
            )
        )
    return elements


def find_ui_element(
    elements: Iterable[UIElement],
    text: str = "",
    text_contains: str = "",
    resource_id: str = "",
    content_desc: str = "",
    class_name: str = "",
    clickable_only: bool = False,
) -> MatchResult:
    """Locate the first UIElement matching all specified non-empty criteria."""
    for elem in elements:
        if clickable_only and not elem.clickable:
            continue
        if text and elem.text != text:
            continue
        if text_contains and text_contains.lower() not in elem.text.lower():
            continue
        if resource_id and resource_id not in elem.resource_id:
            continue
        if content_desc and content_desc.lower() not in elem.content_desc.lower():
            continue
        if class_name and class_name not in elem.class_name:
            continue

        # Require at least one selector to be set (or clickable_only)
        if not any([text, text_contains, resource_id, content_desc, class_name, clickable_only]):
            continue

        return MatchResult(
            found=True,
            rect=elem.bounds,
            confidence=1.0,
            label=elem.display_label,
            text=elem.text,
            extra={
                "resource_id": elem.resource_id,
                "content_desc": elem.content_desc,
                "class_name": elem.class_name,
            },
        )

    summary = text or text_contains or resource_id or content_desc or class_name or "UIElement"
    return MatchResult(found=False, confidence=0.0, label=summary)
