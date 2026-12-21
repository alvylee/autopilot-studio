"""Hybrid recognition engines: OpenCV template matching, color matching, OCR, and Android UI tree."""

from autopilot.vision.matcher import (
    find_all_templates,
    find_template,
    load_image_unicode,
    save_image_unicode,
)
from autopilot.vision.color import (
    bgr_to_hex,
    check_color_at,
    find_color,
    find_multi_color,
    get_pixel_hex,
    hex_to_bgr,
)
from autopilot.vision.ocr import OCREngine, get_ocr_engine
from autopilot.vision.ui_tree import find_ui_element, parse_ui_hierarchy
from autopilot.vision.tutorial import find_motion_hotspot, find_tutorial_spotlight

__all__ = [
    "load_image_unicode",
    "save_image_unicode",
    "find_template",
    "find_all_templates",
    "bgr_to_hex",
    "hex_to_bgr",
    "get_pixel_hex",
    "check_color_at",
    "find_color",
    "find_multi_color",
    "OCREngine",
    "get_ocr_engine",
    "parse_ui_hierarchy",
    "find_ui_element",
    "find_tutorial_spotlight",
    "find_motion_hotspot",
]
