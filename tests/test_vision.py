"""Unit tests for OpenCV template matching, color matching, OCR, and Android UI tree parsing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from autopilot.drivers.mock_driver import MockDriver
from autopilot.models import ColorPoint, Rect
from autopilot.vision.color import check_color_at, find_color, find_multi_color, get_pixel_hex
from autopilot.vision.matcher import (
    find_all_templates,
    find_template,
    load_image_unicode,
    save_image_unicode,
)
from autopilot.vision.ocr import get_ocr_engine
from autopilot.vision.ui_tree import find_ui_element, parse_ui_hierarchy


def test_template_matching_exact_roi_multiscale_and_unicode(tmp_path: Path) -> None:
    driver = MockDriver()
    driver.connect()
    screen = driver.screenshot()

    # Crop the START BATTLE button (640, 390, 260, 96)
    tpl = screen[395:480, 645:895].copy()

    # Save and reload via a path containing Chinese characters (Windows compatibility check)
    cn_path = tmp_path / "模板目录" / "开始战斗按钮.png"
    save_image_unicode(cn_path, tpl)
    reloaded = load_image_unicode(cn_path)
    assert reloaded.shape == tpl.shape

    # Exact match
    res = find_template(screen, cn_path, threshold=0.90)
    assert res.found
    assert res.confidence >= 0.99
    assert res.rect is not None
    assert abs(res.rect.x - 645) <= 2 and abs(res.rect.y - 395) <= 2

    # ROI match
    res_roi = find_template(screen, tpl, threshold=0.90, roi=Rect(600, 360, 340, 150))
    assert res_roi.found
    assert res_roi.rect is not None
    assert abs(res_roi.rect.x - 645) <= 2

    # ROI miss (wrong region)
    res_miss = find_template(screen, tpl, threshold=0.85, roi=Rect(0, 0, 300, 200))
    assert not res_miss.found

    # Multi-scale match (shrink template to 85% and find it with multi_scale=True)
    small_tpl = cv2.resize(tpl, (int(tpl.shape[1] * 0.85), int(tpl.shape[0] * 0.85)))
    res_ms = find_template(screen, small_tpl, threshold=0.80, grayscale=True, multi_scale=True)
    assert res_ms.found
    assert res_ms.confidence >= 0.80


def test_find_all_templates_nms() -> None:
    canvas = np.zeros((300, 400, 3), dtype=np.uint8)
    patch = np.zeros((30, 30, 3), dtype=np.uint8)
    cv2.circle(patch, (15, 15), 11, (40, 200, 250), -1)
    cv2.rectangle(patch, (6, 6), (24, 24), (255, 255, 255), 2)

    positions = [(30, 40), (150, 80), (280, 190)]
    for x, y in positions:
        canvas[y : y + 30, x : x + 30] = patch

    matches = find_all_templates(canvas, patch, threshold=0.95)
    assert len(matches) == 3


def test_single_and_multi_point_color_matching() -> None:
    driver = MockDriver()
    driver.connect()
    screen = driver.screenshot()

    # Check green HP bar color around (450, 130) -> BGR(60, 210, 75) -> #4BD23C
    hp_hex = get_pixel_hex(screen, 450, 130)
    assert hp_hex == "#4BD23C"
    assert check_color_at(screen, 450, 130, "#4BD23C", tolerance=5)

    # Red notification dot on DAILY SIGN button
    res_single = find_color(screen, "#E53935", tolerance=15, roi=Rect(240, 130, 55, 45))
    assert res_single.found

    # Multi-point color match: red dot + neighbor pixels
    res_multi = find_multi_color(
        screen,
        anchor_hex="#E53935",
        offsets=[
            ColorPoint(dx=3, dy=0, color_hex="#E53935", tolerance=15),
            ColorPoint(dx=0, dy=3, color_hex="#E53935", tolerance=15),
        ],
        tolerance=15,
        roi=Rect(240, 130, 55, 45),
    )
    assert res_multi.found
    assert res_multi.center is not None


def test_ui_tree_parsing_and_query() -> None:
    driver = MockDriver()
    driver.connect()
    xml_str = driver.dump_ui_xml()
    assert xml_str is not None

    elements = parse_ui_hierarchy(xml_str)
    assert len(elements) >= 4

    res = find_ui_element(elements, resource_id="btn_signin", clickable_only=True)
    assert res.found
    assert res.text == "DAILY SIGN"
    assert res.center == (170, 180)

    res_by_text = find_ui_element(elements, text_contains="battle")
    assert res_by_text.found
    assert res_by_text.rect is not None
    assert res_by_text.rect.x == 640


def test_rapidocr_recognition_on_mock_screen() -> None:
    driver = MockDriver()
    driver.connect()
    # Navigate to battle scene where ULTIMATE SKILL button is visible
    driver.tap(770, 440)
    assert driver.scene == "battle"
    screen = driver.screenshot()

    ocr = get_ocr_engine()
    assert ocr.is_available
    res = ocr.find_text(screen, query="ULTIMATE", roi=Rect(600, 370, 340, 140), min_confidence=0.4)
    assert res.found
    assert "ULTIMATE" in res.text.upper()
    assert res.center is not None


def test_tutorial_spotlight_detector() -> None:
    from autopilot.vision.tutorial import find_tutorial_spotlight

    # 1. Dimmed tutorial overlay with one bright highlighted button at (620, 310, 180, 64)
    dim_screen = np.full((720, 1280, 3), 28, dtype=np.uint8)
    cv2.rectangle(dim_screen, (620, 310), (800, 374), (60, 210, 240), -1)
    cv2.rectangle(dim_screen, (620, 310), (800, 374), (255, 255, 255), 3)

    res = find_tutorial_spotlight(dim_screen)
    assert res.found
    assert res.center is not None
    assert abs(res.center[0] - 710) <= 5
    assert abs(res.center[1] - 342) <= 5

    # 2. Normal bright game screen (no dark tutorial overlay) -> should NOT trigger
    bright_screen = np.full((720, 1280, 3), 165, dtype=np.uint8)
    res_normal = find_tutorial_spotlight(bright_screen)
    assert not res_normal.found


def test_motion_hotspot_detector() -> None:
    from autopilot.vision.tutorial import find_motion_hotspot

    base = np.full((540, 960, 3), 50, dtype=np.uint8)
    cv2.rectangle(base, (100, 100), (860, 440), (70, 80, 95), -1)

    frame1 = base.copy()
    frame2 = base.copy()
    # Animated tutorial finger/arrow bouncing between y=250 and y=268 around x=440
    cv2.circle(frame1, (440, 250), 16, (50, 220, 255), -1)
    cv2.circle(frame2, (440, 268), 16, (50, 220, 255), -1)

    res = find_motion_hotspot(frame1, frame2)
    assert res.found
    assert res.center is not None
    assert abs(res.center[0] - 440) <= 15
    assert abs(res.center[1] - 259) <= 20

    # Identical static frames -> should NOT trigger
    assert not find_motion_hotspot(frame1, frame1.copy()).found



def test_ocr_engine_caps_rapidocr_threads_with_fallback(monkeypatch) -> None:
    import sys
    import types
    from autopilot.vision.ocr import OCREngine

    calls: list[dict] = []

    class _FakeRapidOCR:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    fake_mod = types.SimpleNamespace(RapidOCR=_FakeRapidOCR)
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_mod)

    eng = OCREngine()
    assert eng.is_available is True
    assert eng.backend_name == "rapidocr-onnxruntime"
    assert calls == [{"intra_op_num_threads": 2, "inter_op_num_threads": 1}]

    # Older RapidOCR without thread kwargs falls back cleanly
    fallback_calls: list[tuple] = []

    class _LegacyRapidOCR:
        def __init__(self):
            fallback_calls.append(())

    fake_legacy = types.SimpleNamespace(RapidOCR=_LegacyRapidOCR)
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_legacy)

    eng2 = OCREngine()
    assert eng2.is_available is True
    assert eng2.backend_name == "rapidocr-onnxruntime"
    assert len(fallback_calls) == 1
