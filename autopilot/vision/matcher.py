"""OpenCV template matching with Unicode path support, ROI cropping, multi-scale, and NMS."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from autopilot.models import MatchResult, Rect


def load_image_unicode(path: str | os.PathLike[str]) -> np.ndarray:
    """Load an image safely even when the Windows file path contains non-ASCII/Chinese characters."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"模板图片不存在: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片文件: {p}")
    return img


def save_image_unicode(path: str | os.PathLike[str], image: np.ndarray) -> Path:
    """Save an image to a path that may contain non-ASCII/Chinese characters."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"图片编码失败: {p}")
    encoded.tofile(str(p))
    return p


def _crop_roi(screen: np.ndarray, roi: Optional[Rect]) -> tuple[np.ndarray, int, int]:
    if roi is None:
        return screen, 0, 0
    h, w = screen.shape[:2]
    x1 = max(0, min(w - 1, roi.x))
    y1 = max(0, min(h - 1, roi.y))
    x2 = max(x1 + 1, min(w, roi.x2))
    y2 = max(y1 + 1, min(h, roi.y2))
    return screen[y1:y2, x1:x2], x1, y1


def _compute_iou(a: Rect, b: Rect) -> float:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a.w * a.h + b.w * b.h - inter
    return inter / float(union) if union > 0 else 0.0


def find_template(
    screen: np.ndarray,
    template: np.ndarray | str | os.PathLike[str],
    threshold: float = 0.80,
    roi: Optional[Rect] = None,
    grayscale: bool = False,
    multi_scale: bool = False,
    scales: Sequence[float] = (0.75, 0.85, 0.92, 1.0, 1.08, 1.15, 1.25),
) -> MatchResult:
    """Locate the best occurrence of template inside screen (or ROI)."""
    tpl = load_image_unicode(template) if isinstance(template, (str, os.PathLike)) else template
    label = Path(template).name if isinstance(template, (str, os.PathLike)) else "template"

    search_img, ox, oy = _crop_roi(screen, roi)

    if grayscale:
        search_proc = cv2.cvtColor(search_img, cv2.COLOR_BGR2GRAY) if search_img.ndim == 3 else search_img
        tpl_proc = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY) if tpl.ndim == 3 else tpl
    else:
        search_proc = search_img
        tpl_proc = tpl

    sh, sw = search_proc.shape[:2]
    scale_list = list(scales) if multi_scale else [1.0]

    best_score = -1.0
    best_rect: Optional[Rect] = None
    best_scale = 1.0

    for scale in scale_list:
        if abs(scale - 1.0) < 1e-6:
            scaled_tpl = tpl_proc
        else:
            nw = max(4, int(round(tpl_proc.shape[1] * scale)))
            nh = max(4, int(round(tpl_proc.shape[0] * scale)))
            scaled_tpl = cv2.resize(tpl_proc, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

        th, tw = scaled_tpl.shape[:2]
        if th > sh or tw > sw:
            continue

        res = cv2.matchTemplate(search_proc, scaled_tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) > best_score:
            best_score = float(max_val)
            best_rect = Rect(ox + int(max_loc[0]), oy + int(max_loc[1]), tw, th)
            best_scale = float(scale)

    if best_rect is not None and best_score >= threshold:
        return MatchResult(
            found=True,
            rect=best_rect,
            confidence=best_score,
            label=label,
            extra={"scale": best_scale},
        )
    return MatchResult(
        found=False,
        rect=best_rect,
        confidence=max(0.0, best_score),
        label=label,
        extra={"scale": best_scale},
    )


def find_all_templates(
    screen: np.ndarray,
    template: np.ndarray | str | os.PathLike[str],
    threshold: float = 0.80,
    roi: Optional[Rect] = None,
    grayscale: bool = False,
    max_results: int = 20,
    iou_threshold: float = 0.4,
) -> list[MatchResult]:
    """Find multiple non-overlapping occurrences of template using NMS."""
    tpl = load_image_unicode(template) if isinstance(template, (str, os.PathLike)) else template
    label = Path(template).name if isinstance(template, (str, os.PathLike)) else "template"

    search_img, ox, oy = _crop_roi(screen, roi)
    if grayscale:
        search_proc = cv2.cvtColor(search_img, cv2.COLOR_BGR2GRAY) if search_img.ndim == 3 else search_img
        tpl_proc = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY) if tpl.ndim == 3 else tpl
    else:
        search_proc = search_img
        tpl_proc = tpl

    th, tw = tpl_proc.shape[:2]
    sh, sw = search_proc.shape[:2]
    if th > sh or tw > sw:
        return []

    res = cv2.matchTemplate(search_proc, tpl_proc, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= threshold)
    if len(xs) == 0:
        return []

    scores = res[ys, xs]
    order = np.argsort(scores)[::-1]

    selected: list[MatchResult] = []
    for idx in order:
        cand_rect = Rect(ox + int(xs[idx]), oy + int(ys[idx]), tw, th)
        if any(_compute_iou(cand_rect, prev.rect) > iou_threshold for prev in selected if prev.rect):
            continue
        selected.append(
            MatchResult(
                found=True,
                rect=cand_rect,
                confidence=float(scores[idx]),
                label=label,
            )
        )
        if len(selected) >= max_results:
            break
    return selected
