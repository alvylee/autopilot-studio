"""Offline OCR recognition engine powered by RapidOCR (ONNX Runtime) with graceful fallback."""

from __future__ import annotations

import re
from typing import Optional

import numpy as np

from autopilot.models import MatchResult, Rect


class OCREngine:
    """Lazy-loaded offline Chinese/English OCR engine."""

    def __init__(self) -> None:
        self._engine = None
        self._backend_name = "uninitialized"
        self._init_error: Optional[str] = None

    @property
    def backend_name(self) -> str:
        if self._backend_name == "uninitialized":
            self._ensure_initialized()
        return self._backend_name

    @property
    def is_available(self) -> bool:
        self._ensure_initialized()
        return self._engine is not None

    def _ensure_initialized(self) -> None:
        if self._backend_name != "uninitialized":
            return
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            try:
                self._engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
            except TypeError:
                self._engine = RapidOCR()
            self._backend_name = "rapidocr-onnxruntime"
            return
        except Exception as exc:
            self._init_error = str(exc)

        try:
            import pytesseract  # type: ignore

            self._engine = pytesseract
            self._backend_name = "pytesseract"
            return
        except Exception as exc:
            self._init_error = f"{self._init_error}; {exc}"
            self._backend_name = "unavailable"
            self._engine = None

    def recognize(
        self,
        screen: np.ndarray,
        roi: Optional[Rect] = None,
        min_confidence: float = 0.45,
    ) -> list[MatchResult]:
        """Run OCR over screen (or ROI) and return detected text boxes in screen coordinates."""
        self._ensure_initialized()
        if self._engine is None:
            raise RuntimeError(
                f"OCR 引擎不可用，请安装 rapidocr-onnxruntime: {self._init_error}"
            )

        h, w = screen.shape[:2]
        if roi is not None:
            if roi.x >= w or roi.y >= h or roi.x2 <= 0 or roi.y2 <= 0:
                return []
            ox = max(0, roi.x)
            oy = max(0, roi.y)
            x2 = min(w, roi.x2)
            y2 = min(h, roi.y2)
            if (x2 - ox) < 8 or (y2 - oy) < 8:
                return []
            crop = screen[oy:y2, ox:x2]
        else:
            ox, oy = 0, 0
            crop = screen

        results: list[MatchResult] = []
        if self._backend_name == "rapidocr-onnxruntime":
            raw_res, _ = self._engine(crop)
            if not raw_res:
                return []
            for item in raw_res:
                box, text, score = item[0], str(item[1]), float(item[2])
                if score < min_confidence:
                    continue
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                rect = Rect.from_bounds(
                    ox + int(min(xs)),
                    oy + int(min(ys)),
                    ox + int(max(xs)),
                    oy + int(max(ys)),
                )
                results.append(
                    MatchResult(
                        found=True,
                        rect=rect,
                        confidence=score,
                        label=text,
                        text=text,
                    )
                )
            return results

        if self._backend_name == "pytesseract":
            import cv2

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            data = self._engine.image_to_data(rgb, output_type=self._engine.Output.DICT)
            n = len(data["text"])
            for i in range(n):
                txt = str(data["text"][i]).strip()
                conf = float(data["conf"][i]) / 100.0 if str(data["conf"][i]) != "-1" else 0.0
                if not txt or conf < min_confidence:
                    continue
                rect = Rect(
                    ox + int(data["left"][i]),
                    oy + int(data["top"][i]),
                    int(data["width"][i]),
                    int(data["height"][i]),
                )
                results.append(
                    MatchResult(found=True, rect=rect, confidence=conf, label=txt, text=txt)
                )
            return results

        return []

    def find_text(
        self,
        screen: np.ndarray,
        query: str,
        roi: Optional[Rect] = None,
        match_mode: str = "contains",  # "contains" | "exact" | "regex"
        case_sensitive: bool = False,
        min_confidence: float = 0.45,
    ) -> MatchResult:
        """Search recognized OCR lines for `query` and return the highest-confidence match."""
        items = self.recognize(screen, roi=roi, min_confidence=min_confidence)
        if not query:
            return MatchResult(found=False, label="")

        target = query if case_sensitive else query.lower()
        flags = 0 if case_sensitive else re.IGNORECASE

        best: Optional[MatchResult] = None
        for item in items:
            candidate = item.text if case_sensitive else item.text.lower()
            matched = False
            if match_mode == "exact":
                matched = candidate.strip() == target.strip()
            elif match_mode == "regex":
                matched = re.search(query, item.text, flags=flags) is not None
            else:
                matched = target in candidate

            if matched and (best is None or item.confidence > best.confidence):
                best = item

        if best is not None:
            return best
        return MatchResult(found=False, confidence=0.0, label=query, text="")


_DEFAULT_OCR_ENGINE: Optional[OCREngine] = None


def get_ocr_engine() -> OCREngine:
    global _DEFAULT_OCR_ENGINE
    if _DEFAULT_OCR_ENGINE is None:
        _DEFAULT_OCR_ENGINE = OCREngine()
    return _DEFAULT_OCR_ENGINE
