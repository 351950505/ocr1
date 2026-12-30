# -*- coding: utf-8 -*-
"""Isolated PP-StructureV3 worker for the optional document-layout OCR pass."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "ppstructure-runtime"
MAX_INFERENCE_LONG_SIDE = 1700


def _runtime_ready() -> bool:
    return (RUNTIME / "paddleocr").is_dir() and (RUNTIME / "paddle").is_dir()


def _plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _box(points: Any) -> list[float] | None:
    points = _plain(points)
    if not isinstance(points, list) or not points:
        return None
    if len(points) == 4 and all(isinstance(value, (int, float)) for value in points):
        x0, y0, x1, y1 = (float(value) for value in points)
        return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    coordinates = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            coordinates.append((float(point[0]), float(point[1])))
        except (TypeError, ValueError):
            continue
    if not coordinates:
        return None
    return [
        min(point[0] for point in coordinates),
        min(point[1] for point in coordinates),
        max(point[0] for point in coordinates),
        max(point[1] for point in coordinates),
    ]


def _prepare_inference_image(
    image_path: Path, work_dir: Path, page_number: int
) -> tuple[Path, float, float]:
    from PIL import Image

    with Image.open(image_path) as source:
        original_width, original_height = source.size
        long_side = max(original_width, original_height)
        if long_side <= MAX_INFERENCE_LONG_SIDE:
            return image_path, 1.0, 1.0

        resized = source.convert("RGB")
        resized.thumbnail(
            (MAX_INFERENCE_LONG_SIDE, MAX_INFERENCE_LONG_SIDE),
            Image.Resampling.LANCZOS,
        )
        output_path = work_dir / f"page-{page_number}.png"
        resized.save(output_path, format="PNG")
        return (
            output_path,
            original_width / resized.width,
            original_height / resized.height,
        )


def _extract_result(
    result: Any, lang: str, scale_x: float = 1.0, scale_y: float = 1.0
) -> dict[str, Any]:
    serialized = result.json
    data = (
        serialized.get("res")
        if isinstance(serialized, dict) and isinstance(serialized.get("res"), dict)
        else serialized
    )
    if not isinstance(data, dict):
        raise ValueError("PP-StructureV3 returned a non-object result")

    overall = data.get("overall_ocr_res") or {}
    texts = overall.get("rec_texts") or []
    polygons = (
        overall.get("rec_polys")
        or overall.get("dt_polys")
        or overall.get("rec_boxes")
        or []
    )
    scores = overall.get("rec_scores") or []
    ocr_lines = []
    for index, text in enumerate(texts):
        text = str(text or "").strip()
        if not text or index >= len(polygons):
            continue
        bbox = _box(polygons[index])
        if bbox is None:
            continue
        bbox = [
            bbox[0] * scale_x,
            bbox[1] * scale_y,
            bbox[2] * scale_x,
            bbox[3] * scale_y,
        ]
        score = 0.0
        if index < len(scores):
            try:
                score = float(scores[index])
            except (TypeError, ValueError):
                score = 0.0
        ocr_lines.append({
            "text": text,
            "x0": bbox[0],
            "y0": bbox[1],
            "x1": bbox[2],
            "y1": bbox[3],
            "conf": score,
        })

    tables = []
    for block in data.get("parsing_res_list") or []:
        if not isinstance(block, dict) or "table" not in str(block.get("block_label", "")).lower():
            continue
        bbox = _box(block.get("block_bbox"))
        content = block.get("block_content")
        if bbox is None or not isinstance(content, str) or not content.strip():
            continue
        tables.append(
            {
                "bbox": [
                    bbox[0] * scale_x,
                    bbox[1] * scale_y,
                    bbox[2] * scale_x,
                    bbox[3] * scale_y,
                ],
                "html": content,
            }
        )

    if not tables:
        for table in data.get("table_res_list") or []:
            if not isinstance(table, dict):
                continue
            content = table.get("pred_html")
            cell_boxes = table.get("cell_box_list") or []
            boxes = [box for box in (_box(cell) for cell in cell_boxes) if box]
            if not boxes or not isinstance(content, str) or not content.strip():
                continue
            bbox = [
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            ]
            tables.append(
                {
                    "bbox": [
                        bbox[0] * scale_x,
                        bbox[1] * scale_y,
                        bbox[2] * scale_x,
                        bbox[3] * scale_y,
                    ],
                    "html": content,
                }
            )

    return {"lang": lang, "ocrLines": ocr_lines, "tables": tables}


def _predict(manifest_path: Path, output_path: Path, lang: str) -> None:
    if not _runtime_ready():
        raise RuntimeError("PP-StructureV3 is not installed. Run setup/install-ppstructure.bat.")

    sys.path.insert(0, str(RUNTIME))
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["FLAGS_use_mkldnn"] = "0"
    from paddleocr import PPStructureV3

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    pages = manifest.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Invalid page manifest")

    pipeline = PPStructureV3(
        lang=lang,
        device="cpu",
        cpu_threads=1,
        enable_mkldnn=False,
        enable_cinn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        use_seal_recognition=False,
        # The invoice parser already detects ruled tables and snaps OCR words
        # to their columns. Loading PP-Structure's region and table models adds
        # several CPU predictors and was the dominant cost on this two-core PC.
        # The normal scan review therefore focuses on layout and OCR lines.
        use_region_detection=False,
        use_table_recognition=False,
        use_formula_recognition=False,
        use_chart_recognition=False,
    )
    results: dict[str, Any] = {}
    work_dir = manifest_path.parent / "ppstructure-input"
    work_dir.mkdir(parents=True, exist_ok=True)
    for page in pages:
        page_number = int(page["page"])
        image_path = Path(page["path"])
        inference_path, scale_x, scale_y = _prepare_inference_image(
            image_path, work_dir, page_number
        )
        page_started = time.perf_counter()
        predictions = list(pipeline.predict(str(inference_path)))
        if not predictions:
            raise ValueError(f"PP-StructureV3 returned no result for page {page_number}")
        extracted = _extract_result(predictions[0], lang, scale_x, scale_y)
        extracted["ms"] = int((time.perf_counter() - page_started) * 1000)
        results[str(page_number)] = extracted

    output_path.write_text(
        json.dumps({"engine": "PP-StructureV3", "version": "3.8.0", "pages": results}, ensure_ascii=False),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--lang", choices=("it", "ch"), default="it")
    args = parser.parse_args(argv)

    if args.check:
        if not _runtime_ready():
            print("PP-StructureV3 尚未安装", file=sys.stderr)
            return 1
        sys.path.insert(0, str(RUNTIME))
        try:
            import paddle
            import paddleocr
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return 1
        print(json.dumps({"ok": True, "paddle": paddle.__version__, "paddleocr": paddleocr.__version__}))
        return 0

    if not args.manifest or not args.output:
        parser.error("--manifest and --output are required")
    try:
        _predict(Path(args.manifest), Path(args.output), args.lang)
        return 0
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
