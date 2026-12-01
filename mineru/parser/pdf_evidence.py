from __future__ import annotations

import re
from collections.abc import Iterator
from difflib import SequenceMatcher
from io import BytesIO
from typing import Any
from unicodedata import normalize

from docvortex.content.inline import inline_plain_text
from docvortex.document.pdf import PDFDocument
from loguru import logger
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pypdf.generic import Destination, DictionaryObject

from ..types import ListBlock, MiddleJson, PageFootnoteBlock, ParagraphTitleBlock, RefTextBlock, TextBlock

_SECTION_NUMBER = re.compile(r"^\s*[1-9][0-9]*(?:\s*\.\s*[1-9][0-9]*)*\.?\s+")
_NOTE_MARKER = re.compile(r"^\s*(?:\^\s*\{\s*([0-9]+)\s*\}|([0-9]+))(?:[.)])?\s+")
_REFERENCE_MARKER = re.compile(r"^\s*\[([0-9]+)\]\s+")
_STATEMENT_NAME = re.compile(r"^(remark|definition|lemma|proposition|theorem|corollary)\.(\d+)$", re.I)
_HIDDEN_ANNOTATION_FLAGS = 1 | 2 | 32
_LINK_CONTEXT = 8


def _apply_pdf_evidence(pdf_bytes: bytes, middle: MiddleJson) -> None:
    try:
        with BytesIO(pdf_bytes) as stream:
            reader = PdfReader(stream)
            destinations = reader.named_destinations
            if not reader.outline and not destinations:
                return
            with PDFDocument(pdf_bytes) as source:
                _apply_pdf_outline(reader, destinations, source, middle)
                if destinations:
                    links = _read_pdf_link_evidence(reader, destinations, source, middle)
                    if links:
                        middle.extensions["local_pdf_link_evidence"] = links
    except (OSError, PdfReadError, ValueError, TypeError, KeyError, IndexError) as exc:
        logger.debug("PDF outline and link evidence unavailable: {}", exc)


def _page_destinations(items: list[Any], depth: int = 2) -> Iterator[tuple[Destination, int]]:
    for item in items:
        if isinstance(item, Destination):
            yield item, min(depth, 6)
        elif isinstance(item, list):
            yield from _page_destinations(item, depth + 1)


def _apply_pdf_outline(
    reader: PdfReader, destinations: dict[str, Destination], source: PDFDocument, middle: MiddleJson
) -> None:
    pages = {page.page_idx: page for page in middle.pages}
    confirmed: set[tuple[int, int]] = set()
    outline_positions: dict[int, list[tuple[float, float]]] = {}
    for dest, depth in _page_destinations(reader.outline):
        position = _destination_position(reader, dest)
        if position is None or (page := pages.get(position[0])) is None:
            continue
        outline_positions.setdefault(page.page_idx, []).append(position[1:])
        expected = _heading_words(dest.title)
        candidates = []
        for i, block in enumerate(page.blocks):
            if not isinstance(block, (TextBlock, ParagraphTitleBlock)) or block.bbox is None:
                continue
            text = inline_plain_text(block.content)
            if isinstance(block, TextBlock) and (not _SECTION_NUMBER.match(text) or block.continues_prev):
                continue
            if _heading_gap(block.bbox, position[1:]) is None or not expected:
                continue
            words = _heading_words(text)
            if (words == expected and isinstance(block, ParagraphTitleBlock)) or _verify_numbered_heading(
                source, page.page_idx, block.bbox, text, words, expected
            ):
                candidates.append((i, block))
        if len(candidates) == 1:
            index, block = candidates[0]
            confirmed.add((page.page_idx, index))
            if isinstance(block, ParagraphTitleBlock) and block.level > 2:
                continue
            page.blocks[index] = ParagraphTitleBlock(
                type="paragraph_title",
                bbox=block.bbox,
                index=block.index,
                content=block.content,
                anchor=block.anchor,
                level=depth,
            )

    for name, dest in destinations.items():
        match = _STATEMENT_NAME.fullmatch(name)
        if match is None or (position := _destination_position(reader, dest)) is None:
            continue
        if (page := pages.get(position[0])) is None:
            continue
        prefix = re.compile(rf"^{match[1]}\s+{match[2]}\.\s+\S", re.I)
        for i, block in enumerate(page.blocks):
            if (
                isinstance(block, ParagraphTitleBlock)
                and (page.page_idx, i) not in confirmed
                and block.level == 2
                and block.bbox is not None
                and _heading_gap(block.bbox, position[1:]) is not None
                and not any(_heading_gap(block.bbox, point) is not None for point in outline_positions.get(page.page_idx, []))
                and prefix.match(inline_plain_text(block.content))
                and prefix.match(_native_block_text(source, page.page_idx, block.bbox).lstrip())
            ):
                page.blocks[i] = TextBlock(
                    type="text", bbox=block.bbox, index=block.index, content=block.content, anchor=block.anchor
                )


def _heading_words(text: str) -> str:
    return " ".join(re.findall(r"\w+", _SECTION_NUMBER.sub("", text).casefold()))


def _verify_numbered_heading(
    source: PDFDocument, page: int, bbox: tuple[float, ...], text: str, words: str, expected: str
) -> bool:
    number = _SECTION_NUMBER.match(text)
    if number is None or SequenceMatcher(None, words, expected, autojunk=False).ratio() < 0.82:
        return False
    native = _native_block_text(source, page, bbox)
    native_number = _SECTION_NUMBER.match(native)
    return (
        native_number is not None
        and re.findall(r"\d+", native_number[0]) == re.findall(r"\d+", number[0])
        and SequenceMatcher(None, _heading_words(native), expected, autojunk=False).ratio() >= 0.82
    )


def _native_block_text(source: PDFDocument, page: int, bbox: tuple[float, ...]) -> str:
    pdf_page = source[page]
    return "".join(char["char"] for char in _block_chars(pdf_page.get_chars(), bbox, *pdf_page.size))


def _heading_gap(bbox: tuple[float, ...], position: tuple[float, ...]) -> float | None:
    x, y = position
    gap = bbox[1] - y
    if abs(bbox[0] - x) <= 0.03 and -0.008 <= gap <= 0.025:
        return abs(gap)
    return None


def _destination_position(reader: PdfReader, dest: Destination) -> tuple[int, float, float] | None:
    index = reader.get_destination_page_number(dest)
    if index is None or index < 0 or dest.typ != "/XYZ":
        return None
    page = reader.pages[index]
    if page.rotation or not isinstance(dest.left, (float, int)) or not isinstance(dest.top, (float, int)):
        return None
    box = page.cropbox
    width, height = float(box.width), float(box.height)
    if width <= 0 or height <= 0:
        return None
    return index, (float(dest.left) - float(box.left)) / width, (float(box.top) - float(dest.top)) / height


def _reference_blocks(blocks: list[Any]) -> Iterator[RefTextBlock | PageFootnoteBlock]:
    for block in blocks:
        if isinstance(block, (RefTextBlock, PageFootnoteBlock)):
            yield block
        elif isinstance(block, ListBlock):
            yield from _reference_blocks(block.content)


def _read_pdf_link_evidence(
    reader: PdfReader, destinations: dict[str, Destination], source: PDFDocument, middle: MiddleJson
) -> dict[str, dict[str, list[list[str | int]]]]:
    targets = {}
    pages = {page.page_idx: page for page in middle.pages}
    for name, dest in destinations.items():
        position = _destination_position(reader, dest)
        if position is None or (page := pages.get(position[0])) is None:
            continue
        matches = []
        for block in _reference_blocks(page.blocks):
            if block.bbox is None:
                continue
            _, x, y = position
            gap = block.bbox[1] - y
            if not (block.bbox[0] - 0.008 <= x <= block.bbox[2] and -0.008 <= gap <= 0.025):
                continue
            text = inline_plain_text(block.content)
            if isinstance(block, RefTextBlock) and (marker := _REFERENCE_MARKER.match(text)):
                matches.append((abs(gap), "citations", marker[1]))
            elif isinstance(block, PageFootnoteBlock) and (marker := _NOTE_MARKER.match(text)):
                matches.append((abs(gap), "footnotes", marker[1] or marker[2]))
        if matches:
            matches.sort()
            if len(matches) == 1 or matches[1][0] - matches[0][0] > 0.002:
                targets[name] = matches[0][1:]

    links: dict[str, dict[str, list[list[str | int]]]] = {}
    if not targets:
        return links
    for page in middle.pages:
        original = reader.pages[page.page_idx]
        if original.rotation:
            continue
        supported = []
        annotations = original["/Annots"] if "/Annots" in original else []
        if not isinstance(annotations, list):
            continue
        for reference in annotations:
            annotation = reference.get_object()
            if (
                not isinstance(annotation, DictionaryObject)
                or annotation.get("/Subtype") != "/Link"
                or int(annotation.get("/F", 0)) & _HIDDEN_ANNOTATION_FLAGS
            ):
                continue
            action = annotation["/A"] if "/A" in annotation else None
            name = (
                action.get("/D")
                if isinstance(action, DictionaryObject) and action.get("/S") == "/GoTo"
                else annotation.get("/Dest")
            )
            if isinstance(name, str) and name in targets and annotation.get("/Rect"):
                supported.append((annotation["/Rect"], *targets[name]))
        if not supported:
            continue
        crop = original.cropbox
        source_page = source[page.page_idx]
        width, height = source_page.size
        chars = source_page.get_chars()
        for rect, kind, label in supported:
            left, bottom, right, top = map(float, rect)
            x0, y0 = left - float(crop.left), float(crop.top) - top
            x1, y1 = right - float(crop.left), float(crop.top) - bottom
            x, y = (x0 + x1) / (2 * width), (y0 + y1) / (2 * height)
            blocks = [
                block
                for block in page.blocks
                if isinstance(block, (TextBlock, ParagraphTitleBlock))
                and block.bbox
                and block.bbox[0] <= x <= block.bbox[2]
                and block.bbox[1] <= y <= block.bbox[3]
            ]
            if len(blocks) == 1:
                block = blocks[0]
                selected = _block_chars(chars, block.bbox, width, height)
                marker = [
                    i
                    for i, char in enumerate(selected)
                    if not char.get("is_generated") and char["char"].strip() and _in_rect(char, (x0, y0, x1, y1))
                ]
                native = "".join(char["char"] for char in selected)
                if not marker or "".join(selected[i]["char"] for i in marker) != label:
                    continue
                start = sum(len(char["char"]) for char in selected[: marker[0]])
                end = sum(len(char["char"]) for char in selected[: marker[-1] + 1])
                if (offset := _match_occurrence(native, start, end, label, inline_plain_text(block.content))) is not None:
                    key = f"{page.page_idx}:{block.index}"
                    entries = links.setdefault(key, {}).setdefault(kind, [])
                    if [offset, label] not in entries:
                        entries.append([offset, label])
    return links


def _block_chars(chars: list[Any], bbox: tuple[float, ...], width: float, height: float) -> list[Any]:
    x0, y0, x1, y1 = bbox
    rect = ((x0 - 0.004) * width, (y0 - 0.002) * height, (x1 + 0.004) * width, (y1 + 0.002) * height)
    return [char for char in chars if _in_rect(char, rect)]


def _in_rect(char: Any, rect: tuple[float, ...]) -> bool:
    if char.get("bbox") is None:
        return False
    bbox = char["bbox"].bbox
    x, y = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def _match_occurrence(native: str, start: int, end: int, label: str, recognized: str) -> int | None:
    prefix, _ = _text_projection(native[:start])
    suffix, _ = _text_projection(native[end:])
    before, after = prefix[-_LINK_CONTEXT:], suffix[:_LINK_CONTEXT]
    if len(before) + len(after) < _LINK_CONTEXT:
        return None
    context = before + label + after
    if _unique_occurrence(prefix + label + suffix, context) is None:
        return None
    text, offsets = _text_projection(recognized)
    match = _unique_occurrence(text, context)
    if match is None:
        return None
    offset = offsets[match + len(before)]
    return offset if recognized.startswith(label, offset) else None


def _unique_occurrence(text: str, context: str) -> int | None:
    start = text.find(context)
    return start if start >= 0 and text.find(context, start + 1) < 0 else None


def _text_projection(text: str) -> tuple[str, list[int]]:
    chars, offsets = [], []
    for index, char in enumerate(text):
        for normalized in normalize("NFKC", char).casefold():
            if normalized.isalnum():
                chars.append(normalized)
                offsets.append(index)
    return "".join(chars), offsets
