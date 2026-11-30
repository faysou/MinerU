from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader, PdfWriter
from pypdf.generic import Destination, Fit, TextStringObject
from reportlab.pdfgen import canvas

from mineru.parser.pdf_evidence import _apply_pdf_evidence
from mineru.types import MiddleJson


def test_pdf_ocr_repairs_require_source_outline_or_internal_links() -> None:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=(500, 500))
    pdf.drawString(50, 450, "1. Topic")
    pdf.drawString(50, 400, "1.1. Detail")
    pdf.drawString(50, 350, "See [1] and a[1].")
    pdf.drawString(50, 300, "1.2. Numbered prose")
    pdf.drawString(50, 250, "[1] Reference")
    pdf.linkRect("", "reference", (76.5, 347, 84.5, 361), relative=0)
    pdf.bookmarkPage("reference", fit="XYZ", left=50, top=260)
    pdf.save()

    writer = PdfWriter(clone_from=PdfReader(buffer))
    parent = writer.add_outline_item(title="Topic", page_number=0, fit=Fit.xyz(50, 460))
    writer.add_outline_item(title="Detail", page_number=0, parent=parent, fit=Fit.xyz(50, 410))
    dest = Destination("reference", writer.pages[0].indirect_reference, Fit.xyz(50, 260))
    writer.add_named_destination_array(TextStringObject("reference"), dest.dest_array)
    writer.pages[0]["/Annots"][0].get_object().update({"/Dest": TextStringObject("reference")})
    source = BytesIO()
    writer.write(source)

    page = [
        ("paragraph_title", 2, (0.10, 0.08, 0.35, 0.11), "1. Topic"),
        ("text", None, (0.10, 0.18, 0.35, 0.21), "1.1. Detail"),
        ("text", None, (0.10, 0.28, 0.50, 0.31), "See [1] and a[1]."),
        ("text", None, (0.10, 0.38, 0.35, 0.41), "1.2. Numbered prose"),
        ("ref_text", None, (0.10, 0.48, 0.35, 0.51), "[1] Reference"),
    ]
    blocks = [
        {
            "type": kind,
            "index": i,
            "bbox": bbox,
            "content": [{"type": "text", "content": title}],
            **({"level": level} if level else {}),
        }
        for i, (kind, level, bbox, title) in enumerate(page)
    ]
    middle = MiddleJson(
        pages=[{"page_idx": 0, "blocks": blocks}],
        is_full_document=True,
        metadata={"file_suffix": "pdf", "producer": {"name": "mineru", "version": "test"}},
    )

    _apply_pdf_evidence(source.getvalue(), middle)

    assert [(block.type, getattr(block, "level", None)) for block in middle.pages[0].blocks] == [
        ("paragraph_title", 2),
        ("paragraph_title", 3),
        ("text", None),
        ("text", None),
        ("ref_text", None),
    ]
    assert middle.extensions["local_pdf_link_evidence"] == {"0:2": {"citations": ["1"]}}
