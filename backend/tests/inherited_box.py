"""A hand-built PDF whose page inherits its MediaBox from the page tree (reportlab always writes it on the page)."""


def page_tree_sized_pdf(lines: list[tuple[float, float, str]],
                        box: tuple[float, float, float, float] = (0, 0, 612, 1122),
                        draw: str = "") -> bytes:
    """One page whose MediaBox is on the /Pages node, so the page has no box of its own, with each (x, baseline y,
    text) in 12 pt Helvetica, then `draw` (content stream operators). pdfium's get_mediabox() and get_cropbox() say Letter for such a page."""
    stream = "BT /F1 12 Tf " + " ".join(f"1 0 0 1 {x} {y} Tm ({text}) Tj" for x, y, text in lines) + f" ET {draw}"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [{' '.join(map(str, box))}] >>",
        "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out
