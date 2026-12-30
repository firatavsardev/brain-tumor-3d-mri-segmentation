"""Inspect Batman University Tez_Yazim_Kilavuzu_(2024)(1).pdf and Tez_Sablonu_(2026).docx
to extract exact margins, styles, fonts, spacing, headers/footers, tables, images, and fields.
"""

from __future__ import annotations

import sys
from pathlib import Path

import fitz
from docx import Document
from docx.oxml.ns import qn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def dump_guide_pdf(pdf_path: Path, out_txt: Path) -> None:
    doc = fitz.open(str(pdf_path))
    lines = [f"=== PDF GUIDE: {pdf_path.name} ({len(doc)} pages) ===\n"]
    for i, page in enumerate(doc):
        lines.append(f"\n--- PAGE {i + 1} ---\n")
        lines.append(page.get_text("text"))
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"Extracted PDF guide ({len(doc)} pages) -> {out_txt}")


def dump_template_docx(docx_path: Path, out_txt: Path) -> None:
    doc = Document(str(docx_path))
    lines = [f"=== DOCX TEMPLATE ANALYSIS: {docx_path.name} ===\n"]

    lines.append("\n[1] SECTIONS:")
    for idx, sec in enumerate(doc.sections):
        lines.append(
            f"  Section {idx}: start={sec.start_type}, "
            f"page=({sec.page_width.cm:.2f}x{sec.page_height.cm:.2f} cm), "
            f"margins(L={sec.left_margin.cm:.2f}, R={sec.right_margin.cm:.2f}, "
            f"T={sec.top_margin.cm:.2f}, B={sec.bottom_margin.cm:.2f} cm), "
            f"hdr_dist={sec.header_distance.cm:.2f}, ftr_dist={sec.footer_distance.cm:.2f}, "
            f"diff_first={sec.different_first_page_header_footer}"
        )
        pg_num = sec._sectPr.find(qn("w:pgNumType"))
        if pg_num is not None:
            lines.append(f"    pgNumType: {dict(pg_num.attrib)}")
        lines.append(f"    header_paras={[p.text for p in sec.header.paragraphs if p.text.strip()]}")
        lines.append(f"    footer_paras={[p.text for p in sec.footer.paragraphs if p.text.strip()]}")
        # Check footer XML for PAGE field
        ftr_xml = sec.footer._element.xml
        if "PAGE" in ftr_xml or "fldChar" in ftr_xml or "instrText" in ftr_xml:
            lines.append("    footer has XML fields (e.g., PAGE)")

    lines.append("\n[2] STYLES:")
    for st in doc.styles:
        try:
            f = st.font
            pf = st.paragraph_format if hasattr(st, "paragraph_format") else None
            sz = f.size.pt if f and f.size else None
            fn = f.name if f else None
            ls = pf.line_spacing if pf else None
            fi = pf.first_line_indent.cm if (pf and pf.first_line_indent) else None
            sb = pf.space_before.pt if (pf and pf.space_before) else None
            sa = pf.space_after.pt if (pf and pf.space_after) else None
            lines.append(
                f"  Style '{st.name}' (id={st.style_id}, type={st.type}): "
                f"font={fn}, size={sz}pt, bold={f.bold if f else None}, "
                f"line_sp={ls}, first_indent={fi}cm, sb={sb}pt, sa={sa}pt"
            )
        except Exception:
            pass

    lines.append("\n[3] BODY PARAGRAPHS & TABLES ORDER:")
    # Walk body children in exact document order
    p_idx = 0
    t_idx = 0
    for child in doc.element.body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            p = doc.paragraphs[p_idx]
            p_idx += 1
            txt = p.text.replace("\n", " | ").strip()
            has_sect = child.find(".//" + qn("w:sectPr")) is not None
            has_br = child.find(".//" + qn("w:br")) is not None
            has_img = child.find(".//" + qn("w:drawing")) is not None or child.find(".//" + qn("w:pict")) is not None
            instrs = [el.text for el in child.findall(".//" + qn("w:instrText")) if el.text]
            runs_info = []
            for r in p.runs[:3]:
                runs_info.append(f"({r.font.name},{r.font.size.pt if r.font.size else None},b={r.bold})")
            lines.append(
                f"  P{p_idx:03d} [style='{p.style.name}'] align={p.alignment} "
                f"sect={has_sect} br={has_br} img={has_img} fld={instrs} runs={runs_info} :: {txt[:140]}"
            )
        elif tag == "tbl":
            t = doc.tables[t_idx]
            t_idx += 1
            first_row = [c.text.replace("\n", " ").strip()[:30] for c in t.rows[0].cells] if t.rows else []
            lines.append(f"  T{t_idx:02d} ({len(t.rows)}x{len(t.columns)}): row0={first_row}")

    lines.append(f"\n[4] EMBEDDED MEDIA / IMAGES COUNT: {len(doc.inline_shapes)}")
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"Analyzed DOCX template ({p_idx} paras, {t_idx} tables) -> {out_txt}")


def main() -> None:
    dump_guide_pdf(config.GUIDE_PDF, config.TEMPLATE_DIR / "guide_extracted.txt")
    dump_template_docx(config.TEMPLATE_DOCX, config.TEMPLATE_DIR / "template_analysis.txt")


if __name__ == "__main__":
    main()
