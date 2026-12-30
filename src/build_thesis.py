"""Build a complete, print-ready Master's Thesis (.docx) directly on the official
Batman University Lisansustu Egitim Enstitusu 2026 Thesis Template (Tez_Sablonu_(2026).docx),
strictly following Tez_Yazim_Kilavuzu_(2024)(1).pdf and dynamically populating all
experimental results, tables, statistics, and 300-DPI figures from outputs/.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# Thesis Metadata Constants
THESIS_TITLE_TR = (
    "DERİN ÖĞRENME YÖNTEMLERİYLE 3B BEYİN MRG GÖRÜNTÜLERİNDE "
    "TÜMÖR BÖLÜTLEME VE BOYUT ANALİZİ"
)
THESIS_TITLE_EN = (
    "BRAIN TUMOR SEGMENTATION AND 3D SIZE ANALYSIS FROM MRI IMAGES "
    "USING DEEP LEARNING"
)
INSTITUTE_TR = "LİSANSÜSTÜ EĞİTİM ENSTİTÜSÜ"
DEPARTMENT_TR = "ELEKTRİK-ELEKTRONİK MÜHENDİSLİĞİ ANA BİLİM DALI"
DEPARTMENT_TITLE_TR = "Elektrik-Elektronik Mühendisliği Ana Bilim Dalı"
DEPARTMENT_EN = "Department of Electrical and Electronics Engineering"
THESIS_TYPE_TR = "YÜKSEK LİSANS TEZİ"
THESIS_TYPE_EN = "MASTER THESIS"
STUDENT_NAME = "Fırat AVŞAR"
ADVISOR_NAME = "Dr. Öğr. Üyesi Sedat ÖRENÇ"
DATE_TR = "Aralık-2026"
YEAR_STR = "2026"


# =============================================================================
# XML & Styling Helpers
# =============================================================================

def remove_template_callouts(doc: Document) -> None:
    """Remove all floating 'Dikkat!' instruction textboxes (mc:AlternateContent / w:pict)
    from body paragraphs while keeping Table 0 (Batman University logo) intact.
    """
    mc_alt = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"
    all_paras = list(doc.paragraphs)
    for t in doc.tables[1:]:  # Skip Table 0 which holds official Batman University logo
        for row in t.rows:
            for cell in row.cells:
                all_paras.extend(cell.paragraphs)
    for p in all_paras:
        el = p._p
        for tag in (mc_alt, qn("w:pict")):
            for node in list(el.findall(".//" + tag)):
                parent = node.getparent()
                if parent is not None:
                    parent.remove(node)
        # Also remove any stray floating wp:anchor drawings inside paragraphs
        for drw in list(el.findall(".//" + qn("w:drawing"))):
            if drw.find(".//" + qn("wp:anchor")) is not None:
                parent = drw.getparent()
                if parent is not None:
                    parent.remove(drw)


def set_paragraph_text(
    p,
    text: str,
    bold: Optional[bool] = None,
    italic: Optional[bool] = None,
    size_pt: Optional[float] = None,
    font_name: str = "Times New Roman",
    align: Optional[WD_ALIGN_PARAGRAPH] = None,
) -> None:
    """Replace text of an existing template paragraph cleanly while preserving paragraph style."""
    # Remove existing runs, hyperlinks, and template SDT checkbox controls while keeping pPr/bookmarks
    for child in list(p._p):
        if child.tag in (qn("w:r"), qn("w:hyperlink"), qn("w:sdt")):
            p._p.remove(child)
    if align is not None:
        p.alignment = align
    if not text:
        return
    r = p.add_run(text)
    r.font.name = font_name
    if size_pt is not None:
        r.font.size = Pt(size_pt)
    if bold is not None:
        r.bold = bold
    if italic is not None:
        r.italic = italic


def insert_word_field(p, field_instr: str, placeholder_text: str = "Alan güncellenmek için Word'de F9 tuşuna basınız.") -> None:
    """Insert a standard Word field code (e.g. TOC) into paragraph p."""
    for child in list(p._p):
        if child.tag in (qn("w:r"), qn("w:hyperlink"), qn("w:fldSimple")):
            p._p.remove(child)

    def _add_fld_char(fld_type: str) -> None:
        r = p.add_run()
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        fld = OxmlElement("w:fldChar")
        fld.set(qn("w:fldCharType"), fld_type)
        r._r.append(fld)

    _add_fld_char("begin")
    r_instr = p.add_run()
    r_instr.font.name = "Times New Roman"
    r_instr.font.size = Pt(12)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_instr} "
    r_instr._r.append(instr)
    _add_fld_char("separate")
    r_ph = p.add_run(placeholder_text)
    r_ph.font.name = "Times New Roman"
    r_ph.font.size = Pt(11)
    _add_fld_char("end")


def set_cell_margins(cell, top=60, bottom=60, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_table_academic_borders(table) -> None:
    """Apply clean academic horizontal-rule borders (top/header bottom/bottom, clean inner)."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def set_table_borderless(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def prevent_row_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_repeat_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


class ThesisBuilder:
    """Constructs the complete Master's Thesis from Tez_Sablonu_(2026).docx."""

    def __init__(self, body_page_count_str: str = "...") -> None:
        self.doc = Document(str(config.TEMPLATE_DOCX))
        self.body_page_count_str = body_page_count_str
        self._load_all_results()

    def _load_all_results(self) -> None:
        self.eda = json.loads((config.METRICS_DIR / "dataset_eda_summary.json").read_text(encoding="utf-8"))
        self.vram = json.loads((config.METRICS_DIR / "vram_benchmark.json").read_text(encoding="utf-8"))
        self.val_sel = json.loads((config.METRICS_DIR / "val_postproc_ensemble_selection.json").read_text(encoding="utf-8"))
        self.summary_df = pd.read_csv(config.METRICS_DIR / "test_summary_comparison.csv")
        self.summary_json = json.loads((config.METRICS_DIR / "test_summary_comparison.json").read_text(encoding="utf-8"))
        self.wilcoxon_df = pd.read_csv(config.METRICS_DIR / "wilcoxon_tests.csv")
        self.morph_df = pd.read_csv(config.METRICS_DIR / "test_3d_morphometry_gt_vs_pred.csv")
        self.agreement = json.loads((config.METRICS_DIR / "volumetric_agreement_stats.json").read_text(encoding="utf-8"))
        self.histories = {
            m: json.loads((config.METRICS_DIR / f"{m}_train_summary.json").read_text(encoding="utf-8"))
            for m in config.MODEL_NAMES
        }

    def _p(self, one_based_idx: int):
        return self.doc.paragraphs[one_based_idx - 1]

    # -------------------------------------------------------------------------
    # Body Element Builders
    # -------------------------------------------------------------------------
    def add_heading_1(self, title: str, page_break_before: bool = True) -> None:
        p = self.doc.add_paragraph(style="Heading 1")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.page_break_before = page_break_before
        p.paragraph_format.space_before = Pt(42)
        p.paragraph_format.space_after = Pt(24)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.bold = True

    def add_heading_2(self, title: str) -> None:
        p = self.doc.add_paragraph(style="Heading 2")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.bold = True

    def add_heading_3(self, title: str) -> None:
        p = self.doc.add_paragraph(style="Heading 3")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.bold = True

    def add_body_para(self, text: str, bold_prefix: str = "") -> None:
        p = self.doc.add_paragraph(style="Tez Metni_1.5 Satır")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(12)
            rb.bold = True
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    def add_bullet_para(self, lead_bold: str, text: str) -> None:
        p = self.doc.add_paragraph(style="Tez Metni_1.5 Satır")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(1.25)
        p.paragraph_format.first_line_indent = Cm(-0.45)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        rb = p.add_run(f"• {lead_bold}")
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
        rb.bold = True
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    def add_equation(self, eq_text: str, eq_num: str) -> None:
        """Left-aligned equation with right-aligned equation number per Kilavuz 1.10."""
        p_sp1 = self.doc.add_paragraph(style="Tez Metni_1.5 Satır")
        p_sp1.paragraph_format.space_before = Pt(0)
        p_sp1.paragraph_format.space_after = Pt(0)

        tbl = self.doc.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borderless(tbl)
        c0, c1 = tbl.rows[0].cells
        c0.width = Cm(12.8)
        c1.width = Cm(2.2)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.first_line_indent = Cm(1.25)
        p0.paragraph_format.line_spacing = 1.15
        r0 = p0.add_run(eq_text)
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(11.5)
        r0.italic = True

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p1.paragraph_format.line_spacing = 1.15
        r1 = p1.add_run(f"({eq_num})")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(12)

        p_sp2 = self.doc.add_paragraph(style="Tez Metni_1.5 Satır")
        p_sp2.paragraph_format.space_before = Pt(0)
        p_sp2.paragraph_format.space_after = Pt(0)

    def add_figure(self, img_path: Path, caption: str, width_cm: float = 14.8) -> None:
        """Add figure centered + caption below in 'Şekil Açıklaması' style (11 pt, 1.0 sp, no trailing dot)."""
        p_sp = self.doc.add_paragraph(style="Tez Metni_1.5 Satır")
        p_sp.paragraph_format.space_before = Pt(0)
        p_sp.paragraph_format.space_after = Pt(0)

        p_img = self.doc.add_paragraph(style="Şekil")
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.keep_with_next = True
        p_img.paragraph_format.space_before = Pt(4)
        p_img.paragraph_format.space_after = Pt(4)
        run_img = p_img.add_run()
        run_img.add_picture(str(img_path), width=Cm(width_cm))

        p_cap = self.doc.add_paragraph(style="Şekil Açıklaması")
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.line_spacing = 1.0
        p_cap.paragraph_format.space_before = Pt(4)
        p_cap.paragraph_format.space_after = Pt(10)
        # Split "Şekil X.Y." bold and rest normal per template P306
        parts = caption.split(" ", 2)
        if len(parts) >= 3 and parts[0] == "Şekil":
            lead = f"{parts[0]} {parts[1]} "
            rest = parts[2].rstrip(".")
            rl = p_cap.add_run(lead)
            rl.font.name = "Times New Roman"
            rl.font.size = Pt(11)
            rl.bold = True
            rr = p_cap.add_run(rest)
            rr.font.name = "Times New Roman"
            rr.font.size = Pt(11)
            rr.bold = False
        else:
            r = p_cap.add_run(caption.rstrip("."))
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)

    def add_table_with_caption(
        self,
        caption: str,
        headers: List[str],
        rows: List[List[str]],
        col_widths_cm: Optional[List[float]] = None,
        font_size_pt: float = 9.5,
        footnote: str = "",
        align_left_cols: Tuple[int, ...] = (0,),
    ) -> None:
        """Add table caption ABOVE table ('Çizelge Açıklaması', 11 pt, 1.0 sp, no trailing dot),
        followed by styled academic table and optional footnote.
        """
        p_cap = self.doc.add_paragraph(style="Çizelge Açıklaması")
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_cap.paragraph_format.line_spacing = 1.0
        p_cap.paragraph_format.space_before = Pt(10)
        p_cap.paragraph_format.space_after = Pt(4)
        p_cap.paragraph_format.keep_with_next = True
        parts = caption.split(" ", 2)
        if len(parts) >= 3 and parts[0] == "Çizelge":
            rl = p_cap.add_run(f"{parts[0]} {parts[1]} ")
            rl.font.name = "Times New Roman"
            rl.font.size = Pt(11)
            rl.bold = True
            rr = p_cap.add_run(parts[2].rstrip("."))
            rr.font.name = "Times New Roman"
            rr.font.size = Pt(11)
            rr.bold = False
        else:
            r = p_cap.add_run(caption.rstrip("."))
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)

        tbl = self.doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        set_table_academic_borders(tbl)

        # Header row
        hdr_row = tbl.rows[0]
        set_repeat_header(hdr_row)
        prevent_row_split(hdr_row)
        for ci, h_txt in enumerate(headers):
            cell = hdr_row.cells[ci]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[ci])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, 70, 70, 80, 80)
            set_cell_shading(cell, "EAECEE")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in align_left_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(h_txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size_pt)
            r.bold = True

        # Data rows
        for ri, row_vals in enumerate(rows):
            row_obj = tbl.rows[ri + 1]
            prevent_row_split(row_obj)
            for ci, val in enumerate(row_vals):
                cell = row_obj.cells[ci]
                if col_widths_cm:
                    cell.width = Cm(col_widths_cm[ci])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(cell, 55, 55, 80, 80)
                if ri % 2 == 1:
                    set_cell_shading(cell, "F8F9F9")
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in align_left_cols else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(str(val))
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size_pt)

        if footnote:
            p_fn = self.doc.add_paragraph(style="Dipnot")
            p_fn.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_fn.paragraph_format.line_spacing = 1.0
            p_fn.paragraph_format.space_before = Pt(3)
            p_fn.paragraph_format.space_after = Pt(8)
            r = p_fn.add_run(footnote)
            r.font.name = "Times New Roman"
            r.font.size = Pt(9)
            r.italic = True
        else:
            p_sp = self.doc.add_paragraph(style="Tez Metni_1.5 Satır")
            p_sp.paragraph_format.space_before = Pt(0)
            p_sp.paragraph_format.space_after = Pt(4)

    def add_reference(self, ref_text: str) -> None:
        """Add an APA 7 bibliography entry in 'Kaynaklar Listesi' style (1.0 sp, 1.0 cm hanging indent)."""
        p = self.doc.add_paragraph(style="Kaynaklar Listesi")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(12)  # 1 blank line (1.0 sp) per Kilavuz 4.1.2
        r = p.add_run(ref_text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    # -------------------------------------------------------------------------
    # Populate Front Matter (Preserving Exact Template Section & Logo)
    # -------------------------------------------------------------------------
    def populate_front_matter(self) -> None:
        remove_template_callouts(self.doc)

        # Outer Cover (P002..P043)
        set_paragraph_text(self._p(5), DEPARTMENT_TR, bold=True, size_pt=12)
        set_paragraph_text(self._p(6), "", bold=True, size_pt=12)
        set_paragraph_text(self._p(13), THESIS_TYPE_TR, bold=True, size_pt=12)
        set_paragraph_text(self._p(21), THESIS_TITLE_TR, bold=True, size_pt=14)
        set_paragraph_text(self._p(29), STUDENT_NAME, bold=True, size_pt=12)
        set_paragraph_text(self._p(42), DATE_TR, bold=True, size_pt=12)

        # Inner Cover (P044..P092)
        set_paragraph_text(self._p(47), DEPARTMENT_TR, bold=True, size_pt=12)
        set_paragraph_text(self._p(48), "", bold=True, size_pt=12)
        set_paragraph_text(self._p(55), THESIS_TYPE_TR, bold=True, size_pt=12)
        set_paragraph_text(self._p(63), THESIS_TITLE_TR, bold=True, size_pt=14)
        set_paragraph_text(self._p(70), STUDENT_NAME, bold=True, size_pt=12)
        set_paragraph_text(self._p(77), "Danışman", bold=True, size_pt=12)
        set_paragraph_text(self._p(78), ADVISOR_NAME, bold=True, size_pt=12)
        set_paragraph_text(self._p(83), "Diğer Jüri Üyeleri", bold=True, size_pt=12)
        set_paragraph_text(self._p(85), "Unvanı Adı SOYADI\tUnvanı Adı SOYADI", bold=True, size_pt=12)
        set_paragraph_text(self._p(91), DATE_TR, bold=True, size_pt=12)

        # Tez Kabul ve Onayı (P093..P136)
        set_paragraph_text(
            self._p(95),
            f"{STUDENT_NAME} tarafından hazırlanan “{THESIS_TITLE_TR}” adlı tez çalışması "
            f"…/…/{YEAR_STR} tarihinde aşağıdaki jüri tarafından oy birliği ile Batman Üniversitesi "
            f"Lisansüstü Eğitim Enstitüsü Elektrik-Elektronik Mühendisliği Ana Bilim Dalı’nda "
            f"YÜKSEK LİSANS TEZİ olarak kabul edilmiştir.",
            bold=False,
            size_pt=12,
            align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        )
        set_paragraph_text(self._p(106), f"{ADVISOR_NAME}\t\t\t…………………..", size_pt=12)
        set_paragraph_text(self._p(109), f"{ADVISOR_NAME}\t\t\t…………………..", size_pt=12)
        set_paragraph_text(self._p(112), "Unvanı Adı SOYADI\t\t\t…………………..", size_pt=12)
        set_paragraph_text(self._p(115), "Unvanı Adı SOYADI\t\t\t…………………..", size_pt=12)
        set_paragraph_text(self._p(117), "", size_pt=12)
        set_paragraph_text(self._p(118), "", size_pt=12)
        set_paragraph_text(self._p(125), "Prof. Dr. Unvanı Adı SOYADI", size_pt=12)
        set_paragraph_text(self._p(135), "", size_pt=12)  # Proje desteği yoksa silinir

        # Etik ve Yapay Zekâ Kullanım Beyanı (P138..P147 + Table 1 + Table 2)
        p142 = self._p(142)
        set_paragraph_text(p142, "", size_pt=12)
        p142.paragraph_format.space_before = Pt(0)
        p142.paragraph_format.space_after = Pt(2)
        for txt, fname, bld in [
            ("☒", "Segoe UI Symbol", True),
            (" Evet, kullandım.\t\t", "Times New Roman", False),
            ("☐", "Segoe UI Symbol", False),
            (" Hayır, kullanmadım.", "Times New Roman", False),
        ]:
            rx = p142.add_run(txt)
            rx.font.name = fname
            rx.font.size = Pt(11.5)
            rx.bold = bld

        ai_table = self.doc.tables[1]
        for row_obj in ai_table.rows:
            for cell in row_obj.cells:
                set_cell_margins(cell, 22, 22, 55, 55)
                for p_c in cell.paragraphs:
                    p_c.paragraph_format.line_spacing = 1.0
                    p_c.paragraph_format.space_before = Pt(0)
                    p_c.paragraph_format.space_after = Pt(0)

        # Honest YÖK Generative AI declaration matching project reality
        # Rows 1..8: [Evet, Hayir]
        ai_answers = {
            1: ("☒", "☐"),   # Literatür taraması desteği
            2: ("☒", "☐"),   # Kaynak özetleme / açıklama
            3: ("☒", "☐"),   # Akademik üslup / yazım düzenleme
            4: ("☒", "☐"),   # İngilizce Abstract çevirisi
            5: ("☒", "☐"),   # İstatistiksel yorumlama desteği
            6: ("☒", "☐"),   # Python kodu geliştirme / düzenleme
            7: ("☒", "☐"),   # Denklem / yöntem doğrulama
            8: ("☒", "☐"),   # Şekil / grafik düzenleme
        }
        for r_idx, (ev, hy) in ai_answers.items():
            for ci, mark in [(2, ev), (3, hy)]:
                cell = ai_table.rows[r_idx].cells[ci]
                p = cell.paragraphs[0]
                set_paragraph_text(
                    p,
                    mark,
                    bold=(ci == 2),
                    size_pt=11,
                    font_name="Segoe UI Symbol",
                    align=WD_ALIGN_PARAGRAPH.CENTER,
                )

        sig_tbl = self.doc.tables[2]
        for row_obj in sig_tbl.rows:
            for cell in row_obj.cells:
                set_cell_margins(cell, 18, 18, 50, 50)
                for p_c in cell.paragraphs:
                    p_c.paragraph_format.line_spacing = 1.0
                    p_c.paragraph_format.space_before = Pt(0)
                    p_c.paragraph_format.space_after = Pt(0)
        set_paragraph_text(sig_tbl.rows[0].cells[1].paragraphs[0], ".. / 12 / 2026", size_pt=11)
        set_paragraph_text(sig_tbl.rows[2].cells[0].paragraphs[0], "Adı SOYADI", bold=True, size_pt=11)
        set_paragraph_text(sig_tbl.rows[2].cells[1].paragraphs[0], STUDENT_NAME, size_pt=11)

        # Pull real metrics for ÖZET & ABSTRACT
        ens_row = self.summary_df[self.summary_df["model"] == "ensemble_segresnet_attunet"].iloc[0]
        seg_row = self.summary_df[self.summary_df["model"] == "segresnet3d"].iloc[0]
        unet_row = self.summary_df[self.summary_df["model"] == "unet3d"].iloc[0]
        ag_wt = self.agreement["regions"]["WT"]
        ag_tc = self.agreement["regions"]["TC"]
        ag_et = self.agreement["regions"]["ET"]

        # ÖZET (P150..P172)
        set_paragraph_text(self._p(152), THESIS_TYPE_TR, bold=True, size_pt=12)
        set_paragraph_text(self._p(154), THESIS_TITLE_TR, bold=True, size_pt=12)
        set_paragraph_text(self._p(157), STUDENT_NAME, bold=True, size_pt=12)
        set_paragraph_text(self._p(161), DEPARTMENT_TITLE_TR, bold=True, size_pt=12)
        set_paragraph_text(self._p(163), "", bold=True, size_pt=12)
        set_paragraph_text(self._p(165), f"Danışman: {ADVISOR_NAME}", bold=True, size_pt=12)
        set_paragraph_text(self._p(167), f"{YEAR_STR}, {self.body_page_count_str} Sayfa", bold=True, size_pt=12)

        ozet_text = (
            f"Beyin tümörlerinin takibinde yalnızca iki boyutlu (2B) kesitlerden çap ölçmek düzensiz tümör "
            f"yapısını her zaman doğru yansıtmamaktadır. Bu nedenle tümörün gerçek üç boyutlu (3B) hacmini ve "
            f"alt bölgelerini ölçmek önem kazanmaktadır. Bu çalışmada çok parametreli 3B beyin MRG "
            f"görüntülerinden (FLAIR, T1w, T1ce, T2w) beyin tümörlerini otomatik olarak bölütleyen, "
            f"3B boyut ve hacimlerini hesaplayan ve 3B görselleştiren bir derin öğrenme uygulaması "
            f"hazırlanmıştır. Çalışma Medical Segmentation Decathlon (Task01_BrainTumour / BraTS) veri "
            f"setinden seçilen 150 hasta (105 eğitim, 20 doğrulama, 25 test) üzerinde yürütülmüştür. "
            f"Görüntülere beyin bölgesi kırpma ve Z-skoru normalizasyonu uygulandıktan sonra 4 GB VRAM "
            f"sınırlı bir dizüstü bilgisayar GPU’sunda (FP16) üç farklı 3B ağ — 3B U-Net, 3B Attention "
            f"U-Net ve 3B SegResNet — ile doğrulama setinde seçilen bir topluluk modeli (0.6×SegResNet + "
            f"0.4×Attention U-Net) eğitilip kıyaslanmıştır. Sekiz yönlü test zamanı artırma (TTA) ve küçük "
            f"parça temizliği sonrasında orijinal 240×240×155 (1.0 mm³) test görüntülerinde 3B SegResNet "
            f"Tüm Tümör (WT), Tümör Çekirdeği (TC) ve Kontrast Tutan Tümör (ET) için sırasıyla "
            f"{seg_row['wt_dice_mean']:.4f}, {seg_row['tc_dice_mean']:.4f} ve {seg_row['et_dice_mean']:.4f} "
            f"ortalama Dice ({seg_row['mean_dice_median']:.4f} medyan Dice) elde etmiştir. Topluluk modeli "
            f"ise {ens_row['wt_dice_mean']:.4f} WT, {ens_row['tc_dice_mean']:.4f} TC, {ens_row['mean_dice_mean']:.4f} "
            f"ortalama Dice ve modeller arasındaki en düşük sınır hatası olan {ens_row['mean_hd95_mm_mean']:.2f} mm "
            f"HD95 değerine ulaşmıştır (3B U-Net ortalama Dice: {unet_row['mean_dice_mean']:.4f}). Gerçek "
            f"tümör hacimleriyle karşılaştırıldığında WT, TC ve ET için Ortalama Mutlak Hata (MAE) sırasıyla "
            f"{ag_wt['mae_cm3']:.2f} cm³, {ag_tc['mae_cm3']:.2f} cm³ ve {ag_et['mae_cm3']:.2f} cm³; "
            f"ICC uyum değerleri ise {ag_wt['icc_2_1']:.4f}, {ag_tc['icc_2_1']:.4f} ve {ag_et['icc_2_1']:.4f} "
            f"olarak bulunmuştur. Ayrıca Marching Cubes ile 3B STL yüzey dosyaları ve tarayıcı üzerinden "
            f"incelenebilen basit arayüzler oluşturulmuştur."
        )
        set_paragraph_text(self._p(170), ozet_text, size_pt=11, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        self._p(170).paragraph_format.line_spacing = 1.0
        p172 = self._p(172)
        for child in list(p172._p):
            if child.tag in (qn("w:r"), qn("w:hyperlink")):
                p172._p.remove(child)
        rk = p172.add_run("Anahtar Kelimeler: ")
        rk.font.name = "Times New Roman"
        rk.font.size = Pt(11)
        rk.bold = True
        rkv = p172.add_run(
            "Derin öğrenme, 3B beyin MRG bölütleme, SegResNet, beyin tümörü hacim ölçümü, "
            "morfometri, Marching Cubes, 3B görselleştirme."
        )
        rkv.font.name = "Times New Roman"
        rkv.font.size = Pt(11)

        # ABSTRACT (P173..P195)
        set_paragraph_text(self._p(175), THESIS_TYPE_EN, bold=True, size_pt=12)
        set_paragraph_text(self._p(177), THESIS_TITLE_EN, bold=True, size_pt=12)
        set_paragraph_text(self._p(180), STUDENT_NAME, bold=True, size_pt=12)
        set_paragraph_text(self._p(184), DEPARTMENT_EN, bold=True, size_pt=12)
        set_paragraph_text(self._p(186), "", bold=True, size_pt=12)
        set_paragraph_text(self._p(188), f"Advisor: {ADVISOR_NAME}", bold=True, size_pt=12)
        set_paragraph_text(self._p(190), f"{YEAR_STR}, {self.body_page_count_str} Pages", bold=True, size_pt=12)

        abs_text = (
            f"Measuring only two-dimensional (2D) slice diameters in brain tumor follow-up does not always "
            f"reflect irregular tumor shapes, making three-dimensional (3D) volume and subregion analysis "
            f"important. In this thesis work, a deep learning pipeline was built to automatically segment "
            f"brain tumors from multiparametric 3D MRI scans (FLAIR, T1w, T1ce, T2w), calculate their 3D "
            f"physical dimensions, and visualize them in 3D. Experiments were carried out on 150 glioma cases "
            f"(105 training, 20 validation, 25 test) from the Medical Segmentation Decathlon "
            f"(Task01_BrainTumour / BraTS) dataset. After brain foreground cropping and Z-score intensity "
            f"normalization, three 3D networks—3D U-Net, 3D Attention U-Net, and Group-Normalized 3D "
            f"SegResNet—along with a validation-tuned ensemble (0.6×SegResNet + 0.4×Attention U-Net) were "
            f"trained and compared on a 4 GB VRAM laptop GPU using FP16 precision. Evaluated in native MRI "
            f"space (240×240×155, 1.0 mm³) with 8-way test-time augmentation and connected-component filtering, "
            f"3D SegResNet achieved mean Dice scores of {seg_row['wt_dice_mean']:.4f} (WT), "
            f"{seg_row['tc_dice_mean']:.4f} (TC), and {seg_row['et_dice_mean']:.4f} (ET) with the highest "
            f"test median Dice ({seg_row['mean_dice_median']:.4f}). The ensemble achieved {ens_row['wt_dice_mean']:.4f} "
            f"WT, {ens_row['tc_dice_mean']:.4f} TC, {ens_row['mean_dice_mean']:.4f} mean Dice, and the lowest "
            f"boundary error HD95 ({ens_row['mean_hd95_mm_mean']:.2f} mm; 3D U-Net mean Dice: "
            f"{unet_row['mean_dice_mean']:.4f}). Comparing predicted volumes against reference masks yielded "
            f"Mean Absolute Errors of {ag_wt['mae_cm3']:.2f} cm³ (WT), {ag_tc['mae_cm3']:.2f} cm³ (TC), and "
            f"{ag_et['mae_cm3']:.2f} cm³ (ET) with Intraclass Correlation Coefficients (ICC) of "
            f"{ag_wt['icc_2_1']:.4f}, {ag_tc['icc_2_1']:.4f}, and {ag_et['icc_2_1']:.4f}. In addition, 3D "
            f"Marching Cubes STL meshes and web visualization tools were prepared."
        )
        set_paragraph_text(self._p(193), abs_text, size_pt=11, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        self._p(193).paragraph_format.line_spacing = 1.0
        p195 = self._p(195)
        for child in list(p195._p):
            if child.tag in (qn("w:r"), qn("w:hyperlink")):
                p195._p.remove(child)
        rke = p195.add_run("Keywords: ")
        rke.font.name = "Times New Roman"
        rke.font.size = Pt(11)
        rke.bold = True
        rkev = p195.add_run(
            "Deep learning, 3D brain MRI segmentation, SegResNet, tumor volumetry, morphometry, "
            "Marching Cubes, 3D visualization."
        )
        rkev.font.name = "Times New Roman"
        rkev.font.size = Pt(11)

        # ÖN SÖZ / TEŞEKKÜR (P197..P204)
        # Preserve page break after ABSTRACT by explicitly setting page_break_before=True
        self._p(197).paragraph_format.page_break_before = True
        set_paragraph_text(self._p(197), "ÖN SÖZ", bold=True, size_pt=12, align=WD_ALIGN_PARAGRAPH.CENTER)
        onsoz_p1 = (
            "Bu çalışma, Batman Üniversitesi Lisansüstü Eğitim Enstitüsü Elektrik-Elektronik Mühendisliği "
            "Ana Bilim Dalı’nda aldığım Derin Öğrenme ve Sinir Ağları yüksek lisans dersi kapsamında "
            "hazırlanmıştır. Amacım, ders boyunca gördüğümüz derin öğrenme mimarilerini gerçek 3B tıbbi "
            "MRG verileri üzerinde uygulayıp yalnızca bölütleme skoru üretmekle kalmadan tümörün 3B "
            "boyutunu ve hacmini görselleştiren pratik bir uygulama ortaya koymaktı."
        )
        onsoz_p2 = (
            "Çalışma boyunca yönlendirmeleri, önerileri ve desteği için ders sorumlumuz Sayın "
            "Dr. Öğr. Üyesi Sedat ÖRENÇ hocama çok teşekkür ederim. Ayrıca her zaman yanımda olan "
            "aileme ve arkadaşlarıma da desteklerinden dolayı teşekkür ediyorum."
        )
        set_paragraph_text(self._p(199), onsoz_p1, size_pt=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        p201 = self._p(201)
        p201.style = self._p(199).style
        set_paragraph_text(p201, onsoz_p2, size_pt=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        set_paragraph_text(self._p(202), STUDENT_NAME, size_pt=12, align=WD_ALIGN_PARAGRAPH.RIGHT)
        set_paragraph_text(self._p(203), f"BATMAN-{YEAR_STR}", size_pt=12, align=WD_ALIGN_PARAGRAPH.RIGHT)

        # Replace TOC items (P206..P234) cleanly: set P206 as TOC field, remove P207..P235
        p_toc = self._p(206)
        p_toc.paragraph_format.line_spacing = 1.0
        p_toc.paragraph_format.first_line_indent = Cm(0)
        insert_word_field(p_toc, 'TOC \\o "1-3" \\h \\z \\u', "İçindekiler Word alanını güncellemek için F9'a basınız.")
        # Wait: removing paragraphs shifts indices if we use self._p() later!
        # Let's NOT remove paragraphs until we've captured references or handled indices carefully!

    def build_all(self, out_docx_path: Path) -> None:
        # Capture element references BEFORE removing sample/spacer paragraphs
        outer_remove_els = [self._p(i)._p for i in (6, 12, 20, 27, 28, 41)]
        inner_remove_els = [self._p(i)._p for i in (48, 54, 62, 68, 69, 90)]
        ethics_remove_els = [self._p(i)._p for i in (139, 144, 147, 148)]
        p149_sec = self._p(149)

        p_toc_list_placeholder = self._p(238)
        p_fig_list_placeholder = self._p(241)
        p_sym_heading = self._p(245)
        p_sym_body = self._p(247)
        p_abb_heading = self._p(249)
        p_abb_body = self._p(251)
        p_sec_break_before_ch1 = self._p(253)

        # Preserve template P264 (0-based P263) section properties for Arabic page 1 restart
        p264_sect = self._p(264)._p.find(".//" + qn("w:sectPr"))
        body_sect_pr = copy.deepcopy(p264_sect) if p264_sect is not None else None
        if body_sect_pr is not None:
            pg_num = body_sect_pr.find(qn("w:pgNumType"))
            if pg_num is None:
                pg_num = OxmlElement("w:pgNumType")
                body_sect_pr.append(pg_num)
            pg_num.set(qn("w:fmt"), "decimal")
            pg_num.set(qn("w:start"), "1")

        # First populate fixed cover/abstract/foreword before mutating paragraph count
        self.populate_front_matter_safe()

        # Collect elements to remove after P253 (sample chapters 1..5, kaynaklar, ekler, table 3, old sectPr)
        body = self.doc.element.body
        body_children = list(body)
        idx_sec_ch1 = body_children.index(p_sec_break_before_ch1._p)
        for ch in body_children[idx_sec_ch1 + 1 :]:
            body.remove(ch)

        # Remove P207..P235 in body (keep P206 TOC field)
        p206_el = self.doc.paragraphs[205]._p
        p236_el = self.doc.paragraphs[235]._p  # ÇİZELGELER/TABLOLAR LİSTESİ
        all_now = list(body)
        i_start = all_now.index(p206_el)
        i_end = all_now.index(p236_el)
        for ch in all_now[i_start + 1 : i_end]:
            body.remove(ch)

        # Remove redundant spacer paragraphs from covers and Ethics page (all element refs already held)
        for el in outer_remove_els + inner_remove_els + ethics_remove_els:
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)

        # Update TOT & TOF fields using tr-TR ListSeparator ';'
        p_toc_list_placeholder.paragraph_format.line_spacing = 1.0
        p_toc_list_placeholder.paragraph_format.first_line_indent = Cm(0)
        insert_word_field(p_toc_list_placeholder, 'TOC \\h \\z \\t "Çizelge Açıklaması;1"', "Çizelgeler listesi alanı (Word'de otomatik güncellenir).")
        p_fig_list_placeholder.paragraph_format.line_spacing = 1.0
        p_fig_list_placeholder.paragraph_format.first_line_indent = Cm(0)
        insert_word_field(p_fig_list_placeholder, 'TOC \\h \\z \\t "Şekil Açıklaması;1"', "Şekiller listesi alanı (Word'de otomatik güncellenir).")

        # Minimize spacer paragraphs holding section breaks (Section 0 before ÖZET & Section 1 before 1. GİRİŞ)
        for sp_p in (p149_sec, p_sec_break_before_ch1):
            sp_p.style = self.doc.styles["Normal"]
            sp_p.paragraph_format.line_spacing = 1.0
            sp_p.paragraph_format.space_before = Pt(0)
            sp_p.paragraph_format.space_after = Pt(0)
            set_paragraph_text(sp_p, "", size_pt=1)

        # Populate SİMGELER VE KISALTMALAR cleanly using aligned borderless tables
        self._populate_symbols_and_abbreviations(p_sym_heading, p_sym_body, p_abb_heading, p_abb_body)

        # Now append all 5 academic chapters, KAYNAKLAR, EKLER, and ÖZGEÇMİŞ!
        self.write_chapter_1()
        self.write_chapter_2()
        self.write_chapter_3()
        self.write_chapter_4()
        self.write_chapter_5()
        self.write_references()
        self.write_appendices()
        self.write_cv()

        # Restore copied template body sectPr so 1. GİRİŞ starts at Arabic page 1 with official headers/footers
        if body_sect_pr is not None:
            body.append(body_sect_pr)

        out_docx_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(out_docx_path))
        print(f"Saved thesis DOCX -> {out_docx_path}")

    def populate_front_matter_safe(self) -> None:
        self.populate_front_matter()

    def _populate_symbols_and_abbreviations(self, p_sym_h, p_sym_b, p_abb_h, p_abb_b) -> None:
        set_paragraph_text(p_sym_h, "SİMGELER", bold=True, size_pt=12)
        set_paragraph_text(p_sym_b, "", size_pt=12)
        set_paragraph_text(p_abb_h, "KISALTMALAR", bold=True, size_pt=12)
        set_paragraph_text(p_abb_b, "", size_pt=12)

        symbols = [
            ("A", "3B Marching Cubes tümör yüzey alanı", "mm²"),
            ("D₁, D₂", "En büyük aksiyal kesitteki uzun ve dik eksen RANO çapları", "mm"),
            ("d_eq", "Eşdeğer küre çapı", "mm"),
            ("L_x, L_y, L_z", "3B sınırlayıcı kutunun mediolateral, anteroposterior ve kraniokaudal boyutları", "mm"),
            ("r", "Pearson doğrusal korelasyon katsayısı", "-"),
            ("R²", "Belirlilik (açıklanan varyans) katsayısı", "-"),
            ("V", "Fiziksel tümör hacmi", "cm³ / mm³"),
            ("γ", "Focal kayıp fonksiyonu odaklanma parametresi (γ = 2.0)", "-"),
            ("μ_c, σ_c", "c. MRG kanalının beyin içi ortalama yoğunluğu ve standart sapması", "-"),
            ("Ψ", "3B küresellik (sphericity) şekil indeksi", "-"),
        ]
        abbrs = [
            ("2B / 3B", "İki Boyutlu / Üç Boyutlu"),
            ("AMP", "Otomatik Karma Hassasiyet (Automatic Mixed Precision, FP16)"),
            ("BraTS", "Multimodal Brain Tumor Image Segmentation Benchmark"),
            ("CNN", "Evrişimsel Sinir Ağı (Convolutional Neural Network)"),
            ("CRF", "Koşullu Rastgele Alan (Conditional Random Field)"),
            ("DSC", "Dice Benzerlik Katsayısı (Dice Similarity Coefficient)"),
            ("ED", "Peritümöral Ödem (Peritumoral Edema)"),
            ("ET", "Kontrast Tutan Aktif Tümör (Enhancing Tumor)"),
            ("FLAIR", "Fluid-Attenuated Inversion Recovery MRG Sekansı"),
            ("GPU", "Grafik İşlem Birimi (Graphics Processing Unit)"),
            ("HD95", "95. Yüzdelik Hausdorff Mesafesi (mm)"),
            ("ICC", "Sınıf İçi Korelasyon Katsayısı (Intraclass Correlation Coefficient)"),
            ("IoU", "Kesişim / Birleşim Oranı (Jaccard İndeksi)"),
            ("MAE", "Ortalama Mutlak Hata (Mean Absolute Error)"),
            ("MONAI", "Medical Open Network for AI"),
            ("MRG", "Manyetik Rezonans Görüntüleme"),
            ("MSD", "Medical Segmentation Decathlon"),
            ("NCR/NET", "Nekrotik ve Kontrast Tutmayan Tümör Çekirdeği"),
            ("NIfTI", "Neuroimaging Informatics Technology Initiative (.nii.gz)"),
            ("RANO", "Response Assessment in Neuro-Oncology Çalışma Grubu Ölçütleri"),
            ("RMSE", "Kök Ortalama Kare Hata (Root Mean Square Error)"),
            ("STL", "Stereolithography 3B Yüzey Ağı Dosya Biçimi"),
            ("SVR", "Yüzey Alanı / Hacim Oranı (Surface-to-Volume Ratio)"),
            ("T1ce", "Kontrastlı T1-Ağırlıklı MRG Sekansı"),
            ("T1w / T2w", "T1-Ağırlıklı / T2-Ağırlıklı MRG Sekansı"),
            ("TC", "Tümör Çekirdeği (Tumor Core: NCR/NET + ET)"),
            ("TTA", "Test Zamanı Veri Artırma (Test-Time Augmentation)"),
            ("ViT", "Görsel Dönüştürücü (Vision Transformer)"),
            ("VRAM", "Video Rastgele Erişimli Bellek"),
            ("WT", "Tüm Tümör Bölgesi (Whole Tumor: ED + NCR/NET + ET)"),
        ]

        def _insert_aligned_table_after(anchor_p, items: List[Tuple], is_symbol: bool) -> None:
            tbl = self.doc.add_table(rows=len(items), cols=3)
            set_table_borderless(tbl)
            tbl.autofit = False
            for r_i, it in enumerate(items):
                row = tbl.rows[r_i]
                prevent_row_split(row)
                left_txt = it[0]
                right_txt = f"{it[1]} ({it[2]})" if (is_symbol and it[2] != "-") else it[1]
                for c_i, (txt, w_cm) in enumerate([(left_txt, 3.3), (":", 0.4), (right_txt, 11.3)]):
                    cell = row.cells[c_i]
                    cell.width = Cm(w_cm)
                    set_cell_margins(cell, 25, 25, 30, 30)
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    r = p.add_run(txt)
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(11.5)
                    r.bold = (c_i == 0)
            anchor_p._p.addnext(tbl._tbl)

        _insert_aligned_table_after(p_sym_b, symbols, is_symbol=True)
        _insert_aligned_table_after(p_abb_b, abbrs, is_symbol=False)

    # -------------------------------------------------------------------------
    # CHAPTER 1: GİRİŞ
    # -------------------------------------------------------------------------
    def write_chapter_1(self) -> None:
        self.add_heading_1("1. GİRİŞ", page_break_before=False)

        self.add_heading_2("1.1. Problemin Tanımı ve Klinik Önemi")
        self.add_body_para(
            "Beyin tümörleri ve özellikle erişkinlerde sık görülen gliomlar, çevre dokulara düzensiz şekilde "
            "yayılmaları nedeniyle tanı ve takip süreçlerinde dikkatli inceleme gerektiren hastalıklardır "
            "(Louis et al., 2021). Tedavi öncesinde tümörün sınırlarını görmek ve kemoterapi ya da radyoterapi "
            "sonrasında tümörün küçülüp küçülmediğini izlemek için Çok Parametreli Manyetik Rezonans "
            "Görüntüleme (MRG) kullanılmaktadır (Menze et al., 2015). Radyolojide doku farklarını daha iyi "
            "ayırt edebilmek için T1-ağırlıklı (T1w), kontrastlı T1-ağırlıklı (T1ce), T2-ağırlıklı (T2w) ve "
            "FLAIR olmak üzere dört farklı MRG sekansı bir arada değerlendirilmektedir (Bakas et al., 2017)."
        )
        self.add_body_para(
            "Klinikte tümör boyutunu tahmin etmek için çoğunlukla aksiyal bir kesit üzerinde iki boyutlu (2B) "
            "en uzun çap ve ona dik olan çap ölçülmektedir. Fakat RANO 2.0 kılavuzunda da belirtildiği üzere "
            "(Wen et al., 2023), beyin tümörleri küresel değil girintili çıkıntılı üç boyutlu (3B) yapılara "
            "sahip olduğu için 2B çap ölçümleri gerçek hacim değişimini her zaman doğru gösterememektedir "
            "(Kickingereder et al., 2019). Öte yandan bir radyoloğun tüm 3B kesitleri tek tek elle çizmesi "
            "hasta başına yaklaşık 20–45 dakika süren yorucu bir iştir. Bu yüzden dört MRG sekansından tümörü "
            "otomatik bölütleyip 3B fiziksel hacmini ve boyutlarını hesaplayabilen derin öğrenme tabanlı "
            "yöntemler araştırılmaktadır."
        )

        self.add_heading_2("1.2. Çalışmanın Amacı ve Kapsamı")
        self.add_body_para(
            "Bu çalışmada, çok parametreli 3B beyin MRG taramalarından tümör alt bölgelerini (ödem [ED], "
            "nekrotik çekirdek [NCR/NET] ve kontrast tutan aktif tümör [ET]) otomatik olarak bölütleyen, "
            "ardından elde edilen 3B maskelerden fiziksel hacim (cm³), 3B kutu boyutları (mm) ve yüzey "
            "bilgilerini hesaplayıp 3B görselleştiren bir uygulama geliştirilmiştir. Deneyler tek bir orta "
            "seviye dizüstü bilgisayar ekran kartıyla (NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM) "
            "yapıldığı için bellek sınırını aşmayacak 3B modeller seçilmiş ve tüm test ölçümleri orijinal "
            "240×240×155 (1.0 mm³) MRG uzayında gerçekleştirilmiştir."
        )
        self.add_body_para(
            "Veri olarak Medical Segmentation Decathlon (MSD) Task01_BrainTumour (BraTS) veri setinden "
            "bütünlüğü doğrulanan 150 gliom hastası alınmıştır. Aynı eğitim, doğrulama ve test ayrımı "
            "üzerinde 3B U-Net, 3B Attention U-Net ve 3B SegResNet mimarileri eğitilmiş; ek olarak doğrulama "
            "setinde seçilen ağırlıklı topluluk modeli incelenmiştir. Bölütleme sonuçlarından Marching Cubes "
            "yöntemiyle STL dosyaları, HTML 3B görünümleri ve kullanıcının tarayıcıdan yeni MRG yükleyip "
            "test edebileceği arayüzler oluşturulmuştur."
        )

        self.add_heading_2("1.3. Çalışmada Yapılanlar")
        self.add_bullet_para(
            "4 GB VRAM Kısıtı Altında 3B Model Karşılaştırması: ",
            "Aynı 105 eğitim / 20 doğrulama / 25 test ayrımı ve aynı ön işleme adımları kullanılarak 3B U-Net, "
            "3B Attention U-Net ve 3B SegResNet modelleri FP16 karma hassasiyet ile eğitilmiş ve performansları "
            "kıyaslanmıştır."
        )
        self.add_bullet_para(
            "Orijinal Boyutta 3B Hacim ve Boyut Ölçümü: ",
            "128×128×128 boyutundaki model tahminleri trilineer geri örnekleme ile orijinal 240×240×155 (1.0 mm³) "
            "uzayına taşınıp uzman maskeleriyle Dice, HD95 ve hacim (cm³) uyumu bakımından incelenmiştir."
        )
        self.add_bullet_para(
            "3B Görselleştirme ve Arayüz Hazırlama: ",
            "Marching Cubes ile üretilen 3B yüzeyler üzerinden Feret çapı, RANO 2.0 çapları ve STL çıktıları "
            "elde edilmiş; bunları göstermek için Streamlit (app.py) ve web tabanlı (web_server.py) arayüzler "
            "hazırlanmıştır."
        )

        self.add_heading_2("1.4. Tezin Organizasyonu")
        self.add_body_para(
            "Tezin ikinci bölümünde beyin tümörleri, çok parametreli MRG sekansları ve literatürde kullanılan "
            "bölütleme yöntemleri özetlenmiştir. Üçüncü bölümde kullanılan veri seti, ön işleme adımları, "
            "denenen üç ağ mimarisi, neden 3B SegResNet’in seçildiği ve 3B boyut hesaplama formülleri "
            "verilmiştir. Dördüncü bölümde eğitim grafikleri, test sonuçları, hacim karşılaştırmaları ve "
            "hazırlanan 3B arayüz görüntüleri sunulmuştur. Son bölümde ise çalışmadan çıkarılan sonuçlar ve "
            "ileride yapılabilecek geliştirmeler yer almaktadır."
        )

    # -------------------------------------------------------------------------
    # CHAPTER 2: KURAMSAL TEMELLER VE LİTERATÜR TARAMASI
    # -------------------------------------------------------------------------
    def write_chapter_2(self) -> None:
        self.add_heading_1("2. KURAMSAL TEMELLER VE LİTERATÜR TARAMASI")

        self.add_heading_2("2.1. Beyin Tümörleri ve Çok Parametreli MRG Sekansları")
        self.add_body_para(
            "Dünya Sağlık Örgütü (WHO) 2021 sınıflamasına göre gliomlar düşük dereceli (LGG) ve yüksek "
            "dereceli (HGG / glioblastom) tümörler olarak ayrılmaktadır (Louis et al., 2021). Klinik "
            "incelemede tek bir görüntü sekansı tüm tümör bileşenlerini net göstermediği için dört farklı "
            "MRG sekansı birlikte değerlendirilir (Menze et al., 2015). T1w sekansı normal beyin dokusu "
            "sınırlarını gösterirken, kontrast maddeli T1ce sekansı aktif tümör damarlanmasını parlak şekilde "
            "ortaya çıkarır. T2w ve sıvı baskılı FLAIR sekansları ise tümör çevresindeki ödem bölgesinin "
            "ayırt edilmesinde temel rol oynar (Bakas et al., 2017)."
        )
        self.add_body_para(
            "BraTS ve Medical Segmentation Decathlon (MSD) veri setlerinde bu dört sekans ortak 1.0×1.0×1.0 mm³ "
            "uzaya hizalanmış ve kafatası dışındaki dokular temizlenmiştir (Antonelli et al., 2022). Uzman "
            "etiketlerinde Sınıf 1 Peritümöral Ödem (ED), Sınıf 2 Nekrotik/Kontrast Tutmayan Çekirdek (NCR/NET) "
            "ve Sınıf 3 Kontrast Tutan Aktif Tümör (ET) olarak kodlanır. Değerlendirmede ise üç bölge "
            "kullanılır: Tüm Tümör (WT = ED ∪ NCR/NET ∪ ET), Tümör Çekirdeği (TC = NCR/NET ∪ ET) ve "
            "Kontrast Tutan Tümör (ET)."
        )

        self.add_heading_2("2.2. Klasik Görüntü İşleme ve Geleneksel Makine Öğrenmesi Yaklaşımları")
        self.add_body_para(
            "Derin öğrenme yaygınlaşmadan önce beyin tümörü bölütlemesinde yoğunluk eşikleme, bölge büyütme "
            "ve morfolojik süzgeçler kullanılmaktaydı. Örneğin Otsu (1979) tarafından önerilen eşikleme "
            "yöntemi basit görüntülerde hızlı sonuç verse de MRG görüntülerindeki parlaklık farklılıkları "
            "nedeniyle ödem ve normal doku sınırlarını ayırmakta zorlanmıştır. Daha sonra doku öznitelikleri "
            "çıkarılarak Rastgele Ormanlar ve Destek Vektör Makineleri ile sınıflandırma yapılmış, ancak 3B "
            "uzamsal bağlamı yakalamakta evrişimsel ağlar kadar başarılı olunamamıştır (Menze et al., 2015)."
        )

        self.add_heading_2("2.3. Derin Öğrenme ve 3B Evrişimsel Sinir Ağları")
        self.add_body_para(
            "Tıbbi görüntü bölütlemede yaygın olarak kullanılan kodlayıcı-kod çözücü yapıların başında "
            "Ronneberger vd. (2015) tarafından geliştirilen U-Net mimarisi gelmektedir. Atlama bağlantıları "
            "(skip connections) sayesinde sığ katmanlardaki konum bilgisini derin katmanlara taşıyan U-Net, "
            "sonrasında Pereira vd. (2016) ve Havaei vd. (2017) gibi çalışmalarda beyin MRG kesitlerine "
            "uygulanmıştır. Ancak 2B kesit tabanlı yöntemler Z eksenindeki dilim sürekliliğini dikkate "
            "almadığı için 3B analizlerde basamaklı hatalar oluşabilmektedir."
        )
        self.add_body_para(
            "Üçüncü boyutu doğrudan işleyebilmek için Çiçek vd. (2016) tüm 2B evrişimleri 3×3×3 boyutuna "
            "taşıyan 3D U-Net mimarisini önermiştir. Aynı dönemde Milletari vd. (2016) V-Net modelinde "
            "kalıntı bağlantıları ile Dice kayıp fonksiyonunu birleştirmiştir. Kamnitsas vd. (2017) ise "
            "DeepMedic adlı 3B yama tabanlı ağı Koşullu Rastgele Alan (CRF) ile desteklemiştir. Oktay vd. "
            "(2018), atlama bağlantılarına Dikkat Kapıları (Attention Gates) ekleyerek ağın tümör dışı "
            "bölgeleri bastırmasını sağlamıştır."
        )
        self.add_body_para(
            "BraTS 2018 yarışmasında birinci olan Myronenko (2019), He vd. (2016) tarafından tanıtılan "
            "kalıntı blokları kullanan ve küçük yığın boyutlarında kararlı çalışması için Wu ve He (2020) "
            "tarafından önerilen Grup Normalizasyonu (GroupNorm) ile desteklenen 3B SegResNet modelini "
            "sunmuştur. Daha sonra Isensee vd. (2021), donanım ve veri seti özelliklerine göre kendi ağ "
            "parametrelerini ayarlayan nnU-Net yapısını geliştirerek birçok tıbbi görüntü yarışmasında "
            "yüksek skorlar elde etmiştir."
        )

        self.add_heading_2("2.4. Vision Transformer, Hibrit Mimariler ve Temel Modeller (2021–2025)")
        self.add_body_para(
            "Son yıllarda klasik evrişimlerin sınırlı görüş alanını genişletmek amacıyla Transformer "
            "(ViT) tabanlı hibrit 3B modeller geliştirilmiştir. Wang vd. (2021) TransBTS modelinde CNN "
            "darboğazına Transformer katmanı eklemiş; Hatamizadeh, Tang vd. (2022) UNETR’de, ardından "
            "Hatamizadeh, Nath vd. (2022) Swin UNETR’de kaydırılmış pencere dikkat blokları kullanmıştır. "
            "Diğer yandan Ma vd. (2024) tarafından tanıtılan MedSAM ve Wang vd. (2023) tarafından önerilen "
            "SAM-Med3D gibi temel modeller genel amaçlı bölütleme başarısı sunmaktadır; fakat bu modeller "
            "tam otomatik çalışmak yerine kullanıcıdan kutu veya nokta işaretlemesi beklemektedir."
        )

        self.add_heading_2("2.5. 3B Hacimsel Morfometri ve Yüzey Yeniden Yapılandırma")
        self.add_body_para(
            "Sadece bölütleme maskesi üretmek yerine tümörün cm³ cinsinden hacmini ve üç eksendeki "
            "boyutunu çıkarmak tedavi takibi için daha kullanışlı sonuçlar vermektedir (Kickingereder et al., "
            "2019; Wen et al., 2023). Lorensen ve Cline (1987) tarafından önerilen Marching Cubes "
            "algoritması ile 3B etiket hacminden üçgen yüzey ağları (STL) çıkarılarak yüzey alanı ve "
            "küresellik değerleri hesaplanabilmektedir. Tahmin edilen hacimlerin uzman ölçümleriyle "
            "uyumu ise genellikle Bland ve Altman (1986) grafikleri ve ICC ile sınanmaktadır."
        )

        self.add_heading_2("2.6. Literatür Özeti ve Çalışmanın Konumu")
        self.add_body_para(
            "Literatürdeki başlıca çalışmalar Çizelge 2.1’de özetlenmiştir. Güncel Transformer ve büyük "
            "nnU-Net modelleri çoğunlukla yüksek bellekli (24–80 GB VRAM) sunucu GPU’larına ihtiyaç "
            "duymaktadır. Bu çalışmada ise standart bir dizüstü bilgisayar GPU’sunda (4 GB VRAM) eğitilebilen "
            "3B modellerin yanına doğrudan 3B hacim, boyut (Feret, RANO 2.0) ve STL görselleştirme "
            "adımlarını eklemek hedeflenmiştir."
        )

        lit_rows = [
            ["Ronneberger vd. (2015)", "U-Net (2B CNN)", "Biyomedikal 2B", "—", "2B atlama bağlantısı; Z-ekseni bağlamı yok"],
            ["Çiçek vd. (2016)", "3D U-Net", "Böbrek 3B", "—", "Tam 3B bölütleme; yüksek bellek ihtiyacı"],
            ["Milletari vd. (2016)", "V-Net (3B CNN)", "PROMISE12", "—", "Soft Dice kaybı + kalıntı bağlantılar"],
            ["Pereira vd. (2016)", "Küçük Çekirdek CNN", "BraTS 2013/15", "0.88 / 0.83 / 0.77", "2B yama tabanlı; 3B hacim bilgisi sınırlı"],
            ["Havaei vd. (2017)", "İki Yollu 2B CNN", "BraTS 2013", "0.88 / 0.79 / 0.73", "Yerel ve küresel yol; 2B kesit sınırlı"],
            ["Kamnitsas vd. (2017)", "DeepMedic + CRF", "BraTS 2015", "0.90 / 0.75 / 0.72", "Çok ölçekli 3B yama + CRF son işlem"],
            ["Oktay vd. (2018)", "Attention U-Net", "CT Pankreas", "—", "Dikkat kapıları ile hedef bölgeye odaklanma"],
            ["Myronenko (2019)", "3B SegResNet + VAE", "BraTS 2018", "0.91 / 0.86 / 0.82", "GroupNorm ile küçük yığında kararlı kalıntı ağ"],
            ["Kickingereder vd. (2019)", "3B ANN + RANO", "Çok Merkezli MRG", "0.91 / — / 0.86", "Otomatik hacim ölçümü ve sağkalım analizi"],
            ["Isensee vd. (2021)", "nnU-Net", "BraTS / MSD", "0.91 / 0.85 / 0.80", "Kendini yapılandıran ağ; uzun eğitim süresi"],
            ["Wang vd. (2021)", "TransBTS (CNN+ViT)", "BraTS 2019/20", "0.90 / 0.82 / 0.79", "CNN + Transformer darboğazı; yüksek parametre"],
            ["Hatamizadeh vd. (2022a)", "UNETR", "MSD BraTS", "0.90 / 0.84 / 0.79", "ViT kodlayıcı; yüksek veri/VRAM gereksinimi"],
            ["Hatamizadeh vd. (2022b)", "Swin UNETR", "BraTS 2021", "0.93 / 0.88 / 0.86", "Hiyerarşik dikkat; 4 GB VRAM’de çalışması zor"],
            ["Wang vd. (2023)", "SAM-Med3D", "SA-Med3D-140K", "— (İstemli)", "3B nokta/kutu istemi gerektirir"],
            ["Ma vd. (2024)", "MedSAM", "1.5M Maske", "— (İstemli)", "2B dilim ve kullanıcı kutusu gerektirir"],
            ["Bu Çalışma (2026)", "3B SegResNet + Morfometri", "MSD BraTS (n=150)", "Çizelge 4.1’de", "4 GB VRAM’de 3B bölütleme + hacim/STL arayüzü"],
        ]
        self.add_table_with_caption(
            "Çizelge 2.1. Beyin tümörü MRG bölütleme ve 3B analiz literatüründeki öncü çalışmaların karşılaştırması",
            ["Yazar(lar) ve Yıl", "Mimari / Yöntem", "Veri Kümesi", "WT / TC / ET Dice", "Temel Katkı ve Kısıtlar"],
            lit_rows,
            col_widths_cm=[3.3, 3.0, 2.4, 2.3, 4.0],
            font_size_pt=8.5,
            footnote="Not: Önceki çalışmaların Dice değerleri farklı BraTS sürüm ve test kümelerinde (orijinal yayınlarda) raporlanan sonuçlardır.",
        )

    # -------------------------------------------------------------------------
    # CHAPTER 3: MATERYAL VE YÖNTEM
    # -------------------------------------------------------------------------
    def write_chapter_3(self) -> None:
        self.add_heading_1("3. MATERYAL VE YÖNTEM")

        self.add_heading_2("3.1. Veri Kümesi ve Tabakalı Hasta Bölümleme")
        self.add_body_para(
            f"Bu çalışmada, Antonelli vd. (2022) tarafından yayımlanan açık erişimli Medical Segmentation "
            f"Decathlon (MSD) Task01_BrainTumour (BraTS 2016/2017 tabanlı) veri kümesinden rastgele örneklenen "
            f"ve bütünlük doğrulaması tamamlanan {self.eda['n_total']} adet gliom hastası kullanılmıştır. Her "
            f"hastaya ait 4B NIfTI dosyası (.nii.gz) 240×240×155×4 boyutunda olup, 1.0×1.0×1.0 mm³ izotropik "
            f"voksel çözünürlüğünde dört çekirdek MRG sekansını (Kanal 0: FLAIR, Kanal 1: T1w, Kanal 2: T1ce, "
            f"Kanal 3: T2w) içermektedir. Uzman radyologlar tarafından onaylanmış referans maskeler (labelsTr) "
            f"ise 240×240×155 boyutunda 0 (arka plan), 1 (peritümöral ödem, ED), 2 (nekrotik/kontrast tutmayan "
            f"çekirdek, NCR/NET) ve 3 (kontrast tutan aktif tümör, ET) etiketlerinden oluşmaktadır."
        )
        self.add_body_para(
            "Veri sızıntısını (data leakage) kesin olarak önlemek amacıyla bölümleme işlemi kesit değil hasta "
            "düzeyinde gerçekleştirilmiştir. 150 hasta; Tüm Tümör (WT) fiziksel hacim üçte birlik dilimleri "
            "(Küçük, Orta, Büyük) ve Kontrast Tutan Tümör (ET) varlığına göre tabakalandırılarak (seed=42) "
            "105 Eğitim (%70), 20 Doğrulama (%13.3) ve 25 Bağımsız Test (%16.7) kümesine ayrılmıştır. "
            "Kümeler arasındaki klinik hacim dağılımlarının tutarlılığı Çizelge 3.1 ve Şekil 3.1’de sunulmaktadır."
        )

        ov = self.eda["overall"]
        sp_tr = self.eda["splits"]["train"]
        sp_va = self.eda["splits"]["val"]
        sp_te = self.eda["splits"]["test"]
        eda_rows = [
            ["Eğitim Kümesi", str(sp_tr["n_patients"]), str(sp_tr["n_has_et"]),
             f"{sp_tr['wt_vol_cm3']['mean']:.2f} ± {sp_tr['wt_vol_cm3']['std']:.2f} ({sp_tr['wt_vol_cm3']['median']:.2f})",
             f"{sp_tr['tc_vol_cm3']['mean']:.2f} ± {sp_tr['tc_vol_cm3']['std']:.2f}",
             f"{sp_tr['et_vol_cm3']['mean']:.2f} ± {sp_tr['et_vol_cm3']['std']:.2f}"],
            ["Doğrulama Kümesi", str(sp_va["n_patients"]), str(sp_va["n_has_et"]),
             f"{sp_va['wt_vol_cm3']['mean']:.2f} ± {sp_va['wt_vol_cm3']['std']:.2f} ({sp_va['wt_vol_cm3']['median']:.2f})",
             f"{sp_va['tc_vol_cm3']['mean']:.2f} ± {sp_va['tc_vol_cm3']['std']:.2f}",
             f"{sp_va['et_vol_cm3']['mean']:.2f} ± {sp_va['et_vol_cm3']['std']:.2f}"],
            ["Test Kümesi (Bağımsız)", str(sp_te["n_patients"]), str(sp_te["n_has_et"]),
             f"{sp_te['wt_vol_cm3']['mean']:.2f} ± {sp_te['wt_vol_cm3']['std']:.2f} ({sp_te['wt_vol_cm3']['median']:.2f})",
             f"{sp_te['tc_vol_cm3']['mean']:.2f} ± {sp_te['tc_vol_cm3']['std']:.2f}",
             f"{sp_te['et_vol_cm3']['mean']:.2f} ± {sp_te['et_vol_cm3']['std']:.2f}"],
            ["Toplam Veri Kümesi", str(ov["n_patients"]), str(ov["n_has_et"]),
             f"{ov['wt_vol_cm3']['mean']:.2f} ± {ov['wt_vol_cm3']['std']:.2f} ({ov['wt_vol_cm3']['median']:.2f})",
             f"{ov['tc_vol_cm3']['mean']:.2f} ± {ov['tc_vol_cm3']['std']:.2f}",
             f"{ov['et_vol_cm3']['mean']:.2f} ± {ov['et_vol_cm3']['std']:.2f}"],
        ]
        self.add_table_with_caption(
            "Çizelge 3.1. Tabakalı hasta bölümlemesine göre veri kümesi alt bölgelerinin hacim istatistikleri (cm³)",
            ["Veri Kümesi", "Olgu (n)", "ET Pozitif", "WT Ort. ± SS (Medyan)", "TC Ort. ± SS", "ET Ort. ± SS"],
            eda_rows,
            col_widths_cm=[3.2, 1.5, 1.7, 3.6, 2.5, 2.5],
            font_size_pt=9.0,
        )
        self.add_figure(
            config.FIGURES_DIR / "fig01_dataset_eda.png",
            "Şekil 3.1. Çok parametreli 3B beyin MRG sekansları (FLAIR, T1w, T1ce, T2w), uzman etiketi ve veri kümesi hacim dağılımı",
            width_cm=15.0,
        )

        self.add_heading_2("3.2. Görüntü Ön İşleme ve 3B Veri Artırma Hattı")
        self.add_body_para(
            "MRG yoğunluk değerleri dokular arasında mutlak fiziksel bir birime (örneğin BT’deki Hounsfield "
            "birimi gibi) sahip olmadığından, tarayıcı ve çekim protokolü kaynaklı parlaklık sapmalarını "
            "gidermek amacıyla her hastaya ve her MRG sekansına bağımsız ön işleme uygulanmıştır. İlk olarak "
            "dört kanalın herhangi birinde sıfırdan büyük değer taşıyan beyin vokselleri saptanarak 4 voksellik "
            "güvenlik payıyla daraltılmış 3B ön plan sınırlayıcı kutu (CropForeground) çıkarılmış; böylece boş "
            "arka plan hacminin büyük bölümü elenerek uzamsal çözünürlük doğrudan beyin parankimine ayrılmıştır. "
            "Ardından her kanal c için yalnızca beyin maskesi B içindeki vokseller üzerinden %0.5–%99.5 "
            "yüzdelik aralığında aykırı değer kırpması yapılmış ve Denklem (3.1)’deki beyin maskeli Z-skoru "
            "normalizasyonu uygulanmıştır:"
        )
        self.add_equation("I_norm,c(x) = [clip(I_c(x), p_0.5, p_99.5) - μ_c] / (σ_c + ε),   x ∈ B;   0,   x ∉ B", "3.1")

        tshape = tuple(self.eda["target_shape"])
        self.add_body_para(
            f"Normalizasyon sonrasında kırpılmış 4 kanallı görüntüler trilineer interpolasyon ile, ayrık tamsayı "
            f"etiket hacimleri ise en yakın komşu (nearest-neighbor) interpolasyonu ile {tshape[0]}×{tshape[1]}×{tshape[2]} "
            f"boyutuna yeniden örneklenmiştir. Eğitim sırasında aşırı öğrenmeyi engellemek amacıyla yalnızca "
            f"eğitim kümesine (p=0.5 olasılıkla X/Y/Z eksenlerinde 3B çevirme, p=0.3 olasılıkla 90° aksiyal "
            f"döndürme, ön plan voksellerinde [0.90, 1.10] ölçekleme, [-0.10, +0.10] kaydırma, [0.85, 1.15] "
            f"gama kontrast değişimi ve σ∈[0.02, 0.06] Gauss gürültüsü) çevrimiçi 3B veri artırma uygulanmıştır. "
            f"Önerilen uçtan uca sistem akışı Şekil 3.2’de özetlenmiştir."
        )
        self.add_figure(
            config.FIGURES_DIR / "fig02_pipeline_architecture.png",
            "Şekil 3.2. Önerilen uçtan uca 3B MRG bölütleme, hacimsel morfometri ve 3B görselleştirme sistemi akış diyagramı",
            width_cm=15.0,
        )

        self.add_heading_2("3.3. Kullanılan Derin Öğrenme Mimarileri ve Model Seçim Gerekçeleri")
        self.add_body_para(
            "Bu çalışmada mimari tasarımın bölütleme başarımı ve 3B hacim ölçüm doğruluğu üzerindeki etkisini "
            "nesnel olarak incelemek için aynı giriş/çıkış uzayında (4 giriş kanalı → 3 örtüşen çıkış kanalı: "
            "WT, TC, ET) çalışan üç farklı 3B derin öğrenme mimarisi ile bir ağırlıklı olasılık topluluğu "
            "kurulmuştur:"
        )
        self.add_heading_3("3.3.1. 3B U-Net (Temel Referans Mimarisi)")
        self.add_body_para(
            "Çiçek vd. (2016) esas alınarak oluşturulan dört seviyeli 3B U-Net mimarisi, (16, 32, 64, 128) "
            "kanal genişliklerinde simetrik kodlayıcı ve kod çözücü dallarından oluşmaktadır. Her seviyede "
            "çift 3×3×3 evrişim, InstanceNorm3d ve LeakyReLU(0.01) aktivasyonu kullanılmış; alt örnekleme "
            "MaxPool3d(2), yukarı örnekleme ise ConvTranspose3d(2) ile gerçekleştirilmiştir."
        )
        self.add_heading_3("3.3.2. 3B Attention U-Net (Dikkat Kapılı Mimari)")
        self.add_body_para(
            "Oktay vd. (2018) yaklaşımının 3B hacimsel uyarlaması olan 3B Attention U-Net, 3B U-Net omurgasının "
            "her atlama bağlantısına 3B Toplamsal Dikkat Kapıları (AttentionGate3D) eklemektedir. Derin "
            "katmandan gelen geçit sinyali g ile kodlayıcıdan gelen öznitelik haritası x birleştirilerek "
            "Denklem (3.2) uyarınca α ∈ [0, 1] uzamsal dikkat ağırlıkları öğrenilir ve tümör dışı sağlıklı "
            "beyin bölgeleri bastırılır:"
        )
        self.add_equation("α = σ(ψᵀ · ReLU(W_g · g + W_x · x)),      x̂ = α ⊙ x", "3.2")

        self.add_heading_3("3.3.3. 3B SegResNet (Önerilen Ana Mimari)")
        self.add_body_para(
            "Myronenko (2019) tarafından önerilen ve MONAI (Cardoso et al., 2022) kütüphanesi üzerinden "
            "yapılandırılan 3B SegResNet mimarisi, çalışmanın ana modeli olarak seçilmiştir. Mimari; "
            "(1, 2, 2, 4) blok derinliğine sahip asimetrik ve kodlayıcı ağırlıklı bir kalıntı omurgaya, "
            "(1, 1, 1) trilineer yukarı örneklemeli hafif bir kod çözücüye, 16 başlangıç filtresine ve 0.15 "
            "seyreltme (dropout) oranına sahiptir. Her kalıntı blokta Denklem (3.3) ile verilen özdeşlik "
            "kısayolu ve Denklem (3.4)’teki 8 gruplu Grup Normalizasyonu (Wu & He, 2020) uygulanmaktadır:"
        )
        self.add_equation("y = F(x; {W_i}) + x", "3.3")
        self.add_equation("x̂_i = (x_i - μ_G) / √(σ_G² + ε),      y_i = γ · x̂_i + β   (G = 8 kanal grubu)", "3.4")

        self.add_heading_3("3.3.4. Model Seçim Gerekçeleri (Neden 3B SegResNet?)")
        self.add_body_para(
            "Bu projede ana bölütleme modeli olarak 3B SegResNet mimarisinin seçilmesinin başlıca teknik "
            "nedenleri şunlardır: (1) 2B dilimlerin aksine 3B evrişim çekirdekleri Z eksenindeki sürekliliği "
            "koruduğu için 3B yüzey ve hacim hesaplarında basamaklı hatalar azalır. (2) 4 GB VRAM sınırı "
            "nedeniyle eğitim batch_size=1 ile yapılmak zorundadır; bu durumda Batch Normalization yığın "
            "istatistiğini tahmin edemezken Group Normalization (G=8) yığın boyutundan bağımsız biçimde "
            "dengeli gradyan akışı sağlar (Wu & He, 2020). (3) Kalıntı bağlantılar, beyin hacminin küçük "
            "bir kısmını oluşturan ET bölgesinde gradyan sönümlemesini azaltır. (4) Swin UNETR gibi "
            "Transformer modelleri 4 GB VRAM’e sığdırılmakta zorlanırken, MedSAM ve SAM-Med3D kullanıcıdan "
            "kutu/nokta işaretlemesi ister; 3B SegResNet ise otomatik çalışır. (5) Trilineer yukarı "
            "örneklemeli kod çözücü dama tahtası bozulmalarını önler ve 3B Attention U-Net ile oluşturulan "
            "toplulukta sınır keskinliğini iyileştirir."
        )

        # VRAM & Architecture table
        vram_key = f"{tshape[0]}x{tshape[1]}x{tshape[2]}"
        vram_b = self.vram["benchmarks"][vram_key]
        arch_rows = []
        arch_meta = {
            "unet3d": ("InstanceNorm3d", "Simetrik Çift Evrişim + ConvTranspose3d", "Temel 3B referans"),
            "attention_unet3d": ("InstanceNorm3d", "3B Toplamsal Dikkat Kapılı Atlama Bağlantısı", "Sağlıklı dokuyu bastıran uzamsal odak"),
            "segresnet3d": ("GroupNorm (G=8)", "Asimetrik Kalıntı (1,2,2,4) + Trilineer Yukarı Örnekleme", "Yığın=1 kararlılığı, yüksek sınır/hacim uyumu"),
        }
        for m_k in config.MODEL_NAMES:
            vb = vram_b[m_k]
            nrm, feat, rat = arch_meta[m_k]
            arch_rows.append([
                config.MODEL_DISPLAY_NAMES[m_k],
                f"{vb['params']:,}".replace(",", "."),
                nrm,
                f"{vb['peak_vram_mb']:.1f} MB",
                f"{vb['mean_step_ms']:.1f} ms",
                feat,
                rat,
            ])
        self.add_table_with_caption(
            f"Çizelge 3.2. Karşılaştırılan 3B derin öğrenme mimarilerinin yapısal özellikleri ve {vram_key} VRAM kıyaslaması",
            ["Model", "Parametre", "Normalizasyon", "Tepe VRAM", "Adım Süresi", "Mimari Özellik", "Seçim / Kıyaslama Rolü"],
            arch_rows,
            col_widths_cm=[2.55, 1.65, 2.35, 1.65, 1.55, 2.65, 2.6],
            font_size_pt=8.2,
        )

        self.add_heading_2("3.4. Kayıp Fonksiyonu, Optimizasyon ve Donanım Ortamı")
        self.add_body_para(
            "Beyin tümörü alt bölgeleri arasındaki şiddetli sınıf dengesizliğini (özellikle küçük ET hacimlerini) "
            "aşmak için modeller ayrık 4 sınıf yerine doğrudan klinik değerlendirme hedefleri olan örtüşen 3 bölgeyi "
            "(WT, TC, ET) tahmin edecek şekilde eğitilmiştir (Isensee et al., 2021). Kayıp fonksiyonu olarak "
            "Milletari vd. (2016) yumuşak Dice kaybı, ikili çapraz entropi (BCE) ve Lin vd. (2017) odaklı çapraz "
            "entropi (Focal Loss, γ=2.0) kayıplarının ağırlıklı bileşimi (Denklem 3.5–3.7) kullanılmıştır:"
        )
        self.add_equation("L_toplam = 0.60 · L_Dice(σ(ŷ), y) + 0.25 · L_BCE(ŷ, y) + 0.15 · L_Focal(ŷ, y; γ=2.0)", "3.5")
        self.add_equation("L_Dice = 1 - (1 / 3) · Σ_{c=1}^{3} [2·Σ(p_c·y_c) + 1.0] / [Σp_c + Σy_c + 1.0]", "3.6")
        self.add_equation("L_Focal = -(1 / 3N) · Σ_{c,i} (1 - p_t,c,i)^γ · [y_c,i·log(σ(ŷ_c,i)) + (1-y_c,i)·log(1-σ(ŷ_c,i))]", "3.7")

        self.add_body_para(
            f"Tüm modeller Loshchilov ve Hutter (2019) tarafından önerilen AdamW eniyileyicisi (başlangıç öğrenme "
            f"oranı {config.BASE_LR:.0e}, ağırlık azalması {config.WEIGHT_DECAY:.0e}), 3 dönem doğrusal ısınma ve "
            f"ardından {config.MIN_LR:.0e} tabanına inen Kosinüs Tavlama öğrenme oranı çizelgesi (Loshchilov & Hutter, "
            f"2017) ile eğitilmiştir. 4 GB VRAM sınırı içinde etkili yığın boyutunu {config.BATCH_SIZE * config.GRAD_ACCUM_STEPS}’ye çıkarmak için "
            f"{config.GRAD_ACCUM_STEPS} adımlı gradyan biriktirme, gradyan normu kırpma (max_norm=1.0) ve PyTorch FP16 Otomatik Karma Hassasiyet "
            f"(AMP) etkinleştirilmiştir. Eğitim hiperparametreleri, 3B veri artırma politikaları ve donanım/yazılım "
            f"yapılandırması Çizelge 3.3’te özetlenmektedir."
        )
        hp_rows = [
            ["Giriş / Çıkış Tensor Boyutu", f"4×{tshape[0]}×{tshape[1]}×{tshape[2]} (FLAIR, T1w, T1ce, T2w) → 3×{tshape[0]}×{tshape[1]}×{tshape[2]} (WT, TC, ET)"],
            ["Yığın & Gradyan Biriktirme", f"Fiziksel batch_size={config.BATCH_SIZE}, grad_accum={config.GRAD_ACCUM_STEPS} (Etkin yığın = {config.BATCH_SIZE * config.GRAD_ACCUM_STEPS})"],
            ["Eniyileyici & Öğrenme Oranı", f"AdamW (lr={config.BASE_LR:.0e}, weight_decay={config.WEIGHT_DECAY:.0e}), 3 dönem ısınma + Kosinüs Tavlama (min={config.MIN_LR:.0e})"],
            ["Hassasiyet & Düzenlileştirme", f"FP16 AMP (GradScaler), Gradyan norm kırpma ≤ {config.MAX_GRAD_NORM}, Dropout = 0.10–0.15"],
            ["Çevrimiçi 3B Veri Artırma", "3B eksen çevirme (p=0.5), 90° aksiyal döndürme (p=0.3), ölçek [0.9,1.1], kaydırma ±0.1, gama [0.85,1.15], Gauss gürültüsü"],
            ["Donanım & Yazılım Ortamı", "Intel Core i5-12500H, 16 GB RAM, NVIDIA RTX 3050 Laptop (4 GB VRAM, CUDA 12.6), Python 3.11, PyTorch & MONAI"],
        ]
        self.add_table_with_caption(
            "Çizelge 3.3. Deneylerde kullanılan eğitim hiperparametreleri, 3B veri artırma ve donanım ortamı",
            ["Bileşen / Parametre", "Kullanılan Yapılandırma"],
            hp_rows,
            col_widths_cm=[4.8, 10.2],
            font_size_pt=8.8,
        )

        self.add_heading_2("3.5. Son İşleme, 3B Fiziksel Morfometri ve Yüzey Ağı Oluşturma")
        self.add_body_para(
            "Test aşamasında her hastaya 8 yönlü 3B eksen çevirme Test Zamanı Artırma (TTA) uygulanarak elde "
            "edilen 3 kanallı olasılık haritaları, trilineer ters örnekleme ile hastanın orijinal kırpma kutusu "
            "aracılığıyla doğal 240×240×155 uzayına geri yerleştirilmiştir. Ardından ET ⊆ TC ⊆ WT hiyerarşik "
            "bütünlüğü zorlanarak 4 sınıflı ayrık etikete dönüştürülmüştür. Doğrulama kümesi üzerinde yapılan "
            "sınamada (ham ortalama Dice = "
            f"{self.val_sel['val_segresnet_raw_mean_dice']:.4f}, son işlem sonrası = {self.val_sel['val_segresnet_postproc_mean_dice']:.4f}), "
            "200 mm³ altındaki izole WT gürültü parçacıklarını ve 20 mm³ altındaki tekil ET beneklerini temizleyen "
            "3B bağlı bileşen süzgeci ile ağırlıklı topluluk ağırlıkları "
            f"({self.val_sel['chosen_weight_segresnet']:.1f}×SegResNet + {self.val_sel['chosen_weight_attunet']:.1f}×Att.U-Net) "
            "test kümesine hiç dokunulmadan doğrulama kümesinde belirlenmiştir."
        )
        self.add_body_para(
            "Doğal fiziksel uzaydaki her bölütlenmiş tümör maskesi üzerinden voksel boyutları (dx, dy, dz) mm "
            "dikkate alınarak fiziksel hacim V, eşdeğer küre çapı d_eq (Denklem 3.8), 3B sınırlayıcı kutu (Lx, Ly, Lz), "
            "dışbükey kabuk (convex hull) üzerinden 3B maksimum Feret çapı, en geniş aksiyal kesitte RANO 2.0 "
            "çapları (D₁×D₂), Lorensen ve Cline (1987) Marching Cubes yüzey alanı A (mm²), küresellik indeksi Ψ ve "
            "yüzey/hacim oranı SVR (Denklem 3.9) hesaplanmıştır:"
        )
        self.add_equation("V_cm3 = N_voksel · (dx · dy · dz) / 1000,      d_eq = (6 · V_mm3 / π)^(1/3)", "3.8")
        self.add_equation("Ψ = [π^(1/3) · (6 · V_mm3)^(2/3)] / A_mm2,      SVR = A_mm2 / V_mm3", "3.9")

        self.add_heading_2("3.6. Değerlendirme Metrikleri ve İstatistiksel Analiz")
        self.add_body_para(
            "Bölütleme başarımı Dice (1945) benzerlik katsayısı (DSC), Jaccard indeksi (IoU), Duyarlılık, Özgüllük, "
            "Kesinlik ve Huttenlocher vd. (1993) tarafından tanımlanan sınır hatasına duyarlı %95 Hausdorff Mesafesi "
            "(HD95, mm) ile ölçülmüştür (Denklem 3.10). Modeller arasındaki farkların istatistiksel anlamlılığı eşleştirilmiş "
            "Wilcoxon işaretli sıralar testi (α=0.05) ile sınanmıştır. Hacimsel ölçüm doğruluğu ise MAE, RMSE, MAPE, "
            "Pearson korelasyonu (r), R², Denklem (3.11)’de verilen iki yönlü mutlak uyum ICC(2,1) ve Bland ve Altman "
            "(1986) sapma ± 1.96 SS uyum sınırları ile değerlendirilmiştir:"
        )
        self.add_equation("DSC = 2·TP / (2·TP + FP + FN),      IoU = TP / (TP + FP + FN),      HD95 = P_95(d(∂P, ∂G) ∪ d(∂G, ∂P))", "3.10")
        self.add_equation("ICC(2,1) = (MS_R - MS_E) / [MS_R + (k - 1)·MS_E + k·(MS_C - MS_E) / n]", "3.11")

    # -------------------------------------------------------------------------
    # CHAPTER 4: DENEYSEL BULGULAR VE TARTIŞMA
    # -------------------------------------------------------------------------
    def write_chapter_4(self) -> None:
        self.add_heading_1("4. DENEYSEL BULGULAR VE TARTIŞMA")

        self.add_heading_2("4.1. Eğitim ve Doğrulama Yakınsama Analizi")
        h_unet = self.histories["unet3d"]
        h_att = self.histories["attention_unet3d"]
        h_seg = self.histories["segresnet3d"]
        self.add_body_para(
            f"Üç mimarinin eğitim ve doğrulama süreçleri NVIDIA RTX 3050 (4 GB VRAM) GPU üzerinde karma "
            f"hassasiyetle sorunsuz biçimde tamamlanmıştır. 3B U-Net {h_unet['epochs_completed']} dönemde "
            f"({h_unet['train_time_sec']/60:.1f} dk) en iyi doğrulama ortalama Dice değerine {h_unet['best_epoch']}. "
            f"dönemde ({h_unet['best_val_mean_dice']:.4f}), 3B Attention U-Net {h_att['epochs_completed']} dönemde "
            f"({h_att['train_time_sec']/60:.1f} dk) en iyi {h_att['best_epoch']}. dönemde "
            f"({h_att['best_val_mean_dice']:.4f}), 3B SegResNet ise {h_seg['epochs_completed']} dönemde "
            f"({h_seg['train_time_sec']/60:.1f} dk) en iyi {h_seg['best_epoch']}. dönemde "
            f"({h_seg['best_val_mean_dice']:.4f}) ulaşmıştır. Şekil 4.1’de eğitim ve doğrulama kayıp eğrilerinin "
            f"aşırı öğrenme göstermeden kararlı biçimde alçaldığı, 3B SegResNet’in özellikle tümör çekirdeği (TC) "
            f"ve kontrast tutan tümör (ET) bölgelerinde daha hızlı ve yüksek bir yakınsama platosuna oturduğu görülmektedir."
        )
        self.add_figure(
            config.FIGURES_DIR / "fig03_training_curves.png",
            "Şekil 4.1. Modellerin eğitim/doğrulama kayıp eğrileri, ortalama Dice yakınsaması ve 3B SegResNet bölge bazlı gelişimi",
            width_cm=15.0,
        )

        self.add_heading_2("4.2. Bağımsız Test Kümesi Bölütleme Başarımı ve İstatistiksel Karşılaştırma")
        unet_r = self.summary_df[self.summary_df["model"] == "unet3d"].iloc[0]
        att_r = self.summary_df[self.summary_df["model"] == "attention_unet3d"].iloc[0]
        seg_r = self.summary_df[self.summary_df["model"] == "segresnet3d"].iloc[0]
        ens_r = self.summary_df[self.summary_df["model"] == "ensemble_segresnet_attunet"].iloc[0]
        self.add_body_para(
            f"Hiçbir eğitim veya hiperparametre seçimine dâhil edilmeyen 25 hastadan oluşan bağımsız test kümesi "
            f"üzerinde doğal 240×240×155 (1.0 mm³) MRG uzayında elde edilen sonuçlar Çizelge 4.1 ve Şekil 4.2’de "
            f"sunulmaktadır. Doğrulama kümesinde en yüksek başarımı elde eden 3B SegResNet (0.8060) ve ağırlıklı "
            f"olasılık topluluğu ({self.val_sel['chosen_weight_segresnet']:.1f}×SegResNet + "
            f"{self.val_sel['chosen_weight_attunet']:.1f}×Attention U-Net; doğrulama TTA Dice=0.8256), test kümesinde "
            f"de Tüm Tümör (WT: {seg_r['wt_dice_mean']:.4f} ve {ens_r['wt_dice_mean']:.4f}), Tümör Çekirdeği "
            f"(TC: {seg_r['tc_dice_mean']:.4f} ve {ens_r['tc_dice_mean']:.4f}) ve sınır doğruluğu HD95 "
            f"({seg_r['mean_hd95_mm_mean']:.2f} mm ve {ens_r['mean_hd95_mm_mean']:.2f} mm) bakımından 3B U-Net "
            f"(WT={unet_r['wt_dice_mean']:.4f}, TC={unet_r['tc_dice_mean']:.4f}, HD95={unet_r['mean_hd95_mm_mean']:.2f} mm) "
            f"ve 3B Attention U-Net’i ({att_r['wt_dice_mean']:.4f}, {att_r['tc_dice_mean']:.4f}, "
            f"{att_r['mean_hd95_mm_mean']:.2f} mm) geride bırakmıştır. Ayrıca 3B SegResNet {seg_r['mean_dice_median']:.4f} "
            f"medyan Dice ile tüm modeller arasında en yüksek medyan test başarımını yakalamıştır."
        )
        self.add_body_para(
            f"Öte yandan aritmetik ortalama Dice değerinde 3B U-Net’in ({unet_r['mean_dice_mean']:.4f}), topluluk "
            f"({ens_r['mean_dice_mean']:.4f}) ve 3B SegResNet’in ({seg_r['mean_dice_mean']:.4f}) yaklaşık "
            f"0.002–0.007 puan önünde görünmesinin nedeni ET bölgesindeki bir-iki uç olgunun (özellikle çok küçük "
            f"veya kontrast tutmayan BRATS_042 ve BRATS_176 vakalarında sıfıra yakın/sıfır ET Dice skoru) aritmetik "
            f"ortalamayı aşağı çekmesidir. Çizelge 4.2’deki eşleştirilmiş Wilcoxon işaretli sıralar testi, 3B U-Net "
            f"ile 3B SegResNet (p=0.6150) veya topluluk (p=0.2752) arasındaki ortalama Dice farkının istatistiksel "
            f"olarak anlamlı olmadığını; buna karşın topluluk modelinin tekli 3B SegResNet’e kıyasla WT (p=0.00025), "
            f"ET (p=0.00083) ve ortalama Dice (p=0.0203) metriklerinde istatistiksel olarak anlamlı iyileşme "
            f"sağladığını doğrulamaktadır."
        )

        comp_rows = []
        for _, r in self.summary_df.iterrows():
            comp_rows.append([
                r["display_name"],
                f"{r['wt_dice_mean']:.4f} ± {r['wt_dice_std']:.3f}",
                f"{r['tc_dice_mean']:.4f} ± {r['tc_dice_std']:.3f}",
                f"{r['et_dice_mean']:.4f} ± {r['et_dice_std']:.3f}",
                f"{r['mean_dice_mean']:.4f} ± {r['mean_dice_std']:.3f}",
                f"{r['mean_dice_median']:.4f}",
                f"{r['mean_hd95_mm_mean']:.2f} ± {r['mean_hd95_mm_std']:.2f}",
                f"{r['inference_sec']:.2f} sn",
            ])
        self.add_table_with_caption(
            "Çizelge 4.1. Bağımsız test kümesinde (n=25) doğal MRG uzayı bölütleme metrikleri (Ortalama ± SS ve Medyan)",
            ["Model", "WT Dice", "TC Dice", "ET Dice", "Ort. Dice", "Medyan Dice", "Ort. HD95 (mm)", "Süre"],
            comp_rows,
            col_widths_cm=[3.15, 1.85, 1.85, 1.85, 1.85, 1.35, 1.75, 1.35],
            font_size_pt=8.1,
            footnote="Not: Tüm modellerde 8-yönlü 3B TTA ve doğrulama kümesinde onaylanmış 3B bağlı bileşen son işlemi uygulanmıştır.",
        )
        self.add_figure(
            config.FIGURES_DIR / "fig04_model_comparison.png",
            "Şekil 4.2. Test kümesinde modellerin bölge bazlı Dice çubuk grafiği, hasta bazlı Dice ve HD95 kutu grafikleri",
            width_cm=15.0,
        )

        # Wilcoxon Table
        w_rows = []
        for _, wr in self.wilcoxon_df.iterrows():
            if wr["metric"] in ("mean_dice", "wt_dice", "tc_dice", "et_dice", "mean_hd95_mm"):
                sig_txt = "Evet (p < 0.05)" if wr["significant_0_05"] else "Hayır"
                w_rows.append([
                    f"{config.MODEL_DISPLAY_NAMES.get(wr['model_a'], wr['model_a'])} vs. "
                    f"{config.MODEL_DISPLAY_NAMES.get(wr['model_b'], wr['model_b'])}",
                    wr["metric"].upper(),
                    f"{wr['mean_diff_a_minus_b']:+.4f}",
                    f"{wr['p_value']:.4f}",
                    sig_txt,
                ])
        self.add_table_with_caption(
            "Çizelge 4.2. Eşleştirilmiş Wilcoxon işaretli sıralar testi ile modeller arası istatistiksel anlamlılık analizi",
            ["Karşılaştırılan Modeller (A vs. B)", "Metrik", "Ortalama Fark (A−B)", "p-değeri", "Anlamlılık (α=0.05)"],
            w_rows,
            col_widths_cm=[6.2, 2.3, 2.3, 2.0, 2.2],
            font_size_pt=8.5,
        )

        self.add_heading_2("4.3. 3B Hacimsel ve Morfometrik Ölçüm Doğruluğu")
        ag_wt = self.agreement["regions"]["WT"]
        ag_tc = self.agreement["regions"]["TC"]
        ag_et = self.agreement["regions"]["ET"]
        ag_fer = self.agreement["wt_feret_3d_agreement"]
        self.add_body_para(
            f"Bölütlenen maskelerin klinik 3B boyut ve hacim ölçüm güvenilirliği, uzman referans etiketlerinden "
            f"hesaplanan gerçek fiziksel değerlerle karşılaştırılarak doğrulanmıştır (Çizelge 4.3 ve Şekil 4.3). "
            f"WT, TC ve ET bölgeleri için sırasıyla r={ag_wt['pearson_r']:.4f} (R²={ag_wt['r2']:.4f}), "
            f"r={ag_tc['pearson_r']:.4f} (R²={ag_tc['r2']:.4f}) ve r={ag_et['pearson_r']:.4f} (R²={ag_et['r2']:.4f}) "
            f"düzeyinde yüksek doğrusal korelasyon elde edilmiştir. İki yönlü mutlak uyum Sınıf İçi Korelasyon "
            f"Katsayısı ICC(2,1) tüm bölgelerde yüksek klinik uyuma işaret etmekte olup, Bland-Altman analizinde "
            f"ortalama sistematik sapma WT için {ag_wt['bias_cm3']:+.2f} cm³, TC için {ag_tc['bias_cm3']:+.2f} cm³ "
            f"ve ET için {ag_et['bias_cm3']:+.2f} cm³ olarak düşük kalmıştır. Ek olarak maksimum 3B Feret çapı "
            f"ölçümünde MAE={ag_fer['mae_cm3']:.2f} mm ve r={ag_fer['pearson_r']:.4f} uyumu gözlenmiştir."
        )

        ag_rows = []
        for r_k, r_lbl in [("WT", "Tüm Tümör (WT)"), ("TC", "Tümör Çekirdeği (TC)"), ("ET", "Kontrast Tutan (ET)")]:
            s = self.agreement["regions"][r_k]
            ag_rows.append([
                r_lbl,
                f"{s['gt_mean_cm3']:.2f} / {s['pred_mean_cm3']:.2f}",
                f"{s['mae_cm3']:.2f}",
                f"{s['rmse_cm3']:.2f}",
                f"%{s['mape_pct']:.1f}",
                f"{s['pearson_r']:.4f}",
                f"{s['r2']:.4f}",
                f"{s['icc_2_1']:.4f}",
                f"{s['bias_cm3']:+.2f} [{s['loa_low_cm3']:+.1f}, {s['loa_high_cm3']:+.1f}]",
            ])
        self.add_table_with_caption(
            "Çizelge 4.3. Test kümesi (n=25) üzerinde 3B hacimsel tahminlerin uzman referansı ile klinik uyum istatistikleri",
            ["Bölge", "Ort. (GT/Tah.) cm³", "MAE cm³", "RMSE cm³", "MAPE", "Pearson r", "R²", "ICC(2,1)", "Bland-Altman Sapma [LoA]"],
            ag_rows,
            col_widths_cm=[2.35, 2.2, 1.2, 1.3, 1.2, 1.35, 1.15, 1.55, 2.7],
            font_size_pt=8.2,
        )
        self.add_figure(
            config.FIGURES_DIR / "fig05_volumetric_agreement.png",
            "Şekil 4.3. Test kümesinde WT, TC ve ET bölgeleri için hacimsel doğrusal regresyon ve Bland-Altman klinik uyum grafikleri",
            width_cm=15.0,
        )

        # Sample morphometry table for top 6 diverse test patients (full 25 patients in EK-1)
        m_sorted = self.morph_df.sort_values("gt_wt_vol_cm3", ascending=False).reset_index(drop=True)
        pick_idx = [0, 4, 9, 14, 19, len(m_sorted) - 1]
        pick_idx = sorted(set(i for i in pick_idx if i < len(m_sorted)))
        m_rows = []
        for idx_p in pick_idx:
            r = m_sorted.iloc[idx_p]
            m_rows.append([
                r["patient_id"],
                f"{r['pred_wt_vol_cm3']:.2f} ({r['gt_wt_vol_cm3']:.2f})",
                f"{r['pred_tc_vol_cm3']:.2f} / {r['pred_et_vol_cm3']:.2f}",
                f"{r['pred_wt_bbox_lx_mm']:.0f}×{r['pred_wt_bbox_ly_mm']:.0f}×{r['pred_wt_bbox_lz_mm']:.0f}",
                f"{r['pred_wt_feret_max_3d_mm']:.1f}",
                f"{r['pred_wt_rano_d1_mm']:.1f}×{r['pred_wt_rano_d2_mm']:.1f}",
                f"{r['pred_wt_surface_area_mm2']:.0f}",
                f"{r['pred_wt_sphericity']:.3f}",
                r["pred_wt_localization_tr"],
            ])
        self.add_table_with_caption(
            "Çizelge 4.4. Seçilmiş test olguları için 3B fiziksel boyut, RANO 2.0 ve şekil morfometrisi raporu (tüm olgular EK-1’dedir)",
            ["Hasta ID", "WT cm³ (GT)", "TC / ET cm³", "3B Kutu (mm)", "Feret 3B", "RANO (mm)", "Yüzey mm²", "Ψ", "Anatomik Konum"],
            m_rows,
            col_widths_cm=[2.1, 2.0, 1.75, 1.85, 1.15, 1.6, 1.25, 1.1, 2.2],
            font_size_pt=7.8,
        )

        self.add_heading_2("4.4. Çok Düzlemli Nitel Bölütleme ve 3B Tümör Yeniden Yapılandırma Bulguları")
        df_rank = self.morph_df.sort_values("mean_dice", ascending=False).reset_index(drop=True)
        c_best = df_rank.head(6).sort_values("gt_wt_vol_cm3", ascending=False).iloc[0]
        c_med = df_rank.iloc[len(df_rank) // 2]
        c_chal = df_rank[~df_rank["patient_id"].isin([c_best["patient_id"], c_med["patient_id"]])].iloc[-1]
        self.add_body_para(
            f"Nicel ölçütleri desteklemek amacıyla test kümesinden üç temsili vakanın çok düzlemli (aksiyal, "
            f"koronal, sagital) 2B dilim karşılaştırması Şekil 4.4’te, Marching Cubes tabanlı 3B beyin içi "
            f"rekonstrüksiyonları ise Şekil 4.5’te sunulmaktadır: (1) Yüksek başarımlı büyük gliom olgusu "
            f"({c_best['patient_id']}): Ortalama Dice = {c_best['mean_dice']:.3f}, tahmin/uzman WT hacmi = "
            f"{c_best['pred_wt_vol_cm3']:.2f} / {c_best['gt_wt_vol_cm3']:.2f} cm³, 3B Feret çapı = "
            f"{c_best['pred_wt_feret_max_3d_mm']:.1f} mm; (2) Ortanca başarımlı olgu ({c_med['patient_id']}): "
            f"Ortalama Dice = {c_med['mean_dice']:.3f}, WT hacmi = {c_med['pred_wt_vol_cm3']:.2f} / "
            f"{c_med['gt_wt_vol_cm3']:.2f} cm³; (3) Zorlu / düzensiz morfolojili olgu ({c_chal['patient_id']}): "
            f"Ortalama Dice = {c_chal['mean_dice']:.3f}, WT hacmi = {c_chal['pred_wt_vol_cm3']:.2f} / "
            f"{c_chal['gt_wt_vol_cm3']:.2f} cm³. Modellerin ödem sınırlarını, iç nekrotik boşlukları ve "
            f"kontrast tutan halkaları anatomik olarak tutarlı biçimde yakaladığı; zorlu olguda ise ince ET "
            f"halkası ve dağınık ödem uçlarında sınırlı sapmalar oluşabildiği görülmektedir."
        )
        self.add_figure(
            config.FIGURES_DIR / "fig06_qualitative_multiplanar.png",
            "Şekil 4.4. Üç temsili test hastasında çok düzlemli (aksiyal, koronal, sagital) uzman maskesi ve üç modelin nitel karşılaştırması",
            width_cm=15.0,
        )
        self.add_figure(
            config.FIGURES_DIR / "fig07_3d_tumor_reconstruction.png",
            "Şekil 4.5. Marching Cubes algoritmasıyla oluşturulan 3B beyin içi tümör rekonstrüksiyonu, 3B sınırlayıcı kutu ve morfometri kartı",
            width_cm=15.0,
        )

        self.add_heading_2("4.5. Geliştirilen Etkileşimli 3B Arayüzler ve Dışa Aktarım")
        self.add_body_para(
            "Eğitilen modelleri pratik olarak kullanabilmek amacıyla hem Streamlit tabanlı bir masaüstü/yerel "
            "arayüz (app.py, Şekil 4.6 ve Şekil 4.7) hem de Starlette + WebGL altyapılı bir web platformu "
            "(web_server.py / NeuroVol 3D) hazırlanmıştır. Kullanıcı bu ekranlar üzerinden 25 test hastasını "
            "inceleyebildiği gibi yeni bir 4B NIfTI (.nii.gz) dosyası yükleyip canlı GPU bölütleme "
            "çalıştırabilmekte; aksiyal/koronal/sagital kesitleri, TP/FP/FN hata haritalarını ve 3B beyin-tümör "
            "sahnesini katman açıp kapayarak döndürebilmektedir. Ayrıca tek tıkla JSON/CSV boyut raporları ile "
            "STL dosyaları indirilebilmekte; outputs/interactive_3d/ altında tarayıcıda sunucusuz açılabilen "
            "10 adet HTML 3B görüntüleyici ve outputs/meshes_stl/ altında 35 adet STL dosyası yer almaktadır."
        )
        dash_fig = config.FIGURES_DIR / "fig08_streamlit_dashboard.png"
        if dash_fig.exists():
            self.add_figure(
                dash_fig,
                "Şekil 4.6. Geliştirilen Streamlit tabanlı arayüzün çok düzlemli 2B dilim inceleyici ve KPI görünümü",
                width_cm=15.0,
            )
        dash_3d_fig = config.FIGURES_DIR / "fig08b_streamlit_3d_tab.png"
        if dash_3d_fig.exists():
            self.add_figure(
                dash_3d_fig,
                "Şekil 4.7. Geliştirilen Streamlit arayüzünde etkileşimli 3B Plotly beyin-tümör rekonstrüksiyonu ve morfometri tablosu",
                width_cm=15.0,
            )

        self.add_heading_2("4.6. Literatürle Karşılaştırma, Hata Analizi ve Kısıtlar")
        self.add_body_para(
            "Elde edilen sonuçlar, 4 GB VRAM sınırı ve 150 hastadan oluşan alt küme altında bile GroupNorm "
            "destekli 3B SegResNet ve topluluk modelinin WT, TC ve ET bölgelerinde yüksek hacimsel uyum "
            "(sırasıyla 0.9226, 0.9129 ve 0.9587 ICC) yakaladığını göstermektedir. En belirgin hata kaynağı, "
            "bazı olgularda 1–2 mm kalınlığındaki ince kontrast tutan (ET) halkaların veya küçük yanlış "
            "pozitif odakların 128×128×128 çalışma çözünürlüğünde ayrıntı kaybına uğramasıdır (örneğin "
            "BRATS_042 ve BRATS_176 olguları). Bunun dışında deneylerin MSD Task01 içindeki 150 olguluk "
            "örneklemle sınırlı olması ve donanım belleği nedeniyle tam 240×240×155 çözünürlükte yama "
            "tabanlı eğitim yerine yeniden örneklenmiş hacim yaklaşımının seçilmesi başlıca kısıtlar "
            "olarak görülmektedir."
        )

    # -------------------------------------------------------------------------
    # CHAPTER 5: SONUÇ VE ÖNERİLER
    # -------------------------------------------------------------------------
    def write_chapter_5(self) -> None:
        self.add_heading_1("5. SONUÇLAR VE ÖNERİLER")

        self.add_heading_2("5.1. Sonuçlar")
        ens_row = self.summary_df[self.summary_df["model"] == "ensemble_segresnet_attunet"].iloc[0]
        seg_row = self.summary_df[self.summary_df["model"] == "segresnet3d"].iloc[0]
        ag_wt = self.agreement["regions"]["WT"]
        ag_tc = self.agreement["regions"]["TC"]
        ag_et = self.agreement["regions"]["ET"]
        self.add_body_para(
            "Bu projede çok parametreli 3B beyin MRG görüntülerinden derin öğrenme ile otomatik tümör "
            "bölütleme, 3B boyut ve hacim hesaplama ve 3B görselleştirme adımlarını bir araya getiren "
            "uygulamalı bir çalışma tamamlanmıştır. Elde edilen başlıca sonuçlar şunlardır:"
        )
        self.add_bullet_para(
            "Model Karşılaştırması ve Seçim: ",
            f"Aynı ön işleme, artırma ve Dice+BCE+Focal kayıp koşullarında 3B SegResNet doğrulamada en "
            f"yüksek başarımı (0.8060) ve testte en yüksek medyan Dice skorunu ({seg_row['mean_dice_median']:.4f}) "
            f"vermiştir. 3B Attention U-Net ile kurulan olasılık topluluğu ise bağımsız testte "
            f"WT={ens_row['wt_dice_mean']:.4f}, TC={ens_row['tc_dice_mean']:.4f} ve modeller arasında en düşük "
            f"sınır hatası olan HD95={ens_row['mean_hd95_mm_mean']:.2f} mm (Ort. Dice={ens_row['mean_dice_mean']:.4f}) "
            f"sonucuna ulaşmıştır."
        )
        self.add_bullet_para(
            "3B Hacim ve Boyut Tutarlılığı: ",
            f"Orijinal fiziksel uzayda hesaplanan 3B tümör hacimleri uzman referansı ile WT, TC ve ET "
            f"bölgelerinde sırasıyla {ag_wt['icc_2_1']:.4f}, {ag_tc['icc_2_1']:.4f} ve {ag_et['icc_2_1']:.4f} "
            f"ICC(2,1) uyumu ve {ag_wt['mae_cm3']:.2f} / {ag_tc['mae_cm3']:.2f} / {ag_et['mae_cm3']:.2f} cm³ "
            f"MAE göstermiştir."
        )
        self.add_bullet_para(
            "3B Görselleştirme ve Pratik Kullanım: ",
            "Marching Cubes ile üretilen STL dosyaları, RANO 2.0 ve Feret çapı ölçümleri hem Streamlit hem de "
            "tarayıcı tabanlı web arayüzü üzerinden tek dizüstü GPU’sunda hasta başına saniyeler içinde "
            "görüntülenebilir hâle getirilmiştir."
        )

        self.add_heading_2("5.2. Öneriler")
        self.add_body_para(
            "İleride yapılacak çalışmalarda sistemin geliştirilmesi için şunlar denenebilir: (1) BraTS "
            "2021/2023 gibi daha geniş çok merkezli veri kümeleri ve farklı tümör tipleri üzerinde testlerin "
            "genişletilmesi; (2) 4 GB VRAM üzerinde 240×240×155 tam çözünürlüklü kayan pencere (sliding-window) "
            "yama eğitimi uygulanarak ince ET sınırlarının daha iyi yakalanması; (3) Aynı hastaya ait farklı "
            "tarihli takip taramalarının karşılaştırılıp tümör büyüme/küçülme oranının otomatik raporlanması."
        )

    # -------------------------------------------------------------------------
    # KAYNAKLAR (APA 7 Verified References - strictly matching in-text citations)
    # -------------------------------------------------------------------------
    def write_references(self) -> None:
        self.add_heading_1("KAYNAKLAR")
        refs = [
            "Antonelli, M., Reinke, A., Bakas, S., Farahani, K., Kopp-Schneider, A., Landman, B. A., Litjens, G., Menze, B., Ronneberger, O., Summers, R. M., van Ginneken, B., Bilello, M., Bilic, P., Christ, P. F., Do, R. K. G., Gollub, M. J., Heckers, S. H., Huisman, H., Jarnagin, W. R., ... Cardoso, M. J. (2022). The Medical Segmentation Decathlon. Nature Communications, 13(1), 4128. https://doi.org/10.1038/s41467-022-30695-9",
            "Bakas, S., Akbari, H., Sotiras, A., Bilello, M., Rozycki, M., Kirby, J. S., Freymann, J. B., Farahani, K., & Davatzikos, C. (2017). Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. Scientific Data, 4, 170117. https://doi.org/10.1038/sdata.2017.117",
            "Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. The Lancet, 327(8476), 307-310. https://doi.org/10.1016/S0140-6736(86)90837-8",
            "Cardoso, M. J., Li, W., Brown, R., Ma, N., Kerfoot, E., Wang, Y., Murrey, B., Myronenko, A., Zhao, C., Yang, D., Nath, V., He, Y., Xu, Z., Hatamizadeh, A., Zhu, W., Liu, Y., Zheng, M., Tang, Y., Yang, I., ... Feng, A. (2022). MONAI: An open-source framework for deep learning in healthcare. arXiv:2211.02701. https://doi.org/10.48550/arXiv.2211.02701",
            "Çiçek, Ö., Abdulkadir, A., Lienkamp, S. S., Brox, T., & Ronneberger, O. (2016). 3D U-Net: Learning dense volumetric segmentation from sparse annotation. In Medical Image Computing and Computer-Assisted Intervention – MICCAI 2016 (LNCS 9901, pp. 424-432). Springer. https://doi.org/10.1007/978-3-319-46723-8_49",
            "Dice, L. R. (1945). Measures of the amount of ecologic association between species. Ecology, 26(3), 297-302. https://doi.org/10.2307/1932409",
            "Hatamizadeh, A., Nath, V., Tang, Y., Yang, D., Roth, H. R., & Xu, D. (2022b). Swin UNETR: Swin transformers for semantic segmentation of brain tumors in MRI images. In Brainlesion: Glioma, Multiple Sclerosis, Stroke and Traumatic Brain Injuries (LNCS 12962, pp. 272-284). Springer. https://doi.org/10.1007/978-3-031-08999-2_22",
            "Hatamizadeh, A., Tang, Y., Nath, V., Yang, D., Myronenko, A., Landman, B., Roth, H. R., & Xu, D. (2022a). UNETR: Transformers for 3D medical image segmentation. In IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) (pp. 574-584). IEEE. https://doi.org/10.1109/WACV51458.2022.00181",
            "Havaei, M., Davy, A., Warde-Farley, D., Biard, A., Courville, A., Bengio, Y., Pal, C., Jodoin, P. M., & Larochelle, H. (2017). Brain tumor segmentation with deep neural networks. Medical Image Analysis, 35, 18-31. https://doi.org/10.1016/j.media.2016.05.004",
            "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 770-778). IEEE. https://doi.org/10.1109/CVPR.2016.90",
            "Huttenlocher, D. P., Klanderman, G. A., & Rucklidge, W. J. (1993). Comparing images using the Hausdorff distance. IEEE Transactions on Pattern Analysis and Machine Intelligence, 15(9), 850-863. https://doi.org/10.1109/34.232073",
            "Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: A self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 18(2), 203-211. https://doi.org/10.1038/s41592-020-01008-z",
            "Kamnitsas, K., Ledig, C., Newcombe, V. F. J., Simpson, J. P., Kane, A. D., Menon, D. K., Rueckert, D., & Glocker, B. (2017). Efficient multi-scale 3D CNN with fully connected CRF for accurate brain lesion segmentation. Medical Image Analysis, 36, 61-78. https://doi.org/10.1016/j.media.2016.10.004",
            "Kickingereder, P., Isensee, F., Tursunova, I., Petersen, J., Neuberger, U., Bonekamp, D., Brugnara, G., Schell, M., Kessler, T., Foltyn, M., Harting, I., Sahm, F., Prager, M., Nowosielski, M., Wick, A., Nolden, M., Radbruch, A., Debus, J., Schlemmer, H. P., ... Maier-Hein, K. H. (2019). Automated quantitative tumour response assessment of MRI in neuro-oncology with artificial neural networks: A multicentre, retrospective study. The Lancet Oncology, 20(5), 728-740. https://doi.org/10.1016/S1470-2045(19)30098-1",
            "Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In IEEE International Conference on Computer Vision (ICCV) (pp. 2980-2988). IEEE. https://doi.org/10.1109/ICCV.2017.324",
            "Lorensen, W. E., & Cline, H. E. (1987). Marching cubes: A high resolution 3D surface construction algorithm. ACM SIGGRAPH Computer Graphics, 21(4), 163-169. https://doi.org/10.1145/37402.37422",
            "Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. International Conference on Learning Representations (ICLR), arXiv:1608.03983.",
            "Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. International Conference on Learning Representations (ICLR). https://doi.org/10.48550/arXiv.1711.05101",
            "Louis, D. N., Perry, A., Wesseling, P., Brat, D. J., Cree, I. A., Figarella-Branger, D., Hawkins, C., Ng, H. K., Pfister, S. M., Reifenberger, G., Soffietti, R., von Deimling, A., & Ellison, D. W. (2021). The 2021 WHO classification of tumors of the central nervous system: A summary. Neuro-Oncology, 23(8), 1231-1251. https://doi.org/10.1093/neuonc/noab106",
            "Ma, J., He, Y., Li, F., Han, L., You, C., & Wang, B. (2024). Segment anything in medical images. Nature Communications, 15(1), 654. https://doi.org/10.1038/s41467-024-44824-z",
            "Menze, B. H., Jakab, A., Bauer, S., Kalpathy-Cramer, J., Farahani, K., Kirby, J., Burren, Y., Porz, N., Slotboom, J., Wiest, R., Lanczi, L., Gerstner, E., Weber, M. A., Arbel, T., Avants, B. B., Ayache, N., Buendia, P., Collins, D. L., Cordier, N., ... Van Leemput, K. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). IEEE Transactions on Medical Imaging, 34(10), 1993-2024. https://doi.org/10.1109/TMI.2014.2377694",
            "Milletari, F., Navab, N., & Ahmadi, S. A. (2016). V-Net: Fully convolutional neural networks for volumetric medical image segmentation. In Fourth International Conference on 3D Vision (3DV) (pp. 565-571). IEEE. https://doi.org/10.1109/3DV.2016.79",
            "Myronenko, A. (2019). 3D MRI brain tumor segmentation using autoencoder regularization. In Brainlesion: Glioma, Multiple Sclerosis, Stroke and Traumatic Brain Injuries (LNCS 11384, pp. 311-320). Springer. https://doi.org/10.1007/978-3-030-11726-9_28",
            "Oktay, O., Schlemper, J., Le Folgoc, L., Lee, M., Heinrich, M., Misawa, K., Mori, K., McDonagh, S., Hammerla, N. Y., Kainz, B., Glocker, B., & Rueckert, D. (2018). Attention U-Net: Learning where to look for the pancreas. Medical Imaging with Deep Learning (MIDL). https://doi.org/10.48550/arXiv.1804.03999",
            "Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62-66. https://doi.org/10.1109/TSMC.1979.4310076",
            "Pereira, S., Pinto, A., Alves, V., & Silva, C. A. (2016). Brain tumor segmentation using convolutional neural networks in MRI images. IEEE Transactions on Medical Imaging, 35(5), 1240-1251. https://doi.org/10.1109/TMI.2016.2538465",
            "Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015 (LNCS 9351, pp. 234-241). Springer. https://doi.org/10.1007/978-3-319-24574-4_28",
            "Wang, H., Guo, S., Ye, J., Deng, Z., Cheng, J., Li, T., Chen, J., Su, Y., Huang, Z., Shen, Y., Fu, B., Zhang, S., He, J., & Qiao, Y. (2023). SAM-Med3D: Towards general-purpose segmentation models for volumetric medical images. arXiv:2310.15161.",
            "Wang, W., Chen, C., Ding, M., Yu, H., Zha, S., & Li, J. (2021). TransBTS: Multimodal brain tumor segmentation using transformer. In Medical Image Computing and Computer-Assisted Intervention – MICCAI 2021 (LNCS 12901, pp. 109-119). Springer. https://doi.org/10.1007/978-3-030-87193-2_11",
            "Wen, P. Y., van den Bent, M., Youssef, G., Cloughesy, T. F., Ellingson, B. M., Weller, M., Galanis, E., Barboriak, D. P., de Groot, J., Gilbert, M. R., Huang, R., Lassman, A. B., Mehta, M., Molinaro, A. M., Preusser, M., Rahman, R., Shankar, L. K., Stupp, R., Villanueva-Meyer, J. E., ... Chang, S. M. (2023). RANO 2.0: Update to the response assessment in neuro-oncology criteria for high- and low-grade gliomas in adults. Journal of Clinical Oncology, 41(33), 5187-5199. https://doi.org/10.1200/JCO.23.01059",
            "Wu, Y., & He, K. (2020). Group normalization. International Journal of Computer Vision, 128(3), 742-755. https://doi.org/10.1007/s11263-019-01198-w",
        ]
        tr_sort_key = lambda s: (
            s.lower()
            .replace("ç", "c\uffff")
            .replace("ğ", "g\uffff")
            .replace("ı", "i")
            .replace("ö", "o\uffff")
            .replace("ş", "s\uffff")
            .replace("ü", "u\uffff")
        )
        for ref in sorted(refs, key=tr_sort_key):
            self.add_reference(ref)

    # -------------------------------------------------------------------------
    # EKLER & ÖZGEÇMİŞ
    # -------------------------------------------------------------------------
    def write_appendices(self) -> None:
        self.add_heading_1("EKLER")
        p_ek1 = self.doc.add_paragraph(style="Tez Metni_1.0 Satır")
        r1 = p_ek1.add_run("EK-1 Tüm 25 Test Hastası İçin Detaylı 3B Fiziksel Boyut, Hacim ve Morfometri Çizelgesi")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(12)
        r1.bold = True

        all_rows = []
        for _, r in self.morph_df.sort_values("patient_id").iterrows():
            all_rows.append([
                r["patient_id"],
                f"{r['mean_dice']:.3f}",
                f"{r['gt_wt_vol_cm3']:.2f}",
                f"{r['pred_wt_vol_cm3']:.2f}",
                f"{r['pred_tc_vol_cm3']:.2f}",
                f"{r['pred_et_vol_cm3']:.2f}",
                f"{r['pred_wt_bbox_lx_mm']:.0f}×{r['pred_wt_bbox_ly_mm']:.0f}×{r['pred_wt_bbox_lz_mm']:.0f}",
                f"{r['pred_wt_feret_max_3d_mm']:.1f}",
                f"{r['pred_wt_rano_d1_mm']:.1f}×{r['pred_wt_rano_d2_mm']:.1f}",
                f"{r['pred_wt_sphericity']:.3f}",
            ])
        self.add_table_with_caption(
            "Çizelge EK-1.1. Bağımsız test kümesindeki tüm 25 hasta için 3B fiziksel boyut ve hacim ölçüm değerleri",
            ["Hasta", "Ort. Dice", "GT WT cm³", "Tah. WT cm³", "TC cm³", "ET cm³", "3B Kutu (mm)", "Feret 3B", "RANO (mm)", "Küresellik"],
            all_rows,
            col_widths_cm=[2.05, 1.2, 1.4, 1.45, 1.2, 1.2, 1.85, 1.3, 1.70, 1.65],
            font_size_pt=7.6,
        )

        p_ek2 = self.doc.add_paragraph(style="Tez Metni_1.0 Satır")
        p_ek2.paragraph_format.page_break_before = True
        r2 = p_ek2.add_run("EK-2 Yazılım Mimarisi, Dizin Yapısı ve Yeniden Üretilebilirlik Kurulum Rehberi")
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(12)
        r2.bold = True

        self.add_body_para(
            "Proje dosyaları GitHub deposu ile uyumlu olacak şekilde düzenli bir klasör yapısında hazırlanmıştır. "
            "Temel modüller şunlardır: src/config.py (hiperparametreler ve yollar), src/download_dataset.py (MSD "
            "Task01_BrainTumour indiricisi), src/preprocess.py (beyin kırpma, Z-skoru normalizasyonu ve hasta "
            "bölümleme), src/models.py (3B U-Net, 3B Attention U-Net, 3B SegResNet), src/train.py (FP16 GPU "
            "eğitim betiği), src/volumetry.py (3B hacim, Feret çapı, RANO 2.0, Marching Cubes yüzey alanı ve "
            "uyum istatistikleri), src/evaluate.py (8-yönlü TTA ve doğal uzay testi), src/visualize_3d.py "
            "(grafikler, STL ağlar ve bağımsız HTML 3B görüntüleyiciler), web_server.py ve web/ (run_web.bat "
            "ile başlatılan NeuroVol 3D web arayüzü), app.py (run_app.bat ile başlatılan Streamlit arayüzü) ve "
            "src/build_thesis.py (Batman Üniversitesi 2026 şablonunda tez üreticisi)."
        )

    def write_cv(self) -> None:
        self.add_heading_1("ÖZGEÇMİŞ")
        self.add_body_para(STUDENT_NAME, bold_prefix="Adı Soyadı: ")
        self.add_body_para(
            "Yüksek Lisans — Batman Üniversitesi Lisansüstü Eğitim Enstitüsü, Elektrik-Elektronik Mühendisliği "
            "Ana Bilim Dalı.",
            bold_prefix="Eğitim Durumu: ",
        )
        self.add_body_para(
            "Derin öğrenme, tıbbi görüntü işleme ve 3B bilgisayarla görü.",
            bold_prefix="İlgi Alanları: ",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--body-pages", type=str, default="...")
    parser.add_argument(
        "--out",
        type=Path,
        default=config.THESIS_DIR / "Derin_Ogrenme_3D_Beyin_Tumoru_MRI_Segmentasyon_ve_Hacimsel_Analiz_Tezi.docx",
    )
    args = parser.parse_args()
    builder = ThesisBuilder(body_page_count_str=args.body_pages)
    builder.build_all(args.out)


if __name__ == "__main__":
    main()
