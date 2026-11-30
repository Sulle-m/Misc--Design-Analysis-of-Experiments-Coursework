"""A small report builder on top of the KU Leuven template of example report 3.

The template supplies the page setup (A4, 2.5 cm margins), the first-page header and
footer with the KU Leuven logos, the page-number footer, the heading styles with
automatic numbering and the caption style. Everything after the cover paragraphs is
removed and rebuilt from the analysis results.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path

import docx
import pandas as pd
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HEADER_FILL = "EAF4F8"     # table header fill (brand soft fill)
STRIPE_FILL = "F5F8FA"     # alternating row fill
INK = RGBColor(0x1A, 0x1A, 0x1A)
TEMPLATE_NUM_ID = "16"     # the template's outline numbering for Heading 1-3
NUM_ID = "901"             # our instance of it, with level 2 restarted at 1 (the template starts it at 3)


def _set_cell_fill(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _cell_margins(table, top=30, bottom=30, left=60, right=60):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def _borders(table, color="5A6B7B"):
    """Horizontal rules only: top and bottom of the table and under the header row."""
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "bottom"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:color"), color)
        b.append(el)
    for side in ("left", "right", "insideV", "insideH"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "nil")
        b.append(el)
    tblPr.append(b)


def _field(paragraph, instr: str, cached: str = "1", rpr=None):
    """Insert a complex field (SEQ, PAGE, TOC entries ...) with a cached result."""
    def run_with(child):
        r = OxmlElement("w:r")
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
        r.append(child)
        paragraph._p.append(r)
    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    run_with(begin)
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "
    run_with(it)
    sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
    run_with(sep)
    t = OxmlElement("w:t"); t.text = cached
    run_with(t)
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    run_with(end)


MARKUP = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")
SCRIPT = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\})")


def _add_scripted(paragraph, text, bold=False, italic=False, size=None):
    """Runs for text that may contain _{subscript} and ^{superscript}."""
    for part in SCRIPT.split(text):
        if not part:
            continue
        if part.startswith("_{"):
            r = paragraph.add_run(part[2:-1]); r.font.subscript = True
        elif part.startswith("^{"):
            r = paragraph.add_run(part[2:-1]); r.font.superscript = True
        else:
            r = paragraph.add_run(part)
        if bold:
            r.bold = True
        if italic:
            r.italic = True
        if size:
            r.font.size = Pt(size)


# A hyphen-minus directly before a digit, not preceded by a letter, digit or period, is a minus sign: U+2212
# keeps it attached to its number at a line break (dates, ranges such as "48 - 30" and "2^{5-1}" are untouched).
MINUS = re.compile(r"(?<![\w.])-(?=\d)")
# A short statistic and its relation stay on one line with their value: "P = 0.035", "f_{0} = 82.9", "(I = ABD".
STAT_REL = re.compile(r"\b(P|r|t_\{0\}|f_\{0\}|z_\{0\}|I) ([=<>]) ")


def typeset(text: str) -> str:
    """Typographic clean-up applied to every string that goes into the document."""
    text = MINUS.sub("\u2212", text)
    return STAT_REL.sub(lambda m: f"{m.group(1)}\u00a0{m.group(2)}\u00a0", text)


def add_marked_text(paragraph, text: str, size: float | None = None, bold: bool = False):
    """Add text with light markup: **bold**, *italic*, _{subscript}, ^{superscript} (scripts may sit inside bold or italic)."""
    text = typeset(text)
    for part in MARKUP.split(text):
        if not part:
            continue
        if MARKUP.fullmatch(part) and part.startswith("**"):
            _add_scripted(paragraph, part[2:-2], bold=True, size=size)
        elif MARKUP.fullmatch(part):
            _add_scripted(paragraph, part[1:-1], bold=bold, italic=True, size=size)
        else:                       # plain text, including a lone "*"
            _add_scripted(paragraph, part, bold=bold, size=size)
    return paragraph


class Report:
    def __init__(self, template: str | Path):
        self.doc = docx.Document(str(template))
        self.body = self.doc.element.body
        self.n_fig = 0
        self.n_tab = 0
        self._strip()
        self._styles()

    # ------------------------------------------------------------ template handling
    def _strip(self):
        """Keep the first five paragraphs (cover and TOC heading) and the section properties."""
        children = list(self.body.iterchildren())
        sect = children[-1]
        assert sect.tag == qn("w:sectPr")
        kept = 0
        for el in children[:-1]:
            if el.tag == qn("w:p") and kept < 4:
                kept += 1
                continue
            self.body.remove(el)
        self.cover_paras = [p for p in self.doc.paragraphs][:4]
        self._add_numbering_instance()
        # drop images and charts that belonged to the removed example content
        used = set(re.findall(r'r:(?:embed|id)="([^"]+)"', self.body.xml))
        for rid, rel in list(self.doc.part.rels.items()):
            if rel.reltype.endswith(("/image", "/chart")) and rid not in used:
                del self.doc.part.rels[rid]

    def _add_numbering_instance(self):
        """Copy the template's heading list definition with every level starting at 1.

        The template starts its second level at 3 (example report 3 numbered its first two
        subsections by hand). A copied definition is honored by Word and LibreOffice alike,
        unlike a start override.
        """
        numbering = self.doc.part.numbering_part.element
        src_num = [n for n in numbering.findall(qn("w:num")) if n.get(qn("w:numId")) == TEMPLATE_NUM_ID][0]
        abstract_id = src_num.find(qn("w:abstractNumId")).get(qn("w:val"))
        src_abs = [a for a in numbering.findall(qn("w:abstractNum")) if a.get(qn("w:abstractNumId")) == abstract_id][0]
        new_abs = copy.deepcopy(src_abs)
        new_abs.set(qn("w:abstractNumId"), "900")
        for tag in ("w:nsid", "w:tmpl"):
            for el in new_abs.findall(qn(tag)):
                new_abs.remove(el)
        nsid = OxmlElement("w:nsid"); nsid.set(qn("w:val"), "5ECD0E90")
        new_abs.insert(0, nsid)
        for lvl in new_abs.findall(qn("w:lvl")):
            start = lvl.find(qn("w:start"))
            if start is not None:
                start.set(qn("w:val"), "1")
        numbering.findall(qn("w:abstractNum"))[-1].addnext(new_abs)
        num = OxmlElement("w:num")
        num.set(qn("w:numId"), NUM_ID)
        a = OxmlElement("w:abstractNumId"); a.set(qn("w:val"), "900")
        num.append(a)
        numbering.findall(qn("w:num"))[-1].addnext(num)

    def _styles(self):
        st = self.doc.styles
        for name in ("Normal", "Heading 1", "Heading 2", "Heading 3", "Caption"):
            rpr = st[name].element.get_or_add_rPr()
            for lang in rpr.findall(qn("w:lang")):
                rpr.remove(lang)
            lang = OxmlElement("w:lang"); lang.set(qn("w:val"), "en-US")
            rpr.append(lang)
        st["Normal"].font.size = Pt(10)
        st["Caption"].font.color.rgb = INK

    # ------------------------------------------------------------ cover and contents
    def _set_text(self, p, text, keep_break_first=False):
        runs = p.runs
        rpr = copy.deepcopy(runs[-1]._r.rPr) if runs and runs[-1]._r.rPr is not None else None
        for r in list(p._p.findall(qn("w:r"))):
            p._p.remove(r)
        for bm in list(p._p.findall(qn("w:bookmarkStart"))) + list(p._p.findall(qn("w:bookmarkEnd"))):
            p._p.remove(bm)
        lines = text.split("\n")
        for i, line in enumerate(lines):
            r = OxmlElement("w:r")
            if rpr is not None:
                r.append(copy.deepcopy(rpr))
            if i > 0:
                r.append(OxmlElement("w:br"))
            t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = line
            r.append(t)
            p._p.append(r)
        for lang in p._p.iter(qn("w:lang")):
            lang.set(qn("w:val"), "en-US")

    def cover(self, title: str, date: str, authors: str, year: str):
        title_p, date_p, blank_p, year_p = self.cover_paras
        self._set_text(title_p, title)
        self._set_text(date_p, date + "\n" + authors)
        self._set_text(year_p, year)
        self._set_text(blank_p, "")

    def toc(self, levels: str = "1-2"):
        h = self.doc.add_paragraph(style=self.doc.styles["TOC Heading"])
        r = h.add_run("Table of Contents")
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(14)
        r.font.color.rgb = RGBColor(0, 0, 0)
        p = self.doc.add_paragraph()
        p.style = self.doc.styles["Normal"]
        _field(p, f'TOC \\o "{levels}" \\h \\z \\u', cached="Right-click and choose Update Field to build the table of contents.")
        self.page_break()

    # ------------------------------------------------------------ text
    def _heading(self, text: str, level: int, numbered: bool = True):
        p = self.doc.add_paragraph(style=self.doc.styles[f"Heading {level}"])
        if numbered:
            pPr = p._p.get_or_add_pPr()
            numPr = OxmlElement("w:numPr")
            ilvl = OxmlElement("w:ilvl"); ilvl.set(qn("w:val"), str(level - 1))
            nid = OxmlElement("w:numId"); nid.set(qn("w:val"), NUM_ID)
            numPr.append(ilvl); numPr.append(nid)
            pPr.insert(1, numPr)
        add_marked_text(p, text)
        return p

    def h1(self, text, numbered=True):
        return self._heading(text, 1, numbered)

    def h2(self, text, numbered=True):
        return self._heading(text, 2, numbered)

    def h3(self, text, numbered=True):
        return self._heading(text, 3, numbered)

    def para(self, text: str, space_after: float = 6, align=None, size=None, keep_with_next: bool = False,
             keep_together: bool = False):
        p = self.doc.add_paragraph(style=self.doc.styles["Normal"])
        add_marked_text(p, text, size=size)
        p.paragraph_format.space_after = Pt(space_after)
        if align == "center":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == "left":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if keep_with_next:
            p.paragraph_format.keep_with_next = True
        if keep_together:
            p.paragraph_format.keep_together = True
        return p

    def bullets(self, items: list[str], numbered: bool = False):
        style = "List Number" if numbered else "List Bullet"
        try:
            sty = self.doc.styles[style]
        except KeyError:
            sty = self.doc.styles["List Paragraph"]
        out = []
        for it in items:
            p = self.doc.add_paragraph(style=sty)
            add_marked_text(p, it)
            p.paragraph_format.space_after = Pt(2)
            out.append(p)
        return out

    def seven_step(self, title: str, steps: list[tuple[str, str]]):
        """The textbook's seven-step procedure as a compact two-column table."""
        rows = [{"Step": s, "Content": c} for s, c in steps]
        self.table(pd.DataFrame(rows), title, col_widths_cm=[3.6, 12.4], header=False, font_size=8.5,
                   bold_first_col=True)

    def page_break(self):
        p = self.doc.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)

    # ------------------------------------------------------------ captions, tables, figures
    def caption(self, kind: str, text: str):
        p = self.doc.add_paragraph(style=self.doc.styles["Caption"])
        if kind == "Table":
            self.n_tab += 1
            n = self.n_tab
        else:
            self.n_fig += 1
            n = self.n_fig
        r = p.add_run(f"{kind} ")
        _field(p, f"SEQ {kind} \\* ARABIC", cached=str(n), rpr=r._r.rPr)
        add_marked_text(p, f": {text}")
        p.paragraph_format.keep_with_next = kind == "Table"
        return n

    def table(self, df: pd.DataFrame, caption: str | None, col_widths_cm=None, header=True, font_size=8,
              align_numbers=True, bold_first_col=False, bold_rows: set | None = None, right_cols: set | None = None):
        # Word stores font sizes in half-points: round, so that the size set here is the size that is rendered
        font_size = round(font_size * 2) / 2
        right_cols = right_cols or set()
        if caption:
            self.caption("Table", caption)
        n_rows = len(df) + (1 if header else 0)
        t = self.doc.add_table(rows=n_rows, cols=len(df.columns))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        _borders(t)
        _cell_margins(t)
        bold_rows = bold_rows or set()

        def fill(cell, text, bold=False, right=False, shade=None):
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            add_marked_text(p, str(text), size=font_size, bold=bold)
            # the paragraph mark gets the table font size too; otherwise an empty cell keeps the 10 pt
            # Normal size and makes its row taller than the others
            pPr = p._p.get_or_add_pPr()
            mark = OxmlElement("w:rPr")
            for tag in ("w:sz", "w:szCs"):
                el = OxmlElement(tag); el.set(qn("w:val"), str(int(round(2 * font_size)))); mark.append(el)
            pPr.append(mark)
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if right else WD_ALIGN_PARAGRAPH.LEFT
            if shade:
                _set_cell_fill(cell, shade)

        # a column is right-aligned when every non-empty value in it is numeric
        def _is_num(v):
            return (isinstance(v, (int, float)) and not isinstance(v, bool)) or _looks_numeric(v)
        col_numeric = [(align_numbers and j > 0 and all(_is_num(v) for v in df[c] if str(v).strip() not in ("", "nan")))
                       or c in right_cols for j, c in enumerate(df.columns)]
        r0 = 0
        if header:
            for j, c in enumerate(df.columns):
                fill(t.cell(0, j), c, bold=True, right=col_numeric[j], shade=HEADER_FILL)
            r0 = 1
            # repeat the header row when a table breaks across pages
            trPr = t.rows[0]._tr.get_or_add_trPr()
            th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
        for row in t.rows:          # never split a row across two pages
            trPr = row._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trPr.append(cs)
        for i, (_, row) in enumerate(df.iterrows()):
            shade = STRIPE_FILL if i % 2 == 1 else None
            for j, c in enumerate(df.columns):
                v = row[c]
                fill(t.cell(r0 + i, j), "" if (isinstance(v, float) and pd.isna(v)) else v,
                     bold=(bold_first_col and j == 0) or (i in bold_rows), right=col_numeric[j], shade=shade)
        # keep a short table (up to 20 rows) on one page: every row except the last is kept with the next;
        # longer tables may break between rows and repeat their header row
        if n_rows <= 20:
            for row in t.rows[:-1]:
                for cell in row.cells:
                    for par in cell.paragraphs:
                        par.paragraph_format.keep_with_next = True
        if col_widths_cm:
            grid = t._tbl.tblGrid.findall(qn("w:gridCol"))
            for j, w in enumerate(col_widths_cm):
                grid[j].set(qn("w:w"), str(int(Cm(w).twips)))
                for cell in t.columns[j].cells:
                    cell.width = Cm(w)
            tblPr = t._tbl.tblPr
            layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
            tblPr.append(layout)
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(4)
        return t

    def figure(self, path: str | Path, caption: str, width_cm: float = 16.0):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        n = self.caption("Figure", caption)
        return n

    def save(self, path: str | Path):
        self.doc.core_properties.title = "Design and Analysis of Experimentation: project report"
        self.doc.core_properties.author = "Sulaiman Malik, Julianne Khademian"
        self.doc.core_properties.comments = ""
        self.doc.core_properties.last_modified_by = "Sulaiman Malik"
        self.doc.save(str(path))


def _looks_numeric(v) -> bool:
    s = str(v).strip().replace(",", "")
    return bool(re.fullmatch(r"[<>]?\s*[-+]?\d*\.?\d+(e[-+]?\d+)?%?", s))
