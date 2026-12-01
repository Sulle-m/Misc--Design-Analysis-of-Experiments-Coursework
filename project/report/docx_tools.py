"""Small helpers to fill the KU Leuven template of example report 3 with python-docx.

The template gives the page setup, the cover with the KU Leuven logos, the page
numbers, the heading styles with automatic numbering and the caption style. All
example text after the cover is removed and replaced by our own.
"""
import copy
import re
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HEADER_FILL, STRIPE_FILL, RULE = "EAF4F8", "F5F8FA", "5A6B7B"
NUM_ID = "901"   # our copy of the template's heading numbering, every level starting at 1


def _el(tag, **attrs):
    el = OxmlElement(tag)
    for k, v in attrs.items():
        el.set(qn(k), str(v))
    return el


def _field(paragraph, instr, cached, rpr=None):
    """A Word field (table of contents, figure number) with a placeholder result."""
    for child in (_el("w:fldChar", **{"w:fldCharType": "begin"}), None,
                  _el("w:fldChar", **{"w:fldCharType": "separate"}), "cached",
                  _el("w:fldChar", **{"w:fldCharType": "end"})):
        r = OxmlElement("w:r")
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
        if child is None:
            child = _el("w:instrText", **{"xml:space": "preserve"})
            child.text = f" {instr} "
        elif child == "cached":
            child = OxmlElement("w:t")
            child.text = cached
        r.append(child)
        paragraph._p.append(r)


MARKUP = re.compile(r"(\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})")


def add_text(paragraph, text, size=None, bold=False):
    """Text with light markup: *italic*, x_{sub}, x^{sup}."""
    for part in MARKUP.split(text):
        if not part:
            continue
        if part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = paragraph.add_run(part[1:-1]); r.italic = True
        elif part.startswith("_{"):
            r = paragraph.add_run(part[2:-1]); r.font.subscript = True
        elif part.startswith("^{"):
            r = paragraph.add_run(part[2:-1]); r.font.superscript = True
        else:
            r = paragraph.add_run(part)
        r.bold = bold or None
        if size:
            r.font.size = Pt(size)
    return paragraph


class Report:
    def __init__(self, template):
        self.doc = docx.Document(str(template))
        self.n = {"Figure": 0, "Table": 0}
        body = self.doc.element.body
        children = list(body.iterchildren())
        kept = 0
        for el in children[:-1]:                     # keep the four cover paragraphs and the page setup
            if el.tag == qn("w:p") and kept < 4:
                kept += 1
                continue
            body.remove(el)
        self.cover_paras = self.doc.paragraphs[:4]
        used = set(re.findall(r'r:(?:embed|id)="([^"]+)"', body.xml))
        for rid, rel in list(self.doc.part.rels.items()):  # drop the example's pictures
            if rel.reltype.endswith(("/image", "/chart")) and rid not in used:
                del self.doc.part.rels[rid]
        self._numbering()
        for name in ("Normal", "Heading 1", "Heading 2", "Heading 3", "Caption"):
            rpr = self.doc.styles[name].element.get_or_add_rPr()
            for lang in rpr.findall(qn("w:lang")):
                rpr.remove(lang)
            rpr.append(_el("w:lang", **{"w:val": "en-US"}))
        self.doc.styles["Normal"].font.size = Pt(10)
        cap = self.doc.styles["Caption"].font
        cap.color.rgb, cap.name, cap.size = RGBColor(0x1A, 0x1A, 0x1A), "Univers", Pt(9)   # same font family as the body
        # Word refreshes the table of contents and the figure numbers when the file is opened
        settings = self.doc.settings.element
        settings.append(_el("w:updateFields", **{"w:val": "true"}))

    def _numbering(self):
        """Copy the template's heading numbering with every level starting at 1 (the template starts level 2 at 3)."""
        numbering = self.doc.part.numbering_part.element
        heading_num = self.doc.styles["Heading 1"].element.find(qn("w:pPr")).find(qn("w:numPr"))
        src_id = heading_num.find(qn("w:numId")).get(qn("w:val")) if heading_num is not None else "16"
        src_num = [n for n in numbering.findall(qn("w:num")) if n.get(qn("w:numId")) == src_id][0]
        abs_id = src_num.find(qn("w:abstractNumId")).get(qn("w:val"))
        src_abs = [a for a in numbering.findall(qn("w:abstractNum")) if a.get(qn("w:abstractNumId")) == abs_id][0]
        new_abs = copy.deepcopy(src_abs)
        new_abs.set(qn("w:abstractNumId"), "900")
        for tag in ("w:nsid", "w:tmpl"):
            for el in new_abs.findall(qn(tag)):
                new_abs.remove(el)
        new_abs.insert(0, _el("w:nsid", **{"w:val": "5ECD0E90"}))
        for lvl in new_abs.findall(qn("w:lvl")):
            if lvl.find(qn("w:start")) is not None:
                lvl.find(qn("w:start")).set(qn("w:val"), "1")
        numbering.findall(qn("w:abstractNum"))[-1].addnext(new_abs)
        num = _el("w:num", **{"w:numId": NUM_ID})
        num.append(_el("w:abstractNumId", **{"w:val": "900"}))
        numbering.findall(qn("w:num"))[-1].addnext(num)

    # ---------------------------------------------------------------- cover and contents
    @staticmethod
    def _set_text(p, text):
        rpr = copy.deepcopy(p.runs[-1]._r.rPr) if p.runs and p.runs[-1]._r.rPr is not None else None
        for r in list(p._p.findall(qn("w:r"))) + list(p._p.findall(qn("w:bookmarkStart"))) + list(p._p.findall(qn("w:bookmarkEnd"))):
            p._p.remove(r)
        for i, line in enumerate(text.split("\n")):
            r = OxmlElement("w:r")
            if rpr is not None:
                r.append(copy.deepcopy(rpr))
            if i:
                r.append(OxmlElement("w:br"))
            t = _el("w:t", **{"xml:space": "preserve"})
            t.text = line
            r.append(t)
            p._p.append(r)
        for lang in p._p.iter(qn("w:lang")):
            lang.set(qn("w:val"), "en-US")

    def cover(self, title, date, authors, year):
        title_p, date_p, blank_p, year_p = self.cover_paras
        self._set_text(title_p, title)
        self._set_text(date_p, f"{date}\n{authors}")
        self._set_text(blank_p, "")
        self._set_text(year_p, year)

    def contents(self, levels="1-1"):
        """Table of contents (main sections) at the top of page 2; the text follows on the same page."""
        self.page_break()
        h = self.doc.add_paragraph(style=self.doc.styles["TOC Heading"])
        r = h.add_run("Table of Contents")
        r.bold, r.font.size, r.font.color.rgb, r.font.name = True, Pt(14), RGBColor(0, 0, 0), "Arial"   # like the other headings
        p = self.doc.add_paragraph(style=self.doc.styles["Normal"])
        _field(p, f'TOC \\o "{levels}" \\h \\z \\u', "Right-click here and choose Update Field to show the table of contents.")
        p.paragraph_format.space_after = Pt(12)

    # ---------------------------------------------------------------- text
    def heading(self, text, level=1):
        p = self.doc.add_paragraph(style=self.doc.styles[f"Heading {level}"])
        numpr = OxmlElement("w:numPr")
        numpr.append(_el("w:ilvl", **{"w:val": level - 1}))
        numpr.append(_el("w:numId", **{"w:val": NUM_ID}))
        p._p.get_or_add_pPr().insert(1, numpr)
        add_text(p, text)
        return p

    def plain_heading(self, text):
        """An unnumbered heading (references, AI statement)."""
        p = self.doc.add_paragraph(style=self.doc.styles["Heading 1"])
        pPr = p._p.get_or_add_pPr()
        numpr = OxmlElement("w:numPr")
        numpr.append(_el("w:ilvl", **{"w:val": 0}))
        numpr.append(_el("w:numId", **{"w:val": 0}))
        pPr.insert(1, numpr)
        add_text(p, text)
        return p

    def para(self, text, after=6, keep_next=False, size=None):
        p = self.doc.add_paragraph(style=self.doc.styles["Normal"])
        add_text(p, text, size=size)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.keep_with_next = keep_next or None
        return p

    def bullets(self, items, numbered=False):
        style = self.doc.styles["List Number" if numbered else "List Bullet"]
        for it in items:
            p = self.doc.add_paragraph(style=style)
            add_text(p, it)
            p.paragraph_format.space_after = Pt(2)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------------------------------------------------------- figures and tables
    def caption(self, kind, text):
        p = self.doc.add_paragraph(style=self.doc.styles["Caption"])
        self.n[kind] += 1
        r = p.add_run(f"{kind} ")
        _field(p, f"SEQ {kind} \\* ARABIC", str(self.n[kind]), rpr=r._r.rPr)
        add_text(p, f": {text}")
        p.paragraph_format.keep_with_next = kind == "Table" or None
        return self.n[kind]

    def figure(self, path, caption, width_cm=16.0):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(0)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        return self.caption("Figure", caption)

    def table(self, rows, caption, widths_cm=None, size=8.5, right=None, header=True):
        """rows: list of lists of strings, the first one the header. `right`: column indexes to right-align."""
        self.caption("Table", caption)
        right = set(right or [])
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        tblPr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "bottom"):
            borders.append(_el(f"w:{side}", **{"w:val": "single", "w:sz": 6, "w:color": RULE}))
        for side in ("left", "right", "insideV", "insideH"):
            borders.append(_el(f"w:{side}", **{"w:val": "nil"}))
        tblPr.append(borders)
        mar = OxmlElement("w:tblCellMar")
        for side, v in (("top", 25), ("left", 60), ("bottom", 25), ("right", 60)):
            mar.append(_el(f"w:{side}", **{"w:w": v, "w:type": "dxa"}))
        tblPr.append(mar)
        for i, row in enumerate(rows):
            tr = t.rows[i]._tr.get_or_add_trPr()
            tr.append(_el("w:cantSplit", **{"w:val": "true"}))
            if i == 0 and header:
                tr.append(_el("w:tblHeader", **{"w:val": "true"}))
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                cell.text = ""
                p = cell.paragraphs[0]
                pf = p.paragraph_format
                pf.space_after, pf.space_before, pf.line_spacing = Pt(0), Pt(0), 1.0
                pf.keep_with_next = (i < len(rows) - 1) or None
                add_text(p, str(value), size=size, bold=(i == 0 and header))
                mark = OxmlElement("w:rPr")
                for tag in ("w:sz", "w:szCs"):
                    mark.append(_el(tag, **{"w:val": int(round(2 * size))}))
                p._p.get_or_add_pPr().append(mark)
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right else WD_ALIGN_PARAGRAPH.LEFT
                fill = HEADER_FILL if (i == 0 and header) else (STRIPE_FILL if i % 2 == 0 else None)
                if fill:
                    tcPr = cell._tc.get_or_add_tcPr()
                    tcPr.append(_el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": fill}))
        if widths_cm:
            grid = t._tbl.tblGrid.findall(qn("w:gridCol"))
            for j, w in enumerate(widths_cm):
                grid[j].set(qn("w:w"), str(int(Cm(w).twips)))
                for cell in t.columns[j].cells:
                    cell.width = Cm(w)
            tblPr.append(_el("w:tblLayout", **{"w:type": "fixed"}))
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def save(self, path, title, authors):
        cp = self.doc.core_properties
        cp.title, cp.author, cp.last_modified_by, cp.comments = title, authors, authors.split(",")[0], ""
        self.doc.save(str(path))


# -------------------------------------------------------------------- PDF with LibreOffice
FONTS_CONF = """<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>
  <alias binding="same"><family>Univers</family><prefer><family>Liberation Sans</family></prefer></alias>
</fontconfig>
"""

PDF_SCRIPT = r'''
import sys, time, uno
from com.sun.star.beans import PropertyValue
def prop(n, v):
    p = PropertyValue(); p.Name, p.Value = n, v; return p
src, pdf, pipe = sys.argv[1:4]
local = uno.getComponentContext()
resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
for _ in range(80):
    try:
        ctx = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext"); break
    except Exception:
        time.sleep(0.5)
desktop = ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
doc = desktop.loadComponentFromURL(uno.systemPathToFileUrl(src), "_blank", 0, (prop("Hidden", True),))
for _ in range(2):
    idx = doc.getDocumentIndexes()
    for i in range(idx.getCount()):
        idx.getByIndex(i).update()
    doc.getTextFields().refresh()
doc.storeToURL(uno.systemPathToFileUrl(pdf), (prop("FilterName", "writer_pdf_Export"),))
doc.close(True)
'''


def export_pdf(docx_path, pdf_path):
    """Render the .docx to PDF with LibreOffice (table of contents filled in), with Arial
    metrics for the template font Univers, which is what Word shows when Univers is missing."""
    import os, subprocess, tempfile, uuid
    tmp = Path(tempfile.mkdtemp(prefix="pdf_"))
    (tmp / "fonts.conf").write_text(FONTS_CONF)
    (tmp / "to_pdf.py").write_text(PDF_SCRIPT)
    pipe = f"report_{uuid.uuid4().hex[:8]}"
    env = dict(os.environ, FONTCONFIG_FILE=str(tmp / "fonts.conf"))
    office = subprocess.Popen(["soffice", "--headless", "--invisible", "--nologo", "--norestore",
                               f"-env:UserInstallation=file://{tmp}/profile", f"--accept=pipe,name={pipe};urp;"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        subprocess.run(["/usr/bin/python3", str(tmp / "to_pdf.py"), str(Path(docx_path).resolve()),
                        str(Path(pdf_path).resolve()), pipe], check=True, env=env)
    finally:
        office.terminate()
        try:
            office.wait(timeout=20)
        except subprocess.TimeoutExpired:
            office.kill()
