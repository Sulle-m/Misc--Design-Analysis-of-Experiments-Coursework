"""Update the table of contents and fields of a .docx with LibreOffice and export a PDF.

Run with the system Python that ships the LibreOffice bridge (not the project venv):
    /usr/bin/python3 finalize_docx.py <input.docx> <output.docx> <output.pdf>

LibreOffice is started headless on a private pipe, the document is opened, every
index (the table of contents) and field is updated, and the result is stored as
Word 2007-365 .docx and as PDF.

Fonts: the template's body font, Univers, is rarely installed. The template tells
Word to fall back to Arial, so LibreOffice is made to render Univers with Arial's
metrics (Liberation Sans) through a private fontconfig alias. The PDF and the page
numbers in the table of contents then match what Word shows without Univers. The
LibreOffice save drops the fallback hint from the .docx, so it is written back.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

FONTS_CONF = """<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>
  <alias binding="same"><family>Univers</family><prefer><family>Liberation Sans</family></prefer></alias>
</fontconfig>
"""

import uno
from com.sun.star.beans import PropertyValue


def prop(name, value):
    p = PropertyValue()
    p.Name, p.Value = name, value
    return p


def restore_font_fallback(path, font="Univers", alt="Arial"):
    """Write the altName/family hint for `font` back into word/fontTable.xml of a .docx."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/fontTable.xml":
                xml = data.decode("utf-8")
                m = re.search(rf'<w:font w:name="{font}"(?:/>|>(.*?)</w:font>)', xml, flags=re.S)
                inner = (m.group(1) or "") if m else ""
                elems = [(e.group(1), e.group(0)) for e in re.finditer(r"<w:(\w+)\b[^>]*?(?:/>|>.*?</w:\1>)", inner, flags=re.S)]
                parts = {tag: el for tag, el in elems if tag not in ("altName", "family")}
                parts["altName"] = f'<w:altName w:val="{alt}"/>'
                parts["family"] = '<w:family w:val="swiss"/>'
                order = ["altName", "panose1", "charset", "family", "notTrueType", "pitch", "sig",
                         "embedRegular", "embedBold", "embedItalic", "embedBoldItalic"]      # schema order of CT_Font
                body = "".join(parts[t] for t in order if t in parts) + "".join(el for t, el in elems if t not in order)
                new = f'<w:font w:name="{font}">{body}</w:font>'
                xml = xml.replace(m.group(0), new) if m else xml.replace("</w:fonts>", new + "</w:fonts>")
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    shutil.move(tmp, path)


def main(src, out_docx, out_pdf):
    pipe = f"finalize_{uuid.uuid4().hex[:8]}"
    profile = f"file:///tmp/lo_profile_{pipe}"
    fc_dir = tempfile.mkdtemp(prefix="fc_")
    with open(os.path.join(fc_dir, "fonts.conf"), "w") as fh:
        fh.write(FONTS_CONF)
    env = dict(os.environ, FONTCONFIG_FILE=os.path.join(fc_dir, "fonts.conf"))
    proc = subprocess.Popen(["soffice", "--headless", "--invisible", "--nologo", "--norestore",
                             f"-env:UserInstallation={profile}", f"--accept=pipe,name={pipe};urp;"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        local = uno.getComponentContext()
        resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
        for _ in range(60):
            try:
                ctx = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("LibreOffice did not start")
        desktop = ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
        url = uno.systemPathToFileUrl(os.path.abspath(src))
        doc = desktop.loadComponentFromURL(url, "_blank", 0, (prop("Hidden", True),))
        for _ in range(2):                      # twice: page numbers settle after the first pass
            indexes = doc.getDocumentIndexes()
            for i in range(indexes.getCount()):
                indexes.getByIndex(i).update()
            doc.getTextFields().refresh()
        doc.storeToURL(uno.systemPathToFileUrl(os.path.abspath(out_docx)),
                       (prop("FilterName", "MS Word 2007 XML"),))
        doc.storeToURL(uno.systemPathToFileUrl(os.path.abspath(out_pdf)),
                       (prop("FilterName", "writer_pdf_Export"),))
        doc.close(True)
        restore_font_fallback(out_docx)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main(*sys.argv[1:4])
