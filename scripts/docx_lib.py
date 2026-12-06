"""Small helpers on top of python-docx for the final report (template styles, chapters, figures, tables, TOC, lists)."""
import copy, re
from docx import Document
from docx.shared import Pt, Inches, Emu, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER, WD_BREAK
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = "Times New Roman"


class Report:
    def __init__(self, template, header_right="November 2026", footer_left="Dept. of CSE, Amrita School of Computing, Bengaluru"):
        self.doc = Document(template)
        body = self.doc.element.body
        for el in list(body):
            if el.tag != qn("w:sectPr"): body.remove(el)
        self.header_right, self.footer_left = header_right, footer_left
        self.figs, self.tabs, self.heads = [], [], []
        self.fig_n = self.tab_n = 0; self.chapter_no = 0; self.sec_n = 0; self.sub_n = 0
        st = self.doc.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        self.first_section = True
        self.page_markers = []

    # ---------------------------------------------------------------- low level
    def _fmt(self, p, spacing=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=6, indent=None, keep=False):
        pf = p.paragraph_format; pf.line_spacing = spacing; pf.space_before = Pt(before); pf.space_after = Pt(after); p.alignment = align
        if indent is not None: pf.first_line_indent = Inches(indent)
        if keep: pf.keep_with_next = True
        return p

    def _run(self, p, text, bold=False, italic=False, size=12, color=None, font=FONT, sup=False):
        r = p.add_run(text); r.bold, r.italic = bold, italic; r.font.size = Pt(size); r.font.name = font
        r._element.rPr.rFonts.set(qn("w:eastAsia"), font)
        if color: r.font.color.rgb = RGBColor(*color)
        if sup: r.font.superscript = True
        return r

    def rich(self, p, text, size=12, bold=False):
        parts = re.split(r"(\*\*.+?\*\*|_.+?_)", text)
        for part in parts:
            if part.startswith("**") and part.endswith("**"): self._run(p, part[2:-2], bold=True, size=size)
            elif part.startswith("_") and part.endswith("_") and len(part) > 2: self._run(p, part[1:-1], italic=True, size=size, bold=bold)
            else: self._run(p, part, size=size, bold=bold)

    def _set_headfoot(self, sec, header_left, page_fmt=None, start=None):
        sec.header.is_linked_to_previous = False; sec.footer.is_linked_to_previous = False
        for part in (sec.header, sec.footer):
            el = part._element
            for child in list(el): el.remove(child)
            el.append(OxmlElement("w:p"))
        hp = sec.header.paragraphs[0]
        for r in list(hp.runs): r._element.getparent().remove(r._element)
        hp.paragraph_format.tab_stops.clear_all()
        width = sec.page_width - sec.left_margin - sec.right_margin
        hp.paragraph_format.tab_stops.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT)
        self._run(hp, header_left, italic=True, size=10); self._run(hp, "\t" + self.header_right, italic=True, size=10)
        pPr = hp._element.get_or_add_pPr(); bd = OxmlElement("w:pBdr"); b = OxmlElement("w:bottom")
        for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:space", "1"), ("w:color", "808080")): b.set(qn(k), v)
        bd.append(b); pPr.append(bd)
        for fp in sec.footer.paragraphs[1:]: fp._element.getparent().remove(fp._element)
        fp = sec.footer.paragraphs[0]
        for r in list(fp.runs): r._element.getparent().remove(r._element)
        fp.paragraph_format.tab_stops.clear_all(); fp.paragraph_format.tab_stops.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT)
        self._run(fp, self.footer_left + "\t", size=10)
        r = fp.add_run(); r.font.size = Pt(10); r.font.name = FONT
        for t, txt in (("begin", None), (None, " PAGE "), ("end", None)):
            if t: e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t)
            else: e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
            r._element.append(e)
        sectPr = sec._sectPr
        for el in sectPr.findall(qn("w:titlePg")): sectPr.remove(el)
        for el in sectPr.findall(qn("w:pgNumType")): sectPr.remove(el)
        if page_fmt or start is not None:
            pg = OxmlElement("w:pgNumType")
            if page_fmt: pg.set(qn("w:fmt"), page_fmt)
            if start is not None: pg.set(qn("w:start"), str(start))
            sectPr.append(pg)

    def new_section(self, header_left, page_fmt=None, start=None):
        if self.first_section:
            sec = self.doc.sections[-1]; self.first_section = False
        else:
            sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._set_headfoot(sec, header_left, page_fmt, start)
        return sec

    # ---------------------------------------------------------------- content
    def front_title(self, text, size=14):
        p = self.doc.add_paragraph(); self._fmt(p, 1.5, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=12)
        self._run(p, text, bold=True, size=size); return p

    def centered(self, text, size=12, bold=False, after=6, italic=False):
        p = self.doc.add_paragraph(); self._fmt(p, 1.15, WD_ALIGN_PARAGRAPH.CENTER, after=after); self._run(p, text, bold=bold, size=size, italic=italic); return p

    def chapter(self, title):
        self.chapter_no += 1; self.sec_n = 0
        self.new_section(f"Chapter {self.chapter_no}: {title.title() if title.isupper() else title}", page_fmt="decimal", start=1 if self.chapter_no == 1 else None)
        p = self.doc.add_paragraph(); self._fmt(p, 1.5, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0)
        self._run(p, f"CHAPTER {self.chapter_no}", bold=True, size=16)
        p = self.doc.add_paragraph(); self._fmt(p, 1.5, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=14)
        self._run(p, title.upper(), bold=True, size=16)
        self.heads.append((0, f"CHAPTER {self.chapter_no}  {title.upper()}", p))
        p.paragraph_format.keep_with_next = True

    def _bookmark(self, p, name):
        s = OxmlElement("w:bookmarkStart"); s.set(qn("w:id"), str(len(self.heads) + 100)); s.set(qn("w:name"), name)
        e = OxmlElement("w:bookmarkEnd"); e.set(qn("w:id"), str(len(self.heads) + 100))
        p._element.insert(0, s) if False else p._element.append(e); p._element.insert(1 if p._element.pPr is not None else 0, s)

    def h1(self, text):
        self.sec_n += 1; self.sub_n = 0
        label = f"{self.chapter_no}.{self.sec_n}  {text}"
        p = self.doc.add_paragraph(); self._fmt(p, 1.5, WD_ALIGN_PARAGRAPH.LEFT, before=10, after=4, keep=True); self._run(p, label, bold=True, size=14)
        self.heads.append((1, label, p)); return p

    def h2(self, text):
        self.sub_n += 1; label = f"{self.chapter_no}.{self.sec_n}.{self.sub_n}  {text}"
        p = self.doc.add_paragraph(); self._fmt(p, 1.5, WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3, keep=True); self._run(p, label, bold=True, size=12)
        self.heads.append((2, label, p)); return p

    def p(self, text, indent=0.0, after=6):
        para = self.doc.add_paragraph(); self._fmt(para, 1.5, WD_ALIGN_PARAGRAPH.JUSTIFY, after=after, indent=indent); self.rich(para, text); return para

    def bullets(self, items, numbered=False):
        for i, it in enumerate(items, 1):
            para = self.doc.add_paragraph(); self._fmt(para, 1.5, WD_ALIGN_PARAGRAPH.JUSTIFY, after=2)
            para.paragraph_format.left_indent = Inches(0.4); para.paragraph_format.first_line_indent = Inches(-0.25)
            self._run(para, (f"{i}. " if numbered else "•  ")); self.rich(para, it)
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(8)

    def equation(self, text, num=None):
        para = self.doc.add_paragraph(); self._fmt(para, 1.3, WD_ALIGN_PARAGRAPH.CENTER, before=2, after=6)
        width = self.doc.sections[-1].page_width - self.doc.sections[-1].left_margin - self.doc.sections[-1].right_margin
        para.paragraph_format.tab_stops.add_tab_stop(int(width / 2), WD_TAB_ALIGNMENT.CENTER); para.paragraph_format.tab_stops.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT)
        self._run(para, "\t" + text, italic=True, size=12)
        if num: self._run(para, f"\t({num})", size=12)
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT

    def code(self, text, size=9):
        for line in text.strip("\n").split("\n"):
            para = self.doc.add_paragraph(); self._fmt(para, 1.0, WD_ALIGN_PARAGRAPH.LEFT, after=0)
            para.paragraph_format.left_indent = Inches(0.15)
            self._run(para, line if line else " ", size=size, font=FONT)
        sp = self.doc.add_paragraph(); self._fmt(sp, 1.0, after=4)

    def figure(self, path, caption, width=6.0):
        self.fig_n += 1
        para = self.doc.add_paragraph(); self._fmt(para, 1.0, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2, keep=True); para.add_run().add_picture(path, width=Inches(width))
        c = self.doc.add_paragraph(); self._fmt(c, 1.15, WD_ALIGN_PARAGRAPH.CENTER, after=10)
        label = f"Fig. {self.chapter_no}.{self.fig_n_in_chapter()}"
        self._run(c, label + ". ", bold=True, size=11); self._run(c, caption, size=11)
        self.figs.append((label, caption, c)); return label

    def fig_n_in_chapter(self):
        return sum(1 for f in self.figs if f[0].startswith(f"Fig. {self.chapter_no}.")) + 1

    def table(self, rows, caption, colw=None, size=10, header=True):
        n = sum(1 for t in self.tabs if t[0].startswith(f"Table {self.chapter_no}.")) + 1
        label = f"Table {self.chapter_no}.{n}"
        c = self.doc.add_paragraph(); self._fmt(c, 1.15, WD_ALIGN_PARAGRAPH.CENTER, before=8, after=3, keep=True)
        self._run(c, label + ". ", bold=True, size=11); self._run(c, caption, size=11); self.tabs.append((label, caption, c))
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0])); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = t._tbl.tblPr; bd = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "808080"); bd.append(e)
        tblPr.append(bd)
        total = (self.doc.sections[-1].page_width - self.doc.sections[-1].left_margin - self.doc.sections[-1].right_margin)
        if colw:
            s = sum(colw)
            t.autofit = False
            tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(total / 635))); tw.set(qn("w:type"), "dxa")
            for old in tblPr.findall(qn("w:tblW")): tblPr.remove(old)
            tblPr.append(tw)
            for j, w in enumerate(colw):
                t.columns[j].width = int(total * w / s)
                for r in t.rows: r.cells[j].width = int(total * w / s)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                cell = t.cell(i, j); cell.text = ""; para = cell.paragraphs[0]; self._fmt(para, 1.0, WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER, after=1)
                self._run(para, str(v), bold=(header and i == 0), size=size)
        sp = self.doc.add_paragraph(); self._fmt(sp, 1.0, after=6)
        return label

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path): self.doc.save(path)
