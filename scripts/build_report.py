"""Builds report/Final_Report.docx from the template + results. usage: python scripts/build_report.py <template.docx> <out.docx> [--pdf]"""
import json, os, re, subprocess, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx_lib import Report
from report_refs import REFS
import report_ch1_2, report_ch3_4, report_ch5_6, report_ch7_8
try: import report_cifar
except ImportError: report_cifar = None

TEMPLATE, OUT = sys.argv[1], sys.argv[2]
R_ = "results/"
summ = pd.read_csv(R_ + "summary_metrics.csv"); o5 = pd.read_csv(R_ + "o5_target_check.csv"); sw = pd.read_csv(R_ + "sweeps.csv")
m = lambda sc, mt, col: float(summ[(summ.scenario == sc) & (summ.method == mt)][col].iloc[0])
D = dict(m=m, o5=o5, sw=sw, o5_status="Met" if o5.meets_10pct_target.all() else "Partly",
         ah_low=f"{m('low_cal','Always-Human','reward_mean'):.1f}", ah_high=f"{m('high_cal','Always-Human','reward_mean'):.1f}",
         scn={"low_cal": "Low workload", "medium_cal": "Medium workload", "high_cal": "High workload", "medium_over": "Medium, over-confident AI"})
if report_cifar: D.update(report_cifar.data())
D["cifar_section"] = report_cifar.section if report_cifar else (lambda R, D: None)
D["cifar_conclusion"] = report_cifar.conclusion if report_cifar else (lambda R, D: None)

# acknowledgement text from the template
tdoc = Document(TEMPLATE); ack = [p.text.strip() for p in tdoc.paragraphs[:8] if p.text.strip()]
ack_body = [t for t in ack[1:6]]
ack_body = [re.sub(r"<GUIDE NAME AND DESIGNATION>", "Dr. Bharath K P, Department of Computer Science and Engineering", t) for t in ack_body]
AUTHORS = [("Kalla Harsha Vardhan", "BL.SC.P2DSC25016"), ("Gajula Sujan Sagar", "BL.SC.P2DSC25011")]
TITLE = "ADAPTIVE HUMAN-AI TASK DELEGATION USING REINFORCEMENT LEARNING"
ABSTRACT = ("Artificial intelligence now matches people on many narrow tasks, but it is still unreliable on unusual, ambiguous and high-stakes cases, while people are slower and become less accurate as they tire. "
            "The practical question is therefore who should handle each task right now. This project learns that decision. We model a work shift of 200 tasks as a Markov decision process in which every task is described by its complexity, urgency, risk and the confidence of an AI model, "
            "and the team by the human's fatigue and the length of the queue. For each task an agent chooses the human, the AI, or the AI with human review. The reward combines correctness, delay on urgent tasks, risk-weighted errors and a penalty for using a tired human. "
            "We built a Gymnasium environment with a fatigue-dependent human and a calibrated or over-confident AI, and a second mode that draws AI confidence from a ResNet-18 trained on CIFAR-10 and human accuracy from the CIFAR-10H annotations. "
            f"We trained DQN, PPO and a LinUCB contextual bandit with five seeds each and compared them with four static baselines on 1,000 test shifts. In the synthetic environment DQN earns {o5.reward_gain_pct.min():.0f}% to {o5.reward_gain_pct.max():.0f}% more reward than the best static rule and lowers the risk-weighted error from about 0.23 to about 0.16, across low, medium and high workload. "
            "PPO matches or slightly exceeds DQN, while the bandit, which cannot plan around fatigue, overloads the human. The learned policies use review while the human is fresh, shift work to the AI as fatigue grows, and demand more AI confidence as risk grows. "
            + (D.get("abstract_cifar", "") + " ") +
            "The project also delivers a tested open-source codebase, a self-contained notebook, and a real-time React and Flask web application that streams the delegation decisions of the trained agents.")
KEYWORDS = "Human-AI collaboration, learning to defer, reinforcement learning, DQN, PPO, contextual bandit, fatigue, CIFAR-10H"


def make(pages):
    R = Report(TEMPLATE)
    # ---- title page
    R.new_section("")
    R.centered("AMRITA VISHWA VIDYAPEETHAM", 16, True, 2); R.centered("Amrita School of Computing, Bengaluru", 13, False, 18)
    R.centered("End Semester Project Report", 14, True, 24)
    R.centered("on", 12, False, 10)
    R.centered(TITLE, 18, True, 26)
    R.centered("Submitted by", 12, False, 8)
    for n, reg in AUTHORS: R.centered(f"{n}   ({reg})", 13, True, 2)
    R.centered("M.Tech (DS)", 12, False, 24)
    R.centered("Under the guidance of", 12, False, 6); R.centered("Dr. Bharath K P", 13, True, 26)
    R.centered("Course: Reinforcement Learning", 12, False, 4); R.centered("November 2026", 12, False, 4)
    # ---- acknowledgements, abstract
    R.new_section("Acknowledgements", page_fmt="lowerRoman", start=1)
    R.front_title("ACKNOWLEDGEMENTS")
    for t in ack_body: R.p(t)
    R.new_section("Abstract", page_fmt="lowerRoman")
    R.front_title("ABSTRACT"); R.p(ABSTRACT); R.p("**Keywords:** " + KEYWORDS)
    # ---- TOC and lists (placeholders replaced in second pass)
    R.new_section("Table of Contents", page_fmt="lowerRoman")
    toc_anchor = R.doc.add_paragraph(); R.front_title("TABLE OF CONTENTS")
    R.new_section("List of Figures", page_fmt="lowerRoman"); R.front_title("LIST OF FIGURES"); lof_anchor = R.doc.add_paragraph()
    R.new_section("List of Tables", page_fmt="lowerRoman"); R.front_title("LIST OF TABLES"); lot_anchor = R.doc.add_paragraph()
    # ---- body
    for mod in (report_ch1_2, report_ch3_4, report_ch5_6, report_ch7_8): mod.build(R, D)
    # ---- references
    R.chapter("References"); R.chapter_no -= 1
    for i, ref in enumerate(REFS, 1):
        p = R.doc.add_paragraph(); R._fmt(p, 1.15, WD_ALIGN_PARAGRAPH.JUSTIFY, after=5)
        p.paragraph_format.left_indent = Inches(0.45); p.paragraph_format.first_line_indent = Inches(-0.45)
        R._run(p, f"[{i}]\t", size=11); R._run(p, ref, size=11)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
    # ---- appendices
    import report_appx; report_appx.build(R, D)
    # ---- fill TOC / lists
    def entry(anchor, text, page, indent=0, bold=False, size=11.5):
        p = R.doc.add_paragraph(); anchor._element.addprevious(p._element)
        R._fmt(p, 1.15, WD_ALIGN_PARAGRAPH.LEFT, after=2); p.paragraph_format.left_indent = Inches(indent)
        width = R.doc.sections[0].page_width - R.doc.sections[0].left_margin - R.doc.sections[0].right_margin
        p.paragraph_format.tab_stops.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        R._run(p, text, bold=bold, size=size); R._run(p, "\t" + str(page), size=size)
    for t, pg in [("ACKNOWLEDGEMENTS", "i"), ("ABSTRACT", "ii"), ("TABLE OF CONTENTS", "iii"), ("LIST OF FIGURES", "v"), ("LIST OF TABLES", "vii")]:
        entry(toc_anchor, t, pages.get(t, pg), 0, True)
    for lvl, label, _ in R.heads:
        if lvl <= 1: entry(toc_anchor, label, pages.get(label, ""), 0 if lvl == 0 else 0.3, lvl == 0, 11.5 if lvl == 0 else 11)
    entry(toc_anchor, "REFERENCES", pages.get("REFERENCES", ""), 0, True)
    for label, cap, _ in R.figs: entry(lof_anchor, f"{label}   {cap[:92]}{'…' if len(cap) > 92 else ''}", pages.get(label, ""), 0, False, 10.5)
    for label, cap, _ in R.tabs: entry(lot_anchor, f"{label}   {cap[:92]}{'…' if len(cap) > 92 else ''}", pages.get(label, ""), 0, False, 10.5)
    R.save(OUT)
    return R


def pdf_pages(docx):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", os.path.dirname(docx) or ".", docx], capture_output=True, timeout=600)
    pdf = docx[:-5] + ".pdf"
    txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout.split("\f")
    return [re.sub(r"\s+", " ", t) for t in txt]


def compute_pages(R, pg):
    start = next(i for i, t in enumerate(pg) if "Chapter 1: Introduction" in t)
    pages = {}
    def find(key, frm=start):
        key = re.sub(r"\s+", " ", key)
        for i in range(frm, len(pg)):
            if key in pg[i]: return i - start + 1
        return ""
    for lvl, label, _ in R.heads: pages[label] = find(label)
    pages["REFERENCES"] = find("REFERENCES")
    for label, cap, _ in R.figs: pages[label] = find(label + ". ")
    for label, cap, _ in R.tabs: pages[label] = find(label + ". ")
    # roman numerals for front matter
    roman = {"ACKNOWLEDGEMENTS": "i", "ABSTRACT": "ii", "TABLE OF CONTENTS": "iii"}
    pages.update(roman)
    li = next((i for i, t in enumerate(pg[:start]) if "LIST OF FIGURES" in t and "Fig." in t), None); lt = next((i for i, t in enumerate(pg[:start]) if "LIST OF TABLES" in t and "Table" in t), None)
    toR = lambda n: ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"][n - 1]
    first_front = next((i for i, t in enumerate(pg) if "ACKNOWLEDGEMENTS" in t and "Acknowledgements" in t), 1)
    if li: pages["LIST OF FIGURES"] = toR(li - first_front + 1)
    if lt: pages["LIST OF TABLES"] = toR(lt - first_front + 1)
    return pages, start, len(pg)


if __name__ == "__main__":
    R = make({}); pg = pdf_pages(OUT); pages, start, total = compute_pages(R, pg)
    R = make(pages); pg = pdf_pages(OUT); pages2, start, total = compute_pages(R, pg)
    if pages2 != pages: R = make(pages2); pg = pdf_pages(OUT)
    words = sum(len(p.text.split()) for p in R.doc.paragraphs)
    print(f"pdf pages {len(pg) - 1}; body starts on pdf page {start + 1}; body pages {len(pg) - 1 - start}; words {words}; figures {len(R.figs)}; tables {len(R.tabs)}")
