#!/usr/bin/env python3
"""Convert paper.tex to a carefully structured Word document."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from latex2mathml.converter import convert as latex_to_mathml
from mathml2omml import convert as mathml_to_omml

try:
    from docx.oxml import parse_xml
except ImportError:
    from docx.oxml.parser import parse_xml


BASE_DIR = Path(__file__).resolve().parent
TEX_PATH = BASE_DIR / "逐次文字提示課題における意味形成過程の時間的推移と個人差" / "paper.tex"
OUT_PATH = BASE_DIR / "逐次文字提示課題における意味形成過程の時間的推移と個人差" / "paper.docx"
OUT_PATH_FALLBACK = BASE_DIR / "逐次文字提示課題における意味形成過程の時間的推移と個人差" / "paper_v2.docx"
IMAGE_DIR = TEX_PATH.parent / "images"


def read_tex() -> str:
    return TEX_PATH.read_text(encoding="utf-8")


def extract_body(tex: str) -> str:
    match = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, re.S)
    if not match:
        raise ValueError("document environment not found")
    return match.group(1)


def extract_bibliography(tex: str) -> dict[str, str]:
    refs: dict[str, str] = {}
    for match in re.finditer(
        r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})",
        tex,
        re.S,
    ):
        key = match.group(1)
        body = clean_text(match.group(2))
        body = re.sub(r"\\textit\{([^}]*)\}", r"\1", body)
        body = re.sub(r"\s+", " ", body).strip()
        refs[key] = body
    return refs


def clean_text(text: str) -> str:
    text = text.replace("~", " ")
    text = text.replace("---", "—")
    text = text.replace("--", "–")
    text = text.replace(r"\,", " ")
    text = text.replace(r"\ldots", "...")
    text = text.replace(r"\cdots", "···")
    text = text.replace(r"\dots", "...")
    text = text.replace(r"\times", "×")
    text = text.replace(r"\pm", "±")
    text = text.replace(r"\geq", "≥")
    text = text.replace(r"\leq", "≤")
    text = text.replace(r"\neq", "≠")
    text = text.replace(r"\in", "∈")
    text = text.replace(r"\setminus", "∖")
    text = text.replace(r"\cap", "∩")
    text = text.replace(r"\cup", "∪")
    text = text.replace(r"\varnothing", "∅")
    text = text.replace(r"\propto", "∝")
    text = text.replace(r"\top", "T")
    text = text.replace(r"\cdot", "·")
    text = text.replace(r"\Delta", "Δ")
    text = text.replace(r"\micro", "µ")
    text = text.replace(r"\_", "_")
    text = text.replace("$", "")
    text = text.replace(r"\mid", "|")
    text = text.replace(r"\mod", "mod")
    text = text.replace(r"\bmod", "mod")
    text = text.replace(r"\left", "")
    text = text.replace(r"\right", "")
    text = text.replace(r"\!", "")
    text = text.replace(r"\;", " ")
    text = text.replace(r"\quad", " ")
    text = text.replace(r"\qquad", "  ")
    text = text.replace(r"\text{", "")
    text = text.replace(r"\mathrm{", "")
    text = text.replace(r"\operatorname{", "")
    text = re.sub(r"\\SI\{([^}]*)\}\{([^}]*)\}", r"\1 \2", text)
    text = re.sub(r"\\SIrange\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}", r"\1 \3–\2 \3", text)
    text = re.sub(r"\\si\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\eqref\{([^}]*)\}", r"(\1)", text)
    text = re.sub(r"\\vect\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\mat\{([^}]*)\}", r"\1", text)
    text = text.replace(r"\diff", "d")
    text = text.replace(r"\R", "R")
    text = text.replace(r"\E", "E")
    text = re.sub(r"\\textbf\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\textit\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\emph\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\texttt\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\path\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\label\{[^}]*\}", "", text)
    text = re.sub(r"\\refstepcounter\{[^}]*\}", "", text)
    text = re.sub(r"\\thefigure", "", text)
    text = re.sub(r"\\thetable", "", text)
    text = re.sub(r"\\centering", "", text)
    text = re.sub(r"\\parbox\{[^}]*\}\{", "", text)
    text = re.sub(r"\\small", "", text)
    text = re.sub(r"\\vspace\{[^}]*\}", "", text)
    text = re.sub(r"\\par\b", "", text)
    text = text.replace("図図", "図")
    text = text.replace("表表", "表")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def short_cite(key: str, bib: dict[str, str]) -> str:
    entry = bib.get(key, key)
    year_match = re.search(r"(19|20)\d{2}", entry)
    year = year_match.group(0) if year_match else "n.d."
    author = entry.split(":", 1)[0].strip()
    author = author.replace(" and ", ", ")
    if len(author) > 40:
        author = author.split(",")[0] + " et al."
    return f"{author}, {year}"


def resolve_cites(text: str, bib: dict[str, str]) -> str:
    def repl(match: re.Match[str]) -> str:
        keys = [k.strip() for k in match.group(1).split(",")]
        cites = [short_cite(k, bib) for k in keys]
        return "(" + "; ".join(cites) + ")"

    return re.sub(r"\\cite\{([^}]+)\}", repl, text)


def resolve_refs(text: str, labels: dict[str, str]) -> str:
    def repl_fig(match: re.Match[str]) -> str:
        label = match.group(1)
        return f"図{labels.get(label, label)}"

    def repl_tab(match: re.Match[str]) -> str:
        label = match.group(1)
        return f"表{labels.get(label, label)}"

    def repl_eq(match: re.Match[str]) -> str:
        label = match.group(1)
        return f"({labels.get(label, label)})"

    def repl(match: re.Match[str]) -> str:
        label = match.group(1)
        return labels.get(label, label)

    text = re.sub(r"図\\ref\{([^}]+)\}", repl_fig, text)
    text = re.sub(r"表\\ref\{([^}]+)\}", repl_tab, text)
    text = re.sub(r"\\eqref\{([^}]+)\}", repl_eq, text)
    return re.sub(r"\\ref\{([^}]+)\}", repl, text)


MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def fix_omml(omml: str) -> str:
    # mathml2omml が groupChrPr を </m:groupChr> で閉じるバグへの対処（\bar 等）
    return re.sub(
        r"(<m:groupChrPr><m:chr[^>]*/><m:pos[^>]*/>)</m:groupChr>",
        r"\1</m:groupChrPr>",
        omml,
    )


def omml_element(omml: str):
    omml = fix_omml(omml)
    if "xmlns:m=" not in omml:
        omml = omml.replace("<m:oMath>", f'<m:oMath xmlns:m="{MATH_NS}">', 1)
    return parse_xml(omml)


def latex_to_omml_element(latex: str):
    mathml = latex_to_mathml(latex)
    omml = mathml_to_omml(mathml)
    return omml_element(omml)


def normalize_latex_for_mathml(latex: str) -> str:
    latex = latex.strip()
    latex = re.sub(r"\\label\{[^}]*\}", "", latex)
    latex = re.sub(r"\\nonumber\b", "", latex)
    latex = latex.replace(r"\!", "")
    latex = latex.replace(r"\left(", "(")
    latex = latex.replace(r"\right)", ")")
    latex = latex.replace(r"\left[", "[")
    latex = latex.replace(r"\right]", "]")
    latex = latex.replace(r"\left\{", "{")
    latex = latex.replace(r"\right\}", "}")
    latex = re.sub(r"\s+", " ", latex)
    latex = latex.replace(r"\boldsymbol", r"\mathbf")
    latex = re.sub(r"\\vect\{([^}]*)\}", r"\\mathbf{\1}", latex)
    latex = re.sub(r"\\mat\{([^}]*)\}", r"\\mathbf{\1}", latex)
    latex = re.sub(r"\\diff\b", r"\\mathrm{d}", latex)
    latex = re.sub(r"\\R\b", r"\\mathbb{R}", latex)
    latex = re.sub(r"\\E\b", r"\\mathbb{E}", latex)
    latex = latex.replace(r"\mathsf T", r"\top")
    latex = latex.replace(r"\mathsf{T}", r"\top")
    latex = latex.replace(r"\qquad", r"\quad")
    latex = re.sub(
        r"\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}\^\{\\top\}",
        lambda m: r"\left( "
        + re.sub(r"\s*&\s*", ", ", m.group(1).replace(r"\\", ", "))
        + r" \right)^{\top}",
        latex,
        flags=re.S,
    )
    latex = re.sub(
        r"\\begin\{cases\}(.*?)\\end\{cases\}",
        lambda m: r"\begin{array}{ll}" + m.group(1) + r"\end{array}",
        latex,
        flags=re.S,
    )
    return latex.strip()


def extract_brace_content(text: str, start: int) -> tuple[str, int] | tuple[None, None]:
    if start >= len(text) or text[start] != "{":
        return None, None
    depth = 0
    out: list[str] = []
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
            if depth > 1:
                out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out), i
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    return None, None


def split_display_math(latex: str) -> list[str]:
    latex = latex.strip()
    if (
        re.search(r"\\\\", latex)
        and r"\begin{array}" not in latex
        and r"\begin{cases}" not in latex
        and r"\begin{bmatrix}" not in latex
        and r"\begin{pmatrix}" not in latex
        and r"\begin{matrix}" not in latex
    ):
        parts = [p.strip() for p in re.split(r"\\\\", latex) if p.strip()]
        if len(parts) > 1:
            return [normalize_latex_for_mathml(p) for p in parts]
    # 独立した2式が \quad で連結されている場合は分割（ERP 平均式など）
    if re.search(r"(?<=[=,)])\s*\\qquad\s+", latex):
        parts = [p.strip() for p in re.split(r"\\qquad", latex) if p.strip()]
        if len(parts) > 1:
            return [normalize_latex_for_mathml(p) for p in parts]
    single = re.sub(r"\s+", " ", latex.replace("\n", " "))
    return [normalize_latex_for_mathml(single)]


def append_inline_math(paragraph, latex: str) -> None:
    latex = normalize_latex_for_mathml(latex)
    run = paragraph.add_run()
    run._r.append(latex_to_omml_element(latex))


def add_math(doc: Document, latex: str, center: bool = True) -> None:
    parts = split_display_math(latex)
    for part in parts:
        p = doc.add_paragraph()
        if center:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # align 環境の整列マーカーは Word 数式変換で不要
        part = part.replace("&", "")
        try:
            p._element.append(latex_to_omml_element(part))
        except Exception:
            fallback = clean_text(part)
            run = p.add_run(fallback if fallback else part)
            run.italic = True
            run.font.name = "Cambria Math"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria Math")


def set_run_font(run, size_pt: float = 10.5, bold: bool = False) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "游明朝")
    run.font.size = Pt(size_pt)
    run.bold = bold


def add_text_paragraph(
    doc: Document,
    text: str,
    *,
    style: str | None = None,
    align: int | None = None,
    bold: bool = False,
    size_pt: float = 10.5,
) -> None:
    text = clean_text(text)
    if not text:
        return
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    set_run_font(run, size_pt=size_pt, bold=bold)


def add_mixed_paragraph(doc: Document, text: str, *, style: str | None = None) -> None:
    text = text.strip()
    if not text:
        return
    p = doc.add_paragraph(style=style)
    pattern = re.compile(r"\$([^$]+)\$")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            run = p.add_run(clean_text(text[pos:match.start()]))
            set_run_font(run)
        try:
            append_inline_math(p, match.group(1))
        except Exception:
            fallback = clean_text(match.group(1))
            run = p.add_run(fallback if fallback else match.group(1))
            run.italic = True
            run.font.name = "Cambria Math"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria Math")
        pos = match.end()
    if pos < len(text):
        run = p.add_run(clean_text(text[pos:]))
        set_run_font(run)


def setup_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "游明朝")
    normal.font.size = Pt(10.5)


def extract_title_author(tex: str) -> tuple[str, str]:
    title_match = re.search(r"\\title\{(.*?)\}", tex, re.S)
    author_match = re.search(r"\\author\{([^}]*)\}", tex)
    title = clean_text(title_match.group(1).replace(r"\\", "\n")) if title_match else ""
    author = clean_text(author_match.group(1)) if author_match else ""
    return title, author


def parse_labels(tex: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    fig_no = 0
    tab_no = 0
    eq_no = 0
    for block in re.finditer(
        r"(\\refstepcounter\{(figure|table)\}.*?\\label\{([^}]+)\})",
        tex,
        re.S,
    ):
        kind = block.group(2)
        label = block.group(3)
        if kind == "figure":
            fig_no += 1
            labels[label] = f"{fig_no}"
        else:
            tab_no += 1
            labels[label] = f"{tab_no}"
    for block in re.finditer(
        r"\\begin\{(figure|table)\}.*?\\label\{([^}]+)\}",
        tex,
        re.S,
    ):
        kind = block.group(1)
        label = block.group(2)
        if label in labels:
            continue
        if kind == "figure":
            fig_no += 1
            labels[label] = f"{fig_no}"
        else:
            tab_no += 1
            labels[label] = f"{tab_no}"
    for block in re.finditer(
        r"\\begin\{(?:equation\*?|align\*?)\}(.*?)\\end\{(?:equation\*?|align\*?)\}",
        tex,
        re.S,
    ):
        b = block.group(1)
        label_match = re.search(r"\\label\{([^}]+)\}", b)
        if label_match:
            eq_no += 1
            labels[label_match.group(1)] = f"{eq_no}"
    return labels


def extract_image_and_caption(block: str) -> tuple[str | None, str, str]:
    image_match = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", block)
    image = image_match.group(1) if image_match else None
    caption_match = re.search(
        r"(?:図|表)\s*\\the(?:figure|table)\s*:\s*(.*?)(?:\\par|\}|\\end\{center\}|$)",
        block,
        re.S,
    )
    caption = ""
    if not caption_match:
        cap_idx = block.find(r"\caption{")
        if cap_idx != -1:
            content, _ = extract_brace_content(block, cap_idx + len(r"\caption"))
            if content is not None:
                caption = clean_text(content)
    else:
        caption = clean_text(caption_match.group(1))
    kind = "table" if r"\begin{tabular}" in block else "figure"
    return image, caption, kind


def parse_tabular(block: str) -> list[list[str]]:
    tabular_match = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", block, re.S)
    if not tabular_match:
        return []
    body = tabular_match.group(1)
    body = re.sub(r"\\toprule|\\midrule|\\bottomrule", "", body)
    rows = []
    for row in body.split(r"\\"):
        row = row.strip()
        if not row:
            continue
        cells = [cell.strip() for cell in row.split("&")]
        rows.append(cells)
    return rows


def add_math_cell(paragraph, text: str) -> None:
    pattern = re.compile(r"\$([^$]+)\$")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            paragraph.add_run(clean_text(text[pos:match.start()]))
        try:
            append_inline_math(paragraph, match.group(1))
        except Exception:
            run = paragraph.add_run(match.group(1))
            run.italic = True
        pos = match.end()
    if pos < len(text):
        paragraph.add_run(clean_text(text[pos:]))


def add_table(doc: Document, rows: list[list[str]], caption: str = "") -> None:
    if caption:
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cap.runs:
            set_run_font(run, bold=True, size_pt=9.5)
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            cell_paragraph = table.rows[i].cells[j].paragraphs[0]
            cell_paragraph.clear()
            add_math_cell(cell_paragraph, cell)
            for run in cell_paragraph.runs:
                if run.font.name != "Cambria Math":
                    set_run_font(run, size_pt=9.5)
    doc.add_paragraph()


def add_figure(doc: Document, image_name: str | None, caption: str, fig_no: int) -> None:
    if image_name:
        image_path = IMAGE_DIR / image_name
        if image_path.exists():
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run()
            run.add_picture(str(image_path), width=Cm(14.5))
        else:
            add_text_paragraph(
                doc,
                f"[画像が見つかりません: {image_name}]",
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )
    cap_text = f"図{fig_no}: {caption}" if caption else f"図{fig_no}"
    cap = doc.add_paragraph(cap_text)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in cap.runs:
        set_run_font(run, size_pt=9.5)
    doc.add_paragraph()


class Parser:
    def __init__(self, body: str, bib: dict[str, str], labels: dict[str, str]) -> None:
        self.body = body
        self.bib = bib
        self.labels = labels
        self.fig_no = 0
        self.tab_no = 0

    def preprocess(self, text: str) -> str:
        text = resolve_cites(text, self.bib)
        text = resolve_refs(text, self.labels)
        return text

    def parse(self, doc: Document) -> None:
        lines = self.body.splitlines()
        i = 0
        paragraph_buf: list[str] = []

        def flush_paragraph() -> None:
            nonlocal paragraph_buf
            if not paragraph_buf:
                return
            text = " ".join(paragraph_buf)
            text = self.preprocess(text)
            add_mixed_paragraph(doc, text)
            paragraph_buf = []

        while i < len(lines):
            line = lines[i].strip()

            if not line:
                flush_paragraph()
                i += 1
                continue

            if line.startswith("%"):
                i += 1
                continue

            if line.startswith(r"\maketitle"):
                i += 1
                continue

            sec = re.match(r"\\section\{(.*)\}", line)
            if sec:
                flush_paragraph()
                doc.add_heading(clean_text(sec.group(1)), level=1)
                i += 1
                continue

            sub = re.match(r"\\subsection\{(.*)\}", line)
            if sub:
                flush_paragraph()
                doc.add_heading(clean_text(sub.group(1)), level=2)
                i += 1
                continue

            para = re.match(r"\\paragraph\{(.*)\}", line)
            if para:
                flush_paragraph()
                p = doc.add_paragraph()
                run = p.add_run(clean_text(para.group(1)))
                set_run_font(run, bold=True)
                i += 1
                continue

            if line.startswith(r"\begin{abstract}"):
                flush_paragraph()
                i += 1
                buf = []
                while i < len(lines) and not lines[i].strip().startswith(r"\end{abstract}"):
                    buf.append(lines[i].strip())
                    i += 1
                doc.add_heading("概要", level=1)
                text = self.preprocess(" ".join(buf))
                add_mixed_paragraph(doc, text)
                i += 1
                continue

            if line.startswith(r"\begin{enumerate}") or line.startswith(r"\begin{itemize}"):
                flush_paragraph()
                ordered = line.startswith(r"\begin{enumerate}")
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(r"\end{enumerate}") and not lines[i].strip().startswith(r"\end{itemize}"):
                    item_match = re.match(r"\\item\s*(.*)", lines[i].strip())
                    if item_match:
                        text = self.preprocess(item_match.group(1))
                        style = "List Number" if ordered else "List Bullet"
                        add_mixed_paragraph(doc, text, style=style)
                    i += 1
                i += 1
                continue

            if line.startswith(r"\["):
                flush_paragraph()
                math_lines = []
                if line != r"\[":
                    math_lines.append(line[2:])
                i += 1
                while i < len(lines) and not lines[i].strip().endswith(r"\]"):
                    math_lines.append(lines[i].strip())
                    i += 1
                if i < len(lines):
                    last = lines[i].strip()
                    if last != r"\]":
                        math_lines.append(last[:-2])
                    i += 1
                add_math(doc, "\n".join(math_lines))
                continue

            if line.startswith(r"\begin{equation") or line.startswith(r"\begin{align"):
                flush_paragraph()
                env = "equation" if "equation" in line else "align"
                end_tag = f"\\end{{{env}}}"
                if env == "align":
                    end_tag = "\\end{align}"
                i += 1
                math_lines = []
                while i < len(lines) and not lines[i].strip().startswith(end_tag):
                    math_lines.append(lines[i].strip())
                    i += 1
                i += 1
                add_math(doc, "\n".join(math_lines))
                continue

            if line.startswith(r"\begin{thebibliography}"):
                flush_paragraph()
                while i < len(lines) and not lines[i].strip().startswith(r"\end{thebibliography}"):
                    i += 1
                i += 1
                continue

            if line.startswith(r"\begin{center}") or line.startswith(r"\begin{figure}") or line.startswith(r"\begin{table}"):
                flush_paragraph()
                block_lines = [line]
                i += 1
                end_tags = [r"\end{center}", r"\end{figure}", r"\end{table}"]
                while i < len(lines) and not any(lines[i].strip().startswith(t) for t in end_tags):
                    block_lines.append(lines[i])
                    i += 1
                if i < len(lines):
                    block_lines.append(lines[i].strip())
                    i += 1
                block = "\n".join(block_lines)
                image, caption, kind = extract_image_and_caption(block)
                if image:
                    self.fig_no += 1
                    add_figure(doc, image, caption, self.fig_no)
                elif r"\begin{tabular}" in block:
                    self.tab_no += 1
                    rows = parse_tabular(block)
                    if caption:
                        cap = f"表{self.tab_no}: {caption}"
                    else:
                        cap_match = re.search(r"\\caption\{(.*?)\}", block, re.S)
                        cap_body = clean_text(cap_match.group(1)) if cap_match else ""
                        cap = f"表{self.tab_no}: {cap_body}" if cap_body else f"表{self.tab_no}"
                    add_table(doc, rows, cap)
                continue

            if line.startswith("\\"):
                flush_paragraph()
                i += 1
                continue

            paragraph_buf.append(line)
            i += 1

        flush_paragraph()

        if self.bib:
            doc.add_page_break()
            doc.add_heading("参考文献", level=1)
            for idx, (key, entry) in enumerate(self.bib.items(), start=1):
                add_text_paragraph(doc, f"{idx}. {entry}")


def convert() -> Path:
    tex = read_tex()
    title, author = extract_title_author(tex)
    body = extract_body(tex)
    bib = extract_bibliography(tex)
    labels = parse_labels(tex)

    doc = Document()
    setup_document(doc)

    if title:
        for part in re.split(r"\\\\", title):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(part.strip())
            set_run_font(run, size_pt=16 if part == re.split(r"\\\\", title)[0] else 12, bold=True)
    if author:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(author)
        set_run_font(run, size_pt=12)
    doc.add_paragraph()

    parser = Parser(body, bib, labels)
    parser.parse(doc)

    try:
        doc.save(OUT_PATH)
        return OUT_PATH
    except PermissionError:
        doc.save(OUT_PATH_FALLBACK)
        return OUT_PATH_FALLBACK


if __name__ == "__main__":
    try:
        out = convert()
        print(f"Saved: {out}")
        print(f"Size: {out.stat().st_size} bytes")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
