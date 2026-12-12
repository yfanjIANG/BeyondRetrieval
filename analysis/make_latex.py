"""Typeset paper/paper.md as an ICML-style two-column LaTeX project (preprint mode).

The Markdown file stays the single source: this script converts it line by line and changes no
wording. Sections and subsections lose their hand-written numbers (LaTeX numbers them in
the same order), figures become full-width `figure*` floats with the vector PDFs from
make_figures.py at their drawn size, the Markdown table becomes a booktabs `table*`,
and the reference list keeps its numbers. Style files are copied unmodified from
the official ICML 2026 template; the footer reads "Preprint." with the date, so no venue
is claimed.

Usage (from the repository root):
    python3 -I analysis/make_latex.py paper/paper.md paper/latex OUT_DIR
paper/latex holds the style files and the generated main.tex; OUT_DIR must be another folder.
Then compile OUT_DIR/main.tex with pdfLaTeX (for example on Overleaf).
"""

import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

STYLE_FILES = ("icml2026.sty", "algorithm.sty", "algorithmic.sty", "fancyhdr.sty")
FIGURE = re.compile(r"^!\[Figure (\d+)\]\((figures/[^)]+)\.png\)$")
CAPTION = re.compile(r"^\*(Figure|Table) (\d+)\. (.+)\*$")
MEDIABOX = re.compile(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)\s*\]")
TEXT_WIDTH_IN = 6.75  # ICML two-column text width
TABLE_GROUP_ENDS = (3, 5)  # Table 1: paired session | LoRA session | runs without the fix
AUTHOR, AFFILIATION = "Yifan Jiang", "Columbia University"
CONTACT = "github.com/yfanjIANG"
PREAMBLE = r"""\documentclass{article}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\newcommand{\theHalgorithm}{\arabic{algorithm}}
\usepackage[preprint]{icml2026}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{enumitem}
\usepackage{needspace}
\usepackage{textcomp}
\renewcommand{\dbltopfraction}{0.9}
\renewcommand{\dblfloatpagefraction}{0.8}
\setcounter{dbltopnumber}{2}
\urlstyle{same}
\setlength{\emergencystretch}{1em}
\raggedbottom
\icmltitlerunning{%(running)s}

\begin{document}

\twocolumn[
  \icmltitle{%(title)s}
  \begin{icmlauthorlist}
    \icmlauthor{%(author)s}{aff}
  \end{icmlauthorlist}
  \icmlaffiliation{aff}{%(affiliation)s}
  \icmlcorrespondingauthor{%(author)s}{%(contact)s}
  \icmlkeywords{coding agents, code graphs, software engineering, evaluation reliability}
  \vskip 0.3in
]
\printAffiliationsAndNotice{}
"""
STATS = ((r"\bp = 2×10⁻⁵", r"$p = 2\\times10^{-5}$"), (r"\br = α = (\d+)", r"$r = \\alpha = \1$"),
         (r"\b([pα]|κ) = (\d[\d.]*\d|\d)\b", lambda m: f"${GREEK.get(m.group(1), m.group(1))} = {m.group(2)}$"))
GREEK = {"α": r"\alpha", "κ": r"\kappa"}
SYMBOLS = {"×": r"$\times$", "→": r"$\rightarrow$", "α": r"$\alpha$", "κ": r"$\kappa$", "−": r"$-$"}


def protect(text: str, store: List[str], pattern: str, render) -> str:
    """Replace each match with a placeholder token holding its finished LaTeX."""
    def keep(match: re.Match) -> str:
        store.append(render(match))
        return f"\x00{len(store) - 1}\x00"
    return re.sub(pattern, keep, text)


def escape(text: str) -> str:
    """Escape LaTeX special characters in plain text."""
    text = text.replace("\\", r"\textbackslash{}")
    for ch in "&%#_{}$":
        text = text.replace(ch, "\\" + ch)
    return text.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")


def inline(text: str) -> str:
    """Convert one Markdown line (math, code, links, emphasis, symbols) to LaTeX."""
    store: List[str] = []
    for pattern, repl in STATS:  # test statistics in math italic: p = 0.18 -> $p = 0.18$
        text = protect(text, store, pattern, lambda m, r=repl: r(m) if callable(r) else m.expand(r))
    for ch, tex in SYMBOLS.items():
        text = text.replace(ch, tex)
    text = protect(text, store, r"\$[^$]+\$", lambda m: m.group(0).replace(r"\tau:", r"\tau\colon"))
    text = protect(text, store, r"`([^`]+)`", lambda m: r"\texttt{" + escape(m.group(1)) + "}")
    text = protect(text, store, r"https?://\S+", lambda m: r"\url{" + m.group(0) + "}")
    text = protect(text, store, r"arXiv:(\d{4}\.\d{4,5})",
                   lambda m: r"\href{https://arxiv.org/abs/" + m.group(1) + "}{arXiv:" + m.group(1) + "}")
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", text)
    text = re.sub(r'"([^"]+)"', r"``\1''", text)
    text = text.replace("§", r"\S").replace("Fig. ", "Fig.~").replace("Table 1", "Table~1")
    return re.sub("\x00(\\d+)\x00", lambda m: store[int(m.group(1))], text)


def paragraph(text: str) -> str:
    """A body paragraph; a leading bold phrase becomes a run-in \\paragraph heading."""
    hyp = re.match(r"^\*\*(H\d \(tested\):)\*\* (.+)$", text)
    if hyp:
        return r"\noindent\textbf{" + hyp.group(1) + r"} \emph{" + inline(hyp.group(2)) + "}"
    head = re.match(r"^\*\*([^*]+\.)\*\* (.+)$", text)
    if head:
        return r"\paragraph{" + inline(head.group(1)) + "} " + inline(head.group(2))
    return inline(text)


def drawn_width(pdf: Path) -> float:
    """Width in inches of a one-page PDF figure (its MediaBox)."""
    return float(MEDIABOX.search(pdf.read_bytes()).group(1)) / 72


def figure(num: str, stem: str, width: float, caption: str) -> str:
    """A two-column float at the figure's drawn size (so its 7-9 pt text keeps its size), capped at the text width."""
    return "\n".join([r"\begin{figure*}[t]", r"  \centering",
                      rf"  \includegraphics[width={min(width, TEXT_WIDTH_IN):.2f}in]{{{stem}.pdf}}",
                      r"  \caption{" + inline(caption) + "}", r"  \label{fig:" + num + "}", r"\end{figure*}"])


def table(caption: str, rows: List[List[str]]) -> str:
    """A booktabs table spanning both columns, caption above, with group rules."""
    head, body = rows[0], rows[2:]
    lines = [r"\begin{table*}[t]", r"  \caption{" + inline(caption) + "}", r"  \label{tab:1}", r"  \centering",
             r"  \small", r"  \begin{tabular}{l" + "r" * (len(head) - 1) + "}", r"    \toprule",
             "    " + " & ".join(inline(c) for c in head) + r" \\", r"    \midrule"]
    for i, row in enumerate(body, 1):
        lines.append("    " + " & ".join(inline(c) for c in row) + r" \\")
        if i in TABLE_GROUP_ENDS:
            lines.append(r"    \midrule")
    return "\n".join(lines + [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"])


def references(paras: List[str]) -> str:
    """The numbered reference list: one "[n] ..." per paragraph; a paragraph without "[n]" is a group label."""
    # Keep each short citation paragraph together across pages/columns.
    out = [r"\section*{References}", r"{\small\raggedright\interlinepenalty=10000"]
    listing = False
    for para in paras:
        label, bracket, rest = para.partition("[")
        if label.strip():
            if listing:
                out.append(r"\end{itemize}")
                listing = False
            out.append(r"\par\smallskip\noindent\emph{" + inline(label.strip().rstrip(":")) + ".}")
        if not bracket:
            continue
        if not listing:
            out.append(r"\begin{itemize}[leftmargin=2.4em,labelwidth=2em,labelsep=0.4em,itemsep=1pt,parsep=0pt,topsep=2pt]")
            listing = True
        for item in re.split(r" (?:· )?(?=\[\d+\] )", "[" + rest):
            num, text = re.match(r"^\[(\d+)\] (.+)$", item.strip()).groups()
            out.append(r"  \item[{[" + num + "]}] " + inline(text))
    return "\n".join(out + ([r"\end{itemize}"] if listing else []) + ["}"])


def blocks(lines: List[str]) -> List[Tuple[str, List[str]]]:
    """Group the draft into (kind, lines) blocks separated by blank lines."""
    out: List[Tuple[str, List[str]]] = []
    cur: List[str] = []
    for line in lines + [""]:
        if line.strip():
            cur.append(line.rstrip())
            continue
        if cur:
            is_table = len(cur) > 1 and re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", cur[1].strip())
            kind = ("heading" if cur[0].startswith("#") else "list" if cur[0].startswith("- ")
                    else "table" if is_table else "text")
            out.append((kind, cur))
            cur = []
    return out


def convert(md: str, root: Path) -> Tuple[str, Dict[str, str]]:
    """Return main.tex and the figure stems it includes (figure paths relative to `root`)."""
    lines = md.splitlines()
    title, subtitle = lines[0][2:].strip(), lines[2][4:].strip()
    body, figures, section, pending = [], {}, "", None
    abstract, refs = [], []
    for kind, blk in blocks(lines[3:]):
        if kind == "heading":
            level, name = blk[0].split(" ", 1)
            name = re.sub(r"^\d+(\.\d+)?\.? ", "", name)
            section = name
            if name not in ("Abstract", "References"):
                # Keep the short section opening or conclusion paragraph together.
                if name in ("Repeatability and Limits of Interpretation", "Conclusion"):
                    body.append(r"\Needspace{12\baselineskip}")
                body.append((r"\section{" if level == "##" else r"\subsection{") + inline(name) + "}")
            continue
        if section == "Abstract":
            abstract.append(inline(" ".join(blk)))
            continue
        if section == "References":
            refs.append(" ".join(blk))
            continue
        fig = FIGURE.match(blk[0])
        cap = CAPTION.match(blk[-1])
        if fig and cap and cap.group(1) == "Figure":
            stem = Path(fig.group(2)).name
            figures[stem] = fig.group(2)
            width = drawn_width(root / (fig.group(2) + ".pdf"))
            rendered = figure(fig.group(1), "figures/" + stem, width, cap.group(3))
            if section == "Repeatability and Limits of Interpretation":
                # Queue the two-column float before the reserved section opening,
                # so it remains near its discussion rather than entering the references.
                body.insert(body.index(r"\Needspace{12\baselineskip}"), rendered)
            else:
                body.append(rendered)
        elif kind == "text" and cap and cap.group(1) == "Table":
            pending = cap.group(3)
        elif kind == "table":
            rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in blk]
            body.append(table(pending, rows))
            pending = None
        elif kind == "list":
            items = [r"  \item " + inline(item[2:]) for item in blk]
            body.append("\n".join([r"\begin{itemize}[leftmargin=1.2em,itemsep=2pt,parsep=0pt,topsep=4pt]"] + items
                                  + [r"\end{itemize}"]))
        else:
            body.append(paragraph(" ".join(blk)))
    if pending is not None:
        raise ValueError("table caption without a table")
    head = PREAMBLE % {"running": inline(title), "title": inline(f"{title}: {subtitle}"), "author": AUTHOR,
                       "affiliation": AFFILIATION, "contact": CONTACT}
    tex = (head + "\n\\begin{abstract}\n"
           + "\n\n".join(abstract) + "\n\\end{abstract}\n\n" + "\n\n".join(body) + "\n\n"
           + references(refs) + "\n\n\\end{document}\n")
    return tex, figures


def main(argv: List[str]) -> int:
    """Write main.tex, copy the style files and figure PDFs into the output directory."""
    src, template, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
    tex, figures = convert(src.read_text(), src.parent)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(tex)
    for name in STYLE_FILES:
        shutil.copy2(template / name, out / name)
    for stem, rel in figures.items():
        shutil.copy2(src.parent / (rel + ".pdf"), out / "figures" / (stem + ".pdf"))
    print(f"{out / 'main.tex'}: {len(tex.splitlines())} lines, {len(figures)} figures, style files {', '.join(STYLE_FILES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
