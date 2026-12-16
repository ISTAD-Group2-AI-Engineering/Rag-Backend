"""Executive PDF report generator for Studio Reviewer Code Review reports using PyMuPDF Story."""
from __future__ import annotations

import html
import io
import re

import pymupdf


def _esc(text: str | None) -> str:
    return html.escape(str(text or ""), quote=True)


def _strip_trailing_json(md: str) -> str:
    idx = (md or "").rfind("```json")
    if idx != -1:
        return md[:idx].strip()
    return (md or "").strip()


def _markdown_to_simple_html(md: str) -> str:
    """Convert review markdown into safe, clean HTML blocks for PyMuPDF Story."""
    clean = _strip_trailing_json(md)
    if not clean:
        return ""

    # Split out fenced code blocks first
    parts = re.split(r"```[a-zA-Z0-9_+-]*\n([\s\S]*?)```", clean)
    blocks: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            code_text = part.strip()
            if code_text:
                blocks.append(f"<pre class='code'>{_esc(code_text)}</pre>")
            continue

        lines = part.splitlines()
        in_list = False
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                if in_list:
                    blocks.append("</ul>")
                    in_list = False
                continue

            if line.startswith("### "):
                if in_list:
                    blocks.append("</ul>")
                    in_list = False
                blocks.append(f"<h4>{_inline_format(line[4:])}</h4>")
            elif line.startswith("## "):
                if in_list:
                    blocks.append("</ul>")
                    in_list = False
                blocks.append(f"<h3>{_inline_format(line[3:])}</h3>")
            elif line.startswith("# "):
                if in_list:
                    blocks.append("</ul>")
                    in_list = False
                blocks.append(f"<h3>{_inline_format(line[2:])}</h3>")
            elif line.startswith(("- ", "* ")):
                if not in_list:
                    blocks.append("<ul>")
                    in_list = True
                blocks.append(f"<li>{_inline_format(line[2:])}</li>")
            else:
                if in_list:
                    blocks.append("</ul>")
                    in_list = False
                blocks.append(f"<p>{_inline_format(line)}</p>")

        if in_list:
            blocks.append("</ul>")

    return "\n".join(blocks)


def _inline_format(text: str) -> str:
    escaped = _esc(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
    return escaped


def _severity_color(sev: str) -> tuple[str, str]:
    mapping = {
        "critical": ("#be123c", "#ffe4e6"),
        "high": ("#c2410c", "#ffedd5"),
        "medium": ("#b45309", "#fef3c7"),
        "low": ("#0369a1", "#e0f2fe"),
        "info": ("#475569", "#f1f5f9"),
    }
    return mapping.get((sev or "info").lower(), ("#475569", "#f1f5f9"))


def _verdict_label(verdict: str) -> tuple[str, str, str]:
    if verdict == "approve":
        return ("APPROVED / LOOKS GOOD", "#15803d", "#dcfce7")
    if verdict == "request_changes":
        return ("CHANGES NEEDED", "#be123c", "#ffe4e6")
    return ("SUGGESTIONS", "#b45309", "#fef3c7")


def build_code_review_pdf(review: dict) -> bytes:
    """Render a structured, multi-page A4 PDF report for a saved code review."""
    title = _esc(review.get("title") or "Code Review Report")
    score = max(0, min(100, int(review.get("overall_score") or 0)))
    verdict_text, verdict_fg, verdict_bg = _verdict_label(str(review.get("verdict") or "comment"))
    model_used = _esc(review.get("model_used") or "Ollama")
    provider = _esc(review.get("provider") or "ollama")
    created_at = _esc(str(review.get("created_at") or "")[:19].replace("T", " "))
    latency_ms = int(review.get("latency_ms") or 0)
    latency_str = f"{latency_ms / 1000:.1f}s" if latency_ms > 0 else "N/A"
    filenames = review.get("filenames") or []
    files_str = _esc(", ".join(str(f) for f in filenames)) if filenames else "snippet"
    summary = _esc(review.get("summary") or "")
    findings = review.get("findings") or []
    patched_code = str(review.get("patched_code") or "").strip()
    sources = review.get("sources") or []
    trace = review.get("trace") or []

    score_fg = "#15803d" if score >= 80 else ("#b45309" if score >= 50 else "#be123c")

    # Severity counts
    counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for f in findings:
        s = str(f.get("severity") or "").lower()
        if s in counts:
            counts[s] += 1

    # Findings HTML
    findings_html = ""
    if findings:
        items_html: list[str] = []
        for idx, f in enumerate(findings, start=1):
            sev = str(f.get("severity") or "medium").lower()
            fg, bg = _severity_color(sev)
            f_file = _esc(f.get("file") or "")
            f_line = f.get("line")
            loc = f"{f_file}:{f_line}" if (f_file and f_line) else (f_file or (f"Line {f_line}" if f_line else ""))
            cat = _esc(f.get("category") or "")
            desc = _esc(f.get("description") or "")
            sugg = _esc(f.get("suggestion") or "")
            cite = _esc(f.get("source_citation") or "")
            items_html.append(
                f"""
                <div class="finding" style="border-left: 4px solid {fg};">
                  <div class="finding-head">
                    <span class="sev" style="color:{fg}; background:{bg};">{sev.upper()}</span>
                    <b>#{idx} {_esc(f.get("title") or "Finding")}</b>
                    {f'<span class="meta-pill">{cat}</span>' if cat else ''}
                    {f'<span class="meta-pill">{loc}</span>' if loc else ''}
                  </div>
                  {f'<p class="finding-desc">{desc}</p>' if desc else ''}
                  {f'<p class="finding-fix"><b>Suggested Fix:</b> {sugg}</p>' if sugg else ''}
                  {f'<p class="finding-cite">Reference: {cite}</p>' if cite else ''}
                </div>
                """
            )
        findings_html = f"""
        <h2>Detailed Findings ({len(findings)})</h2>
        {''.join(items_html)}
        """

    # Review prose HTML
    review_html_body = _markdown_to_simple_html(str(review.get("review_markdown") or ""))
    review_section = f"<h2>Review Analysis</h2>{review_html_body}" if review_html_body else ""

    # Fixed Code HTML
    fixed_section = ""
    if patched_code:
        numbered = "\n".join(
            f"{i + 1:>3} | {line}" for i, line in enumerate(patched_code.splitlines())
        )
        fixed_section = f"""
        <h2>Suggested Fixed Code</h2>
        <pre class="code">{_esc(numbered)}</pre>
        """

    # Sources HTML
    sources_section = ""
    if sources:
        src_items = "".join(
            f"<li><b>{_esc(s.get('source'))}</b> (p.{_esc(s.get('page'))})</li>"
            for s in sources[:10]
        )
        sources_section = f"<h2>RAG Knowledge References</h2><ul>{src_items}</ul>"

    # Trace HTML
    trace_section = ""
    if trace:
        tr_items = "".join(
            f"<li><b>{_esc(t.get('step'))}:</b> {_esc(t.get('summary'))} ({int(t.get('duration_ms') or 0)} ms)</li>"
            for t in trace
        )
        trace_section = f"<h2>Agent Execution Trace</h2><ul>{tr_items}</ul>"

    css = """
    body {
      font-family: sans-serif;
      color: #0f172a;
      font-size: 10pt;
      line-height: 1.45;
    }
    .banner {
      background-color: #1e1b4b;
      color: #ffffff;
      padding: 14px 16px;
      margin-bottom: 14px;
    }
    .banner-brand {
      font-size: 9pt;
      color: #c4b5fd;
      letter-spacing: 0.6px;
      text-transform: uppercase;
      margin-bottom: 4px;
    }
    .banner-title {
      font-size: 16pt;
      font-weight: bold;
      margin: 0;
      color: #ffffff;
    }
    .banner-meta {
      font-size: 8.5pt;
      color: #cbd5e1;
      margin-top: 6px;
    }
    table.kpi {
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 12px;
    }
    table.kpi td {
      border: 1px solid #cbd5e1;
      padding: 8px 10px;
      background-color: #f8fafc;
      vertical-align: top;
    }
    .kpi-label {
      font-size: 8pt;
      color: #64748b;
      text-transform: uppercase;
    }
    .kpi-val {
      font-size: 14pt;
      font-weight: bold;
      margin-top: 2px;
    }
    .badge {
      display: inline-block;
      padding: 2px 7px;
      font-size: 8.5pt;
      font-weight: bold;
    }
    .summary-box {
      border: 1px solid #cbd5e1;
      background-color: #f8fafc;
      padding: 10px 12px;
      margin-bottom: 12px;
    }
    h2 {
      font-size: 12.5pt;
      color: #1e3a8a;
      border-bottom: 1.5px solid #cbd5e1;
      padding-bottom: 3px;
      margin-top: 14px;
      margin-bottom: 8px;
    }
    h3, h4 {
      font-size: 10.5pt;
      color: #0f172a;
      margin-top: 9px;
      margin-bottom: 4px;
    }
    .finding {
      border: 1px solid #e2e8f0;
      background-color: #ffffff;
      padding: 8px 10px;
      margin-bottom: 8px;
    }
    .finding-head {
      margin-bottom: 4px;
    }
    .sev {
      font-size: 7.5pt;
      font-weight: bold;
      padding: 2px 5px;
      margin-right: 6px;
    }
    .meta-pill {
      font-size: 7.5pt;
      color: #475569;
      background-color: #f1f5f9;
      padding: 1px 5px;
      margin-left: 5px;
    }
    .finding-desc {
      margin: 4px 0;
      color: #334155;
      font-size: 9.5pt;
    }
    .finding-fix {
      margin: 4px 0 0 0;
      padding: 5px 8px;
      background-color: #f0fdf4;
      color: #14532d;
      font-size: 9pt;
    }
    .finding-cite {
      margin: 3px 0 0 0;
      color: #64748b;
      font-size: 8pt;
    }
    pre.code {
      font-family: monospace;
      font-size: 8pt;
      line-height: 1.35;
      background-color: #f1f5f9;
      border: 1px solid #cbd5e1;
      padding: 8px 10px;
      white-space: pre-wrap;
      word-break: break-all;
      color: #0f172a;
    }
    code {
      font-family: monospace;
      font-size: 8.5pt;
      background-color: #f1f5f9;
      padding: 1px 3px;
    }
    ul {
      margin: 4px 0 8px 16px;
      padding: 0;
    }
    li {
      margin-bottom: 3px;
    }
    .footer-note {
      margin-top: 16px;
      border-top: 1px solid #e2e8f0;
      padding-top: 6px;
      font-size: 8pt;
      color: #64748b;
    }
    """

    full_html = f"""
    <html>
    <head><meta charset="utf-8"><style>{css}</style></head>
    <body>
      <div class="banner">
        <div class="banner-brand">Studio Reviewer — Automated Code Review Report</div>
        <div class="banner-title">{title}</div>
        <div class="banner-meta">
          Files: {files_str} &nbsp;|&nbsp; Model: {model_used} ({provider}) &nbsp;|&nbsp;
          Latency: {latency_str} &nbsp;|&nbsp; Date: {created_at} UTC
        </div>
      </div>

      <table class="kpi">
        <tr>
          <td style="width: 24%;">
            <div class="kpi-label">Quality Score</div>
            <div class="kpi-val" style="color: {score_fg};">{score} / 100</div>
          </td>
          <td style="width: 34%;">
            <div class="kpi-label">Verdict</div>
            <div style="margin-top: 4px;">
              <span class="badge" style="color:{verdict_fg}; background:{verdict_bg};">{verdict_text}</span>
            </div>
          </td>
          <td style="width: 42%;">
            <div class="kpi-label">Issues Breakdown ({len(findings)} Total)</div>
            <div style="margin-top: 4px; font-size: 9pt;">
              Critical: <b>{counts['critical']}</b> &nbsp;·&nbsp;
              High: <b>{counts['high']}</b> &nbsp;·&nbsp;
              Medium: <b>{counts['medium']}</b> &nbsp;·&nbsp;
              Low: <b>{counts['low']}</b>
            </div>
          </td>
        </tr>
      </table>

      {f'<div class="summary-box"><b>Executive Summary:</b> {summary}</div>' if summary else ''}
      {findings_html}
      {review_section}
      {fixed_section}
      {sources_section}
      {trace_section}

      <div class="footer-note">
        Generated by Studio Reviewer — Full-Stack RAG &amp; Code Reviewer Agent (ISTAD AI Engineering).
      </div>
    </body>
    </html>
    """

    story = pymupdf.Story(html=full_html)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    mediabox = pymupdf.paper_rect("a4")
    content_rect = mediabox + (36, 36, -36, -36)

    more = True
    page_guard = 0
    while more and page_guard < 40:
        page_guard += 1
        dev = writer.begin_page(mediabox)
        more, _ = story.place(content_rect)
        story.draw(dev)
        writer.end_page()

    writer.close()
    return buf.getvalue()
