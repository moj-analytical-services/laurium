"""Self-contained interactive HTML report for exploring labelling errors."""

from __future__ import annotations

import json
from pathlib import Path

from laurium.components.error_analysis import FieldEvaluation

_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
body{font-family:sans-serif;margin:1.5em;color:#222}
.tabs button{padding:.5em 1em;border:1px solid #888;background:#eee;
cursor:pointer}
.tabs button.on{background:#1d70b8;color:#fff}
table{border-collapse:collapse;margin:.8em 0}
td,th{border:1px solid #bbb;padding:.35em .7em;text-align:right}
td.cell{cursor:pointer}td.cell.sel{outline:3px solid #f47738}
.controls label{margin-right:1.2em}
.group{margin-top:1em;border-top:2px solid #1d70b8}
.doc{border:1px solid #ddd;margin:.4em 0;padding:.5em;white-space:pre-wrap}
.tag{display:inline-block;background:#eee;border-radius:3px;padding:0 .4em;
margin-right:.4em;font-size:.85em}
</style></head><body>
<h1>__TITLE__</h1>
<div class="tabs" id="tabs"></div>
<div id="summary"></div>
<p>Rows are the human label, columns the AI label. Click a cell to list its
documents; click it again to clear.</p>
<div id="matrix"></div>
<div class="controls">
<label>Show <select id="kind"></select></label>
<label>Group by <select id="group">
<option value="">nothing</option><option value="ai">AI label</option>
<option value="human">human label</option></select></label>
<label>Search <input id="q" type="search"></label>
</div>
<p id="count"></p>
<div id="docs"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const OK = ["correct", "TP", "TN"];
let field = Object.keys(DATA)[0], cell = null;
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function drawTabs() {
  $("tabs").replaceChildren();
  for (const f of Object.keys(DATA)) {
    const b = el("button", f, f === field ? "on" : "");
    b.onclick = () => { field = f; cell = null; draw(); };
    $("tabs").append(b);
  }
}
function drawSummary() {
  const t = el("table"), s = DATA[field].scores;
  const head = el("tr"), row = el("tr");
  for (const k of Object.keys(s)) {
    head.append(el("th", k));
    const v = typeof s[k] === "number" ? s[k].toFixed(3) : String(s[k]);
    row.append(el("td", v));
  }
  t.append(head, row);
  $("summary").replaceChildren(t);
}
function drawMatrix() {
  const d = DATA[field], t = el("table"), head = el("tr");
  head.append(el("th", "human \\\\ AI"));
  d.labels.forEach(l => head.append(el("th", l)));
  t.append(head);
  const max = Math.max(1, ...d.matrix.flat());
  d.labels.forEach((hl, i) => {
    const r = el("tr");
    r.append(el("th", hl));
    d.labels.forEach((al, j) => {
      const c = el("td", String(d.matrix[i][j]), "cell");
      c.style.background = `rgba(29,112,184,${d.matrix[i][j] / max})`;
      if (d.matrix[i][j] / max > 0.5) c.style.color = "#fff";
      if (cell && cell[0] === hl && cell[1] === al) c.classList.add("sel");
      c.onclick = () => {
        cell = cell && cell[0] === hl && cell[1] === al ? null : [hl, al];
        draw();
      };
      r.append(c);
    });
    t.append(r);
  });
  $("matrix").replaceChildren(t);
}
function drawKinds() {
  const sel = $("kind"), prev = sel.value;
  const kinds = [...new Set(DATA[field].rows.map(r => r.error_type))].sort();
  const errs = kinds.filter(k => !OK.includes(k));
  const opts = [["errors", "all errors"], ["all", "all documents"]]
    .concat(errs.concat(kinds.filter(k => OK.includes(k)))
      .map(k => [k, k]));
  sel.replaceChildren(...opts.map(([v, t]) => {
    const o = el("option", t); o.value = v; return o;
  }));
  sel.value = opts.some(o => o[0] === prev) ? prev : "errors";
}
function drawDocs() {
  const d = DATA[field], kind = $("kind").value, g = $("group").value;
  const q = $("q").value.toLowerCase();
  const rows = d.rows.filter(r => {
    if (cell) return r.human === cell[0] && r.ai === cell[1];
    if (kind === "errors") return !OK.includes(r.error_type);
    return kind === "all" || r.error_type === kind;
  }).filter(r => !q || r.text.toLowerCase().includes(q));
  $("count").textContent = `${rows.length} document(s)` +
    (cell ? ` where human=${cell[0]}, AI=${cell[1]}` : "");
  const groups = new Map();
  rows.forEach(r => {
    const k = g ? r[g] : "";
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  });
  const out = [];
  for (const [k, items] of [...groups].sort()) {
    const box = el("div", undefined, "group");
    const who = g === "ai" ? "AI" : "human";
    if (g) box.append(el("h3", `${who} label: ${k} (${items.length})`));
    items.forEach(r => {
      const doc = el("div", undefined, "doc");
      doc.append(el("span", r.error_type, "tag"),
        el("span", `human: ${r.human}`, "tag"),
        el("span", `AI: ${r.ai}`, "tag"),
        el("div", r.text));
      box.append(doc);
    });
    out.push(box);
  }
  $("docs").replaceChildren(...out);
}
function draw() {
  drawTabs(); drawSummary(); drawMatrix(); drawKinds(); drawDocs();
}
["kind", "group", "q"].forEach(
  id => $(id).addEventListener("input", drawDocs));
draw();
</script></body></html>
"""


def _safe_json(payload: object) -> str:
    """Serialise to JSON that cannot close the surrounding script tag."""
    return (
        json.dumps(payload)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _field_payload(result: FieldEvaluation) -> dict:
    return {
        "scores": {
            k: (v if isinstance(v, int | float) else str(v))
            for k, v in result.scores.items()
        },
        "labels": [str(i) for i in result.confusion.index],
        "matrix": result.confusion.to_numpy().tolist(),
        "rows": [
            {
                "text": str(r.text),
                "ai": str(r.ai),
                "human": str(r.human),
                "error_type": str(r.error_type),
            }
            for r in result.errors.itertuples()
        ],
    }


def build_error_report(
    results: dict[str, FieldEvaluation],
    output_path: str | Path | None = None,
    title: str = "Laurium error explorer",
) -> str:
    """Build a standalone HTML report for exploring errors by field.

    The report needs no network or server: open the file in a browser or
    display the returned string in a notebook with ``IPython.display.HTML``.
    It embeds the document text, so store it with the same care as the data.

    Parameters
    ----------
    results : dict[str, FieldEvaluation]
        Output of ``evaluate_extraction``.
    output_path : str | Path | None, default=None
        If given, the HTML is also written to this file.
    title : str, default="Laurium error explorer"
        Page heading.

    Returns
    -------
    str
        The HTML document.
    """
    if not results:
        raise ValueError("results must contain at least one field")
    payload = {name: _field_payload(r) for name, r in results.items()}
    html = _TEMPLATE.replace("__TITLE__", _escape(title)).replace(
        "__DATA__", _safe_json(payload)
    )
    if output_path is not None:
        Path(output_path).write_text(html, encoding="utf-8")
    return html


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
