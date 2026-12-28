"use strict";
const el = id => document.getElementById(id);
const cases = [...document.querySelectorAll("[data-case]")];
const offline = document.getElementById("saved-packets");
const examples = offline ? JSON.parse(offline.textContent) : null;
const node = (tag, text, cls = "") => {
  const item = document.createElement(tag);
  item.textContent = text;
  item.className = cls;
  return item;
};
const svgEl = (tag, attrs = {}, text = "") => {
  const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) item.setAttribute(k, String(v));
  if (text) item.textContent = text;
  return item;
};
let generation = 0;

function drawGraph(result) {
  const svg = el("link-graph");
  svg.replaceChildren();
  const rec = result.reconciliation;
  const conflictKinds = new Set(rec.conflicts.map(c => (c.kind || "") + " " + (c.detail || "")));
  const poBad = [...conflictKinds].some(s => /purchase order|order|po-/i.test(s));
  const payBad = [...conflictKinds].some(s => /invoice|receipt|payment|overpaid|exceed|paid|link/i.test(s));

  const roles = {};
  for (const d of result.documents) roles[d.role] = Object.fromEntries(d.fields.map(f => [f.name, f.answer]));
  const inv = roles.invoice || {}, po = roles.purchase_order || {}, rct = roles.receipt || {};

  // Edges
  const e1Color = poBad ? "#b3123f" : "#0b5d4c";
  const e2Color = payBad ? "#b3123f" : "#0b5d4c";
  svg.append(
    svgEl("line", {x1: 185, y1: 54, x2: 300, y2: 54, stroke: e1Color, "stroke-width": 3, "stroke-dasharray": poBad ? "7 5" : ""}),
    svgEl("line", {x1: 470, y1: 54, x2: 595, y2: 54, stroke: e2Color, "stroke-width": 3, "stroke-dasharray": payBad ? "7 5" : ""}),
    svgEl("text", {x: 242.5, y: 42, "text-anchor": "middle", fill: e1Color, "font-size": 11.5, "font-weight": 700}, poBad ? "PO MISMATCH" : "PO MATCH"),
    svgEl("text", {x: 532.5, y: 42, "text-anchor": "middle", fill: e2Color, "font-size": 11.5, "font-weight": 700}, payBad ? "CONFLICT" : "REF + AMT OK")
  );
  // Nodes
  const nodes = [
    {x: 15, title: "Purchase Order", sub: po.purchase_order_number || "—", bad: poBad},
    {x: 300, title: "Invoice", sub: (inv.invoice_number || "—") + " · " + (inv.grand_total || "—"), bad: poBad || payBad},
    {x: 595, title: "Receipt", sub: (rct.invoice_number || "—") + " · " + (rct.amount_paid || "—"), bad: payBad},
  ];
  for (const n of nodes) {
    const stroke = result.status === "consistent" ? "#0b5d4c" : (n.bad ? "#b3123f" : "#262a78");
    const fill = n.bad && result.status !== "consistent" ? "#fff1f4" : "#ffffff";
    svg.append(
      svgEl("rect", {x: n.x, y: 18, width: 170, height: 72, rx: 5, fill, stroke, "stroke-width": 2}),
      svgEl("text", {x: n.x + 85, y: 46, "text-anchor": "middle", fill: "#262a78", "font-size": 13, "font-weight": 700}, n.title),
      svgEl("text", {x: n.x + 85, y: 69, "text-anchor": "middle", fill: stroke, "font-size": 11.5, "font-family": "ui-monospace, monospace"}, n.sub)
    );
  }
}

function render(documents, result, saved) {
  const rec = result.reconciliation;
  const alerts = [...rec.conflicts, ...rec.missing_evidence];
  const flagged = new Set(alerts.flatMap(c => c.evidence));
  el("source").textContent = saved ? "Constructed packet · Saved H100 Patram 1.5 reads" : "Live Patram 1.5 reads";
  el("verdict").textContent = ({consistent: "The references and payment agree", conflict: "Conflicting evidence detected",
    incomplete: "A person needs to check this packet"})[result.status];
  const badge = el("cert-badge");
  badge.className = "badge " + (result.status === "consistent" ? "ok" : result.status === "conflict" ? "bad" : "warn");
  badge.textContent = ({consistent: "PROOF: CONSISTENT · AUTHENTICITY UNASSESSED",
    conflict: "PROOF: BLOCKED (" + rec.conflicts.length + " CONFLICT" + (rec.conflicts.length === 1 ? "" : "S") + ")",
    incomplete: "PROOF: ESCALATED TO REVIEW"})[result.status];
  el("reasons").replaceChildren(...alerts.map(c => node("p", c.detail)));
  el("checks").replaceChildren(...rec.checks.filter(c => c.result === "consistent").map(c => node("li", c.detail)));
  drawGraph(result);
  el("proof-json").textContent = JSON.stringify({
    status: result.status,
    authenticity: result.authenticity,
    reconciliation: result.reconciliation,
    documents: result.documents.map(d => ({
      role: d.role,
      fields: d.fields.map(f => ({name: f.name, status: f.status, answer: f.answer, page: f.evidence?.page, boxes: f.evidence?.evidence})),
    })),
  }, null, 2);

  result.documents.forEach((doc, i) => {
    const card = node("article", "");
    const h2 = node("h2", doc.role.replaceAll("_", " "));
    h2.append(node("span", doc.fields.length + " verified fields", "role-tag"));
    const paper = node("div", "", "paper");
    const img = node("img", "");
    img.alt = doc.role.replaceAll("_", " ");
    img.src = documents[i].image;
    paper.append(img);
    card.append(h2, paper);
    const fields = [];
    function highlight(only) {
      paper.querySelectorAll(".box").forEach(b => b.remove());
      if (!img.naturalWidth) return;
      fields.forEach(({field, bad}, j) => {
        if (only !== undefined ? only !== j : !bad) return;
        for (const [x, y, x1, y1] of field.evidence?.evidence || []) {
          const mark = node("span", "", bad ? "box bad" : "box");
          Object.assign(mark.style, {left: 100*x/img.naturalWidth+"%", width: 100*(x1-x)/img.naturalWidth+"%",
            top: 100*y/img.naturalHeight+"%", height: 100*(y1-y)/img.naturalHeight+"%"});
          paper.append(mark);
        }
      });
    }
    doc.fields.forEach((field, j) => {
      const bad = flagged.has("d"+i+".f"+j) || field.status !== "answered";
      fields.push({field, bad});
      const btn = node("button", field.name.replaceAll("_", " "), bad ? "field bad" : "field");
      btn.append(node("b", field.answer ?? "Check manually"));
      for (const ev of ["focus", "mouseenter", "click"]) btn.addEventListener(ev, () => highlight(j));
      for (const ev of ["blur", "mouseleave"]) btn.addEventListener(ev, () => highlight());
      card.append(btn);
    });
    img.onload = () => highlight();
    highlight();
    el("cards").append(card);
  });
}
async function show(name, files) {
  const id = ++generation;
  for (const b of cases) b.setAttribute("aria-pressed", String(b.dataset.case === name));
  for (const key of ["source","cards","reasons","checks"]) el(key).replaceChildren();
  el("verdict").textContent = name ? "Loading saved evidence…" : "Reading the three pages…";
  try {
    let docs, response;
    if (examples) {
      const selected = examples[name];
      render(selected.documents, selected.result, true);
      return;
    }
    if (name) {
      response = await fetch("/packet/examples/"+name);
    } else {
      docs = await Promise.all([...files].map(([role, file]) => new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve({role, image: reader.result});
        reader.onerror = () => reject(new Error("Could not open the image."));
        reader.readAsDataURL(file);
      })));
      response = await fetch("/packet", {method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({documents:docs})});
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not read the packet.");
    if (id === generation) render(docs || data.documents, name ? data.result : data, Boolean(name));
  } catch (error) {
    if (id === generation) el("verdict").textContent = error.message;
  }
}
for (const b of cases) b.onclick = () => show(b.dataset.case);
if (!examples) {
  el("submit").onsubmit = e => { e.preventDefault(); show(null, new FormData(e.target)); };
  fetch("/state").then(r => r.json()).then(state => { el("upload").hidden = !state.live; });
}
show("match");
