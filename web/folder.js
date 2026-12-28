"use strict";
const $ = id => document.getElementById(id);
const offlineEl = document.getElementById("saved-folder-bundle");
const OFFLINE = offlineEl ? JSON.parse(offlineEl.textContent) : null;

let state = { documents: [], ledger: null, csv: "", saved: true, source: "", scenario: "baseline" };

const mk = (tag, text = "", cls = "") => {
  const n = document.createElement(tag);
  if (text) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};

// Lightweight client-side reconciler mirror ONLY for completely offline static export (when no server is running)
function offlineReconcile(docs) {
  const canonId = v => v ? String(v).toUpperCase().replace(/[^A-Z0-9]/g, "") : null;
  const canonRole = v => {
    const s = String(v || "").toLowerCase();
    if (s.includes("credit")) return "credit_note";
    if (s.includes("order") || s === "po") return "purchase_order";
    if (s.includes("receipt")) return "receipt";
    if (s.includes("invoice")) return "invoice";
    return "unknown";
  };
  const money = v => {
    const m = String(v || "").replace(/^(?:INR|USD|EUR|GBP|RS\.?|₹|\$)\s*/i, "").replace(/,/g, "").trim();
    const num = Number(m);
    return Number.isFinite(num) && m !== "" ? Math.round(num * 100) : null;
  };
  const fmt = p => p == null ? null : (p / 100).toFixed(2);
  const supToks = s => new Set((String(s || "").toLowerCase().match(/[a-z0-9]{2,}/g) || []).filter(w => !["pvt","ltd","llp","co","company","limited"].includes(w)));
  const supCompat = (a, b) => {
    const ta = supToks(a), tb = supToks(b);
    if (!ta.size || !tb.size) return true;
    for (const t of ta) if (tb.has(t)) return true;
    return false;
  };

  const kept = [], dups = [], seen = {};
  docs.forEach((d, i) => {
    const ch = d.content_hash || d.doc_id || ("d" + i);
    if (seen[ch]) { dups.push({file_name: d.file_name, doc_id: d.doc_id, duplicate_of: seen[ch]}); return; }
    seen[ch] = d.doc_id;
    kept.push(d);
  });

  const recs = kept.map(d => {
    const fm = Object.fromEntries((d.fields || []).map(f => [f.name, f]));
    const acc = n => (fm[n] && fm[n].status === "answered" && fm[n].answer) ? fm[n].answer : null;
    const role = canonRole(d.manual_role || acc("document_type"));
    const own = acc("document_number");
    const inv = acc("invoice_number") || (role === "invoice" ? own : null);
    const po = acc("purchase_order_number") || (role === "purchase_order" ? own : null);
    // Match the required fields by document role in sakshya/ledger.py.
    const required = {
      invoice: ["document_type", "invoice_number", "currency", "amount"],
      purchase_order: ["document_type", "purchase_order_number", "currency", "amount"],
      receipt: ["document_type", "document_number", "invoice_number", "currency", "amount"],
      credit_note: ["document_type", "document_number", "invoice_number", "currency", "amount"],
    }[role] || ["document_type"];
    const held = required.filter(n => !(n === "document_type" && d.manual_role) && !acc(n))
      .map(n => ({field: n, reason: fm[n]?.reason || fm[n]?.why || "field not verified"}));
    return {
      doc_id: d.doc_id, file_name: d.file_name, role, supplier: acc("supplier_name"),
      document_number: own, invoice_number: inv, invoice_id_key: canonId(inv),
      purchase_order_number: po, po_id_key: canonId(po), currency: (acc("currency") || "INR").toUpperCase(),
      amount_p: money(acc("amount")), amount_raw: acc("amount"), held_fields: held,
      reviewed_by_human: Boolean(d.reviewed_by_human || (d.fields || []).some(f => f.reviewed_by_human)),
    };
  });

  const byRole = {invoice: [], purchase_order: [], credit_note: [], receipt: []};
  recs.forEach(r => { if (byRole[r.role]) byRole[r.role].push(r); });
  const invMap = new Map();
  byRole.invoice.forEach(r => { if (r.invoice_id_key) { if (!invMap.has(r.invoice_id_key)) invMap.set(r.invoice_id_key, []); invMap.get(r.invoice_id_key).push(r); } });
  const orphans = [...byRole.receipt, ...byRole.credit_note].filter(r => r.invoice_id_key && !invMap.has(r.invoice_id_key));

  const txns = [], cleared = [], conditional = [], held = [], totals = {};
  for (const [ikey, grp] of invMap.entries()) {
    const inv = grp[0], conflicts = [], linked = [inv];
    if (grp.length > 1) conflicts.push({type: "duplicate_invoice_id", detail: `Duplicate distinct invoices for ${inv.invoice_number}.`, docs: grp.map(x => x.doc_id)});
    if (inv.held_fields.length) conflicts.push({type: "unverified_extraction", detail: `Unverified fields on ${inv.invoice_number}.`, docs: [inv.doc_id]});
    const po = byRole.purchase_order.find(p => p.po_id_key && p.po_id_key === inv.po_id_key);
    if (po) linked.push(po);
    const creds = byRole.credit_note.filter(c => c.invoice_id_key === ikey);
    const rcts = byRole.receipt.filter(r => r.invoice_id_key === ikey);
    linked.push(...creds, ...rcts);
    [...creds, ...rcts].forEach(x => {
      if (x.held_fields.length) conflicts.push({type: "unverified_extraction", detail: `Unverified field on ${x.doc_id}.`, docs: [x.doc_id]});
      if (x.currency !== inv.currency) conflicts.push({type: "currency", detail: `Currency mismatch ${x.currency} vs ${inv.currency}.`, docs: [inv.doc_id, x.doc_id]});
    });
    if (!rcts.length) {
      orphans.filter(o => o.role === "receipt" && supCompat(inv.supplier, o.supplier)).forEach(o => {
        linked.push(o);
        conflicts.push({
          type: "identifier_link",
          detail: `Receipt ${o.document_number || o.doc_id} from ${o.supplier} references ${o.invoice_number}, which does not match invoice ${inv.invoice_number}.`,
          docs: [inv.doc_id, o.doc_id], printed_refs: [inv.invoice_number, o.invoice_number],
        });
      });
    }
    const cSum = creds.reduce((a, x) => a + (x.amount_p || 0), 0);
    const pSum = rcts.reduce((a, x) => a + (x.amount_p || 0), 0);
    if (inv.amount_p == null) conflicts.push({type: "invoice_total", detail: "Missing verified total.", docs: [inv.doc_id]});
    else if (pSum > inv.amount_p) conflicts.push({type: "payments_vs_total", detail: "Payments exceed invoice total.", docs: [inv.doc_id]});
    else if (cSum + pSum > inv.amount_p) conflicts.push({type: "payments_and_credits_vs_total", detail: "Credits + payments exceed total.", docs: [inv.doc_id]});

    let status = conflicts.length ? "held" : (!rcts.length ? "conditional" : "cleared");
    let rem = status === "cleared" ? (inv.amount_p - cSum - pSum) : null;
    if (status === "cleared") totals[inv.currency] = (totals[inv.currency] || 0) + rem;
    const t = {
      invoice_number: inv.invoice_number, invoice_id_key: ikey, supplier: inv.supplier, currency: inv.currency,
      invoice_total: fmt(inv.amount_p), credits_total: fmt(cSum), payments_total: rcts.length ? fmt(pSum) : null,
      remaining: fmt(rem), status, reviewed_by_human: linked.some(x => x.reviewed_by_human),
      doc_ids: [...new Set(linked.map(x => x.doc_id))], conflicts,
    };
    txns.push(t);
    (status === "cleared" ? cleared : status === "conditional" ? conditional : held).push(t);
  }
  const verifiedTotals = Object.fromEntries(Object.entries(totals).map(([k, v]) => [k, fmt(v)]));
  const csvRows = ["invoice_number,supplier,currency,invoice_total,credits_total,payments_total,remaining_outstanding,reviewed_by_human,supporting_docs",
    ...cleared.map(t => [t.invoice_number, t.supplier, t.currency, t.invoice_total, t.credits_total, t.payments_total, t.remaining, t.reviewed_by_human ? "yes" : "no", t.doc_ids.join(";")].join(","))];
  return {
    ledger: {
      documents_input: docs.length, documents_unique: recs.length, duplicates_deduped: dups,
      transactions: txns, cleared, conditional, held, verified_outstanding_by_currency: verifiedTotals,
      assumptions: [
        "Computes only against supplied, policy-verified fields; held items are excluded from verified totals.",
        "Identifier matching keeps O/0, I/1, and S/5 strictly distinct; amount equality is never treated as identity.",
        "Missing receipts stay conditional/unknown and are never assumed to mean zero paid.",
        "Exact duplicate files (matching SHA-256) are deduplicated with provenance retained.",
      ],
    },
    csv: csvRows.join("\n"),
  };
}

function renderAll() {
  const L = state.ledger;
  if (!L) return;
  const pill = $("mode-pill");
  pill.className = "pill " + (state.saved ? "saved" : "live");
  pill.textContent = state.saved ? ("Saved H100 Patram 1.5 evidence · " + (state.scenario || "")) : "Live Patram 1.5 inference";

  const totText = Object.entries(L.verified_outstanding_by_currency || {}).map(([c, v]) => `${c} ${v}`).join(" · ") || "INR 0.00";
  const kpis = $("kpis");
  kpis.replaceChildren(
    kpiCard("Verified Outstanding", totText, "ok"),
    kpiCard("Cleared Transactions", String((L.cleared || []).length), "ok"),
    kpiCard("Held / Needs Clerk", String((L.held || []).length), (L.held || []).length ? "bad" : "ok"),
    kpiCard("Unique Pages (Deduped)", `${L.documents_unique} / ${L.documents_input} (${(L.duplicates_deduped || []).length} dup)`, (L.duplicates_deduped || []).length ? "warn" : "")
  );

  const dupNote = $("dup-note");
  if ((L.duplicates_deduped || []).length) {
    dupNote.hidden = false;
    dupNote.textContent = `${L.duplicates_deduped.length} exact duplicate file deduplicated (zero double-counting)`;
  } else {
    dupNote.hidden = true;
  }

  const tbody = $("ledger-table").querySelector("tbody");
  tbody.replaceChildren();
  const conflictDocIds = new Set();
  for (const t of L.transactions || []) {
    (t.conflicts || []).forEach(c => (c.docs || []).forEach(id => conflictDocIds.add(id)));
    const tr = mk("tr");
    const stTag = mk("span", t.status.toUpperCase() + (t.reviewed_by_human ? " · REVIEWED" : ""), "tag " + t.status);
    tr.append(
      mk("td", t.invoice_number || "Unverified"),
      mk("td", t.supplier || "—"),
      mk("td", t.invoice_total ? `${t.currency} ${t.invoice_total}` : "—"),
      mk("td", `${t.currency || ""} ${t.credits_total}`),
      mk("td", t.payments_total ? `${t.currency} ${t.payments_total}` : "Unknown"),
      mk("td", t.remaining != null ? `${t.currency} ${t.remaining}` : (t.status === "held" ? "EXCLUDED (HELD)" : "CONDITIONAL")),
      (() => { const td = mk("td"); td.append(stTag); return td; })()
    );
    tr.onclick = () => { if (t.invoice_number) { $("search-input").value = t.invoice_number; runIntent(t.status === "held" ? "explain_hold" : "outstanding_balances"); } };
    tr.style.cursor = "pointer";
    tbody.append(tr);
  }
  $("assumptions").replaceChildren(...(L.assumptions || []).map(a => mk("div", "• " + a)));
  $("ledger-json").textContent = JSON.stringify({verified_outstanding_by_currency: L.verified_outstanding_by_currency, duplicates_deduped: L.duplicates_deduped, transactions: L.transactions}, null, 2);

  // Render document cards with clickable evidence highlights and inline human review override
  const grid = $("docs-grid");
  grid.replaceChildren();
  for (const doc of state.documents) {
    const card = mk("article", "", "doc-card" + (conflictDocIds.has(doc.doc_id) ? " conflict" : ""));
    const roleF = (doc.fields || []).find(f => f.name === "document_type");
    const h3 = mk("h3", doc.file_name || doc.doc_id);
    h3.append(mk("span", (roleF && roleF.answer) || doc.manual_role || "Unknown", "tag rev"));
    card.append(h3);

    const paper = mk("div", "", "paper");
    const img = mk("img");
    img.src = doc.image || "";
    img.alt = doc.doc_id;
    paper.append(img);
    card.append(paper);

    function showBox(field, isBad) {
      paper.querySelectorAll(".box").forEach(b => b.remove());
      const W = img.naturalWidth || doc.width || 1120;
      const H = img.naturalHeight || doc.height || 1400;
      const boxes = field.region || field.evidence || [];
      for (const [x0, y0, x1, y1] of boxes) {
        const b = mk("span", "", isBad ? "box bad" : "box");
        Object.assign(b.style, {left: 100 * x0 / W + "%", width: 100 * (x1 - x0) / W + "%", top: 100 * y0 / H + "%", height: 100 * (y1 - y0) / H + "%"});
        paper.append(b);
      }
    }

    for (const f of doc.fields || []) {
      if (f.status === "absent") continue;
      const isHeld = f.status === "person";
      const row = mk("div", "", "frow" + (isHeld ? " held" : ""));
      const valText = f.status === "answered" ? f.answer : `HELD (direct: ${f.direct_patram || "none"})`;
      row.append(mk("span", f.name.replaceAll("_", " ")), mk("strong", valText));
      row.onclick = () => { showBox(f, isHeld || conflictDocIds.has(doc.doc_id)); };
      card.append(row);

      if (isHeld || (conflictDocIds.has(doc.doc_id) && f.name === "invoice_number")) {
        const form = mk("div", "", "review-form");
        const inp = mk("input");
        inp.value = f.answer || f.direct_patram || "";
        inp.placeholder = "Reviewer correction";
        const btn = mk("button", isHeld ? "Confirm / Correct" : "Override ref (Review)");
        btn.onclick = () => submitReview(doc.doc_id, f.name, inp.value);
        form.append(inp, btn);
        card.append(form);
      }
    }
    grid.append(card);
  }
}

function kpiCard(label, value, cls) {
  const d = mk("div", "", "kpi " + cls);
  d.append(mk("small", label), mk("strong", value));
  return d;
}

async function runIntent(intent, targetOverride) {
  const target = (targetOverride !== undefined ? targetOverride : $("search-input").value).trim();
  const out = $("query-out");
  if (OFFLINE) {
    const L = state.ledger;
    const k = target.toUpperCase().replace(/[^A-Z0-9]/g, "");
    const t = (L.transactions || []).find(x => x.invoice_id_key === k);
    if (!t) {
      out.innerHTML = `<strong>ABSENT (${intent})</strong>: No document matching <code>${target}</code> exists in this folder (0 false joins).`;
      return;
    }
    if (intent === "supporting_docs") {
      out.innerHTML = `<strong>Supporting docs for ${t.invoice_number} (${t.status.toUpperCase()}):</strong> ${t.doc_ids.join(", ")}`;
    } else if (intent === "outstanding_balances") {
      out.innerHTML = `<strong>${t.invoice_number} (${t.supplier}):</strong> status = <b>${t.status.toUpperCase()}</b> · Remaining = <b>${t.remaining != null ? t.currency + " " + t.remaining : "EXCLUDED / CONDITIONAL"}</b> (docs: ${t.doc_ids.join(", ")})`;
    } else {
      const reasons = (t.conflicts || []).map(c => c.detail).join(" | ") || "Cleared — no hold.";
      out.innerHTML = `<strong>Hold explanation for ${t.invoice_number}:</strong> ${reasons}`;
    }
    return;
  }
  const resp = await fetch("/folder/reconcile", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({documents: state.documents, intent, target}),
  });
  const data = await resp.json();
  const q = data.query_result || {};
  if (q.status === "absent") {
    out.textContent = `ABSENT (${intent}): ${q.answer}`;
  } else if (intent === "supporting_docs") {
    out.textContent = `Supporting docs for ${target} (${q.status}): ${(q.pages || []).join(", ")}`;
  } else if (intent === "outstanding_balances") {
    out.textContent = `${target}: status=${q.status} · remaining=${q.remaining != null ? (q.currency + " " + q.remaining) : "EXCLUDED/CONDITIONAL"} · pages=${(q.pages || []).join(", ")}`;
  } else {
    const reasons = (q.conflicts || []).map(c => c.detail).join(" | ") || q.answer || "No conflict.";
    out.textContent = `Hold check (${target}): ${reasons}`;
  }
}

async function submitReview(docId, field, value) {
  if (OFFLINE) {
    state.documents = state.documents.map(d => {
      if (d.doc_id !== docId) return d;
      return {
        ...d, reviewed_by_human: true,
        fields: (d.fields || []).map(f => f.name === field ? {...f, status: "answered", decision: "accept", answer: value, reviewed_by_human: true} : f),
      };
    });
    const r = offlineReconcile(state.documents);
    state.ledger = r.ledger; state.csv = r.csv;
    renderAll();
    $("query-out").textContent = `Reviewer updated ${docId}.${field} -> "${value}". Marked reviewed permanently; ledger recomputed.`;
    return;
  }
  const resp = await fetch("/folder/review", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({documents: state.documents, doc_id: docId, field, value, action: "correct"}),
  });
  const data = await resp.json();
  state.documents = data.documents; state.ledger = data.ledger; state.csv = data.csv;
  renderAll();
  $("query-out").textContent = `Reviewer updated ${docId}.${field} -> "${value}" (marked reviewed). Verified totals: ${JSON.stringify(data.diff.before_totals)} -> ${JSON.stringify(data.diff.after_totals)}.`;
}

async function loadScenario(name) {
  document.querySelectorAll("[data-scenario]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.scenario === name)));
  if (OFFLINE) {
    const map = OFFLINE.scenarios || {
      baseline: ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_6345", "hero_inv_73S1", "hero_rct_9102"],
      swap_receipt: ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_swap", "hero_inv_73S1", "hero_rct_9102"],
      add_duplicate: ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_6345", "hero_rct_6345", "hero_inv_73S1", "hero_rct_9102"],
    };
    const seen = {};
    const docs = map[name].map((pid, idx) => {
      const d = JSON.parse(JSON.stringify(OFFLINE.docs[pid]));
      if (seen[pid]) { d.doc_id = pid + "_copy" + idx; d.file_name = pid + "_duplicate_copy.png"; }
      seen[pid] = true;
      return d;
    });
    const r = offlineReconcile(docs);
    state = {documents: docs, ledger: r.ledger, csv: r.csv, saved: true, source: OFFLINE.source, scenario: name};
    renderAll();
    runIntent(name === "swap_receipt" ? "explain_hold" : "outstanding_balances", "INV-7351");
    return;
  }
  const resp = await fetch("/folder/examples/" + name);
  const data = await resp.json();
  state = {documents: data.documents, ledger: data.ledger, csv: data.csv, saved: true, source: data.source, scenario: name};
  renderAll();
  runIntent(name === "swap_receipt" ? "explain_hold" : "outstanding_balances", "INV-7351");
}

document.querySelectorAll("[data-scenario]").forEach(b => { b.onclick = () => loadScenario(b.dataset.scenario); });
document.querySelectorAll("[data-intent]").forEach(b => { b.onclick = () => runIntent(b.dataset.intent); });
$("btn-absent").onclick = () => { $("search-input").value = "INV-9999"; runIntent("outstanding_balances", "INV-9999"); };
$("btn-csv").onclick = () => {
  const blob = new Blob([state.csv || ""], {type: "text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "sakshya-verified-ledger.csv"; a.click();
};

if (!OFFLINE) {
  fetch("/state").then(r => r.json()).then(st => { if (st.live) $("live-upload-wrap").hidden = false; });
  $("live-files").onchange = async e => {
    const fl = [...e.target.files];
    if (!fl.length) return;
    $("query-out").textContent = `Reading ${fl.length} uploaded file(s) with live Patram 1.5…`;
    const payload = await Promise.all(fl.map(file => new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res({file_name: file.name, image: r.result});
      r.onerror = () => rej(new Error("Read failed"));
      r.readAsDataURL(file);
    })));
    const resp = await fetch("/folder/upload", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({files: payload})});
    const data = await resp.json();
    if (!resp.ok) { $("query-out").textContent = data.detail || "Upload failed."; return; }
    state = {documents: data.documents, ledger: data.ledger, csv: data.csv, saved: false, source: data.source, scenario: "live_upload"};
    renderAll();
    $("query-out").textContent = `Live Patram 1.5 reconciled ${data.ledger.documents_unique} unique page(s).`;
  };
}

loadScenario("baseline");
