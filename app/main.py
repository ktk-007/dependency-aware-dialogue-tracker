"""DARC Dependency-Aware Dialogue Assistant — chat + dependency graph + belief state UI."""
from __future__ import annotations

import html as _html
import json
import re
import time
import uuid
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Dependency-Aware Dialogue Assistant",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

import streamlit.components.v1 as components

from app.analysis import answer_historical_query, belief_rows, detect_domain, evaluate_candidates_summary, fmt_value, impact, revision_pairs
from app.ask_policy import Policy, decide, format_question
from app.dialogue_manager import generate_turn_response
from app.extractor import extract
from app.graph_component import DEFAULT_GRAPH_HEIGHT, EXPANDED_GRAPH_HEIGHT, LayoutStore, render_graph
from app.ui_style import CSS
from graph.constraints import Verdict
from graph.neural_verifier import DEFAULT_CKPT
from graph.schema import AddAssumption, AddDecision, Clarify, Confirm, Conflict, OpList, Retract, Revise, parse_ops
from graph.tracker import Tracker

ROOT = Path(__file__).parent.parent
REPLAY_FILES = {
    "Hotel Booking (MultiWOZ)": ROOT / "replay" / "hotel_replay.json",
    "Laptop Purchase (DARC Blueprint)": ROOT / "replay" / "laptop_replay.json",
    "Trip Planning Scenario": ROOT / "replay" / "demo_replay.json",
}
EVAL_RESULTS_PATH = ROOT / "eval" / "results.json"
STATUS_COLOR = {
    "active": "#43a35a",
    "selected": "#15803d",
    "candidate": "#8b5cf6",
    "question": "#ca8a04",
    "tentative": "#64748b",
    "uncertain": "#d97706",
    "disputed": "#ea580c",
    "needs_revalidation": "#e05252",
    "conflicted": "#dc2626",
    "stale": "#e05252",
    "violated": "#b71c1c",
    "superseded": "#64748b",
    "alternative": "#8b5cf6",
    "retracted": "#90a4ae",
}
VIEWS = ["Chat", "Graph", "State", "Analysis", "Dataset", "Settings"]
DATASET_INFO = {
    "MultiWOZ 2.4": "Task-oriented scenarios (hotel, restaurant, train). Drives the domain slots and example dialogues; not used to train the verifier.",
    "DECODE": "Contradiction detection. 27,184 train / 4,026 dev / 4,216 test dialogues used to fine-tune the DeBERTa-v3 verifier.",
    "CI-ToD": "Consistency in task-oriented dialogue (KB inconsistency). 2,553 / 319 / 318 dialogues; also used to fine-tune the verifier.",
}


# ───────────────────────── state ─────────────────────────
def _new_conv() -> dict:
    cid = uuid.uuid4().hex[:6]
    return {
        "id": cid, "title": "New conversation", "domain": "General",
        "dataset": "—", "tracker": Tracker(use_neural=True), "messages": [], "changed": [],
        "prev_view": {}, "events": [], "actions": [], "verdicts": {}, "replay_idx": 0,
        "titled": False, "layout_store": LayoutStore(graph_id=cid),
    }


def _init_state() -> None:
    ss = st.session_state
    if "convs" not in ss:
        c = _new_conv()
        ss.convs = {c["id"]: c}
        ss.active = c["id"]
    ss.setdefault("view", "Chat")
    ss.setdefault("tracking", True)
    ss.setdefault("debug_mode", False)
    ss.setdefault("expand_graph", False)
    ss.setdefault("datasets", ["MultiWOZ 2.4", "DECODE", "CI-ToD"])
    ss.setdefault("analysis_section", "Impact Analysis")
    ss.setdefault("replay_name", list(REPLAY_FILES)[0])
    ss.setdefault("lm_host", "http://localhost:11434")
    ss.setdefault("lm_model", "qwen2.5:1.5b")
    ss.setdefault("use_lm", True)


def C() -> dict:
    return st.session_state.convs[st.session_state.active]


def _go(view: str, section: str | None = None) -> None:
    st.session_state.view = view
    if section:
        st.session_state.analysis_section = section


def _select(cid: str) -> None:
    st.session_state.active = cid


def _add_conv() -> None:
    c = _new_conv()
    st.session_state.convs[c["id"]] = c
    st.session_state.active = c["id"]
    st.session_state.view = "Chat"


def _delete_conv() -> None:
    ss = st.session_state
    if len(ss.convs) > 1:
        ss.convs.pop(ss.active)
        ss.active = next(iter(ss.convs))
    else:
        ss.convs.clear()
        c = _new_conv()
        ss.convs[c["id"]] = c
        ss.active = c["id"]


# ───────────────────────── html helpers ─────────────────────────
def H(s: str) -> str:
    return "".join(line.strip() for line in s.splitlines())


def esc(s) -> str:
    t = _html.escape(str(s))
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t.replace("\n", "<br>")


def _msg_html(m: dict) -> str:
    if m["role"] == "user":
        return H(f"<div class='row user'><div class='bub user'>{esc(m['content'])}"
                 f"<span class='ts'>{m['time']}</span></div><div class='av'>U</div></div>")
    debug_on = bool(st.session_state.get("debug_mode", False))
    body = ""
    display_text = m.get("debug_text") if (debug_on and m.get("debug_text")) else m.get("text", "")
    if display_text:
        body += f"<div>{esc(display_text)}</div>"
    if debug_on:
        for b in m.get("banners", []):
            icon = {"warn": "⚠️", "bad": "⛔", "ok": "✅"}[b["kind"]]
            body += f"<div class='banner {b['kind']}'>{icon} {esc(b['text'])}</div>"
        for c in m.get("chips", []):
            cls = "" if c["status"] == "active" else " stale"
            mark = "✅" if c["status"] == "active" else "⚠️"
            body += (f"<details class='dec{cls}'><summary>{mark} {esc(c['title'])}</summary>"
                     f"<div>Status: {c['status']} · depends on: {esc(c['deps'])}</div>"
                     f"<div>{esc(c['reason'])}</div></details>")
        if m.get("question"):
            body += f"<div style='margin-top:6px'>{esc(m['question'])}</div>"
    return H(f"<div class='row'><div class='av'>🤖</div><div class='bub bot'>{body}"
             f"<span class='ts'>{m['time']}</span></div></div>")


# ───────────────────────── core logic ─────────────────────────
def process_message(user_text: str, ops: OpList | None = None, source: str = "lm") -> None:
    ss, conv = st.session_state, C()
    tracker: Tracker = conv["tracker"]
    tracker.use_neural = any(d in ss.datasets for d in ("DECODE", "CI-ToD"))
    now = time.strftime("%H:%M")
    conv["messages"].append({"role": "user", "content": user_text, "time": now})

    det = detect_domain(user_text)
    if det and not conv["titled"]:
        conv["domain"], conv["dataset"] = det
        n = sum(1 for c in ss.convs.values() if c["domain"] == det[0])
        conv["title"] = f"{det[0]} ({det[1].split()[0]})" + (f" #{n}" if n > 1 else "")
        conv["titled"] = True

    if not ss.tracking:
        conv.setdefault("ignored_when_off", []).append(user_text.strip())
        conv["messages"].append({
            "role": "assistant", "time": now, "source": "off", "ops": [], "results": [], "policy": "off",
            "text": "Dependency tracking is OFF, so this turn was not recorded into the belief state or graph. "
                    "Turn tracking ON in the header to record assumptions and decisions.",
        })
        return

    graph = tracker.graph
    if ops is None:
        ops, source = extract(user_text, graph, model=ss.lm_model, host=ss.lm_host, use_lm=ss.use_lm)

    olds = {op.id: graph.value(op.id) for op in ops.ops if isinstance(op, Revise) and op.id in graph.g}
    labels_before = {n: graph.node(n).label for n in graph.g.nodes}
    report = tracker.apply(ops)
    snap = graph.snapshot()
    pairs = dict(revision_pairs(snap))
    policy, ask_nodes = decide(report, graph)

    texts, banners, chips, actions = [], [], [], []
    revised = [op for op in ops.ops if isinstance(op, Revise) and op.id in olds]
    new_decs = [op for op in ops.ops if isinstance(op, AddDecision)]
    adds = [op for op in ops.ops if isinstance(op, AddAssumption)]
    tstamp = time.strftime("%H:%M:%S")

    for op in ops.ops:
        if isinstance(op, AddAssumption):
            tag = f" [{op.status}]" if op.status != "active" else ""
            conv["events"].append((tstamp, "add", f"Assumption {op.id}{tag}: {op.label} = {fmt_value(op.value)}"))
        elif isinstance(op, AddDecision):
            conv["events"].append((tstamp, "add", f"Decision {op.id}: {op.label}"))
        elif isinstance(op, Revise) and op.id in olds:
            conv["events"].append((tstamp, "rev", f"Revised {op.id} ({labels_before.get(op.id)}): "
                                   f"{fmt_value(olds[op.id])} → {fmt_value(op.value)}"))
            actions.append(f"Revise {op.id}: {labels_before.get(op.id)} {fmt_value(olds[op.id])} → {fmt_value(op.value)}.")
        elif isinstance(op, Conflict):
            lbl = labels_before.get(op.id, op.id)
            conv["events"].append((tstamp, "stale", f"Conflict on {op.id} ({lbl}): {fmt_value(op.values)}"))
            actions.append(f"Flagged unresolved conflict on {op.id} ({lbl}): {fmt_value(op.values)}.")
            banners.append({"kind": "bad", "text":
                            f"Unresolved Hard Conflict on {lbl} ({op.id}): {op.reason}. "
                            "Both claims are retained; please clarify which one to keep."})
        elif isinstance(op, Clarify):
            conv["events"].append((tstamp, "rev", f"Clarification needed on {op.slot}: {op.question}"))
            actions.append(f"Ask clarification for {op.slot}: {op.question}")
            banners.append({"kind": "warn", "text": f"Clarification needed ({op.slot}): {op.question} ({op.reason})"})
        elif isinstance(op, Retract):
            conv["events"].append((tstamp, "ret", f"Retracted {op.id}"))
            actions.append(f"Retract {op.id}.")
        elif isinstance(op, Confirm):
            conv["events"].append((tstamp, "ok", f"Confirmed {op.id}"))
    for nid in report.newly_stale:
        if nid in graph.g:
            conv["events"].append((tstamp, "stale", f"{nid} ({graph.node(nid).label}) became {graph.status(nid).value}"))

    if adds:
        committed_adds = [a for a in adds if a.status == "active"]
        cand_adds = [a for a in adds if a.status == "candidate"]
        quest_adds = [a for a in adds if a.status == "question"]
        if committed_adds:
            texts.append("Got it — noted " + ", ".join(f"{a.label} = {fmt_value(a.value)}" for a in committed_adds) + ".")
        if cand_adds:
            texts.append("Recorded candidate options (none selected yet): " +
                         ", ".join(f"{a.label} ∈ [{fmt_value(a.value)}]" for a in cand_adds) + ".")
        if quest_adds:
            texts.append("Noted open question (not committed as a hard requirement): " +
                         ", ".join(f"{a.label}: {fmt_value(a.value)}" for a in quest_adds) + ".")
    for op in revised:
        lbl = labels_before.get(op.id, op.id)
        if op.status == "candidate":
            texts.append(f"Updated candidate options for {lbl}: {fmt_value(op.value)} (neither selected yet).")
        else:
            banners.append({"kind": "warn", "text":
                            f"Change detected ({op.event_type}): your {lbl} has been updated from {fmt_value(olds[op.id])} → {fmt_value(op.value)}."})
    stale_old = [n for n in report.newly_stale if n in graph.g and graph.node(n).type.value == "decision"
                 and graph.status(n).value in ("stale", "violated", "uncertain")]
    if revised and stale_old:
        names = ", ".join(f"{n} ({graph.node(n).label} -> {graph.status(n).value})" for n in stale_old)
        lbl = labels_before.get(revised[0].id, "assumption")
        tail = " I've re-evaluated it against active constraints." if new_decs else ""
        texts.append(f"Downstream re-evaluation triggered for {names} after change to {lbl}.{tail}")
    for op in new_decs:
        actions.append(f"Generate {op.id}: {op.label}.") if revised else None
        res = next((r for r in report.results if r.node_id == op.id), None)
        chips.append({
            "title": f"{'Revised ' if revised else ''}Decision {op.id}: {op.label}",
            "status": graph.status(op.id).value if op.id in graph.g else "active",
            "deps": ", ".join(op.depends_on) or "none",
            "reason": res.reason if res else "Recorded.",
        })
        conv["verdicts"][op.id] = res.reason if res else "Recorded."
    for r in report.results:
        conv["verdicts"][r.node_id] = f"{r.verdict.value}: {r.reason}"
        if r.node_id not in graph.g:
            continue
        lbl = graph.node(r.node_id).label
        if r.verdict == Verdict.VIOLATED:
            banners.append({"kind": "bad", "text": f"Conflict: {lbl} ({r.node_id}) fails constraint check — {r.reason}."})
        elif r.verdict == Verdict.UNCLEAR and graph.node(r.node_id).specs.get("unverified_specs"):
            banners.append({"kind": "warn", "text": f"Incomplete Verification on {lbl} ({r.node_id}): {r.reason}."})
        elif r.verdict == Verdict.VALID and r.node_id in report.newly_stale:
            banners.append({"kind": "ok", "text": f"{lbl} ({r.node_id}) was re-validated and all checked constraints hold."})
    for op in ops.ops:
        if isinstance(op, Retract) and op.id in graph.g:
            banners.append({"kind": "warn", "text": f"Withdrawn: {graph.node(op.id).label} ({op.id})."})
    if report.errors:
        texts.append("Couldn't apply: " + "; ".join(report.errors))

    ask_ids = [n for n in ask_nodes if n not in pairs
               and not (policy == Policy.ASK_BEFORE and graph.node(n).label.lower().startswith("search"))]
    question = format_question(policy if ask_ids else Policy.SILENT, ask_ids, graph)
    if not ops.ops:
        if re.search(r"\b(what\s+still\s+works|within\s+that\s+budget|which\s+options\s+work)\b", user_text, re.I):
            texts.append(evaluate_candidates_summary(graph))
        else:
            hist_ans = answer_historical_query(user_text, graph)
            if hist_ans:
                texts.append(hist_ans)
        if not texts:
            texts.append("Keeping your current state unchanged — no committed requirement was modified.")
    elif not (texts or banners or chips):
        texts.append("Recorded: " + ", ".join(f"{op.op} {getattr(op, 'id', getattr(op, 'slot', ''))}" for op in ops.ops) + ".")

    new_view = {n["id"]: (n["status"], json.dumps(n["value"], default=str)) for n in snap}
    conv["changed"] = [i for i, v in new_view.items() if conv["prev_view"].get(i) != v]
    conv["prev_view"] = new_view
    if actions:
        conv["actions"] = actions

    mode_str = "debug" if ss.get("debug_mode", False) else "normal"
    resp_plan = generate_turn_response(
        user_text,
        ops,
        report,
        graph,
        mode=mode_str,
        use_lm=bool(ss.get("use_lm", True)),
        history=conv["messages"][:-1],
    )
    gen_trace = resp_plan.turn_trace.get("generation", {})

    conv["messages"].append({
        "role": "assistant", "time": now,
        "text": resp_plan.natural_text,
        "debug_text": resp_plan.debug_text,
        "legacy_tracker_text": "\n".join(texts),
        "banners": banners,
        "chips": chips, "question": question, "source": source,
        "response_source": gen_trace.get("response_source", "deterministic_grounded"),
        "policy": policy.value,
        "state_version": graph.state_version,
        "dialogue_action": resp_plan.dialogue_action,
        "turn_trace": resp_plan.turn_trace,
        "ops": [op.model_dump() for op in ops.ops],
        "results": [{"node_id": r.node_id, "verdict": r.verdict.value, "reason": r.reason}
                    for r in report.results],
    })


# ───────────────────────── panels ─────────────────────────
def belief_panel() -> None:
    conv = C()
    rows = belief_rows(conv["tracker"].graph, conv["domain"])
    if not rows:
        st.markdown("<div class='empty'>No slots tracked yet.</div>", unsafe_allow_html=True)
        return
    body = "".join(
        f"<tr><td>{r['domain']}</td><td>{esc(r['slot'])}</td><td><b>{esc(r['current'])}</b></td>"
        f"<td>{esc(r['previous'])}</td><td style='color:#16a34a'>{'✓' if r['changed'] else '–'}</td></tr>"
        for r in rows)
    st.markdown(H("<table class='dst'><tr><th>Domain</th><th>Slot</th><th>Value (Current)</th>"
                  f"<th>Previous Value</th><th>Changed</th></tr>{body}</table>"), unsafe_allow_html=True)


def impact_panel() -> None:
    conv = C()
    snap = conv["tracker"].graph.snapshot()
    imp = impact(snap, conv["tracker"].graph)
    if imp.get("conflicts"):
        c_items = "".join(
            f"<li>{c['id']} ({esc(c['label'])}): mutually exclusive values <b>{esc(c['value'])}</b></li>"
            for c in imp["conflicts"]
        )
        st.markdown(H(f"<div class='imp red'><b class='r'>⛔ Unresolved Hard Conflicts ({len(imp['conflicts'])})</b>"
                      f"<ul>{c_items}</ul></div>"), unsafe_allow_html=True)
    if not imp["stale"] and not imp.get("conflicts"):
        st.markdown(H("<div class='imp green'><b class='g'>No stale decisions or conflicts</b><br>"
                      "All tracked decisions are consistent with current assumptions.</div>"),
                    unsafe_allow_html=True)
    elif imp["stale"]:
        items = "".join(
            f"<li>{s['id']}: {esc(s['label'])} — depends on {esc(', '.join(s['drivers']))}"
            f"{' → replaced by ' + s['replacement'] if s['replacement'] else ' (needs attention)'}</li>"
            for s in imp["stale"])
        st.markdown(H(f"<div class='imp red'><b class='r'>🔴 Stale / Invalidated Decisions ({len(imp['stale'])})</b>"
                      f"<ul>{items}</ul></div>"), unsafe_allow_html=True)
    if conv["actions"]:
        items = "".join(f"<li>{esc(a)}</li>" for a in conv["actions"])
        st.markdown(H(f"<div class='imp green'><b class='g'>✅ Actions Taken</b><ul>{items}</ul></div>"),
                    unsafe_allow_html=True)


def consistency_panel() -> None:
    conv = C()
    decs = [n for n in conv["tracker"].graph.snapshot() if n["type"] == "decision"]
    if not decs:
        st.markdown("<div class='empty'>No decisions to check yet.</div>", unsafe_allow_html=True)
        return
    body = "".join(
        f"<tr><td>{d['id']}</td><td>{esc(d['label'])}</td>"
        f"<td style='color:{STATUS_COLOR[d['status']]};font-weight:600'>{d['status'].title()}</td>"
        f"<td>{esc(conv['verdicts'].get(d['id'], '–'))}</td></tr>" for d in decs)
    st.markdown(H("<table class='dst'><tr><th>ID</th><th>Decision</th><th>Status</th><th>Last verification</th></tr>"
                  f"{body}</table>"), unsafe_allow_html=True)


def history_panel() -> None:
    ev = C()["events"]
    if not ev:
        st.markdown("<div class='empty'>No revisions yet.</div>", unsafe_allow_html=True)
        return
    icon = {"add": "➕", "rev": "🔁", "ret": "🗑️", "ok": "✅", "stale": "🟠"}
    st.markdown("<div class='tl'>" + "".join(
        f"<div><small>{t}</small>{icon[k]} {esc(txt)}</div>" for t, k, txt in reversed(ev)) + "</div>",
        unsafe_allow_html=True)


def details_panel() -> None:
    graph = C()["tracker"].graph
    snap = graph.snapshot()
    if not snap:
        st.markdown("<div class='empty'>Nothing to inspect yet.</div>", unsafe_allow_html=True)
        return
    for n in snap:
        node = graph.node(n["id"])
        kids = [m["id"] for m in snap if n["id"] in m["depends_on"]]
        hist = " → ".join(map(fmt_value, node.history)) if node.history else "none"
        st.markdown(H(
            f"<div class='nodecard' style='--c:{STATUS_COLOR[n['status']]}'><b>{n['id']} · {esc(n['label'])}</b> = "
            f"{esc(fmt_value(n['value']))} <span class='chip'>{n['type']}</span>"
            f"<span class='chip' style='color:{STATUS_COLOR[n['status']]}'>{n['status']}</span>"
            f"<small>depends on: {', '.join(n['depends_on']) or 'none'} · supports: {', '.join(kids) or 'none'}"
            f" · superseded values: {esc(hist)}</small></div>"), unsafe_allow_html=True)
    last = next((m for m in reversed(C()["messages"]) if m["role"] == "assistant" and m.get("ops") is not None), None)
    if last:
        with st.expander("Extractor & Pipeline Turn Trace (last turn)"):
            st.caption(
                f"Extractor: `{last['source']}` · Response Source: `{last.get('response_source', '–')}` · "
                f"Dialogue Action: `{last.get('dialogue_action', '–')}` · "
                f"State Version: `v{last.get('state_version', 0)}`"
            )
            if last.get("turn_trace"):
                st.code(json.dumps(last["turn_trace"], indent=2, ensure_ascii=False), language="json")
            else:
                st.code(json.dumps({"ops": last["ops"]}, indent=2, ensure_ascii=False), language="json")
            for r in last["results"]:
                st.markdown(f"- `{r['node_id']}` **{r['verdict'].upper()}**: {r['reason']}")


def graph_panel(height: int = DEFAULT_GRAPH_HEIGHT) -> None:
    conv = C()
    store = conv.setdefault("layout_store", LayoutStore(graph_id=conv["id"]))
    render_graph(
        conv["tracker"].graph.snapshot(),
        height=height,
        changed=conv["changed"],
        layout_store=store,
        graph_id=conv["id"],
    )


def live_status() -> None:
    conv = C()
    snap = conv["tracker"].graph.snapshot()
    live = [n for n in snap if n["status"] != "retracted"]
    a = sum(1 for n in live if n["type"] == "assumption")
    d = sum(1 for n in live if n["type"] == "decision")
    deps = sum(len(n["depends_on"]) for n in live)
    bad = any(n["status"] in ("violated", "conflicted") for n in live)
    imp = impact(snap, conv["tracker"].graph)
    ns = len(imp["stale"])
    tail = "" if not ns else (" (Resolved)" if imp["resolved"] == ns else " (Open)")
    cons = ("<span style='color:#b91c1c'>✖ Conflict</span>" if bad
            else "<span style='color:#16a34a'>✔ Consistent</span>")
    tiles = [("Assumptions", a), ("Decisions", d), ("Dependencies", deps), ("Consistency", cons),
             ("Stale Decisions", f"{ns}{tail}")]
    st.markdown(H("<div class='live'>" + "".join(
        f"<div class='t'><small>{k}</small><b>{v}</b></div>" for k, v in tiles) + "</div>"),
        unsafe_allow_html=True)


# ───────────────────────── views ─────────────────────────
def sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        st.button("＋  New Conversation", type="primary", width="stretch", on_click=_add_conv)
        st.markdown("<div class='side-h'>Conversations</div>", unsafe_allow_html=True)
        for cid, c in ss.convs.items():
            st.button(("● " if cid == ss.active else "○ ") + c["title"], key=f"c_{cid}",
                      width="stretch", on_click=_select, args=(cid,),
                      type="secondary")
        st.button("🗑  Delete current", key="del", width="stretch", on_click=_delete_conv)

        st.markdown("<div class='side-h'>Datasets</div>", unsafe_allow_html=True)
        for name in list(ss.datasets):
            st.checkbox(name, value=True, key=f"ds_{name}", help=DATASET_INFO.get(name, "User-added dataset"))
        with st.expander("＋ Add Dataset"):
            new = st.text_input("Dataset name", key="new_ds", label_visibility="collapsed",
                                placeholder="e.g. SGD")
            if st.button("Add", key="add_ds") and new and new not in ss.datasets:
                ss.datasets.append(new)
                st.rerun()

        st.markdown("<div class='side-h'>Analysis Tools</div>", unsafe_allow_html=True)
        for label, view, sec in [
            ("🕸  Dependency Graph", "Graph", None),
            ("🧠  Belief State (DST)", "State", None),
            ("🛡  Consistency Check", "Analysis", "Consistency Check"),
            ("📊  Impact Analysis", "Analysis", "Impact Analysis"),
            ("🕘  Revision History", "Analysis", "Revision History"),
        ]:
            st.button(label, key=f"tool_{label}", width="stretch", on_click=_go, args=(view, sec))
        ok = (DEFAULT_CKPT / "config.json").exists()
        st.caption("🟢 DeBERTa-v3 verifier ready" if ok else "🟡 DeBERTa-v3 checkpoint not found")


def chat_view() -> None:
    ss = st.session_state
    conv = C()
    col_weights = [3.4, 6.6] if ss.get("expand_graph", False) else [4.4, 5.6]
    left, right = st.columns(col_weights, gap="medium")
    with left:
        h1, h2, h3 = st.columns([2.6, 1.3, 1.3])
        with h1:
            ds = conv["dataset"]
            st.markdown(H(f"<div><b style='font-size:16px'>{esc(conv['title'])}</b><br>"
                          f"<span class='chip'>Dataset: {esc(ds)}</span>"
                          f"<span class='chip'>Domain: {esc(conv['domain'])}</span></div>"),
                        unsafe_allow_html=True)
        with h2:
            st.toggle("Dependency Tracking", key="tracking")
        with h3:
            st.toggle("Developer / Debug", key="debug_mode", help="Show internal node IDs, raw operations, and constraint verification breakdown.")
        box = st.container(height=470, border=True)
        with box:
            if not conv["messages"]:
                st.markdown("<div class='empty'>Say anything. State your needs (e.g. \"I'm thinking about buying a "
                            "laptop\") and I'll help you naturally while tracking assumptions, candidates, and dependencies.</div>",
                            unsafe_allow_html=True)
            st.markdown("".join(_msg_html(m) for m in conv["messages"]) + "<div id='chat-end'></div>",
                        unsafe_allow_html=True)
        components.html(
            "<script>setTimeout(function(){var e=parent.document.getElementById('chat-end');"
            "if(e){e.scrollIntoView({block:'end'});}},150);</script>", height=0)
        if text := st.chat_input("Type a message..."):
            process_message(text)
            st.rerun()
        live_status()
    with right:
        g_hdr1, g_hdr2 = st.columns([3.5, 1.5])
        with g_hdr2:
            st.toggle("Expand Graph (720px)", key="expand_graph")
        t1, t2, t3, t4 = st.tabs(["2D Graph Workspace", "Belief State", "Details", "History"])
        with t1:
            g_height = EXPANDED_GRAPH_HEIGHT if ss.get("expand_graph", False) else DEFAULT_GRAPH_HEIGHT
            graph_panel(g_height)
            with st.expander("Current Belief State (DST)", expanded=not ss.get("expand_graph", False)):
                belief_panel()
            with st.expander("Impact Analysis", expanded=not ss.get("expand_graph", False)):
                impact_panel()
        with t2:
            belief_panel()
        with t3:
            details_panel()
        with t4:
            history_panel()


def other_view(view: str) -> None:
    ss = st.session_state
    st.markdown(f"### {view}")
    if view == "Graph":
        graph_panel(540)
        impact_panel()
    elif view == "State":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Belief state (DST)**")
            belief_panel()
        with c2:
            st.markdown("**Assumptions & decisions**")
            details_panel()
    elif view == "Analysis":
        sec = st.segmented_control("Section", ["Consistency Check", "Impact Analysis", "Revision History"],
                                   key="analysis_section", label_visibility="collapsed")
        {"Consistency Check": consistency_panel, "Impact Analysis": impact_panel,
         "Revision History": history_panel}.get(sec or "Impact Analysis", impact_panel)()
    elif view == "Dataset":
        for name in ss.datasets:
            on = "on" if ss.get(f"ds_{name}", True) else "off"
            st.markdown(H(f"<div class='card'><h4>{esc(name)} <span class='chip {on}'>{on.upper()}</span></h4>"
                          f"{esc(DATASET_INFO.get(name, 'User-added dataset.'))}</div>"), unsafe_allow_html=True)
        mp = DEFAULT_CKPT / "metrics.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            t = m.get("test") or m.get("test_combined")
            if t:
                st.markdown(f"**Verifier held-out test** — F1 **{t['f1']:.4f}** · P {t['precision']:.4f} · "
                            f"R {t['recall']:.4f} · Acc {t['accuracy']:.4f} (n={t['n']})")
        if EVAL_RESULTS_PATH.exists():
            res = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            rows = res.get("ad_consistency_benchmark")
            if rows:
                st.markdown("**AD-Consistency benchmark (baselines vs DARC)**")
                lines = ["| System | Impact-F1 | Valid-Acc | DADC | Rev-FPR | Latency (ms) |",
                         "| :-- | :-: | :-: | :-: | :-: | :-: |"]
                lines += [f"| {r['system']} | {r['stale_f1']:.3f} | {r['decision_validity_acc']:.3f} | "
                          f"{r['dadc_score']:.3f} | {r['revision_fp_rate']:.3f} | {r['avg_latency_ms']:.2f} |"
                          for r in rows]
                st.markdown("\n".join(lines))
        dst_path = ROOT / "eval" / "dst_test.json"
        if dst_path.exists():
            dres = json.loads(dst_path.read_text(encoding="utf-8"))
            st.markdown(f"**MultiWOZ 2.4 Paired Plug-in Evaluation (`{dres.get('model')}`, {dres.get('n_dialogs')} dialogues)**")
            dlines = ["| Arm | JGA | Slot-F1 | Slot-P | Slot-R | Revision-Acc | Slot-Regression | Time (s) |",
                      "| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"]
            for k, r in dres.get("results", {}).items():
                dlines.append(
                    f"| **{k} — {r['name']}** | **{r['JGA']:.3f}** | **{r['slot_F1']:.3f}** | "
                    f"{r['slot_P']:.3f} | {r['slot_R']:.3f} | {r['revision_acc']:.3f} | "
                    f"{r['regression_rate']:.3f} | {r['seconds']:.1f} |"
                )
            st.markdown("\n".join(dlines))
    elif view == "Settings":
        st.markdown("**Extractor**")
        ss.use_lm = st.toggle("Use Qwen2.5 (local): natural chat + open-schema graph", value=ss.use_lm,
                              help="Off = rule extractor. On = Qwen replies and every attribute (brand, model, price, ...) becomes a node.")
        ss.lm_host = st.text_input("Ollama host", ss.lm_host)
        ss.lm_model = st.text_input("Model name", ss.lm_model)
        st.markdown("**Demo replay** (steps scripted turns into the active conversation)")
        ss.replay_name = st.selectbox("Scenario", list(REPLAY_FILES), index=list(REPLAY_FILES).index(ss.replay_name))
        rp = REPLAY_FILES[ss.replay_name]
        if rp.exists():
            data = json.loads(rp.read_text(encoding="utf-8"))
            conv = C()
            st.caption(f"Turn {conv['replay_idx']}/{len(data)}")
            if st.button("▶ Step next turn", disabled=conv["replay_idx"] >= len(data)):
                turn = data[conv["replay_idx"]]
                process_message(turn["user"], parse_ops(json.dumps({"ops": turn["ops"]})), "replay")
                conv["replay_idx"] += 1
                st.session_state.view = "Chat"
                st.rerun()


def main() -> None:
    _init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar()
    t, n = st.columns([4, 5])
    with t:
        st.markdown(H("<div class='app-title'><div class='logo'>⛓</div><div><b>Dependency-Aware Dialogue Assistant</b>"
                      "<span>Assumption Tracking • Dependency Graph • Consistency Checking • Belief Revision</span>"
                      "</div></div>"), unsafe_allow_html=True)
    with n:
        st.segmented_control("Navigate", VIEWS, key="view", label_visibility="collapsed")
    view = st.session_state.view or "Chat"
    if view == "Chat":
        chat_view()
    else:
        other_view(view)


if __name__ == "__main__":
    main()
