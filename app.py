"""DARC V2 demo.   streamlit run app.py

Chat on the left, the live dependency graph and an inspector for every pipeline stage beside it.
The offline backend needs no GPU or network, so the demo cannot fail on stage.
"""
from __future__ import annotations

import html
import json

import streamlit as st

from darc2 import DarcEngine, Kind, Status
from darc2.backends import HeuristicBackend
from darc2.types import SELECTED_STAGES

st.set_page_config(page_title="DARC V2 · Dependency-aware dialogue tracking", page_icon="🧭", layout="wide")

CSS = """
<style>
html, body, [class*="css"] { font-family: Georgia, 'Iowan Old Style', 'Palatino Linotype', serif; }
.block-container { padding-top: 1.4rem; max-width: 1280px; }
h1, h2, h3 { color:#5a3b1c; letter-spacing:.2px; }
.mono, code, pre { font-family: 'JetBrains Mono','Fira Code',Consolas,monospace !important; font-size:.86rem; }
.box { border-radius:10px; padding:.6rem .85rem; margin:.35rem 0; border:1px solid; line-height:1.45; }
.ok    { background:#e6efd8; border-color:#a9c58a; color:#2f4a1c; }
.warn  { background:#f8e7b8; border-color:#d9b24f; color:#5c4308; }
.bad   { background:#f6cfc9; border-color:#d98a80; color:#6b1d14; }
.disp  { background:#e6d9f2; border-color:#b497d6; color:#40235f; }
.hyp   { background:#d9e8f4; border-color:#8db4d6; color:#17405f; border-style:dashed; }
.gone  { background:#e9e4d8; border-color:#c9c0aa; color:#7a705a; text-decoration:line-through; }
.ask   { background:#fff4d6; border-color:#e0b84a; color:#5c4308; font-weight:600; }
.tag { display:inline-block; font-size:.72rem; padding:1px 7px; border-radius:999px; margin-left:6px; background:#00000012; }
.small { font-size:.8rem; color:#7a6246; }
.stTabs [data-baseweb="tab-list"] { gap:4px; flex-wrap:wrap; }
@media (max-width: 700px) { .block-container { padding:.6rem .7rem; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

DEMOS = {
    "Venue under a budget (revision, correction, what-if, switching)": [
        "Our total spend must be at most 500 dollars.",
        "We are considering Harbor or Summit for the venue.",
        "Harbor costs 320 dollars and Summit costs 410 dollars.",
        "The guest count is 80 people.",
        "Based on the guest count, let's go with Harbor for the venue.",
        "What if the guest count were 150 people?",
        "Actually, Harbor costs 540 dollars.",
        "Let's go with Summit for the venue.",
        "Change the guest count to 120 people.",
    ],
    "Contradiction and assumption chain": [
        "The deadline is 14 days.",
        "The deadline is 30 days.",
        "Sorry, I meant 14 days.",
        "Assume the delivery takes 5 days.",
        "The setup time is 2 days, based on the delivery.",
        "Now the delivery takes 9 days.",
        "Keep the setup time.",
        "Forget the delivery.",
    ],
}


# --------------------------------------------------------------------------- state
def wide(fn, *a, **k):
    """Full-width widget on both old and new Streamlit (use_container_width was replaced by width)."""
    try:
        return fn(*a, width="stretch", **k)
    except TypeError:
        return fn(*a, use_container_width=True, **k)


def make_backend(kind: str, model: str):
    if kind.startswith("Offline"):
        return HeuristicBackend()
    if kind.startswith("Ollama"):
        from darc2.backends import OllamaBackend
        return OllamaBackend(model or "qwen2.5:3b")
    from darc2.backends import HFBackend
    return HFBackend(model or "Qwen/Qwen2.5-1.5B-Instruct")


@st.cache_resource(show_spinner="Loading language model…")
def cached_backend(kind: str, model: str):
    return make_backend(kind, model)


def reset(kind="Offline demo (no GPU)", model=""):
    be = cached_backend(kind, model) if not kind.startswith("Offline") else HeuristicBackend()
    st.session_state.engine = DarcEngine(be)
    st.session_state.kind = kind
    st.session_state.demo_i = 0


if "engine" not in st.session_state:
    reset()
eng: DarcEngine = st.session_state.engine

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### DARC V2")
    st.caption("The language model proposes meaning. A deterministic engine keeps the state consistent.")
    kind = st.radio("Language backend", ["Offline demo (no GPU)", "Ollama (local server)", "Qwen via Hugging Face (GPU)"],
                    index=["Offline demo (no GPU)", "Ollama (local server)", "Qwen via Hugging Face (GPU)"].index(st.session_state.get("kind", "Offline demo (no GPU)")))
    model = ""
    if not kind.startswith("Offline"):
        model = st.text_input("Model", "qwen2.5:3b" if kind.startswith("Ollama") else "Qwen/Qwen2.5-1.5B-Instruct")
    if wide(st.button, "Apply backend and restart"):
        try:
            reset(kind, model)
            st.rerun()
        except Exception as exc:
            st.error(f"Could not start that backend: {exc}. Falling back to offline.")
            reset()
    st.markdown("---")
    demo_name = st.selectbox("Scripted demo", list(DEMOS))
    script = DEMOS[demo_name]
    c1, c2 = st.columns(2)
    play_next = wide(c1.button, "Next line")
    play_all = wide(c2.button, "Play all")
    if wide(st.button, "Reset conversation"):
        reset(st.session_state.get("kind", "Offline demo (no GPU)"), model)
        st.rerun()
    show_retracted = st.checkbox("Show retracted nodes in graph", True)
    show_hyp = st.checkbox("Show hypotheticals in graph", True)
    st.markdown("---")
    st.markdown('<div class="small">Legend</div>', unsafe_allow_html=True)
    st.markdown('<div class="box ok">active</div><div class="box warn">stale: an upstream value changed</div>'
                '<div class="box bad">violates a constraint</div><div class="box disp">disputed</div>'
                '<div class="box hyp">hypothetical (not committed)</div><div class="box gone">retracted</div>',
                unsafe_allow_html=True)

# --------------------------------------------------------------------------- input handling
pending = None
if play_next and st.session_state.demo_i < len(script):
    pending = script[st.session_state.demo_i]
    st.session_state.demo_i += 1
user_text = st.chat_input("Say something. Try changing a number you gave earlier.")
if user_text:
    pending = user_text
if play_all:
    for line in script[st.session_state.demo_i:]:
        eng.process_turn(line)
    st.session_state.demo_i = len(script)
if pending:
    with st.spinner("Tracking…"):
        eng.process_turn(pending)

# --------------------------------------------------------------------------- views
def esc(x) -> str:
    return html.escape(str(x))


def box(cls: str, body: str, tag: str = "") -> str:
    t = f'<span class="tag">{esc(tag)}</span>' if tag else ""
    return f'<div class="box {cls}">{body}{t}</div>'


def node_class(n, flags):
    if n.status == Status.RETRACTED:
        return "gone"
    if n.status == Status.HYPOTHETICAL:
        return "hyp"
    if n.status == Status.DISPUTED:
        return "disp"
    if n.id in flags["violated"]:
        return "bad"
    if n.id in flags["stale"]:
        return "warn"
    return "ok"


def graph_dot(g, flags) -> str:
    fill = {"ok": "#e6efd8", "warn": "#f8e7b8", "bad": "#f6cfc9", "disp": "#e6d9f2", "hyp": "#d9e8f4", "gone": "#e9e4d8"}
    line = {"ok": "#7ea05a", "warn": "#c79a2d", "bad": "#c5594d", "disp": "#8f6fb8", "hyp": "#5f93bd", "gone": "#a9a08a"}
    out = ['digraph G { rankdir=LR; bgcolor="transparent"; nodesep=.35; ranksep=.7;',
           'node [fontname="Georgia", fontsize=11, style="filled,rounded", margin="0.12,0.07"];',
           'edge [fontname="Georgia", fontsize=9, color="#8a5a2b"];']
    shown = set()
    for n in g.nodes.values():
        if n.status == Status.RETRACTED and not show_retracted:
            continue
        if n.status == Status.HYPOTHETICAL and not show_hyp:
            continue
        c = node_class(n, flags)
        shape = {"CONSTRAINT": "hexagon", "DECISION": "box", "ASSUMPTION": "ellipse", "FACT": "box"}[n.kind.value]
        lab = n.label.replace('"', "'")
        extra = ""
        if n.kind == Kind.DECISION:
            extra = f"\\n[{n.stage.value}]"
        if n.kind == Kind.CONSTRAINT and n.id in flags["constraints"] and flags["constraints"][n.id]["total"] is not None:
            extra = f"\\ntotal {flags['constraints'][n.id]['total']:g}"
        style = "filled,dashed" if c in ("hyp", "gone") else "filled,rounded"
        pen = "2" if n.kind == Kind.DECISION else "1"
        out.append(f'"{n.id}" [label="{n.id}  {lab}{extra}", shape={shape}, fillcolor="{fill[c]}", color="{line[c]}", style="{style}", penwidth={pen}];')
        shown.add(n.id)
    for e in g.edges:
        if e.src in shown and e.dst in shown:
            stale = e.dst in flags["stale"] and g.nodes[e.src].version > e.seen_version
            out.append(f'"{e.src}" -> "{e.dst}" [label="{e.relation.replace("_", " ")}", color="{"#c79a2d" if stale else "#8a5a2b"}", penwidth={"2" if stale else "1"}];')
    for cid, info in flags["constraints"].items():
        for nid in info["contributors"]:
            if cid in shown and nid in shown:
                out.append(f'"{nid}" -> "{cid}" [style=dashed, color="#a99876", arrowhead=none, label="counts toward", fontcolor="#a99876"];')
    out.append("}")
    return "\n".join(out)


def state_cards(g, flags):
    groups = [("Constraints", Kind.CONSTRAINT), ("Decisions", Kind.DECISION), ("Facts", Kind.FACT), ("Assumptions", Kind.ASSUMPTION)]
    for title, kd in groups:
        items = [n for n in g.nodes.values() if n.kind == kd and n.status != Status.HYPOTHETICAL]
        if not items:
            continue
        st.markdown(f"**{title}**")
        for n in items:
            tags = []
            if n.kind == Kind.DECISION:
                tags.append(n.stage.value)
            if n.status in (Status.DISPUTED, Status.RETRACTED):
                tags.append(n.status.value)
            body = f'<span class="mono">{esc(n.id)}</span> &nbsp; {esc(n.label)}'
            if n.kind == Kind.CONSTRAINT and n.id in flags["constraints"]:
                i = flags["constraints"][n.id]
                if i["total"] is not None:
                    body += f'<br><span class="mono">total = {i["total"]:g} &nbsp;(limit {n.comparator} {n.bound:g})</span>'
                for w in i["warnings"]:
                    body += f'<br><span class="small">⚠ {esc(w)}</span>'
            if n.id in flags["stale"]:
                body += "<br><span class='small'>STALE: " + esc("; ".join(flags["stale"][n.id])) + "</span>"
            if n.id in flags["violated"] and n.kind != Kind.CONSTRAINT:
                body += "<br><span class='small'>VIOLATES: " + esc(", ".join(flags["violated"][n.id])) + "</span>"
            if len(n.history) > 1:
                hist = " → ".join(f"{h.value}{'✗' if h.wrong else ''}" for h in n.history)
                body += f'<br><span class="mono small">history: {esc(hist)}</span>'
            st.markdown(box(node_class(n, flags), body, " · ".join(tags)), unsafe_allow_html=True)
    hyp = [n for n in g.nodes.values() if n.status == Status.HYPOTHETICAL]
    if hyp:
        st.markdown("**Hypotheticals (not committed)**")
        for h in hyp:
            wi = g.whatif.get(h.id, {})
            body = f'<span class="mono">{esc(h.id)}</span> &nbsp; {esc(h.label)}'
            for c in wi.get("constraints_broken", []):
                body += f"<br>would break: {esc(g.nodes[c].label)}"
            for c in wi.get("constraints_fixed", []):
                body += f"<br>would resolve: {esc(g.nodes[c].label)}"
            for v in wi.get("newly_stale", {}).values():
                body += f"<br>would make stale: {esc(v['label'])}"
            st.markdown(box("hyp", body), unsafe_allow_html=True)


# --------------------------------------------------------------------------- layout
st.markdown("## DARC V2 &nbsp;<span class='small'>dependency-aware dialogue state tracking</span>", unsafe_allow_html=True)
flags = eng.g.flags()
tab_chat, tab_graph, tab_state, tab_time, tab_trace = st.tabs(["Conversation", "Dependency graph", "Current state", "Timeline", "Pipeline inspector"])

with tab_chat:
    if not eng.traces:
        st.markdown(box("ok", "Start with a limit, a few options and their prices, then change something you said earlier. "
                              "Or pick a scripted demo in the sidebar and press <b>Next line</b>."), unsafe_allow_html=True)
    for tr in eng.traces:
        with st.chat_message("user"):
            st.write(tr.user_text)
        with st.chat_message("assistant"):
            for line in tr.reply.split("\n"):
                cls = "ask" if line.endswith("?") else "bad" if line.startswith(("Constraint violated", "Violates")) else \
                    "warn" if line.startswith("Needs re-check") else "hyp" if line.startswith(("Exploring", "If so")) else \
                    "ok" if line.startswith(("Resolved", "Dispute resolved", "Confirmed")) else ""
                st.markdown(box(cls, esc(line)) if cls else esc(line), unsafe_allow_html=True)
            st.caption(f"reply: {tr.reply_source}")

with tab_graph:
    if eng.g.nodes:
        wide(st.graphviz_chart, graph_dot(eng.g, flags))
        st.caption("Arrows run from the thing relied on to the thing that relies on it. Amber arrows carry an unacknowledged change.")
    else:
        st.info("The graph appears as soon as something is tracked.")

with tab_state:
    state_cards(eng.g, flags)
    if not eng.g.nodes:
        st.info("Nothing tracked yet.")

with tab_time:
    for e in reversed(eng.g.events):
        who = {"model": "", "classifier": " · classifier", "engine": " · engine"}.get(e.source, "")
        st.markdown(f'<div class="box" style="background:#fbf6ea;border-color:#e0d2b4"><span class="mono">t{e.turn} #{e.id} {esc(e.op)}</span>{esc(who)}'
                    f'<br>{esc(e.before) if e.before else ""}{" → " if e.before and e.after else ""}{esc(e.after) if e.after else ""}'
                    f'<br><span class="small">{esc(e.note)}</span></div>', unsafe_allow_html=True)
    if not eng.g.events:
        st.info("No events yet. Every change is an immutable, auditable event.")

with tab_trace:
    if not eng.traces:
        st.info("Send a message to inspect every stage of the pipeline.")
    else:
        idx = st.slider("Turn", 1, len(eng.traces), len(eng.traces)) if len(eng.traces) > 1 else 1
        tr = eng.traces[idx - 1]
        st.markdown(f"**1 · User message** &nbsp; <span class='mono'>{esc(tr.user_text)}</span>", unsafe_allow_html=True)
        with st.expander("2 · Raw model output (never discarded)", expanded=False):
            st.code(tr.raw_output or "(empty)", language="json")
        with st.expander(f"3 · Parsed operations ({len(tr.proposals)})"):
            st.json(tr.proposals)
        with st.expander(f"4 · Validator and parser diagnostics ({len(tr.diagnostics)})", expanded=any(d.level != 'info' for d in tr.diagnostics)):
            for d in tr.diagnostics:
                cls = {"reject": "bad", "warn": "warn"}.get(d.level, "")
                st.markdown(box(cls, f"<span class='mono'>{esc(d.level)} · {esc(d.code)}</span> &nbsp; {esc(d.message)}"), unsafe_allow_html=True)
            if not tr.diagnostics:
                st.write("none")
        with st.expander(f"5 · Transition decisions made by the engine ({len(tr.decisions)})", expanded=bool(tr.decisions)):
            for d in tr.decisions:
                st.markdown(box("warn", f"<span class='mono'>{esc(d['from'])} → {esc(d['to'])}</span> &nbsp; {esc(d['about'])}<br>"
                                        f"<span class='small'>{esc(d['reason'])}</span>"), unsafe_allow_html=True)
            if not tr.decisions:
                st.write("The model's operation labels were used as given.")
        with st.expander(f"6 · Committed events ({len(tr.events)})"):
            st.json(tr.events)
        with st.expander("7 · What changed downstream"):
            st.json(tr.impact)
        with st.expander("8 · Exact state the host reply was grounded on"):
            st.code(tr.state_context)
        st.markdown(f"**9 · Reply** &nbsp; <span class='small'>source: {esc(tr.reply_source)} · grounding check: "
                    f"{'passed' if tr.reply_check.get('ok', True) else 'FAILED: ' + esc(', '.join(tr.reply_check.get('issues', [])))}</span>",
                    unsafe_allow_html=True)
        st.code(tr.reply, language=None)
        if tr.errors:
            st.error("\n".join(tr.errors))
        st.download_button("Download full trace (JSON)", json.dumps([t.to_dict() for t in eng.traces], indent=1, default=str),
                           file_name="darc_trace.json", mime="application/json")
