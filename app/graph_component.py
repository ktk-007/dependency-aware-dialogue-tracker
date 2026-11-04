"""Light-theme dependency graph (vis.js) with typed nodes, balanced levels, typed edge relations & conflict styling."""
from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

from app.analysis import fmt_value, revision_pairs

# Decision / general status -> (background, border)
PALETTE = {
    "active":             ("#e6f7ea", "#43a35a"),
    "candidate":          ("#f3e8ff", "#8b5cf6"),
    "question":           ("#fef9c3", "#ca8a04"),
    "tentative":          ("#f1f5f9", "#64748b"),
    "uncertain":          ("#fef3c7", "#d97706"),
    "needs_revalidation": ("#fde8e8", "#e05252"),
    "conflicted":         ("#fee2e2", "#dc2626"),
    "stale":              ("#fde8e8", "#e05252"),
    "violated":           ("#fbd5d5", "#b71c1c"),
    "superseded":         ("#e2e8f0", "#64748b"),
    "alternative":        ("#f3e8ff", "#8b5cf6"),
    "retracted":          ("#eceff1", "#90a4ae"),
}
ASSUMPTION_ACTIVE = ("#e3f0ff", "#4f8fe8")


def _build(snapshot: list[dict]) -> tuple[list[dict], list[dict]]:
    nodes, edges = [], []
    assumptions = [n for n in snapshot if n["type"] == "assumption"]
    decisions = [n for n in snapshot if n["type"] == "decision"]
    pairs = dict(revision_pairs(snapshot))
    replaced_targets = set(pairs.values())

    for idx, n in enumerate(assumptions):
        st_val = n["status"]
        if st_val == "active":
            bg, bd = ASSUMPTION_ACTIVE
            tag = "\n[Hard Max]" if n.get("modality") == "hard_constraint" else ""
        elif st_val == "candidate":
            bg, bd = PALETTE["candidate"]
            tag = "\n[Candidate Set]"
        elif st_val == "question":
            bg, bd = PALETTE["question"]
            tag = "\n[Question / Undecided]"
        elif st_val == "conflicted":
            bg, bd = PALETTE["conflicted"]
            tag = "\n[CONFLICT]"
        else:
            bg, bd = PALETTE.get(st_val, ASSUMPTION_ACTIVE)
            tag = f"\n[{st_val.title()}]"

        hist = n.get("history") or []
        rev_note = f"\n(was: {fmt_value(hist[-1])})" if (hist and st_val == "active") else ""
        label = f"{n['id']}: {n['label'].replace('_', ' ').title()}\n= {fmt_value(n['value'])}{rev_note}{tag}"
        lvl = (idx % 2) if len(assumptions) > 4 else 0
        nodes.append({
            "id": n["id"], "label": label, "shape": "box", "level": lvl,
            "color": {"background": bg, "border": bd,
                      "highlight": {"background": bg, "border": bd}},
            "font": {"color": "#1e293b", "size": 12, "face": "Inter, Segoe UI, sans-serif"},
            "borderWidth": 2 if st_val == "conflicted" else 1.5,
            "margin": 8, "shapeProperties": {"borderRadius": 6},
            "title": f"{n['id']} · {n['type']} · {st_val} · modality={n.get('modality', 'committed')} · {fmt_value(n['value'])}",
        })

    base_dec_lvl = 2 if len(assumptions) > 4 else 1
    for n in decisions:
        st_val = n["status"]
        bg, bd = PALETTE.get(st_val, PALETTE["active"])
        val_note = f"\n({fmt_value(n['value'])})" if isinstance(n.get("value"), (int, float)) else ""
        label = f"{n['id']}: {n['label']}{val_note}\n[{st_val.upper()}]"
        lvl = (base_dec_lvl + 1) if n["id"] in replaced_targets else base_dec_lvl
        nodes.append({
            "id": n["id"], "label": label, "shape": "box", "level": lvl,
            "color": {"background": bg, "border": bd,
                      "highlight": {"background": bg, "border": bd}},
            "font": {"color": "#1e293b", "size": 12, "face": "Inter, Segoe UI, sans-serif"},
            "borderWidth": 1.5, "margin": 8, "shapeProperties": {"borderRadius": 6},
            "title": f"{n['id']} · {n['type']} · {st_val} · {fmt_value(n['value'])}",
        })
        edge_rels = n.get("edge_relations") or {}
        for dep in n.get("depends_on", []):
            rel = edge_rels.get(dep, "CONSTRAINS")
            edge_color = "#dc2626" if rel == "CONFLICTS_WITH" else ("#8b5cf6" if rel == "PREFERS" else "#334155")
            edges.append({
                "from": dep, "to": n["id"], "arrows": "to",
                "label": rel.lower(),
                "font": {"size": 9, "color": edge_color, "strokeWidth": 2, "strokeColor": "#fff"},
                "color": {"color": edge_color}, "width": 1.8 if rel == "CONFLICTS_WITH" else 1.5,
                "title": f"{dep} --[{rel}]--> {n['id']}",
            })

    for old, new in pairs.items():
        edges.append({"from": old, "to": new, "arrows": "to", "dashes": True,
                      "color": {"color": "#dc2626"}, "width": 1.5, "label": "supersedes",
                      "font": {"size": 10, "color": "#dc2626", "strokeWidth": 3,
                               "strokeColor": "#fff"},
                      "smooth": {"type": "curvedCW", "roundness": 0.3}})
    return nodes, edges


_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"/>
<script src="https://unpkg.com/vis-network@9.1.9/dist/vis-network.min.js"></script>
<style>
 body{{margin:0;font-family:Inter,Segoe UI,sans-serif;background:#fff}}
 #g{{width:100%;height:{height}px;border:1px solid #e5e7eb;border-radius:10px;background:#fcfcff}}
 .lg{{display:flex;gap:10px;flex-wrap:wrap;font-size:11px;color:#475569;padding:6px 2px}}
 .lg i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:-1px}}
 .tb{{position:absolute;right:10px;top:10px;display:flex;gap:4px;z-index:5}}
 .tb button{{border:1px solid #e5e7eb;background:#fff;border-radius:6px;width:26px;height:26px;cursor:pointer}}
</style></head><body>
<div style="position:relative"><div class="tb">
 <button onclick="net.fit({{animation:true}})" title="Fit">⛶</button>
 <button onclick="net.moveTo({{scale:net.getScale()*0.8,animation:true}})" title="Zoom out">−</button>
 <button onclick="net.moveTo({{scale:net.getScale()*1.25,animation:true}})" title="Zoom in">+</button></div>
<div id="g"></div></div>
<div class="lg"><b>Legend:</b>
 <span><i style="background:#4f8fe8"></i>Constraint/Fact</span>
 <span><i style="background:#8b5cf6"></i>Candidate/Preference</span>
 <span><i style="background:#d97706"></i>Uncertain (Unknown Specs)</span>
 <span><i style="background:#dc2626"></i>Violated/Conflict</span>
 <span><i style="background:#43a35a"></i>Validated Decision</span>
 <span>→ constrains / prefers / supports</span><span style="color:#dc2626">⇢ supersedes</span></div>
<script>
var nodes=new vis.DataSet({nodes}),edges=new vis.DataSet({edges}),changed={changed};
var net=new vis.Network(document.getElementById('g'),{{nodes:nodes,edges:edges}},{{
 layout:{{hierarchical:{{enabled:true,direction:'LR',levelSeparation:165,nodeSpacing:65,treeSpacing:80}}}},
 physics:false,interaction:{{hover:true,zoomView:true,dragView:true}},
 edges:{{smooth:{{type:'cubicBezier',roundness:0.35}}}}}});
net.once('afterDrawing',function(){{net.fit();}});
var t=0,p=setInterval(function(){{t++;var w=Math.sin(t/2),u=[];
 changed.forEach(function(id){{u.push({{id:id,borderWidth:2+1.5*(w+1),shadow:{{enabled:true,size:8+8*(w+1),color:'rgba(91,70,232,.5)'}}}});}});
 if(u.length)nodes.update(u);
 if(t>30){{clearInterval(p);var r=[];changed.forEach(function(id){{r.push({{id:id,borderWidth:1.5,shadow:false}});}});if(r.length)nodes.update(r);}}
}},120);
</script></body></html>"""


def render_graph(snapshot: list[dict], height: int = 260, changed: list[str] | None = None) -> None:
    if not snapshot:
        st.markdown(
            "<div class='empty'>No assumptions or decisions yet.<br>"
            "Tell the assistant your constraints and choices to see the graph.</div>",
            unsafe_allow_html=True,
        )
        return
    nodes, edges = _build(snapshot)
    components.html(
        _HTML.format(height=height, nodes=json.dumps(nodes), edges=json.dumps(edges),
                     changed=json.dumps(changed or [])),
        height=height + 50, scrolling=False,
    )
