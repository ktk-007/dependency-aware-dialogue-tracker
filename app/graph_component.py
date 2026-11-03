"""Light-theme dependency graph (vis.js) with typed nodes, dashed revision edges and pulse on change."""
from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

from app.analysis import fmt_value, revision_pairs

# status -> (background, border) ; assumptions are always blue
PALETTE = {
    "active": ("#e6f7ea", "#43a35a"),
    "stale": ("#fde8e8", "#e05252"),
    "violated": ("#fbd5d5", "#b71c1c"),
    "retracted": ("#eceff1", "#90a4ae"),
}
ASSUMPTION = ("#e3f0ff", "#4f8fe8")


def _build(snapshot: list[dict]) -> tuple[list[dict], list[dict]]:
    nodes, edges = [], []
    for n in snapshot:
        if n["type"] == "assumption":
            bg, bd = ASSUMPTION
            label = f"{n['id']}: {n['label'].title()}\n= {fmt_value(n['value'])}"
        else:
            bg, bd = PALETTE.get(n["status"], PALETTE["active"])
            label = f"{n['id']}: {n['label']}\n[{n['status'].title()}]"
        nodes.append({
            "id": n["id"], "label": label, "shape": "box",
            "color": {"background": bg, "border": bd,
                      "highlight": {"background": bg, "border": bd}},
            "font": {"color": "#1e293b", "size": 12, "face": "Inter, Segoe UI, sans-serif"},
            "borderWidth": 1.5, "margin": 8, "shapeProperties": {"borderRadius": 6},
            "title": f"{n['id']} · {n['type']} · {n['status']} · {n['value']}",
        })
        for dep in n.get("depends_on", []):
            edges.append({"from": dep, "to": n["id"], "arrows": "to",
                          "color": {"color": "#334155"}, "width": 1.5})
    for old, new in revision_pairs(snapshot):
        edges.append({"from": old, "to": new, "arrows": "to", "dashes": True,
                      "color": {"color": "#dc2626"}, "width": 1.5, "label": "revision",
                      "font": {"size": 10, "color": "#dc2626", "strokeWidth": 3,
                               "strokeColor": "#fff"},
                      "smooth": {"type": "curvedCW", "roundness": 0.3}})
    return nodes, edges


_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"/>
<script src="https://unpkg.com/vis-network@9.1.9/dist/vis-network.min.js"></script>
<style>
 body{{margin:0;font-family:Inter,Segoe UI,sans-serif;background:#fff}}
 #g{{width:100%;height:{height}px;border:1px solid #e5e7eb;border-radius:10px;background:#fcfcff}}
 .lg{{display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:#475569;padding:6px 2px}}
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
 <span><i style="background:#4f8fe8"></i>Assumption (A)</span>
 <span><i style="background:#8b5cf6"></i>Decision (D)</span>
 <span><i style="background:#e05252"></i>Stale</span>
 <span><i style="background:#43a35a"></i>Active</span>
 <span>→ Dependency</span><span style="color:#dc2626">⇢ Revision / impact</span></div>
<script>
var nodes=new vis.DataSet({nodes}),edges=new vis.DataSet({edges}),changed={changed};
var net=new vis.Network(document.getElementById('g'),{{nodes:nodes,edges:edges}},{{
 layout:{{hierarchical:{{enabled:true,direction:'LR',sortMethod:'directed',levelSeparation:170,nodeSpacing:70}}}},
 physics:false,interaction:{{hover:true,zoomView:true,dragView:true}},
 edges:{{smooth:{{type:'cubicBezier',roundness:0.4}}}}}});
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
