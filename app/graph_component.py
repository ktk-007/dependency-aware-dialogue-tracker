"""Interactive 2D dependency graph workspace (vis.js) with unrestricted free-plane node dragging, persistent layout store, undo/redo, auto-arrange, minimap, keyboard nudging, and viewport auto-pan."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from app.analysis import fmt_value, revision_pairs

DEFAULT_GRAPH_HEIGHT = 520
EXPANDED_GRAPH_HEIGHT = 720

# Decision / general status -> (background, border)
PALETTE = {
    "active":             ("#e6f7ea", "#43a35a"),
    "selected":           ("#dcfce7", "#15803d"),
    "candidate":          ("#f3e8ff", "#8b5cf6"),
    "question":           ("#fef9c3", "#ca8a04"),
    "tentative":          ("#f1f5f9", "#64748b"),
    "uncertain":          ("#fef3c7", "#d97706"),
    "disputed":           ("#ffedd5", "#ea580c"),
    "needs_revalidation": ("#fde8e8", "#e05252"),
    "conflicted":         ("#fee2e2", "#dc2626"),
    "stale":              ("#fde8e8", "#e05252"),
    "violated":           ("#fbd5d5", "#b71c1c"),
    "superseded":         ("#e2e8f0", "#64748b"),
    "alternative":        ("#f3e8ff", "#8b5cf6"),
    "retracted":          ("#eceff1", "#90a4ae"),
}
ASSUMPTION_ACTIVE = ("#e3f0ff", "#4f8fe8")


@dataclass
class LayoutStore:
    """Separates semantic graph state from 2D world-coordinate layout state (G2-G12)."""

    graph_id: str = "default"
    positions: dict[str, dict[str, float]] = field(default_factory=dict)
    pinned: set[str] = field(default_factory=set)
    zoom: float = 1.0
    pan: dict[str, float] = field(default_factory=lambda: {"x": 0.0, "y": 0.0})
    interaction_mode: str = "select"  # "select" (Select/Move) | "pan" (Pan Canvas)
    selected_nodes: list[str] = field(default_factory=list)
    undo_stack: list[dict[str, dict[str, float]]] = field(default_factory=list)
    redo_stack: list[dict[str, dict[str, float]]] = field(default_factory=list)

    def _snapshot_positions(self) -> dict[str, dict[str, float]]:
        return copy.deepcopy(self.positions)

    @staticmethod
    def compute_auto_layout(snapshot: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        """Compute clean, non-overlapping 2D world coordinates (x, y) for all nodes in snapshot."""
        assumptions = [n for n in snapshot if n["type"] == "assumption"]
        decisions = [n for n in snapshot if n["type"] == "decision"]
        pairs = dict(revision_pairs(snapshot))
        replaced_targets = set(pairs.values())

        coords: dict[str, dict[str, float]] = {}
        col_counts: dict[int, int] = {}

        for idx, n in enumerate(assumptions):
            lvl = (idx % 2) if len(assumptions) > 4 else 0
            row = col_counts.get(lvl, 0)
            col_counts[lvl] = row + 1
            coords[n["id"]] = {
                "x": float(lvl * 270),
                "y": float(row * 115 + (35 if lvl == 1 else 0)),
            }

        base_dec_lvl = 2 if len(assumptions) > 4 else 1
        for n in decisions:
            lvl = (base_dec_lvl + 1) if n["id"] in replaced_targets else base_dec_lvl
            row = col_counts.get(lvl, 0)
            col_counts[lvl] = row + 1
            coords[n["id"]] = {
                "x": float(lvl * 290),
                "y": float(row * 135 + 40),
            }
        return coords

    def sync_snapshot(self, snapshot: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        """Incremental layout update (G8): preserve existing manual positions and place only newly added nodes."""
        auto_coords = self.compute_auto_layout(snapshot)
        existing_xy = list(self.positions.values())

        for n in snapshot:
            nid = n["id"]
            if nid not in self.positions:
                cand = dict(auto_coords.get(nid, {"x": 0.0, "y": 0.0}))
                # Avoid overlapping any manually positioned node
                while any(abs(cand["x"] - p["x"]) < 140 and abs(cand["y"] - p["y"]) < 75 for p in existing_xy):
                    cand["y"] += 110.0
                self.positions[nid] = cand
                existing_xy.append(cand)
        return self.positions

    def set_position(self, node_id: str, x: float, y: float, record_undo: bool = True) -> dict[str, float]:
        """Move any node freely in 2D world coordinates (G2, G3, G4, G5)."""
        if record_undo:
            self.undo_stack.append(self._snapshot_positions())
            self.redo_stack.clear()
        self.positions[node_id] = {"x": float(x), "y": float(y)}
        self.pinned.add(node_id)
        return dict(self.positions[node_id])

    def drag_node(
        self,
        node_id: str,
        delta_screen_x: float,
        delta_screen_y: float,
        viewport_width: float = 900.0,
        viewport_height: float = 520.0,
        cursor_screen_x: float | None = None,
        cursor_screen_y: float | None = None,
    ) -> dict[str, float]:
        """Simulate/execute a 2D cursor drag at current zoom and pan, with edge-of-viewport auto-pan (G2-G6, G12)."""
        cur = self.positions.get(node_id, {"x": 0.0, "y": 0.0})
        scale = max(self.zoom, 0.1)
        new_x = cur["x"] + (delta_screen_x / scale)
        new_y = cur["y"] + (delta_screen_y / scale)

        # G12: Edge-of-viewport auto-pan when cursor approaches canvas boundary
        edge_margin = 45.0
        auto_pan_step = 35.0
        if cursor_screen_x is not None:
            if cursor_screen_x > viewport_width - edge_margin:
                self.pan["x"] -= auto_pan_step
                new_x += auto_pan_step / scale
            elif cursor_screen_x < edge_margin:
                self.pan["x"] += auto_pan_step
                new_x -= auto_pan_step / scale
        if cursor_screen_y is not None:
            if cursor_screen_y > viewport_height - edge_margin:
                self.pan["y"] -= auto_pan_step
                new_y += auto_pan_step / scale
            elif cursor_screen_y < edge_margin:
                self.pan["y"] += auto_pan_step
                new_y -= auto_pan_step / scale

        return self.set_position(node_id, new_x, new_y, record_undo=True)

    def nudge_selected(self, key: str, step: float = 16.0) -> dict[str, dict[str, float]]:
        """Keyboard arrow-key movement of selected node(s) (G11)."""
        deltas = {
            "ArrowUp": (0.0, -step),
            "ArrowDown": (0.0, step),
            "ArrowLeft": (-step, 0.0),
            "ArrowRight": (step, 0.0),
        }
        if key not in deltas or not self.selected_nodes:
            return {}
        dx, dy = deltas[key]
        self.undo_stack.append(self._snapshot_positions())
        self.redo_stack.clear()
        updated: dict[str, dict[str, float]] = {}
        for nid in self.selected_nodes:
            cur = self.positions.get(nid, {"x": 0.0, "y": 0.0})
            self.positions[nid] = {"x": cur["x"] + dx, "y": cur["y"] + dy}
            self.pinned.add(nid)
            updated[nid] = dict(self.positions[nid])
        return updated

    def set_interaction_mode(self, mode: str) -> str:
        if mode not in ("select", "pan"):
            raise ValueError(f"Unsupported interaction mode: {mode}")
        self.interaction_mode = mode
        return self.interaction_mode

    def auto_arrange(self, snapshot: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        """Recompute clean layout while saving manual positions on undo stack (G9)."""
        if self.positions:
            self.undo_stack.append(self._snapshot_positions())
            self.redo_stack.clear()
        self.positions = self.compute_auto_layout(snapshot)
        return copy.deepcopy(self.positions)

    def undo(self) -> bool:
        """Restore previous node layout before Auto-Arrange or drag (G9)."""
        if not self.undo_stack:
            return False
        self.redo_stack.append(self._snapshot_positions())
        self.positions = self.undo_stack.pop()
        return True

    def redo(self) -> bool:
        """Re-apply undone node layout change (G9)."""
        if not self.redo_stack:
            return False
        self.undo_stack.append(self._snapshot_positions())
        self.positions = self.redo_stack.pop()
        return True

    def to_json(self) -> str:
        return json.dumps({
            "graph_id": self.graph_id,
            "positions": self.positions,
            "pinned": sorted(self.pinned),
            "zoom": self.zoom,
            "pan": self.pan,
            "interaction_mode": self.interaction_mode,
        })

    @classmethod
    def from_json(cls, payload: str) -> LayoutStore:
        data = json.loads(payload)
        return cls(
            graph_id=data.get("graph_id", "default"),
            positions={k: {"x": float(v["x"]), "y": float(v["y"])} for k, v in data.get("positions", {}).items()},
            pinned=set(data.get("pinned", [])),
            zoom=float(data.get("zoom", 1.0)),
            pan=dict(data.get("pan", {"x": 0.0, "y": 0.0})),
            interaction_mode=data.get("interaction_mode", "select"),
        )


def _build(
    snapshot: list[dict],
    layout_store: LayoutStore | None = None,
) -> tuple[list[dict], list[dict]]:
    """Build Vis.js nodes and edges with explicit 2D world coordinates and unrestricted 2D dragging."""
    nodes, edges = [], []
    assumptions = [n for n in snapshot if n["type"] == "assumption"]
    decisions = [n for n in snapshot if n["type"] == "decision"]
    pairs = dict(revision_pairs(snapshot))
    replaced_targets = set(pairs.values())

    store = layout_store or LayoutStore()
    coords = store.sync_snapshot(snapshot)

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
        pos = coords.get(n["id"], {"x": float(lvl * 270), "y": float(idx * 115)})
        nodes.append({
            "id": n["id"],
            "label": label,
            "shape": "box",
            "level": lvl,
            "x": pos["x"],
            "y": pos["y"],
            "fixed": {"x": False, "y": False},
            "physics": False,
            "draggable": True,
            "nodeType": n["type"],
            "semanticClass": n.get("semantic_class", "ASSUMPTION"),
            "validTime": n.get("valid_time", "current"),
            "status": st_val,
            "modality": n.get("modality", "committed"),
            "rawValue": fmt_value(n["value"]),
            "provenance": n.get("provenance", ""),
            "sourceTurn": n.get("source_turn", 0),
            "dependsOn": list(n.get("depends_on") or []),
            "history": [fmt_value(h) for h in hist],
            "disputedValues": [fmt_value(d) for d in (n.get("disputed_values") or [])],
            "color": {
                "background": bg,
                "border": bd,
                "highlight": {"background": bg, "border": "#1d4ed8"},
                "hover": {"background": bg, "border": "#2563eb"},
            },
            "font": {"color": "#1e293b", "size": 12, "face": "Inter, Segoe UI, sans-serif"},
            "borderWidth": 2.2 if st_val == "conflicted" else 1.6,
            "margin": 10,
            "shapeProperties": {"borderRadius": 8},
            "title": f"{n['id']} · {n['type']} · {st_val} · modality={n.get('modality', 'committed')} · {fmt_value(n['value'])}",
        })

    base_dec_lvl = 2 if len(assumptions) > 4 else 1
    for idx, n in enumerate(decisions):
        st_val = n["status"]
        bg, bd = PALETTE.get(st_val, PALETTE["active"])
        val_note = f"\n({fmt_value(n['value'])})" if isinstance(n.get("value"), (int, float)) else ""
        label = f"{n['id']}: {n['label']}{val_note}\n[{st_val.upper()}]"
        lvl = (base_dec_lvl + 1) if n["id"] in replaced_targets else base_dec_lvl
        pos = coords.get(n["id"], {"x": float(lvl * 290), "y": float(idx * 135 + 40)})
        nodes.append({
            "id": n["id"],
            "label": label,
            "shape": "box",
            "level": lvl,
            "x": pos["x"],
            "y": pos["y"],
            "fixed": {"x": False, "y": False},
            "physics": False,
            "draggable": True,
            "nodeType": n["type"],
            "semanticClass": n.get("semantic_class", "CANDIDATE"),
            "validTime": n.get("valid_time", "current"),
            "status": st_val,
            "modality": n.get("modality", "committed"),
            "rawValue": fmt_value(n["value"]),
            "provenance": n.get("provenance", ""),
            "sourceTurn": n.get("source_turn", 0),
            "dependsOn": list(n.get("depends_on") or []),
            "checkResults": n.get("check_results") or {},
            "color": {
                "background": bg,
                "border": bd,
                "highlight": {"background": bg, "border": "#1d4ed8"},
                "hover": {"background": bg, "border": "#2563eb"},
            },
            "font": {"color": "#1e293b", "size": 12, "face": "Inter, Segoe UI, sans-serif"},
            "borderWidth": 1.8,
            "margin": 10,
            "shapeProperties": {"borderRadius": 8},
            "title": f"{n['id']} · {n['type']} · {st_val} · {fmt_value(n['value'])}",
        })
        edge_rels = n.get("edge_relations") or {}
        for dep in n.get("depends_on", []):
            rel = edge_rels.get(dep, "CONSTRAINS")
            edge_color = "#dc2626" if rel == "CONFLICTS_WITH" else ("#8b5cf6" if rel == "PREFERS" else "#334155")
            edges.append({
                "id": f"{dep}->{n['id']}",
                "from": dep,
                "to": n["id"],
                "arrows": "to",
                "label": rel.lower(),
                "font": {"size": 10, "color": edge_color, "strokeWidth": 2, "strokeColor": "#fff"},
                "color": {"color": edge_color},
                "width": 2.0 if rel == "CONFLICTS_WITH" else 1.6,
                "title": f"{dep} --[{rel}]--> {n['id']}",
            })

    for old, new in pairs.items():
        edges.append({
            "id": f"{old}=>{new}",
            "from": old,
            "to": new,
            "arrows": "to",
            "dashes": True,
            "color": {"color": "#dc2626"},
            "width": 1.6,
            "label": "supersedes",
            "font": {"size": 10, "color": "#dc2626", "strokeWidth": 3, "strokeColor": "#fff"},
            "smooth": {"type": "curvedCW", "roundness": 0.25},
        })
    return nodes, edges


def inspect_node(snapshot: list[dict[str, Any]], node_id: str) -> dict[str, Any]:
    """Return structured Node Inspector payload for a selected node (Section 2.2 / G8)."""
    target = next((n for n in snapshot if n["id"] == node_id), None)
    if not target:
        raise KeyError(f"Unknown node in snapshot: {node_id}")
    dependents = [n["id"] for n in snapshot if node_id in (n.get("depends_on") or [])]
    return {
        "id": target["id"],
        "label": target["label"],
        "type": target["type"],
        "semantic_class": target.get("semantic_class", "ASSUMPTION"),
        "valid_time": target.get("valid_time", "current"),
        "value": target["value"],
        "status": target["status"],
        "modality": target.get("modality", "committed"),
        "provenance": target.get("provenance", ""),
        "source_turn": target.get("source_turn", 0),
        "history": list(target.get("history") or []),
        "disputed_values": list(target.get("disputed_values") or []),
        "depends_on": list(target.get("depends_on") or []),
        "dependents": dependents,
        "check_results": dict(target.get("check_results") or {}),
    }


_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"/>
<script src="https://unpkg.com/vis-network@9.1.9/dist/vis-network.min.js"></script>
<style>
 *{{box-sizing:border-box}}
 body{{margin:0;font-family:Inter,Segoe UI,sans-serif;background:#fff;user-select:none}}
 .ws-wrap{{position:relative;border:1px solid #cbd5e1;border-radius:12px;background:#f8fafc;overflow:hidden;box-shadow:0 1px 3px rgba(15,23,42,.06)}}
 .tb{{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;padding:7px 10px;background:#ffffff;border-bottom:1px solid #e2e8f0;font-size:11px}}
 .tb-grp{{display:flex;align-items:center;gap:4px;flex-wrap:wrap}}
 .tb button{{border:1px solid #cbd5e1;background:#fff;color:#1e293b;border-radius:6px;padding:4px 8px;font-size:11px;font-weight:500;cursor:pointer;transition:all .12s}}
 .tb button:hover{{background:#f1f5f9;border-color:#94a3b8}}
 .tb button.active{{background:#eff6ff;border-color:#3b82f6;color:#1d4ed8;font-weight:600}}
 .tb input{{border:1px solid #cbd5e1;border-radius:6px;padding:4px 8px;font-size:11px;width:130px;outline:none}}
 .tb input:focus{{border-color:#3b82f6}}
 .zoom-pill{{background:#f1f5f9;border:1px solid #e2e8f0;border-radius:6px;padding:3px 7px;font-weight:600;color:#334155;min-width:46px;text-align:center}}
 .badge-free{{background:#ecfdf5;color:#047857;border:1px solid #a7f3d0;border-radius:999px;padding:2px 8px;font-size:10px;font-weight:600}}
 #g{{width:100%;height:{height}px;background:radial-gradient(#cbd5e1 1px, transparent 1px);background-size:20px 20px;background-color:#fcfdff;outline:none;cursor:grab}}
 #g.dragging-node{{cursor:grabbing !important}}
 #minimap{{position:absolute;right:12px;bottom:48px;width:136px;height:86px;background:rgba(255,255,255,.92);border:1px solid #cbd5e1;border-radius:8px;box-shadow:0 2px 6px rgba(15,23,42,.08);pointer-events:none;z-index:4}}
 .insp{{display:flex;align-items:center;justify-content:space-between;padding:6px 12px;background:#fff;border-top:1px solid #e2e8f0;font-size:11.5px;color:#334155;min-height:34px}}
 .lg{{display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:#475569;padding:6px 4px 2px 4px}}
 .lg i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:-1px}}
</style></head><body>
<div class="ws-wrap">
 <div class="tb">
  <div class="tb-grp">
   <button id="btnSelect" class="active" onclick="setMode('select')" title="Select & Freely Drag Nodes in 2D">✥ Select / Move</button>
   <button id="btnPan" onclick="setMode('pan')" title="Pan Canvas Mode">✋ Pan</button>
   <span style="color:#cbd5e1">|</span>
   <button onclick="fitAll()" title="Fit entire graph in viewport">⛶ Fit All</button>
   <button onclick="fitSelected()" title="Zoom to selected node(s)">🎯 Fit Selected</button>
   <button onclick="zoomBy(0.8)" title="Zoom out">−</button>
   <span id="zoomReadout" class="zoom-pill">100%</span>
   <button onclick="zoomBy(1.25)" title="Zoom in">+</button>
   <button onclick="resetView()" title="Reset zoom to 100%">1:1</button>
  </div>
  <div class="tb-grp">
   <button onclick="autoArrange()" title="Auto-Arrange nodes into clean columns (Undoable)">✨ Auto-Arrange</button>
   <button id="btnUndo" onclick="undoLayout()" title="Undo node move or Auto-Arrange">↩ Undo</button>
   <button id="btnRedo" onclick="redoLayout()" title="Redo node move">↪ Redo</button>
   <button onclick="resetSavedLayout()" title="Clear saved positions and reset layout">⟳ Reset</button>
   <input id="searchBox" type="text" placeholder="Search node..." oninput="filterNodes(this.value)"/>
   <span class="badge-free">2D Free-Drag</span>
  </div>
 </div>
 <div id="g" tabindex="0"></div>
 <canvas id="minimap" width="136" height="86"></canvas>
 <div id="inspector" class="insp">
  <span>💡 <b>Tip:</b> Drag any node in any direction (horizontal, vertical, diagonal). Click a node to inspect or use Arrow keys to nudge.</span>
  <span id="coordInfo" style="color:#64748b;font-family:monospace"></span>
 </div>
</div>
<div class="lg"><b>Legend:</b>
 <span><i style="background:#4f8fe8"></i>Constraint / Fact</span>
 <span><i style="background:#8b5cf6"></i>Candidate / Preference</span>
 <span><i style="background:#d97706"></i>Uncertain (Unknown Specs)</span>
 <span><i style="background:#dc2626"></i>Violated / Conflict</span>
 <span><i style="background:#43a35a"></i>Validated Decision</span>
 <span>→ constrains / prefers / supports</span><span style="color:#dc2626">⇢ supersedes</span>
</div>
<script>
var STORAGE_KEY = 'darc_graph_layout_' + {graph_id};
var initialNodes = {nodes};
var initialEdges = {edges};
var changed = {changed};
var autoPositions = {{}};
initialNodes.forEach(function(n){{
  autoPositions[n.id] = {{x: n.x, y: n.y}};
  n.fixed = {{x: false, y: false}};
  n.physics = false;
}});

// Restore saved user layout from localStorage if available (G7, G8)
var savedState = null;
try {{
  var raw = localStorage.getItem(STORAGE_KEY);
  if (raw) savedState = JSON.parse(raw);
}} catch(e) {{}}

if (savedState && savedState.positions) {{
  initialNodes.forEach(function(n) {{
    if (savedState.positions[n.id]) {{
      n.x = savedState.positions[n.id].x;
      n.y = savedState.positions[n.id].y;
    }}
  }});
}}

var nodes = new vis.DataSet(initialNodes);
var edges = new vis.DataSet(initialEdges);
var undoStack = [];
var redoStack = [];
var currentMode = 'select';
var dragStartSnapshot = null;

var container = document.getElementById('g');
var net = new vis.Network(container, {{nodes: nodes, edges: edges}}, {{
  layout: {{ hierarchical: {{ enabled: false }} }},
  physics: {{ enabled: false }},
  interaction: {{
    dragNodes: true,
    dragView: true,
    zoomView: true,
    hover: true,
    multiselect: true,
    selectable: true
  }},
  edges: {{
    smooth: {{ type: 'cubicBezier', forceDirection: 'none', roundness: 0.32 }}
  }}
}});

function capturePositions() {{
  var pos = net.getPositions();
  var out = {{}};
  Object.keys(pos).forEach(function(k) {{
    out[k] = {{x: Math.round(pos[k].x), y: Math.round(pos[k].y)}};
  }});
  return out;
}}

function persistPositions() {{
  try {{
    var payload = {{
      positions: capturePositions(),
      scale: net.getScale(),
      viewPosition: net.getViewPosition()
    }};
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  }} catch(e) {{}}
  drawMinimap();
}}

function applyPositionsMap(posMap) {{
  var updates = [];
  Object.keys(posMap).forEach(function(id) {{
    if (nodes.get(id)) {{
      updates.push({{id: id, x: posMap[id].x, y: posMap[id].y, fixed: {{x: false, y: false}}, physics: false}});
      net.moveNode(id, posMap[id].x, posMap[id].y);
    }}
  }});
  if (updates.length) nodes.update(updates);
  net.redraw();
  persistPositions();
}}

function updateZoomReadout() {{
  var pct = Math.round(net.getScale() * 100);
  document.getElementById('zoomReadout').textContent = pct + '%';
  drawMinimap();
}}

net.once('afterDrawing', function() {{
  if (savedState && savedState.scale && savedState.viewPosition) {{
    net.moveTo({{position: savedState.viewPosition, scale: savedState.scale, animation: false}});
  }} else {{
    net.fit({{animation: false}});
  }}
  updateZoomReadout();
  drawMinimap();
}});

net.on('zoom', function() {{
  updateZoomReadout();
  persistPositions();
}});

net.on('dragStart', function(params) {{
  if (params.nodes && params.nodes.length > 0) {{
    dragStartSnapshot = capturePositions();
    container.classList.add('dragging-node');
  }}
}});

// G2-G6 & G12: Real-time 2D free drag + edge-of-viewport auto-pan
net.on('dragging', function(params) {{
  if (!params.nodes || params.nodes.length === 0) return;
  var nid = params.nodes[0];
  var pos = net.getPositions([nid])[nid];
  if (pos) {{
    document.getElementById('coordInfo').textContent = nid + ' @ (' + Math.round(pos.x) + ', ' + Math.round(pos.y) + ')';
  }}
  if (params.event && params.event.center) {{
    var rect = container.getBoundingClientRect();
    var cx = params.event.center.x - rect.left;
    var cy = params.event.center.y - rect.top;
    var margin = 42, panStep = 14;
    var vp = net.getViewPosition();
    var sc = net.getScale();
    var dx = 0, dy = 0;
    if (cx < margin) dx = -panStep / sc;
    else if (cx > rect.width - margin) dx = panStep / sc;
    if (cy < margin) dy = -panStep / sc;
    else if (cy > rect.height - margin) dy = panStep / sc;
    if (dx !== 0 || dy !== 0) {{
      net.moveTo({{position: {{x: vp.x + dx, y: vp.y + dy}}, scale: sc, animation: false}});
    }}
  }}
  drawMinimap();
}});

net.on('dragEnd', function(params) {{
  container.classList.remove('dragging-node');
  if (params.nodes && params.nodes.length > 0 && dragStartSnapshot) {{
    undoStack.push(dragStartSnapshot);
    redoStack = [];
    dragStartSnapshot = null;
    var cur = capturePositions();
    params.nodes.forEach(function(id) {{
      if (cur[id]) {{
        nodes.update({{id: id, x: cur[id].x, y: cur[id].y, fixed: {{x: false, y: false}}, physics: false}});
      }}
    }});
  }}
  persistPositions();
}});

net.on('Click', function() {{ container.focus(); }});

net.on('selectNode', function(params) {{
  container.focus();
  if (!params.nodes || !params.nodes.length) return;
  var id = params.nodes[0];
  var n = nodes.get(id);
  var pos = net.getPositions([id])[id] || {{x: 0, y: 0}};
  var checksHtml = '';
  if (n.checkResults && Object.keys(n.checkResults).length) {{
    var pairs = Object.keys(n.checkResults).map(function(k) {{
      return k + '=' + n.checkResults[k].status;
    }});
    checksHtml = ' · <b>Checks:</b> ' + pairs.join(', ');
  }}
  var histHtml = (n.history && n.history.length) ? ' · <b>Prior:</b> ' + n.history.join(' → ') : '';
  document.getElementById('inspector').innerHTML =
    '<span><b>' + n.id + '</b> (' + n.nodeType + ' · <b>' + n.status.toUpperCase() + '</b> · modality=' + n.modality + ') — ' +
    'Value: <b>' + n.rawValue + '</b>' + histHtml + checksHtml + '</span>' +
    '<span id="coordInfo" style="color:#64748b;font-family:monospace">' + n.id + ' @ (' + Math.round(pos.x) + ', ' + Math.round(pos.y) + ')</span>';
}});

net.on('deselectNode', function() {{
  document.getElementById('inspector').innerHTML =
    '<span>💡 <b>Tip:</b> Drag any node in any direction (horizontal, vertical, diagonal). Click a node to inspect or use Arrow keys to nudge.</span>' +
    '<span id="coordInfo" style="color:#64748b;font-family:monospace"></span>';
}});

// G10: Select/Move vs Pan Mode
function setMode(mode) {{
  currentMode = mode;
  document.getElementById('btnSelect').className = (mode === 'select') ? 'active' : '';
  document.getElementById('btnPan').className = (mode === 'pan') ? 'active' : '';
  net.setOptions({{
    interaction: {{
      dragNodes: (mode === 'select'),
      dragView: true
    }}
  }});
}}

function fitAll() {{
  net.fit({{animation: {{duration: 280, easingFunction: 'easeInOutQuad'}}}});
  setTimeout(updateZoomReadout, 300);
}}

function fitSelected() {{
  var sel = net.getSelectedNodes();
  if (sel && sel.length > 0) {{
    net.fit({{nodes: sel, animation: {{duration: 280, easingFunction: 'easeInOutQuad'}}}});
  }} else {{
    fitAll();
  }}
  setTimeout(updateZoomReadout, 300);
}}

function zoomBy(factor) {{
  var newScale = Math.min(Math.max(net.getScale() * factor, 0.25), 3.0);
  net.moveTo({{scale: newScale, animation: {{duration: 180}}}});
  setTimeout(updateZoomReadout, 200);
}}

function resetView() {{
  net.moveTo({{scale: 1.0, animation: {{duration: 200}}}});
  setTimeout(updateZoomReadout, 220);
}}

// G9: Auto-Arrange with Undo / Redo
function autoArrange() {{
  undoStack.push(capturePositions());
  redoStack = [];
  applyPositionsMap(autoPositions);
  fitAll();
}}

function undoLayout() {{
  if (!undoStack.length) return;
  redoStack.push(capturePositions());
  var prev = undoStack.pop();
  applyPositionsMap(prev);
}}

function redoLayout() {{
  if (!redoStack.length) return;
  undoStack.push(capturePositions());
  var next = redoStack.pop();
  applyPositionsMap(next);
}}

function resetSavedLayout() {{
  try {{ localStorage.removeItem(STORAGE_KEY); }} catch(e) {{}}
  autoArrange();
}}

function filterNodes(q) {{
  var ql = (q || '').trim().toLowerCase();
  var all = nodes.get();
  var updates = [];
  var matched = [];
  all.forEach(function(n) {{
    var hit = !ql || n.label.toLowerCase().indexOf(ql) !== -1 || n.id.toLowerCase().indexOf(ql) !== -1;
    updates.push({{id: n.id, opacity: hit ? 1.0 : 0.25}});
    if (ql && hit) matched.push(n.id);
  }});
  nodes.update(updates);
  if (matched.length === 1) {{
    net.selectNodes(matched);
    net.focus(matched[0], {{scale: Math.max(net.getScale(), 1.0), animation: true}});
  }}
}}

// G11: Keyboard Arrow-Key Node Movement
container.addEventListener('keydown', function(e) {{
  var sel = net.getSelectedNodes();
  if (!sel || !sel.length) return;
  var step = e.shiftKey ? 32 : 16;
  var dx = 0, dy = 0;
  if (e.key === 'ArrowUp') dy = -step;
  else if (e.key === 'ArrowDown') dy = step;
  else if (e.key === 'ArrowLeft') dx = -step;
  else if (e.key === 'ArrowRight') dx = step;
  else return;
  e.preventDefault();
  undoStack.push(capturePositions());
  redoStack = [];
  var pos = net.getPositions(sel);
  sel.forEach(function(id) {{
    var nx = pos[id].x + dx;
    var ny = pos[id].y + dy;
    net.moveNode(id, nx, ny);
    nodes.update({{id: id, x: nx, y: ny, fixed: {{x: false, y: false}}, physics: false}});
    document.getElementById('coordInfo').textContent = id + ' @ (' + Math.round(nx) + ', ' + Math.round(ny) + ')';
  }});
  net.redraw();
  persistPositions();
}});

function drawMinimap() {{
  var cv = document.getElementById('minimap');
  if (!cv) return;
  var ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  var pos = net.getPositions();
  var ids = Object.keys(pos);
  if (!ids.length) return;
  var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  ids.forEach(function(id) {{
    var p = pos[id];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }});
  var pad = 120;
  minX -= pad; maxX += pad; minY -= pad; maxY += pad;
  var spanX = Math.max(maxX - minX, 200);
  var spanY = Math.max(maxY - minY, 150);
  var scale = Math.min((cv.width - 16) / spanX, (cv.height - 16) / spanY);

  ids.forEach(function(id) {{
    var p = pos[id];
    var nd = nodes.get(id);
    var mx = 8 + (p.x - minX) * scale;
    var my = 8 + (p.y - minY) * scale;
    ctx.fillStyle = (nd && nd.color && nd.color.border) ? nd.color.border : '#4f8fe8';
    ctx.fillRect(mx - 4, my - 3, 8, 6);
  }});
}}

// Highlight newly changed nodes briefly
var t = 0, p = setInterval(function() {{
  t++;
  var w = Math.sin(t / 2), u = [];
  changed.forEach(function(id) {{
    if (nodes.get(id)) {{
      u.push({{id: id, borderWidth: 2 + 1.5 * (w + 1), shadow: {{enabled: true, size: 8 + 8 * (w + 1), color: 'rgba(91,70,232,.45)'}}}});
    }}
  }});
  if (u.length) nodes.update(u);
  if (t > 24) {{
    clearInterval(p);
    var r = [];
    changed.forEach(function(id) {{
      if (nodes.get(id)) r.push({{id: id, borderWidth: 1.6, shadow: false}});
    }});
    if (r.length) nodes.update(r);
  }}
}}, 120);
</script></body></html>"""


def render_graph(
    snapshot: list[dict],
    height: int = DEFAULT_GRAPH_HEIGHT,
    changed: list[str] | None = None,
    layout_store: LayoutStore | None = None,
    graph_id: str = "default",
) -> None:
    if not snapshot:
        st.markdown(
            "<div class='empty'>No assumptions or decisions yet.<br>"
            "Tell the assistant your constraints and choices to see the interactive 2D graph.</div>",
            unsafe_allow_html=True,
        )
        return
    if layout_store is None and "layout_store" in st.session_state:
        layout_store = st.session_state.layout_store
    nodes, edges = _build(snapshot, layout_store=layout_store)
    components.html(
        _HTML.format(
            height=height,
            nodes=json.dumps(nodes),
            edges=json.dumps(edges),
            changed=json.dumps(changed or []),
            graph_id=json.dumps(graph_id),
        ),
        height=height + 115,
        scrolling=False,
    )
