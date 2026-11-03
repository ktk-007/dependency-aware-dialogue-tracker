"""CSS for the DARC assistant UI (light, 3-panel layout)."""

CSS = """
<style>
:root{--pri:#5b46e8;--pri-l:#eeeaff;--bd:#e5e7eb;--tx:#1e293b;--mut:#64748b}
.stApp{background:#f4f5fb}
header[data-testid="stHeader"]{background:transparent;height:0}
.block-container{padding-top:.8rem!important;max-width:100%!important;padding-left:1.2rem;padding-right:1.2rem}
section[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--bd);min-width:285px}
section[data-testid="stSidebar"] .block-container{padding-top:1rem}
.app-title{display:flex;gap:10px;align-items:center}
.app-title .logo{width:38px;height:38px;border-radius:10px;background:var(--pri);color:#fff;display:flex;align-items:center;justify-content:center;font-size:20px}
.app-title b{font-size:17px;color:var(--tx)} .app-title span{display:block;font-size:11.5px;color:var(--mut)}
.side-h{font-weight:700;font-size:13px;color:var(--tx);margin:14px 0 4px}
.card{background:#fff;border:1px solid var(--bd);border-radius:12px;padding:10px 14px;margin-bottom:10px}
.card h4{margin:0 0 8px;font-size:13.5px;color:var(--tx)}
.chip{display:inline-block;font-size:11px;padding:2px 9px;border-radius:999px;background:var(--pri-l);color:var(--pri);margin-right:6px;font-weight:600}
.chip.on{background:#e6f7ea;color:#2e7d32;border:1px solid #b7e1c1}
.chip.off{background:#f1f5f9;color:#64748b;border:1px solid var(--bd)}
.row{display:flex;gap:8px;margin:10px 0;align-items:flex-start}
.row.user{justify-content:flex-end}
.av{width:30px;height:30px;border-radius:50%;background:var(--pri-l);display:flex;align-items:center;justify-content:center;font-size:15px;flex:none}
.row.user .av{background:#e5e7eb;font-weight:700;font-size:12px;color:#475569;order:2}
.bub{max-width:82%;padding:9px 13px;border-radius:14px;font-size:14px;line-height:1.45;color:var(--tx);position:relative}
.bub.bot{background:#fff;border:1px solid var(--bd)}
.bub.user{background:#e9e5ff}
.ts{display:block;text-align:right;font-size:10px;color:#94a3b8;margin-top:3px}
.banner{border-radius:8px;padding:7px 10px;margin:6px 0;font-size:13px}
.banner.warn{background:#fff4e0;border:1px solid #fcd9a0;color:#92400e}
.banner.bad{background:#fde8e8;border:1px solid #f5b5b5;color:#991b1b}
.banner.ok{background:#e6f7ea;border:1px solid #b7e1c1;color:#166534}
details.dec{border:1px solid #cfe9d6;background:#f3fbf5;border-radius:8px;padding:5px 10px;margin-top:6px;font-size:13px}
details.dec.stale{border-color:#f5c2c2;background:#fff5f5}
details.dec summary{cursor:pointer;font-weight:600}
details.dec div{font-size:12px;color:var(--mut);margin-top:4px}
table.dst{width:100%;border-collapse:collapse;font-size:12.5px}
table.dst th{text-align:left;color:var(--mut);font-weight:600;border-bottom:1px solid var(--bd);padding:5px 6px}
table.dst td{padding:5px 6px;border-bottom:1px solid #f1f5f9}
.imp{border-radius:8px;padding:8px 11px;margin-bottom:8px;font-size:12.5px}
.imp.red{background:#fde8e8;border:1px solid #f5b5b5}.imp.green{background:#e8f6ec;border:1px solid #b7e1c1}
.imp b.r{color:#b91c1c}.imp b.g{color:#15803d}
.imp ul{margin:4px 0 0 16px;padding:0}
.live{display:flex;gap:8px;margin-top:6px}
.live .t{flex:1;background:#fff;border:1px solid var(--bd);border-radius:10px;padding:7px 10px}
.live .t small{display:block;color:var(--mut);font-size:11px}
.live .t b{font-size:15px;color:var(--tx)}
.empty{border:1px dashed #cbd5e1;border-radius:10px;padding:22px;text-align:center;color:var(--mut);font-size:13px;background:#fcfcff}
.nodecard{border-left:4px solid var(--c);background:#fff;border:1px solid var(--bd);border-left-width:4px;border-left-color:var(--c);border-radius:8px;padding:7px 10px;margin:6px 0;font-size:13px}
.nodecard small{display:block;color:var(--mut)}
.tl{border-left:2px solid #ddd6fe;margin-left:6px;padding-left:12px}
.tl div{margin:0 0 9px;font-size:12.5px}.tl small{color:#94a3b8;display:block}
div.stButton>button{border-radius:9px}
div.stButton>button[kind="primary"]{background:var(--pri);border-color:var(--pri)}
</style>
"""

