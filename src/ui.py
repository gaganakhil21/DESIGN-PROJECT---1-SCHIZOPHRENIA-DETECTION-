"""Look and feel for the Streamlit dashboard: dark colourful theme, animations, animated gauge, electrode map.
Pure presentation. No numbers are computed here."""
import json

# bright versions of the zone colours (the report.py ones are for white paper)
ZC = {"low": "#3dd6b0", "mid": "#f5b94a", "high": "#ff6b6b"}
BLUE, ORANGE, GREEN, RED, VIOLET = "#6aa3ff", "#ff9b54", "#3dd6b0", "#ff6b6b", "#9b8cff"
INK, SOFT, LINE = "#e8ecf5", "#9aa6bd", "rgba(255,255,255,.10)"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
@property --num { syntax: '<integer>'; inherits: false; initial-value: 0; }
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -5%, rgba(106,163,255,.16), transparent 60%),
    radial-gradient(800px 500px at 95% 0%, rgba(155,140,255,.14), transparent 60%),
    radial-gradient(700px 500px at 50% 110%, rgba(61,214,176,.09), transparent 60%),
    #0a0f1f;
}
.block-container { padding-top: 1.1rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { letter-spacing: -0.01em; color: #f4f7ff; }
p, li, label, .stMarkdown { color: #d5dcec; }

/* ---------- animations */
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes shimmer { 0% { background-position: 0% 50%; } 100% { background-position: 200% 50%; } }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(61,214,176,.45); } 50% { box-shadow: 0 0 0 7px rgba(61,214,176,0); } }
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-10px); } }
@keyframes wave { to { stroke-dashoffset: -400; } }
@keyframes count { from { --num: 0; } to { --num: var(--to); } }
@keyframes glow { 0%,100% { opacity: .55; } 50% { opacity: 1; } }
.fx { animation: fadeUp .7s cubic-bezier(.2,.7,.2,1) both; }
.d1 { animation-delay: .08s; } .d2 { animation-delay: .16s; } .d3 { animation-delay: .24s; }
.d4 { animation-delay: .32s; } .d5 { animation-delay: .40s; } .d6 { animation-delay: .48s; }

/* ---------- hero */
.hero { position: relative; overflow: hidden; border-radius: 22px; padding: 30px 34px 26px; margin-bottom: 18px;
  border: 1px solid rgba(255,255,255,.12);
  background: linear-gradient(120deg, #0f1d3d 0%, #1b2f66 38%, #3a2a78 70%, #0f1d3d 100%); background-size: 220% 100%;
  animation: shimmer 14s linear infinite, fadeUp .7s both; }
.hero:before, .hero:after { content: ""; position: absolute; border-radius: 50%; filter: blur(50px); pointer-events: none; }
.hero:before { width: 260px; height: 260px; right: -60px; top: -90px; background: rgba(106,163,255,.38); animation: float 7s ease-in-out infinite; }
.hero:after { width: 220px; height: 220px; right: 22%; bottom: -120px; background: rgba(61,214,176,.28); animation: float 9s ease-in-out infinite reverse; }
.hero .eyebrow { font-size: 11px; font-weight: 700; letter-spacing: .14em; color: #9fc2ff; text-transform: uppercase; }
.hero h1 { color: #fff; font-size: 33px; font-weight: 800; margin: 6px 0 6px 0; padding: 0; line-height: 1.15; position: relative; }
.hero h1 span { background: linear-gradient(90deg, #7fe8cf, #8db8ff, #b7a8ff); -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero .sub { color: #c4d3ee; font-size: 14.5px; max-width: 760px; position: relative; }
.hero .chips { margin-top: 14px; position: relative; }
.chip { display: inline-block; background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.2); color: #eaf1ff; padding: 4px 12px;
  border-radius: 99px; font-size: 12px; margin: 0 6px 6px 0; backdrop-filter: blur(6px); transition: all .25s; }
.chip:hover { background: rgba(255,255,255,.2); transform: translateY(-2px); }
.hero svg.wave { position: absolute; left: 0; right: 0; bottom: 0; width: 100%; height: 46px; opacity: .55; }
.hero svg.wave path { fill: none; stroke-width: 2; stroke-dasharray: 200 200; animation: wave 6s linear infinite; }

/* ---------- cards */
.card { border: 1px solid rgba(255,255,255,.10); border-radius: 18px; padding: 18px 20px; height: 100%;
  background: linear-gradient(160deg, rgba(255,255,255,.065), rgba(255,255,255,.02)); backdrop-filter: blur(10px);
  box-shadow: 0 8px 30px rgba(0,0,0,.25); transition: transform .25s, border-color .25s; animation: fadeUp .6s both; }
.card:hover { transform: translateY(-3px); border-color: rgba(255,255,255,.22); }
.card .tag { font-size: 11px; font-weight: 700; letter-spacing: .1em; color: #9aa6bd; }
.card .sub { font-size: 12.5px; color: #9aa6bd; }
.step { border-radius: 16px; padding: 14px 15px; min-height: 160px; position: relative; overflow: hidden;
  background: linear-gradient(160deg, rgba(255,255,255,.07), rgba(255,255,255,.02)); border: 1px solid rgba(255,255,255,.10);
  transition: transform .25s, border-color .25s; animation: fadeUp .7s both; }
.step:hover { transform: translateY(-5px); border-color: var(--c); }
.step:before { content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3px; background: var(--c); }
.step .n { font-size: 26px; font-weight: 800; color: var(--c); line-height: 1; }
.step .t { font-weight: 700; margin: 8px 0 3px 0; color: #f4f7ff; }
.step .d { font-size: 12.5px; color: #a9b4ca; }
.stat { border-radius: 16px; padding: 16px 18px; border: 1px solid rgba(255,255,255,.10); animation: fadeUp .7s both;
  background: linear-gradient(160deg, rgba(255,255,255,.07), rgba(255,255,255,.02)); transition: transform .25s; }
.stat:hover { transform: translateY(-3px); }
.stat .v { font-size: 32px; font-weight: 800; line-height: 1.1; background: linear-gradient(90deg, var(--a, #7fe8cf), var(--b, #8db8ff));
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.stat .v.cnt { animation: count 1.5s cubic-bezier(.2,.7,.2,1) forwards; counter-reset: num var(--num); }
.stat .v.cnt:after { content: counter(num) var(--suf, ''); }
.stat .l { font-size: 12.5px; color: #9aa6bd; margin-top: 3px; }

/* ---------- outcome */
.outcome { border-radius: 22px; padding: 22px 26px; border: 1px solid var(--zc); position: relative; overflow: hidden; animation: fadeUp .7s both;
  background: linear-gradient(150deg, color-mix(in srgb, var(--zc) 16%, #0f1730), #0d1428 70%);
  box-shadow: 0 0 0 1px color-mix(in srgb, var(--zc) 25%, transparent), 0 18px 50px color-mix(in srgb, var(--zc) 18%, transparent); }
.outcome:before { content: ""; position: absolute; right: -70px; top: -70px; width: 220px; height: 220px; border-radius: 50%;
  background: var(--zc); filter: blur(70px); opacity: .28; animation: glow 4s ease-in-out infinite; }
.outcome .lab { font-size: 11px; font-weight: 800; letter-spacing: .12em; color: #9aa6bd; position: relative; }
.outcome .head { font-size: 27px; font-weight: 800; line-height: 1.2; margin: 6px 0 8px 0; color: var(--zc); position: relative; }
.outcome .body { font-size: 14.5px; color: #d9e1f2; position: relative; }
.outcome .adv { font-size: 13px; color: #9aa6bd; margin-top: 10px; font-style: italic; position: relative; }
.badge { display: inline-block; padding: 3px 11px; border-radius: 99px; font-size: 12px; font-weight: 700; color: #0a0f1f; margin: 0 6px 4px 0; }
.zonebar { position: relative; margin: 38px 0 4px 0; }
.zonebar .zones { display: flex; height: 16px; border-radius: 9px; overflow: hidden; transform-origin: left; animation: grow 1.1s cubic-bezier(.2,.7,.2,1) both; }
.zonebar .mk { position: absolute; top: -6px; width: 4px; height: 28px; margin-left: -2px; background: #fff; border-radius: 2px; box-shadow: 0 0 12px #fff; animation: fadeUp 1.2s both; }
.zonebar .pc { position: absolute; top: -28px; transform: translateX(-50%); font-weight: 800; font-size: 15px; animation: fadeUp 1.2s both; }
.zonebar .ci { position: absolute; top: 3px; height: 10px; background: rgba(255,255,255,.5); border-radius: 5px; animation: fadeUp 1.4s both; }
.zonebar .ax { display: flex; font-size: 11px; color: #9aa6bd; margin-top: 7px; }
.mrow { display: flex; align-items: center; margin: 9px 0; font-size: 13.5px; }
.mrow .nm { width: 185px; color: #e8ecf5; }
.mrow .bar { flex: 1; height: 10px; background: rgba(255,255,255,.08); border-radius: 6px; position: relative; margin: 0 10px; overflow: hidden; }
.mrow .fill { position: absolute; left: 0; top: 0; height: 10px; border-radius: 6px; transform-origin: left; animation: grow 1.2s cubic-bezier(.2,.7,.2,1) both; }
.mrow .pc { width: 44px; text-align: right; font-weight: 800; }
.vrow { display: flex; align-items: center; gap: 10px; font-size: 14px; margin: 7px 0; color: #d9e1f2; }

/* ---------- streamlit widgets */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1530, #0a0f1f); border-right: 1px solid rgba(255,255,255,.07); }
div[data-testid="stTabs"] button[data-baseweb="tab"] { font-weight: 600; font-size: 15px; padding: 10px 16px; border-radius: 12px 12px 0 0; transition: all .2s; color: #9aa6bd; }
div[data-testid="stTabs"] button[data-baseweb="tab"]:hover { color: #fff; background: rgba(255,255,255,.05); }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #fff; }
div[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #6aa3ff, #9b8cff) !important; height: 3px !important; }
div[data-testid="stExpander"] { border: 1px solid rgba(255,255,255,.10) !important; border-radius: 16px !important; overflow: hidden;
  background: linear-gradient(160deg, rgba(255,255,255,.055), rgba(255,255,255,.015)); margin: 10px 0; transition: border-color .25s, box-shadow .25s; animation: fadeUp .6s both; }
div[data-testid="stExpander"]:hover { border-color: rgba(106,163,255,.55) !important; box-shadow: 0 6px 26px rgba(106,163,255,.12); }
div[data-testid="stExpander"] summary { font-weight: 700; font-size: 15px; padding: 14px 18px; }
div[data-testid="stExpander"] summary:hover { color: #fff; }
div[data-testid="stMetric"] { background: linear-gradient(160deg, rgba(255,255,255,.07), rgba(255,255,255,.02)); border: 1px solid rgba(255,255,255,.10);
  border-radius: 16px; padding: 12px 16px; transition: transform .25s; animation: fadeUp .6s both; }
div[data-testid="stMetric"]:hover { transform: translateY(-3px); }
div[data-testid="stMetricValue"] { font-weight: 800; background: linear-gradient(90deg, #7fe8cf, #8db8ff); -webkit-background-clip: text; background-clip: text; color: transparent; }
.stButton > button[kind="primary"], .stDownloadButton > button { border: 0; border-radius: 14px; font-weight: 700; color: #fff; padding: .6rem 1rem;
  background: linear-gradient(110deg, #4f86f7, #8b6cf6, #4f86f7); background-size: 200% 100%; transition: all .3s; box-shadow: 0 8px 24px rgba(79,134,247,.35); }
.stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover { background-position: 100% 0; transform: translateY(-2px); box-shadow: 0 12px 30px rgba(139,108,246,.45); color: #fff; }
.stButton > button[kind="primary"]:disabled { background: rgba(255,255,255,.08); box-shadow: none; color: #66708a; }
div[data-testid="stFileUploaderDropzone"] { border: 2px dashed rgba(106,163,255,.5); border-radius: 18px; background: rgba(106,163,255,.06); transition: all .25s; }
div[data-testid="stFileUploaderDropzone"]:hover { background: rgba(106,163,255,.13); border-color: #8db8ff; box-shadow: 0 0 30px rgba(106,163,255,.18); }
div[data-testid="stAlert"] { border-radius: 14px; border: 1px solid rgba(255,255,255,.1); }
div[data-testid="stImage"] img { border-radius: 14px; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,.08); }
div[data-baseweb="select"] > div { border-radius: 12px; }
hr { border-color: rgba(255,255,255,.08); }
</style>
"""


def hero(chips, title_html, sub, eyebrow="Research prototype · design project"):
    c = "".join(f"<span class='chip'>{x}</span>" for x in chips)
    return (f"<div class='hero'><div class='eyebrow'>{eyebrow}</div><h1>{title_html}</h1><div class='sub'>{sub}</div>"
            f"<div class='chips'>{c}</div>"
            "<svg class='wave' viewBox='0 0 800 46' preserveAspectRatio='none'>"
            "<path d='M0 23 Q 20 4 40 23 T 80 23 T 120 23 T 160 23 T 200 23 T 240 23 T 280 23 T 320 23 T 360 23 T 400 23 T 440 23 T 480 23 T 520 23 T 560 23 T 600 23 T 640 23 T 680 23 T 720 23 T 760 23 T 800 23' stroke='#7fe8cf'/>"
            "<path d='M0 28 Q 25 10 50 28 T 100 28 T 150 28 T 200 28 T 250 28 T 300 28 T 350 28 T 400 28 T 450 28 T 500 28 T 550 28 T 600 28 T 650 28 T 700 28 T 750 28 T 800 28' stroke='#8db8ff' style='animation-duration:9s'/>"
            "</svg></div>")


def stat(v, label, num=None, suffix="", a="#7fe8cf", b="#8db8ff", delay=0.0):
    """num given -> the number counts up from 0 (pure CSS); otherwise v is shown as plain text"""
    style = f"--a:{a};--b:{b};animation-delay:{delay}s"
    if num is not None:
        return (f"<div class='stat' style='animation-delay:{delay}s'><div class='v cnt' style=\"--to:{int(round(num))};--suf:'{suffix}';--a:{a};--b:{b}\"></div>"
                f"<div class='l'>{label}</div></div>")
    return f"<div class='stat' style='animation-delay:{delay}s'><div class='v' style='--a:{a};--b:{b}'>{v}</div><div class='l'>{label}</div></div>"


def step(n, title, desc, color, delay=0.0):
    return f"<div class='step' style='--c:{color};animation-delay:{delay}s'><div class='n'>{n}</div><div class='t'>{title}</div><div class='d'>{desc}</div></div>"


def zone_bar(p, lo, hi, color, low_max=0.40, high_min=0.60):
    return (
        "<div class='zonebar'>"
        f"<div class='pc' style='left:{p * 100:.1f}%;color:{color}'>{p * 100:.0f}%</div>"
        "<div class='zones'>"
        f"<div style='width:{low_max * 100:.0f}%;background:{ZC['low']}'></div>"
        f"<div style='width:{(high_min - low_max) * 100:.0f}%;background:{ZC['mid']}'></div>"
        f"<div style='width:{(1 - high_min) * 100:.0f}%;background:{ZC['high']}'></div></div>"
        f"<div class='ci' style='left:{lo * 100:.1f}%;width:{max((hi - lo) * 100, 0.8):.1f}%'></div>"
        f"<div class='mk' style='left:{p * 100:.1f}%'></div>"
        "<div class='ax'>"
        f"<div style='width:{low_max * 100:.0f}%'>healthy-like</div>"
        f"<div style='width:{(high_min - low_max) * 100:.0f}%;text-align:center'>borderline</div>"
        f"<div style='width:{(1 - high_min) * 100:.0f}%;text-align:right'>schizophrenia-like</div></div></div>")


_GAUGE = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;font-family:Inter,Segoe UI,Arial,sans-serif;color:#e8ecf5}
svg{display:block;margin:0 auto;overflow:visible}
</style></head><body>
<svg id="g" viewBox="0 0 320 238" width="100%" height="238">
<defs><filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="3.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
<g id="arcs"></g><path id="ci" fill="none" stroke="rgba(255,255,255,.55)" stroke-width="4" stroke-linecap="round"/>
<g id="ticks"></g>
<g id="needle" style="transform-origin:160px 170px"><path d="M156.5 170 L160 60 L163.5 170 Z" fill="#fff" filter="url(#glow)"/><circle cx="160" cy="170" r="9" fill="#0a0f1f" stroke="#fff" stroke-width="3"/></g>
<text id="num" x="160" y="208" text-anchor="middle" font-size="38" font-weight="800" fill="__COLOR__">0%</text>
<text x="160" y="229" text-anchor="middle" font-size="12" fill="#9aa6bd">of windows flagged as schizophrenia-like</text>
<text x="40" y="192" text-anchor="middle" font-size="11" fill="#9aa6bd">0%</text><text x="280" y="192" text-anchor="middle" font-size="11" fill="#9aa6bd">100%</text>
</svg>
<script>
const P=__P__, LO=__LO__, HI=__HI__, CX=160, CY=170, R=120;
const pt=(f,r)=>{const a=Math.PI*(1-f);return [CX+r*Math.cos(a), CY-r*Math.sin(a)]};
const arc=(f0,f1,r)=>{const [x0,y0]=pt(f0,r),[x1,y1]=pt(f1,r);return `M${x0} ${y0} A${r} ${r} 0 0 1 ${x1} ${y1}`};
const Z=[[0,.4,"__LOW__"],[.4,.6,"__MID__"],[.6,1,"__HIGH__"]];
document.getElementById('arcs').innerHTML=Z.map(z=>`<path d="${arc(z[0]+.004,z[1]-.004,R)}" fill="none" stroke="${z[2]}" stroke-width="20" stroke-linecap="butt" opacity=".92"/>`).join('');
document.getElementById('ci').setAttribute('d',arc(LO,HI,R+17));
let t='';for(let i=0;i<=10;i++){const f=i/10,[x0,y0]=pt(f,R-16),[x1,y1]=pt(f,R-22);t+=`<line x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}" stroke="rgba(255,255,255,.35)" stroke-width="1.5"/>`}
document.getElementById('ticks').innerHTML=t;
const needle=document.getElementById('needle'), num=document.getElementById('num');
const back=x=>{const c1=1.4,c3=c1+1;return 1+c3*Math.pow(x-1,3)+c1*Math.pow(x-1,2)};
const T=1700, t0=performance.now();
function frame(now){const k=Math.min(1,(now-t0)/T), e=back(k), f=P*e;
 needle.style.transform=`rotate(${-90+f*180}deg)`; num.textContent=Math.round(P*100*Math.min(1,k*1.05))+'%';
 if(k<1)requestAnimationFrame(frame);}
requestAnimationFrame(frame);
</script></body></html>"""


def gauge_html(p, lo, hi, color):
    return (_GAUGE.replace("__P__", f"{p:.4f}").replace("__LO__", f"{lo:.4f}").replace("__HI__", f"{hi:.4f}").replace("__COLOR__", color)
            .replace("__LOW__", ZC["low"]).replace("__MID__", ZC["mid"]).replace("__HIGH__", ZC["high"]))


# standard 10-20 positions (x right, y up), unit head
_POS = {"Fp1": (-.31, .88), "Fp2": (.31, .88), "F7": (-.74, .55), "F3": (-.4, .5), "Fz": (0, .5), "F4": (.4, .5), "F8": (.74, .55),
        "T3": (-.88, 0), "C3": (-.45, 0), "Cz": (0, 0), "C4": (.45, 0), "T4": (.88, 0),
        "T5": (-.74, -.55), "P3": (-.4, -.5), "Pz": (0, -.5), "P4": (.4, -.5), "T6": (.74, -.55), "O1": (-.31, -.88), "O2": (.31, -.88)}


def headmap_html(selected, size=330):
    sel = set(selected)
    cx = cy = 150
    r = 112
    parts = [f"<circle cx='{cx}' cy='{cy}' r='{r + 10}' fill='rgba(255,255,255,.03)' stroke='rgba(255,255,255,.25)' stroke-width='2'/>",
             f"<path d='M{cx - 16} {cy - r - 7} L{cx} {cy - r - 26} L{cx + 16} {cy - r - 7}' fill='none' stroke='rgba(255,255,255,.25)' stroke-width='2'/>",
             f"<path d='M{cx - r - 10} {cy - 14} q-14 14 0 28 M{cx + r + 10} {cy - 14} q14 14 0 28' fill='none' stroke='rgba(255,255,255,.25)' stroke-width='2'/>"]
    for i, (name, (x, y)) in enumerate(_POS.items()):
        px, py = cx + x * r, cy - y * r
        if name in sel:
            parts.append(f"<circle cx='{px:.1f}' cy='{py:.1f}' r='15' fill='{ZC['low']}' opacity='.25'><animate attributeName='r' values='13;21;13' dur='2.4s' begin='{i * .13:.2f}s' repeatCount='indefinite'/>"
                         f"<animate attributeName='opacity' values='.35;0;.35' dur='2.4s' begin='{i * .13:.2f}s' repeatCount='indefinite'/></circle>"
                         f"<circle cx='{px:.1f}' cy='{py:.1f}' r='12' fill='{ZC['low']}' stroke='#fff' stroke-width='1.5'/>"
                         f"<text x='{px:.1f}' y='{py + 3.5:.1f}' text-anchor='middle' font-size='9' font-weight='800' fill='#06251d'>{name}</text>")
        else:
            parts.append(f"<circle cx='{px:.1f}' cy='{py:.1f}' r='10' fill='rgba(255,255,255,.07)' stroke='rgba(255,255,255,.2)'/>"
                         f"<text x='{px:.1f}' y='{py + 3:.1f}' text-anchor='middle' font-size='8' fill='#8a96b0'>{name}</text>")
    svg = f"<svg viewBox='0 0 300 300' width='100%' height='{size}'>{''.join(parts)}</svg>"
    return f"<!doctype html><html><body style='margin:0;background:transparent;font-family:Inter,Arial,sans-serif'>{svg}</body></html>"


def mpl_dark():
    import matplotlib
    matplotlib.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
        "text.color": INK, "axes.labelcolor": "#b7c1d6", "axes.edgecolor": "#52607d", "xtick.color": "#9aa6bd", "ytick.color": "#9aa6bd",
        "axes.titlecolor": "#f4f7ff", "legend.labelcolor": "#d5dcec", "grid.color": "#2b3654",
    })


def show_html(html, height):
    """render a self-contained HTML snippet (works on old and new Streamlit versions)"""
    import streamlit as st
    if hasattr(st, "iframe"):
        return st.iframe(html, height=height)
    import streamlit.components.v1 as components
    return components.html(html, height=height)
