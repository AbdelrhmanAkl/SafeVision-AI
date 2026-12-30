import json
import random
import time
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.config import SUPPORTED_IMAGE_TYPES, validate_project_files
from src.detector import SafeVisionDetector
from src.utils import format_percentage, get_safety_status

TEST_DIR = Path(__file__).parent / "assets" / "test"
PPE = ["helmet", "goggles", "gloves", "boots", "vest"]
PAGE_SIZE = 8
# Shortcuts for a live demo: file name in assets/test -> button label.
DEMO_IMAGES = {"image1014.jpg": "Full PPE", "image1152.jpg": "Missing helmet"}

# Pick the look here: "calm" (light) or "dusk" (dark).
THEME = "calm"
THEMES = {
    "calm": dict(bg="#f4f6f5", surface="#ffffff", line="#e2e7e5", text="#1b2523", muted="#64716d",
                 accent="#2f6b65", onaccent="#ffffff", ok="#2f7d5c", warn="#96691f", bad="#b0473f"),
    "dusk": dict(bg="#151a1b", surface="#1d2425", line="#2e3839", text="#e7ecea", muted="#97a5a1",
                 accent="#82bfb3", onaccent="#0f1f1c", ok="#7ec9a2", warn="#d8b272", bad="#e08b82"),
}
# detector's annotated array comes from YOLO plot() in BGR order (red shows as blue).
# Set to False if src/detector.py is changed to return RGB.
ANNOTATED_IS_BGR = True

st.set_page_config(page_title="SafeVision AI", page_icon="🦺", layout="wide")

# Theme native widgets from this file (no config.toml needed). Uses Streamlit's
# private config API; one rerun sends the theme to the browser.
if "themed" not in st.session_state:
    palette = THEMES[THEME]
    for option, value in {"base": "dark" if THEME == "dusk" else "light",
                          "primaryColor": palette["accent"], "backgroundColor": palette["bg"],
                          "secondaryBackgroundColor": palette["surface"],
                          "textColor": palette["text"]}.items():
        st._config.set_option(f"theme.{option}", value)
    st.session_state["themed"] = True
    st.rerun()

st.markdown("<style>:root{" + "".join(f"--{k}:{v};" for k, v in THEMES[THEME].items())
            + "}</style>", unsafe_allow_html=True)

st.markdown("""<style>
.stApp [data-baseweb="tab-highlight"]{background:var(--accent)}
.stApp .stDownloadButton button{background:var(--surface);border:1px solid var(--line);color:var(--text)}
.stApp,[data-testid="stHeader"]{background:var(--bg);color:var(--text)}
.stApp h2,.stApp h3,.stApp label,.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"],.stApp button[data-baseweb="tab"]{color:var(--text)}
.stApp .stButton button{background:var(--surface);border:1px solid var(--line);color:var(--text);border-radius:8px}
.stApp .stButton button:hover{border-color:var(--accent)}
.stApp .stButton button[kind="primary"]{background:var(--accent);border-color:var(--accent)}
.stApp .stButton button[kind="primary"] *{color:var(--onaccent)}
.stApp .stButton button:disabled{opacity:.4}
.stApp [data-testid="stFileUploaderDropzone"]{background:var(--surface);color:var(--text)}
[class*="st-key-card_"]{background:var(--surface);border-color:var(--line)}
.st-key-preview{background:var(--surface);border-color:var(--line);position:sticky;top:4rem}
.block-container{max-width:1320px;padding-top:3.5rem}
.top{background:var(--surface);border-radius:12px;padding:18px 22px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;
 border-left:5px solid var(--accent);margin-bottom:12px}
.brand{font-size:1.9rem;font-weight:800;color:var(--text)}.muted{color:var(--muted);font-size:.88rem}
.chip{border:1px solid var(--line);border-radius:6px;padding:5px 10px;font-size:.8rem;color:var(--text)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:8px 0 16px}
.card{background:var(--surface);border:1px solid var(--line);border-top:3px solid var(--c,var(--line));border-radius:10px;padding:14px}
.val{font-size:1.7rem;font-weight:800;color:var(--text)}.state{color:var(--c);font-weight:700;font-size:.85rem}
.bar{height:5px;background:var(--line);border-radius:4px;margin-top:8px}.bar i{display:block;height:100%;background:var(--c)}
[class*="st-key-card_"]{transition:border-color .2s}
[class*="st-key-card_"]:hover{border-color:var(--accent)}
.st-key-stage img{max-height:66vh;object-fit:contain}
.verdict{display:flex;gap:18px;align-items:center;background:var(--surface);border-radius:14px;padding:18px}
.ring{flex:0 0 112px;height:112px;border-radius:50%;display:grid;place-items:center;
 background:conic-gradient(var(--c) var(--p),var(--line) 0)}
.ring span{width:88px;height:88px;border-radius:50%;background:var(--surface);display:grid;place-items:center;font-size:1.25rem;font-weight:800}
.status{font-size:1.4rem;font-weight:800;color:var(--c)}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0;font-size:.75rem;color:var(--muted)}
.stats div{background:var(--surface);border-radius:10px;padding:10px}.stats b{display:block;font-size:1.4rem;color:var(--text)}
.item{display:flex;align-items:center;gap:12px;padding:9px 4px;border-bottom:1px solid var(--line)}
.item i{width:10px;height:10px;border-radius:50%;background:var(--c)}
.item small{display:block;color:var(--c)}.item span{margin-left:auto;font-weight:800}
.scroll{overflow-x:auto;margin-bottom:12px}
table.det{width:100%;border-collapse:collapse;background:var(--surface)}
table.det th,table.det td{border:0;border-bottom:1px solid var(--line);padding:10px 14px;text-align:left}
table.det th{color:var(--muted);font-weight:600}.kind{color:var(--c)}table.det .bar{min-width:120px;margin:0}
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
</style><style>
.stApp,.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp button,.stApp table,.stApp div[class]{font-family:Manrope,"Segoe UI",sans-serif}
.stApp [data-testid="stIconMaterial"]{font-family:"Material Symbols Rounded"}
.block-container{max-width:1240px}
.stApp h3{font-size:1.15rem;font-weight:700;margin-top:1.2rem}
.top{background:transparent;border:0;border-bottom:1px solid var(--line);border-radius:0;padding:4px 0 22px}
.brand{display:flex;align-items:center;gap:12px;font-size:1.55rem;letter-spacing:-.02em}
.mark{width:38px;height:38px;border-radius:11px;background:var(--accent);color:var(--onaccent);display:grid;place-items:center;font-size:.95rem}
.chip{display:flex;align-items:center;gap:8px;border-radius:99px;background:var(--surface);color:var(--muted);padding:7px 14px}
.chip i{width:8px;height:8px;border-radius:50%;background:var(--ok)}
.stApp [role="tablist"]{gap:6px;border:0}
.stApp [role="tab"]{padding:6px 16px;border-radius:99px}
.stApp [role="tab"][aria-selected="true"]{background:var(--surface);box-shadow:0 1px 8px #0000000f}
.stApp [data-baseweb="tab-highlight"],.stApp [data-baseweb="tab-border"]{display:none}
.stApp .stButton button,.stApp .stDownloadButton button{border-radius:10px;font-weight:600;min-height:42px}
.stApp [class*="st-key-card_"]{border-radius:16px;box-shadow:0 2px 14px #0000000a;transition:border-color .2s,box-shadow .2s}
.stApp [class*="st-key-card_"]:hover{box-shadow:0 8px 24px #00000014}
.stApp .st-key-preview{border-radius:18px;box-shadow:0 8px 30px #0000000d}
.verdict,.card{border:1px solid var(--line);box-shadow:0 2px 14px #0000000a}
.card{border-top-width:1px;border-radius:16px}.verdict{border-radius:18px;padding:22px}
.stats div{border:1px solid var(--line)}
table.det{border-radius:14px;overflow:hidden}
.stApp [data-testid="stImage"] img{border-radius:12px}
section[data-testid="stSidebar"]{background:var(--surface);border-right:1px solid var(--line)}
section[data-testid="stSidebar"] *{color:var(--text)}
.side{display:flex;justify-content:space-between;padding:9px 2px;border-bottom:1px solid var(--line);font-size:.86rem}
.side em{font-style:normal;font-size:.72rem;color:var(--muted)}
.steps{display:flex;gap:8px;margin:6px 0 18px}
.steps div{flex:1;border-top:3px solid var(--line);padding-top:8px;font-size:.8rem;font-weight:600;color:var(--muted)}
.steps div.on{border-color:var(--accent);color:var(--text)}
.stApp [role="radiogroup"]{gap:8px}
.stApp [role="radiogroup"] label{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:7px 14px;margin:0}
.stApp [data-testid="stFileUploaderDropzone"]{border:1.5px dashed var(--accent);border-radius:16px;padding:28px}
.stApp [data-testid="stAlert"]>div{border-radius:14px}
.empty{border:1.5px dashed var(--line);border-radius:12px;padding:44px 16px;text-align:center;color:var(--muted);margin-bottom:12px}
.foot{margin-top:48px;padding-top:18px;border-top:1px solid var(--line);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:.78rem;color:var(--muted)}
.stApp button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media(max-width:700px){.block-container{padding:3.5rem 1rem}.verdict{flex-direction:column;text-align:center}.stats{grid-template-columns:1fr}.steps div{font-size:.7rem}}
@media(prefers-reduced-motion:reduce){.stApp *{transition:none!important}}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading YOLO11n model...")
def load_detector():
    return SafeVisionDetector()


try:
    validate_project_files()
    detector = load_detector()
except Exception as error:
    st.error(f"SafeVision AI could not start: {error}")
    st.stop()


def open_image(source):
    with Image.open(source) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


@st.cache_data(show_spinner=False)
def thumbnail(path, modified):
    img = open_image(path)
    box = img.convert("L").point(lambda v: 255 if v > 18 else 0).getbbox()
    return ImageOps.fit(img.crop(box) if box else img, (360, 270))


@st.cache_data(show_spinner=False)
def varied(paths, limit=PAGE_SIZE, min_difference=28):
    chosen, seen = [], []
    for path in paths:
        try:
            small = thumbnail(path, Path(path).stat().st_mtime).resize((16, 12))
        except Exception:
            continue
        sig = np.asarray(small, dtype=float)
        if all(np.abs(sig - other).mean() >= min_difference for other in seen):
            chosen.append(path)
            seen.append(sig)
        if len(chosen) == limit:
            break
    return chosen


def stem(name):
    return name.lower().replace("-", "_").replace(" ", "_").rstrip("s")


def card(label, value, note="", color="var(--muted)", bar=None):
    meter = "" if bar is None else f'<div class="bar"><i style="width:{bar}%"></i></div>'
    return (f'<div class="card" style="--c:{color}"><div class="muted">{label}</div>'
            f'<div class="val">{value}</div><div class="state">{note}</div>{meter}</div>')


def grid(cards):
    st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def steps(active):
    names = ["Choose an image", "Run analysis", "Review results"]
    st.markdown('<div class="steps">' + "".join(
        f'<div class="{"on" if i < active else ""}">{n}</div>' for i, n in enumerate(names))
        + "</div>", unsafe_allow_html=True)


def show_results(run):
    result, image = run["result"], run["image"]
    safety, detections = result["safety"], result["detections"]
    annotated = np.asarray(result["annotated_image"])
    if ANNOTATED_IS_BGR and annotated.ndim == 3:
        annotated = annotated[..., 2::-1]

    # Evidence is read from detections only. Absence is never a violation.
    counts = {}
    for d in detections:
        counts[stem(d["class_name"])] = counts.get(stem(d["class_name"]), 0) + 1
    evidence = {p: (counts.get(stem(p), 0), counts.get("no_" + stem(p), 0)) for p in PPE}
    measurable = sum(1 for pos, neg in evidence.values() if pos or neg)
    observed = sum(1 for pos, _ in evidence.values() if pos)
    violations = safety["violations"]
    confirmed = sum(v["count"] for v in violations)
    score = safety["safety_score"] if measurable else None
    status = get_safety_status(score, safety["score_status"]) if score is not None else "Insufficient evidence"
    color = {"Safe": "var(--ok)", "Needs Attention": "var(--warn)", "High Risk": "var(--bad)"}.get(status, "var(--muted)")
    compliance = {stem(k): v for k, v in safety["compliance"].items()}

    steps(3)
    stage, panel = st.columns([1.55, 1], gap="large")
    with stage.container(key="stage"):
        marked, original = st.tabs(["Detections", "Original"])
        marked.image(annotated, width="stretch")
        original.image(image, width="stretch")
        st.caption(f"{run['name']} · inference {run['ms']:.0f} ms · {result['detection_count']} detections")

    with panel:
        fill = 0 if score is None else max(0.0, min(100.0, float(score)))
        text = "N/A" if score is None else format_percentage(score)
        st.markdown(
            f'<div class="verdict" style="--c:{color}">'
            f'<div class="ring" style="--p:{fill}%"><span>{text}</span></div>'
            f'<div><div class="status">{escape(str(status))}</div>'
            f'<div class="muted">Weighted safety score, based on {measurable} of {len(PPE)} PPE items</div></div></div>'
            f'<div class="stats"><div><b>{confirmed}</b>confirmed violations</div>'
            f'<div><b>{observed}</b>PPE types observed</div>'
            f'<div><b>{len(PPE) - measurable}</b>insufficient evidence</div></div>',
            unsafe_allow_html=True)
        rows = ""
        for item, (pos, neg) in evidence.items():
            if not (pos or neg):
                tone, note, value = "var(--warn)", "Insufficient evidence", "—"
            else:
                tone = "var(--bad)" if neg else "var(--ok)"
                note = f"{pos} positive, {neg} negative"
                try:
                    value = format_percentage(float(compliance.get(stem(item))))
                except (TypeError, ValueError):
                    value = "N/A"
            rows += (f'<div class="item" style="--c:{tone}"><i></i><div><b>{item.title()}</b>'
                     f'<small>{note}</small></div><span>{value}</span></div>')
        st.markdown(rows, unsafe_allow_html=True)
        for v in violations:
            st.error(f"**{v['category']}**: `{v['violation_class']}`, {v['count']} detection(s)")
        if not violations:
            st.caption("No explicit violation detected. This does not certify that the scene is safe.")

    st.subheader("Detection details")
    body = ""
    ppe_keys = [stem(p) for p in PPE]
    for d in detections:
        key = stem(d["class_name"])
        kind, tone = (("Violation", "var(--bad)") if key.startswith("no_") else
                      ("PPE detected", "var(--ok)") if key in ppe_keys else ("Other", "var(--muted)"))
        box = ", ".join(str(round(float(n))) for n in d["bbox"])
        pct = float(d["confidence"]) * 100
        body += (f'<tr style="--c:{tone}"><td><b>{escape(str(d["class_name"]))}</b></td>'
                 f'<td class="kind">{kind}</td><td><div class="bar"><i style="width:{pct}%"></i></div></td>'
                 f'<td>{pct:.1f}%</td><td class="muted">{box}</td></tr>')
    if body:
        st.markdown('<div class="scroll"><table class="det"><tr><th>Class</th><th>Category</th>'
                    '<th>Confidence</th><th></th><th>Box (x1, y1, x2, y2)</th></tr>'
                    + body + '</table></div>', unsafe_allow_html=True)
    else:
        st.info("No objects were detected. Try a clearer image with the worker fully visible.")

    png = BytesIO()
    Image.fromarray(np.ascontiguousarray(annotated)).save(png, format="PNG")
    report = {"image": run["name"], "inference_ms": round(run["ms"]), "safety": safety,
              "detections": detections}
    one, two, _ = st.columns([1, 1, 3])
    one.download_button("Download annotated image", png.getvalue(), "safevision_annotated.png",
                        "image/png", width="stretch")
    two.download_button("Download JSON report", json.dumps(report, indent=2, default=str),
                        "safevision_report.json", "application/json", width="stretch")


st.markdown("""<div class="top"><div><div class="brand"><span class="mark">SV</span>SafeVision AI</div>
<div class="muted">PPE detection and evidence-based safety analysis for workplace images</div></div>
<div class="chip"><i></i>Model loaded · YOLO11n</div></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("**Detection classes**")
    st.markdown("".join(
        f'<div class="side">{name}<em>{kind}</em></div>' for name, kind in
        [("Person", "Context"), ("Helmet", "PPE"), ("No Helmet", "Violation"), ("Goggles", "PPE"),
         ("No Goggles", "Violation"), ("Gloves", "PPE"), ("No Gloves", "Violation"),
         ("Boots", "PPE"), ("Vest", "PPE")]), unsafe_allow_html=True)
    st.caption("Built with YOLO11n, Ultralytics, PyTorch, OpenCV and Streamlit.")

analyze_tab, eval_tab, about_tab = st.tabs(["Analysis", "Model evaluation", "How to read results"])

def turn_page(step):
    st.session_state["page"] += step


def reshuffle():
    st.session_state.update(seed=random.randrange(10**6), page=1)
    st.session_state.pop("picked", None)


def show_picker():
    mode = st.radio("Image source", ["Test gallery", "Upload image"], horizontal=True, key="mode")
    source, name = None, None
    steps(2 if st.session_state.get("picked") and mode == "Test gallery" else 1)
    workspace, panel = st.columns([2.4, 1], gap="large")

    with workspace:
        if mode == "Upload image":
            upload = st.file_uploader("Drop a workplace image", type=SUPPORTED_IMAGE_TYPES)
            if upload:
                source, name = upload, upload.name
        else:
            allowed = {"." + t.lower().lstrip(".") for t in SUPPORTED_IMAGE_TYPES}
            files = sorted(p for p in TEST_DIR.glob("*") if p.suffix.lower() in allowed) if TEST_DIR.is_dir() else []
            if not files:
                st.warning("No test images found in assets/test/. Use Upload image instead.")
            else:
                demos = {f: label for f, label in DEMO_IMAGES.items() if (TEST_DIR / f).is_file()}
                if demos:
                    st.markdown("**Demo scenarios**")
                    for column, (file, label) in zip(st.columns(len(demos)), demos.items()):
                        column.button(label, on_click=st.session_state.__setitem__,
                                      args=("picked", file), width="stretch")
                seed = st.session_state.setdefault("seed", random.randrange(10**6))
                random.Random(seed).shuffle(files)
                st.button("Shuffle images", on_click=reshuffle)
                if not st.toggle(f"Browse all {len(files)} test images", key="show_all"):
                    files = [Path(p) for p in varied([str(p) for p in files])]
                pages = max(1, (len(files) + PAGE_SIZE - 1) // PAGE_SIZE)
                page = min(max(st.session_state.setdefault("page", 1), 1), pages)
                st.session_state["page"] = page
                columns = st.columns(4)
                for i, path in enumerate(files[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]):
                    with columns[i % 4].container(border=True, key=f"card_{i}"):
                        try:
                            st.image(thumbnail(str(path), path.stat().st_mtime), width="stretch")
                        except Exception:
                            st.warning(f"Unreadable: {path.name}")
                            continue
                        chosen = st.session_state.get("picked") == path.name
                        st.button("✓ Selected" if chosen else "Select", key=f"pick_{path.name}",
                                  type="primary" if chosen else "secondary", width="stretch",
                                  on_click=st.session_state.__setitem__, args=("picked", path.name))
                if pages > 1:
                    back, label, forward = st.columns([1, 2, 1])
                    back.button("Previous", disabled=page == 1, on_click=turn_page, args=(-1,), width="stretch")
                    label.markdown(f"<p style='text-align:center'>Page {page} of {pages}</p>", unsafe_allow_html=True)
                    forward.button("Next", disabled=page == pages, on_click=turn_page, args=(1,), width="stretch")
                picked = st.session_state.get("picked")
                source = TEST_DIR / picked if picked and (TEST_DIR / picked).is_file() else None
                name = source.name if source else None

    started = False
    with panel.container(border=True, key="preview"):
        st.markdown("**Selected image**")
        if source is None:
            st.markdown('<div class="empty">No image selected.<br>Pick one to preview it here.</div>',
                        unsafe_allow_html=True)
        else:
            try:
                st.image(open_image(source), caption=name, width="stretch")
            except Exception:
                st.error("This image can't be read. Choose another one.")
        if st.button("Run analysis", type="primary", disabled=source is None, width="stretch"):
            try:
                image = open_image(source)
                with st.spinner("Running YOLO11n inference..."):
                    began = time.perf_counter()
                    result = detector.predict(image)
                st.session_state["run"] = {"name": name, "image": image, "result": result,
                                           "ms": (time.perf_counter() - began) * 1000}
                started = True
            except Exception as error:
                st.error(f"Analysis failed for {name}: {error}")
    if started:
        st.rerun()


with analyze_tab:
    # Keep picker choices while the result view is open.
    for k in ("mode", "show_all"):
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
    run = st.session_state.get("run")
    if run:
        st.button("← Analyze another image", on_click=st.session_state.pop, args=("run",))
        show_results(run)
    else:
        show_picker()

with eval_tab:
    st.info("Historical results from the README for a 141-image test set. They are not live inference results.")
    grid([card("Test images", 141), card("PPE detection image rate", "100%"),
          card("Images with confirmed violations", 22, "15.60% of images"),
          card("Insufficient-evidence images", 4), card("Average measurable safety score", "84.43%")])
    st.caption("A detection image rate is not accuracy, precision or recall.")

with about_tab:
    st.markdown("""
**Pipeline:** image → YOLO11n detector → safety engine (configured rules) → this dashboard.

- **PPE detected:** the model found the item.
- **Confirmed violation:** the model found an explicit negative class.
- **Insufficient evidence:** neither was found. This is not a violation.

Analysis is per detection in a single image. PPE is not linked to individual workers.
This is a portfolio project, not a certified safety compliance system.""")

st.markdown('<div class="foot"><span>SafeVision AI, an end-to-end computer vision portfolio project</span>'
            '<span>Not a certified safety compliance system</span></div>', unsafe_allow_html=True)
