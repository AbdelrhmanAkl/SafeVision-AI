import base64
import json
import random
import time
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.config import SUPPORTED_IMAGE_TYPES, validate_project_files
from src.detector import SafeVisionDetector
from src.utils import format_percentage, get_safety_status

TEST_DIR = Path(__file__).parent / "assets" / "test"
PPE = ["helmet", "goggles", "gloves", "boots", "vest"]
PAGE_SIZE = 6
# Shown first in the library. Add your own site photos by file name.
FEATURED = ["image149.jpg", "image696.jpg", "image1014.jpg", "image1019.jpg"]
DEMO_IMAGES = {"image1014.jpg": "Full PPE", "image1152.jpg": "Missing helmet"}
# YOLO plot() returns BGR. Set False if src/detector.py starts returning RGB.
ANNOTATED_IS_BGR = True
INK, YELLOW, OK, WARN, BAD, MUTED = "#17191d", "#ffc400", "#1b8a3f", "#c25e00", "#d32029", "#5f636b"

st.set_page_config(page_title="SafeVision AI", page_icon="🦺", layout="wide")

# Private Streamlit API: themes native widgets without a config.toml file.
if "themed" not in st.session_state:
    for option, value in {"base": "light", "primaryColor": YELLOW, "backgroundColor": "#f3f3f0",
                          "secondaryBackgroundColor": "#ffffff", "textColor": INK}.items():
        st._config.set_option(f"theme.{option}", value)
    st.session_state["themed"] = True
    st.rerun()

st.markdown(f"""<style>
.block-container{{max-width:1500px;padding:3.6rem 2rem 2rem}}
section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{{display:none}}
.st-key-topbar{{background:{INK};border-radius:10px;padding:14px 20px}}
.st-key-topbar p,.st-key-topbar label{{color:#fff}}
.viewer{{height:520px;background:{INK};border-radius:8px;display:flex;align-items:center;justify-content:center;color:#b9bdc4;text-align:center;overflow:hidden}}
.viewer img{{width:100%;height:100%;object-fit:contain}}
.hazard{{height:8px;border-radius:2px;background:repeating-linear-gradient(-45deg,{YELLOW} 0 12px,#000 12px 24px)}}
.brand{{font-size:1.5rem;font-weight:800;color:#fff}}.sub{{font-size:.8rem;color:#b9bdc4}}
.title{{font-size:1.7rem;font-weight:800;letter-spacing:-.02em;color:{INK}}}.muted{{color:{MUTED};font-size:.85rem}}
.stButton button,.stDownloadButton button{{border-radius:6px;font-weight:700}}
.stButton button[kind="primary"]{{background:{YELLOW};border-color:{YELLOW};color:{INK}}}
[class*="st-key-panel"]{{background:#fff;border-radius:10px}}
.banner{{display:grid;grid-template-columns:minmax(210px,1.6fr) repeat(4,1fr);background:#fff;border:1px solid #e1e1dc;border-radius:10px;overflow:hidden;margin-bottom:14px}}
.banner>div{{padding:16px 18px;border-left:1px solid #e1e1dc;font-size:.78rem;color:{MUTED}}}
.banner b{{display:block;font-size:1.8rem;line-height:1.3;color:{INK}}}
.banner .lead{{background:var(--c);border:0;color:#fff}}.banner .lead b{{color:#fff}}
.item{{background:#fff;border:1px solid #e1e1dc;border-left:6px solid var(--c);border-radius:6px;padding:11px 14px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center}}
.item small{{display:block;color:var(--c);font-weight:700}}.item span{{font-size:1.15rem;font-weight:800}}
.st-key-stage img{{max-height:60vh;object-fit:contain}}
.scroll{{overflow-x:auto}}table.det{{width:100%;background:#fff;border-collapse:collapse}}
table.det th{{background:{INK};color:#fff;text-align:left}}table.det td,table.det th{{padding:9px 14px;border:0;border-bottom:1px solid #e1e1dc}}
@media(max-width:800px){{.banner{{grid-template-columns:1fr 1fr}}.banner .lead{{grid-column:1/-1}}}}
</style>""", unsafe_allow_html=True)


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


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
def varied(paths):
    """Drop near-duplicate shots, keeping the given order."""
    chosen, seen = [], []
    for path in paths:
        try:
            sig = np.asarray(thumbnail(path, Path(path).stat().st_mtime).resize((16, 12)), dtype=float)
        except Exception:
            continue
        if all(np.abs(sig - other).mean() >= 28 for other in seen):
            chosen.append(path)
            seen.append(sig)
        if len(chosen) == 24:
            break
    return chosen


def stem(name):
    return name.lower().replace("-", "_").replace(" ", "_").rstrip("s")


def pick(name):
    st.session_state["picked"] = name


def turn(step):
    st.session_state["page"] += step


def reshuffle():
    st.session_state.update(seed=random.randrange(10**6), page=1)


def library():
    """Image chooser. Returns (source, name, key)."""
    mode = st.radio("Source", ["Test library", "Upload"], horizontal=True, key="mode")
    if mode == "Upload":
        upload = st.file_uploader("Drop a workplace image", type=SUPPORTED_IMAGE_TYPES)
        return (upload, upload.name, upload.file_id) if upload else (None, None, None)
    allowed = {"." + t.lower().lstrip(".") for t in SUPPORTED_IMAGE_TYPES}
    files = sorted(p for p in TEST_DIR.glob("*") if p.suffix.lower() in allowed) if TEST_DIR.is_dir() else []
    if not files:
        st.warning("No test images found in assets/test/. Use Upload instead.")
        return None, None, None
    demos = [(f, label) for f, label in DEMO_IMAGES.items() if (TEST_DIR / f).is_file()]
    if demos:
        st.caption("Demo scenarios")
        for column, (file, label) in zip(st.columns(len(demos)), demos):
            column.button(label, on_click=pick, args=(file,), width="stretch")
    random.Random(st.session_state.setdefault("seed", random.randrange(10**6))).shuffle(files)
    show_all = st.toggle(f"All {len(files)} images", key="show_all")
    featured = [TEST_DIR / f for f in FEATURED if (TEST_DIR / f).is_file()]
    others = [p for p in files if p not in featured]
    if not show_all:
        others = [Path(p) for p in varied([str(p) for p in others])]
    files = featured + others
    pages = max(1, (len(files) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(max(st.session_state.setdefault("page", 1), 1), pages)
    st.session_state["page"] = page
    columns = st.columns(2)
    for i, path in enumerate(files[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]):
        with columns[i % 2]:
            try:
                st.image(thumbnail(str(path), path.stat().st_mtime), width="stretch")
            except Exception:
                st.caption(f"Unreadable: {path.name}")
                continue
            chosen = st.session_state.get("picked") == path.name
            st.button("Selected" if chosen else "Select", key=f"pick_{path.name}", on_click=pick,
                      args=(path.name,), type="primary" if chosen else "secondary", width="stretch")
    back, forward = st.columns(2)
    back.button("Previous", disabled=page == 1, on_click=turn, args=(-1,), width="stretch")
    forward.button("Next", disabled=page == pages, on_click=turn, args=(1,), width="stretch")
    st.caption(f"Page {page} of {pages}")
    st.button("Shuffle", on_click=reshuffle, width="stretch")
    picked = st.session_state.get("picked")
    if picked and (TEST_DIR / picked).is_file():
        return TEST_DIR / picked, picked, picked
    return None, None, None


def draw_boxes(image, detections):
    """Green: PPE, red: violation, grey (unlabelled): everything else."""
    canvas = image.copy()
    pen = ImageDraw.Draw(canvas)
    width = max(2, max(canvas.size) // 300)
    try:
        font = ImageFont.load_default(size=max(12, max(canvas.size) // 45))
    except TypeError:
        font = ImageFont.load_default()
    ppe_keys = [stem(p) for p in PPE]
    order = {BAD: 2, OK: 1, "#9aa0a8": 0}
    boxes = []
    for d in detections:
        key = stem(d["class_name"])
        tone = BAD if key.startswith("no_") else OK if key in ppe_keys else "#9aa0a8"
        boxes.append((order[tone], tone, d))
    for rank, tone, d in sorted(boxes, key=lambda item: item[0]):
        x1, y1, x2, y2 = (float(n) for n in d["bbox"])
        pen.rectangle((x1, y1, x2, y2), outline=tone, width=width if rank else max(1, width // 2))
        if rank:
            text = f'{d["class_name"]} {float(d["confidence"]):.0%}'
            left, top, right, bottom = pen.textbbox((0, 0), text, font=font)
            y = max(0, y1 - (bottom - top) - 8)
            pen.rectangle((x1, y, x1 + right - left + 8, y + bottom - top + 8), fill=tone)
            pen.text((x1 + 4 - left, y + 4 - top), text, fill="white", font=font)
    return canvas


def report(run):
    result = run["result"]
    safety, detections = result["safety"], result["detections"]
    annotated = np.asarray(result["annotated_image"])
    if ANNOTATED_IS_BGR and annotated.ndim == 3:
        annotated = annotated[..., 2::-1]
    # Redraw only when the boxes share the input image's pixel space.
    if annotated.shape[:2] == (run["image"].height, run["image"].width):
        annotated = np.asarray(draw_boxes(run["image"], detections))
    # Evidence comes from detections only. Absence is never a violation.
    counts = {}
    for d in detections:
        counts[stem(d["class_name"])] = counts.get(stem(d["class_name"]), 0) + 1
    evidence = {p: (counts.get(stem(p), 0), counts.get("no_" + stem(p), 0)) for p in PPE}
    measurable = sum(1 for pos, neg in evidence.values() if pos or neg)
    violations = safety["violations"]
    score = safety["safety_score"] if measurable else None
    status = get_safety_status(score, safety["score_status"]) if score is not None else "Insufficient evidence"
    color = {"Safe": OK, "Needs Attention": WARN, "High Risk": BAD}.get(status, MUTED)
    summary = "Violations confirmed" if violations else "No violations detected"
    summary += f", {measurable} of {len(PPE)} items measured"
    html(f'<div class="banner"><div class="lead" style="--c:{color}">Safety status<b>{escape(str(status))}</b>{summary}</div>'
         f'<div>Weighted safety score<b>{"N/A" if score is None else format_percentage(score)}</b></div>'
         f'<div>Confirmed violations<b>{sum(v["count"] for v in violations)}</b></div>'
         f'<div>PPE types observed<b>{sum(1 for pos, _ in evidence.values() if pos)}</b></div>'
         f'<div>Measurable items<b>{measurable} / {len(PPE)}</b></div></div>')

    stage, checks = st.columns([1.8, 1])
    with stage.container(key="stage"):
        marked, original = st.tabs(["Detections", "Original"])
        marked.image(annotated, width="stretch")
        original.image(run["image"], width="stretch")
        st.caption(f"YOLO11n inference {run['ms']:.0f} ms")
    with checks:
        compliance = {stem(k): v for k, v in safety["compliance"].items()}
        rows = ""
        for item, (pos, neg) in evidence.items():
            tone, note, value = WARN, "Insufficient evidence", "—"
            if pos or neg:
                tone, note = (BAD if neg else OK), f"{pos} positive, {neg} negative"
                try:
                    value = format_percentage(float(compliance.get(stem(item))))
                except (TypeError, ValueError):
                    value = "N/A"
            rows += (f'<div class="item" style="--c:{tone}"><div>{item.title()}<small>{note}</small></div>'
                     f'<span>{value}</span></div>')
        html(rows)

    for v in violations:
        st.error(f"**{v['category']}**: `{v['violation_class']}`, {v['count']} detection(s)")
    if not violations:
        st.info("No explicit violation detected. This does not certify that the scene is safe.")

    st.subheader(f"Detections ({result['detection_count']})")
    body = ""
    ppe_keys = [stem(p) for p in PPE]
    for d in detections:
        key = stem(d["class_name"])
        kind, tone = (("Violation", BAD) if key.startswith("no_") else
                      ("PPE detected", OK) if key in ppe_keys else ("Other", MUTED))
        box = ", ".join(str(round(float(n))) for n in d["bbox"])
        body += (f'<tr><td><b>{escape(str(d["class_name"]))}</b></td><td style="color:{tone}">{kind}</td>'
                 f'<td>{float(d["confidence"]):.1%}</td><td>{box}</td></tr>')
    if body:
        html('<div class="scroll"><table class="det"><tr><th>Class</th><th>Category</th><th>Confidence</th>'
             f'<th>Box (x1, y1, x2, y2)</th></tr>{body}</table></div>')
    else:
        st.info("No objects were detected. Try a clearer image.")

    png = BytesIO()
    Image.fromarray(np.ascontiguousarray(annotated)).save(png, format="PNG")
    data = {"image": run["name"], "inference_ms": round(run["ms"]), "safety": safety, "detections": detections}
    one, two = st.columns(2)
    one.download_button("Download annotated image", png.getvalue(), "safevision_annotated.png",
                        "image/png", width="stretch")
    two.download_button("Download JSON report", json.dumps(data, indent=2, default=str),
                        "safevision_report.json", "application/json", width="stretch")


def inspect_page():
    html('<div class="title">Site inspection</div><div class="muted">Choose an image and run the PPE check.</div>')
    chooser, work = st.columns([1, 2.8], gap="large")
    with chooser.container(height=620, border=True, key="panel_library"):
        source, name, key = library()
    with work:
        if source is None:
            with st.container(border=True, key="panel_empty"):
                html('<div class="viewer">Pick a test image or a demo from the library, or upload your own.</div>')
            return
        card = st.container(border=True, key="panel_work")
        with card:
            label, action = st.columns([3, 1])
            label.markdown(f"**{name}**")
            if action.button("Run analysis", type="primary", width="stretch"):
                try:
                    image = open_image(source)
                    with st.spinner("Running YOLO11n inference..."):
                        began = time.perf_counter()
                        result = detector.predict(image)
                    st.session_state["run"] = {"key": key, "name": name, "image": image, "result": result,
                                               "ms": (time.perf_counter() - began) * 1000}
                except Exception as error:
                    st.session_state.pop("run", None)
                    st.error(f"Analysis failed for {name}: {error}")
        run = st.session_state.get("run")
        if run and run["key"] == key:
            report(run)
            return
        with card:
            try:
                preview = open_image(source)
                preview.thumbnail((1400, 1400))
                data = BytesIO()
                preview.save(data, format="JPEG", quality=90)
                encoded = base64.b64encode(data.getvalue()).decode()
                html(f'<div class="viewer"><img src="data:image/jpeg;base64,{encoded}" alt="{escape(name)}"></div>')
            except Exception:
                st.error("This image can't be read. Choose another one.")


def evaluation_page():
    html('<div class="title">Model evaluation</div>')
    st.info("Historical results from the README for a 141-image test set. They are not live inference results.")
    html('<div class="banner"><div class="lead" style="--c:#17191d">Test images<b>141</b></div>'
         '<div>PPE detection image rate<b>100%</b></div><div>Images with violations (15.60%)<b>22</b></div>'
         '<div>Insufficient-evidence images<b>4</b></div><div>Average measurable score<b>84.43%</b></div></div>')
    st.caption("A detection image rate is not accuracy, precision or recall.")


def method_page():
    html('<div class="title">How it works</div>')
    st.markdown("""**Pipeline:** image → YOLO11n detector → safety engine → this console.

- **PPE detected:** the model found the item.
- **Confirmed violation:** the model found an explicit negative class.
- **Insufficient evidence:** neither was found. This is not a violation.

**Detection classes:** Person, Helmet, No Helmet, Goggles, No Goggles, Gloves, No Gloves, Boots, Vest.

**Stack:** YOLO11n, Ultralytics, PyTorch, OpenCV, Streamlit.

Analysis is per detection in a single image. PPE is not linked to individual workers. This is a portfolio project, not a certified safety compliance system.""")


# Keep chooser settings when switching pages.
for k in ("mode", "show_all"):
    if k in st.session_state:
        st.session_state[k] = st.session_state[k]

PAGES = {"Inspection": inspect_page, "Evaluation": evaluation_page, "How it works": method_page}
with st.container(key="topbar"):
    brand, nav = st.columns([1, 1.4])
    with brand:
        html('<div class="brand">SafeVision AI</div><div class="sub">PPE safety console · YOLO11n loaded</div>')
    with nav:
        page_name = st.radio("Navigation", list(PAGES), label_visibility="collapsed", horizontal=True)
    html('<div class="hazard"></div>')
PAGES[page_name]()
