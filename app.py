import json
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
# detector's annotated array comes from YOLO plot() in BGR order (red shows as blue).
# Set to False if src/detector.py is changed to return RGB.
ANNOTATED_IS_BGR = True

st.set_page_config(page_title="SafeVision AI", page_icon="🦺", layout="wide")

st.markdown("""<style>
.stApp [data-baseweb="tab-highlight"]{background:#ff8a1f}
.stApp .stDownloadButton button{background:#16223a;border:1px solid #2b3d5c;color:#e5eaf2}
.stApp,[data-testid="stHeader"]{background:#0a101c;color:#e5eaf2}
.stApp h2,.stApp h3,.stApp label,.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"],.stApp button[data-baseweb="tab"]{color:#e5eaf2}
.stApp .stButton button{background:#16223a;border:1px solid #2b3d5c;color:#e5eaf2;border-radius:8px}
.stApp .stButton button:hover{border-color:#ff8a1f}
.stApp .stButton button[kind="primary"]{background:#ff8a1f;border-color:#ff8a1f}
.stApp .stButton button[kind="primary"] *{color:#111827}
.stApp .stButton button:disabled{opacity:.4}
.stApp [data-testid="stFileUploaderDropzone"]{background:#121c2e;color:#e5eaf2}
[class*="st-key-card_"]{background:#121c2e;border-color:#26364f}
.st-key-preview{background:#121c2e;border-color:#26364f;position:sticky;top:4rem}
.block-container{max-width:1320px;padding-top:3.5rem}
.top{background:#121c2e;border-radius:12px;padding:18px 22px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;
 border-left:5px solid #ff8a1f;margin-bottom:12px}
.brand{font-size:1.9rem;font-weight:800;color:#f3f6fb}.muted{color:#94a3b8;font-size:.88rem}
.chip{border:1px solid #26364f;border-radius:6px;padding:5px 10px;font-size:.8rem;color:#cbd5e1}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:8px 0 16px}
.card{background:#121c2e;border:1px solid #26364f;border-top:3px solid var(--c,#475569);border-radius:10px;padding:14px}
.val{font-size:1.7rem;font-weight:800;color:#f3f6fb}.state{color:var(--c);font-weight:700;font-size:.85rem}
.bar{height:5px;background:#26364f;border-radius:4px;margin-top:8px}.bar i{display:block;height:100%;background:var(--c)}
[class*="st-key-card_"]{transition:border-color .2s}
[class*="st-key-card_"]:hover{border-color:#ff8a1f}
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


def card(label, value, note="", color="#475569", bar=None):
    meter = "" if bar is None else f'<div class="bar"><i style="width:{bar}%"></i></div>'
    return (f'<div class="card" style="--c:{color}"><div class="muted">{label}</div>'
            f'<div class="val">{value}</div><div class="state">{note}</div>{meter}</div>')


def grid(cards):
    st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def show_results(run):
    result, image = run["result"], run["image"]
    safety, detections = result["safety"], result["detections"]
    annotated = np.asarray(result["annotated_image"])
    if ANNOTATED_IS_BGR and annotated.ndim == 3:
        annotated = annotated[..., 2::-1]

    # Evidence is read from detections only. Absence is never a violation.
    counts = {}
    for d in detections:
        key = stem(d["class_name"])
        counts[key] = counts.get(key, 0) + 1
    evidence = {p: (counts.get(stem(p), 0), counts.get("no_" + stem(p), 0)) for p in PPE}
    measurable = sum(1 for pos, neg in evidence.values() if pos or neg)
    violations = safety["violations"]
    score = safety["safety_score"] if measurable else None
    status = get_safety_status(score, safety["score_status"]) if score is not None else "Insufficient evidence"
    color = {"Safe": "#34d399", "Needs Attention": "#fbbf24", "High Risk": "#f87171"}.get(status, "#94a3b8")

    found = ", ".join(f"{v['category']} ({v['count']})" for v in violations)
    finding = (f"Confirmed violations: {found}." if violations else
               "No explicit violation detected.")
    finding += f" Visual evidence covers {measurable} of {len(PPE)} PPE items."
    st.subheader("Safety assessment")
    (st.error if violations else st.info)(finding)
    grid([
        card("Weighted safety score", "N/A" if score is None else format_percentage(score),
             escape(str(status)), color),
        card("Confirmed violation detections", sum(v["count"] for v in violations),
             "Explicit negative classes", "#f87171" if violations else "#475569"),
        card("PPE observed", sum(1 for pos, _ in evidence.values() if pos), "Item types with positive evidence", "#34d399"),
        card("Measurable requirements", f"{measurable} / {len(PPE)}",
             f"{len(PPE) - measurable} with insufficient evidence", "#fbbf24"),
    ])
    if measurable < len(PPE):
        st.warning(f"The score covers only the {measurable} of {len(PPE)} PPE items with visual evidence.")

    left, right = st.columns(2)
    left.caption(f"Original: {run['name']}")
    left.image(image, width="stretch")
    right.caption(f"YOLO11n detections ({run['ms']:.0f} ms)")
    right.image(annotated, width="stretch")

    st.subheader("PPE compliance by item")
    compliance = {stem(k): v for k, v in safety["compliance"].items()}
    cards = []
    for item, (pos, neg) in evidence.items():
        value = compliance.get(stem(item))
        note = f"{pos} positive, {neg} negative"
        tone = "#f87171" if neg else "#34d399"
        if not (pos or neg):
            cards.append(card(item.title(), "—", "Insufficient evidence", "#fbbf24"))
            continue
        try:
            number = max(0.0, min(100.0, float(value)))
            cards.append(card(item.title(), format_percentage(value), note, tone, number))
        except (TypeError, ValueError):
            cards.append(card(item.title(), "N/A", note, tone))
    grid(cards)

    st.subheader("Confirmed violations")
    for v in violations:
        st.error(f"**{v['category']}**: class `{v['violation_class']}`, {v['count']} detection(s)")
    if not violations:
        st.info("No explicit violation class was detected. This does not certify that the scene is safe.")

    png = BytesIO()
    Image.fromarray(np.ascontiguousarray(annotated)).save(png, format="PNG")
    report = {"image": run["name"], "inference_ms": round(run["ms"]), "safety": safety,
              "detections": detections}
    one, two, _ = st.columns([1, 1, 3])
    one.download_button("Download annotated image", png.getvalue(), "safevision_annotated.png",
                        "image/png", width="stretch")
    two.download_button("Download JSON report", json.dumps(report, indent=2, default=str),
                        "safevision_report.json", "application/json", width="stretch")

    st.subheader(f"Detection details ({result['detection_count']})")
    rows = []
    for d in detections:
        x1, y1, x2, y2 = (round(float(n)) for n in d["bbox"])
        key = stem(d["class_name"])
        kind = ("Violation" if key.startswith("no_") else
                "PPE detected" if key in map(stem, PPE) else "Other")
        rows.append({"Class": d["class_name"], "Category": kind, "Confidence": float(d["confidence"]) * 100,
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True, column_config={
            "Confidence": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
    else:
        st.info("No objects were detected. Try a clearer image with the worker fully visible.")


st.markdown("""<div class="top"><div><div class="brand">🦺 SafeVision AI</div>
<div class="muted">PPE detection and evidence-based safety analysis for workplace images</div></div>
<div class="chip">🟢 Model loaded · YOLO11n</div></div>""", unsafe_allow_html=True)

analyze_tab, eval_tab, about_tab = st.tabs(["Analysis", "Model evaluation", "How to read results"])

def turn_page(step):
    st.session_state["page"] += step


def show_picker():
    mode = st.radio("Image source", ["Test gallery", "Upload image"], horizontal=True, key="mode")
    source, name = None, None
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
                source = next((p for p in files if p.name == st.session_state.get("picked")), None)
                name = source.name if source else None

    started = False
    with panel.container(border=True, key="preview"):
        st.markdown("**Selected image**")
        if source is None:
            st.caption("Select an image to start.")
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
