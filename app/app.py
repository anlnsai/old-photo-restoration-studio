"""Gradio app: upload an old photo, restore it, compare before and after, download the result.

Run locally:  python app/app.py        (Colab: add  --share  for a public link)
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _patch_gradio_uploads() -> None:
    """Work around Gradio cache-overwrite collisions on Windows and silence aborted-upload tracebacks."""
    from gradio import route_utils as gr_route_utils
    from gradio import routes as gr_routes
    from starlette.formparsers import MultiPartException
    from starlette.requests import ClientDisconnect

    if getattr(gr_route_utils.move_uploaded_files_to_cache, "_win_safe", False):
        return

    orig_parse = gr_route_utils.GradioMultiPartParser.parse

    async def _safe_parse(self):
        try:
            return await orig_parse(self)
        except ClientDisconnect as exc:
            for f in getattr(self, "_files_to_close_on_error", ()):
                try:
                    f.close()
                except OSError:
                    pass
                _unlink_quiet(Path(f.name))
            raise MultiPartException("Upload cancelled by client.") from exc

    def _safe_move_uploaded_files_to_cache(files: list[str], destinations: list[str]) -> None:
        for src, dst in zip(files, destinations, strict=False):
            src_path, dst_path = Path(src), Path(dst)
            if dst_path.exists() and src_path.exists():
                try:
                    if dst_path.stat().st_size == src_path.stat().st_size:
                        # Content-addressed cache (<sha>/<name>) already has identical bytes; avoid overwriting an active Windows handle.
                        _unlink_quiet(src_path)
                        continue
                except OSError:
                    pass
            try:
                os.replace(src, dst)
            except OSError:
                try:
                    shutil.move(src, dst)
                except PermissionError:
                    if dst_path.exists():
                        _unlink_quiet(src_path)
                    else:
                        raise

    _safe_move_uploaded_files_to_cache._win_safe = True  # type: ignore[attr-defined]
    gr_route_utils.GradioMultiPartParser.parse = _safe_parse  # type: ignore[method-assign]
    gr_route_utils.move_uploaded_files_to_cache = _safe_move_uploaded_files_to_cache
    gr_routes.move_uploaded_files_to_cache = _safe_move_uploaded_files_to_cache


_patch_gradio_uploads()

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from pipeline import ALL_STAGES, get_default_pipeline, prepare_image  # noqa: E402

STAGE_CHOICES = [("Detect damage", "detect"), ("Repair", "repair"), ("Colorize", "colorize"), ("Enhance 4×", "enhance")]
STEP_LABELS = {"input": "Original", "mask": "Detected damage", "repaired": "Repaired", "colorized": "Colorized",
               "output": "Final"}
EXAMPLES = sorted(str(p) for p in (APP_DIR / "examples").glob("*.png"))

NOTICE = ("Results are AI-generated. Colors are a plausible guess, not the true colors, and restored faces may "
          "differ from the real person.")


# --------------------------------------------------------------------------- logic
def painted_mask(editor_value, photo):
    """Damage painted in the "Mark damage" editor -> boolean mask at the photo's size, or None."""
    if not isinstance(editor_value, dict) or photo is None:
        return None
    marked = None
    for layer in editor_value.get("layers") or []:
        if layer is None:
            continue
        alpha = np.array(layer.convert("RGBA"))[..., 3] > 0
        if alpha.any():
            marked = alpha if marked is None else (marked | alpha)
    if marked is None:
        return None
    if marked.shape != (photo.height, photo.width):
        marked = np.array(Image.fromarray(marked.astype(np.uint8) * 255).resize(photo.size, Image.NEAREST)) > 0
    return marked


def to_editor(photo):
    """A new photo goes into the "Mark damage" editor as its background, with nothing painted yet."""
    return None if photo is None else {"background": photo, "layers": [], "composite": None}


def sync_marks_on_photo(photo, is_open: bool, is_synced: bool):
    """Sync the damage editor only when open; clear stale strokes when a new photo arrives."""
    if is_open:
        return to_editor(photo), photo is not None
    if is_synced:
        return None, False
    return gr.skip(), False


def sync_marks_on_expand(photo, is_synced: bool):
    """Populate the damage editor on expand without wiping strokes already drawn for this photo."""
    if not is_synced and photo is not None:
        return True, True, to_editor(photo)
    return True, is_synced, gr.skip()


def damage_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The photo, dimmed, with the detected or painted damage in red."""
    out = (image.astype(np.float32) * 0.55).astype(np.uint8)
    out[mask > 0] = (235, 64, 52)
    return out


def format_log(lines: list) -> str:
    """Pipeline log -> short Markdown list, one line per stage."""
    rows = []
    for line in lines:
        stage, _, text = line.partition(":")
        rows.append(f"- **{stage.strip().capitalize()}**: {text.strip()}" if text else f"- {line}")
    return "\n".join(rows)


def models_table() -> str:
    """HTML table of the models the pipeline loaded (stage, model, weights)."""
    models = getattr(get_default_pipeline(), "models", [])
    if not models:
        return "<p class='muted'>No model loaded.</p>"
    rows = "".join(f"<tr><td class='stage'>{s}</td><td>{m}</td><td><code>{w}</code></td></tr>" for s, m, w in models)
    return f"<table class='models'><thead><tr><th>Stage</th><th>Model</th><th>Weights</th></tr></thead><tbody>{rows}</tbody></table>"


# Live progress. The pipeline reports when each stage starts; within a stage the bar moves by the time that
# stage is expected to take (seconds per megapixel, learned from the previous runs), and stops at 95% of the
# stage until it really finishes, so it never runs ahead of the work.
STAGE_VERBS = {"detect": "Detecting damage", "repair": "Repairing", "colorize": "Colorizing", "enhance": "Enhancing 4×"}
SEC_PER_MP = {"detect": 0.1, "repair": 0.6, "colorize": 1.8, "enhance": 4.0}     # first guess, then measured


def progress_html(pct: float, title: str, sub: str = "", done: bool = False) -> str:
    return (f"<div class='prog{' done' if done else ''}'><div class='prog-top'><span>{title}</span>"
            f"<span class='prog-pct'>{pct:.0f}%</span></div><div class='prog-track'>"
            f"<div class='prog-fill' style='width:{pct:.1f}%'></div></div><div class='prog-sub'>{sub}</div></div>")


def run_with_progress(image, ordered, **kwargs):
    """Run the pipeline in a worker thread; yield (percent, title, subtitle) while it works, then the result."""
    mp = image.shape[0] * image.shape[1] / 1e6
    expected = {s: max(SEC_PER_MP[s] * mp, 0.05) for s in ordered}
    total = sum(expected.values())
    state = {"stage": None, "t": time.perf_counter(), "times": {}, "result": None, "error": None}

    def on_stage(name):
        now = time.perf_counter()
        if state["stage"] is not None:
            state["times"][state["stage"]] = now - state["t"]
        state["stage"], state["t"] = name, now

    def work():
        try:
            state["result"] = get_default_pipeline().run(image, ordered, on_stage=on_stage, **kwargs)
        except Exception as e:                       # shown to the user after the loop
            state["error"] = e

    start = time.perf_counter()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    while worker.is_alive():
        stage = state["stage"]
        if stage in expected:
            before = sum(expected[s] for s in ordered[:ordered.index(stage)])
            inside = min(time.perf_counter() - state["t"], 0.95 * expected[stage])
            pct = 100 * (before + inside) / total
            title = f"{STAGE_VERBS[stage]}…"
            sub = f"Step {ordered.index(stage) + 1} of {len(ordered)} · {time.perf_counter() - start:.1f} s"
        else:
            pct, title, sub = 0.0, "Starting…", ""
        yield min(pct, 99.0), title, sub
        time.sleep(0.2)
    worker.join()
    if state["error"] is not None:
        raise gr.Error(f"Restoration failed: {state['error']}")
    for name, sec in state["times"].items():           # learn how long each stage takes on this machine
        if name in SEC_PER_MP and mp > 0:
            SEC_PER_MP[name] = 0.5 * SEC_PER_MP[name] + 0.5 * sec / mp
    yield state["result"], time.perf_counter() - start


def restore(photo, marks, stages: list, face_weight: float, fix_fading: bool = False, repair_large_damage: bool = False):
    """Generator: yields live progress for the bar under the button, then the results."""
    if photo is None:
        raise gr.Error("Upload a photo first.")
    if not stages:
        raise gr.Error("Choose at least one step.")
    marked = painted_mask(marks, photo)
    image = prepare_image(photo)
    if marked is not None and marked.shape != image.shape[:2]:      # e.g. an EXIF-rotated upload
        marked = np.array(Image.fromarray(marked.astype(np.uint8) * 255).resize(image.shape[1::-1], Image.NEAREST)) > 0
    ordered = [s for s in ALL_STAGES if s in stages]
    keep = (gr.skip(),) * 4
    yield (gr.HTML(progress_html(0, "Starting…"), visible=True),) + keep
    for update in run_with_progress(image, ordered, face_weight=face_weight, fix_fading=fix_fading,
                                    repair_large_damage=repair_large_damage, marked=marked):
        if isinstance(update[0], dict):
            result, seconds = update
            break
        yield (progress_html(*update),) + keep
    # The 4x images take a few seconds to reach the browser (more over a share link); say so instead of a stuck bar.
    yield (progress_html(99, "Preparing the result…", f"Restored in {seconds:.1f} s · sending the full-resolution images"),) + keep

    # Before / after at the same size (the enhanced output is 4x larger).
    out = result["output"]
    before = np.array(Image.fromarray(result["input"]).resize(out.shape[1::-1], Image.BICUBIC))

    steps = [(result["input"], STEP_LABELS["input"])]
    if result["mask"] is not None:
        steps.append((damage_overlay(result["input"], result["mask"]), STEP_LABELS["mask"]))
    for key, stage in (("repaired", "repair"), ("colorized", "colorize")):
        if stage in ordered:
            steps.append((result[key], STEP_LABELS[key]))
    steps.append((out, STEP_LABELS["output"]))

    path = Path(tempfile.mkdtemp()) / "restored.png"
    Image.fromarray(out).save(path)
    h, w = out.shape[:2]
    summary = f"**{w} × {h} px** · steps: {', '.join(lbl for lbl, v in STAGE_CHOICES if v in ordered)}"
    done = progress_html(100, "Done", f"{len(ordered)} step{'s' if len(ordered) > 1 else ''} in {seconds:.1f} s", done=True)
    yield done, (before, out), steps, summary + "\n\n" + format_log(result["log"]), gr.DownloadButton(value=str(path), visible=True)


# --------------------------------------------------------------------------- look
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral, secondary_hue=gr.themes.colors.neutral, neutral_hue=gr.themes.colors.zinc,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_md, spacing_size=gr.themes.sizes.spacing_md,
).set(
    body_background_fill="#fafafa", body_background_fill_dark="#09090b",
    block_background_fill="#ffffff", block_background_fill_dark="#111113",
    block_border_width="1px", block_border_color="#e4e4e7", block_border_color_dark="#27272a",
    block_shadow="none", block_label_text_weight="500",
    button_primary_background_fill="#18181b", button_primary_background_fill_hover="#3f3f46",
    button_primary_text_color="#ffffff",
    button_primary_background_fill_dark="#fafafa", button_primary_background_fill_hover_dark="#d4d4d8",
    button_primary_text_color_dark="#09090b",
)

CSS = """
.gradio-container { max-width: 1240px !important; width: 100% !important; margin: 0 auto !important; }
#hero { padding: 28px 4px 8px; }
#hero h1 { font-size: 30px; font-weight: 650; letter-spacing: -0.02em; margin: 0 0 6px; }
#hero p { color: #71717a; font-size: 15px; margin: 0; max-width: 760px; }
.dark #hero p { color: #a1a1aa; }
.pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; }
.pill { font-size: 12px; padding: 3px 10px; border-radius: 999px; border: 1px solid var(--block-border-color);
        color: var(--body-text-color-subdued); background: var(--block-background-fill); }
.step-n { font-variant-numeric: tabular-nums; color: var(--body-text-color-subdued); margin-right: 4px; }
#restore-btn { height: 46px; font-size: 15px; font-weight: 600; }
#notice { font-size: 12.5px; color: var(--body-text-color-subdued); text-align: center; padding: 18px 0 6px; }
table.models { width: 100% !important; border-collapse: collapse !important; border: none !important; font-size: 13.5px; table-layout: fixed; }
table.models th, table.models td { border: none !important; border-bottom: 1px solid var(--block-border-color) !important;
  padding: 9px 10px !important; text-align: left; vertical-align: top; background: none !important; }
table.models th { font-weight: 600; }
table.models th:nth-child(1) { width: 18%; } table.models th:nth-child(2) { width: 44%; }
table.models tr:last-child td { border-bottom: none !important; }
table.models td.stage { color: #71717a; }
table.models code { font-size: 12px; background: none !important; padding: 0; word-break: break-all; }
#hero-row { align-items: flex-start; }
#theme-btn { margin-top: 30px; font-size: 13px; }
#marks-hint { font-size: 12.5px; color: #71717a; margin: 0 2px 6px; }
#progress, #progress > div, #progress .prose { padding: 0 !important; margin: 0 !important; }
#progress .wrap, #progress .progress-text, #progress .eta-bar, #progress .meta-text { display: none !important; }  /* Gradio's own timer */
.prog { padding: 12px 14px 10px; border: 1px solid var(--block-border-color); border-radius: 10px; background: var(--block-background-fill); }
.prog-top { display: flex; justify-content: space-between; font-size: 13.5px; font-weight: 550; margin-bottom: 8px; }
.prog-pct { font-variant-numeric: tabular-nums; color: var(--body-text-color-subdued); font-weight: 500; }
.prog-track { height: 6px; border-radius: 999px; background: var(--border-color-primary, #e4e4e7); overflow: hidden; }
.prog-fill { height: 100%; border-radius: 999px; background: var(--button-primary-background-fill);
             transition: width 0.25s linear; position: relative; overflow: hidden; }
.prog:not(.done) .prog-fill::after { content: ""; position: absolute; inset: 0;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.45), transparent); animation: prog-shine 1.2s linear infinite; }
.dark .prog:not(.done) .prog-fill::after { background: linear-gradient(90deg, transparent, rgba(0,0,0,.35), transparent); }
@keyframes prog-shine { from { transform: translateX(-100%); } to { transform: translateX(100%); } }
.prog-sub { font-size: 12px; color: var(--body-text-color-subdued); margin-top: 7px; min-height: 14px; font-variant-numeric: tabular-nums; }
.prog.done .prog-fill { background: #16a34a; }
footer { display: none !important; }
"""

# Light / dark switch: Gradio marks dark mode with the "dark" class on <body>; the choice is remembered in the browser.
THEME_TOGGLE_JS = """() => {
  const dark = !document.body.classList.contains('dark');
  document.body.classList.toggle('dark', dark);
  try { localStorage.setItem('ops-theme', dark ? 'dark' : 'light'); } catch (e) {}
  const b = document.querySelector('#theme-btn'); if (b) b.textContent = dark ? '☀ Light' : '☾ Dark';
}"""
THEME_INIT_JS = """() => {
  let t = null; try { t = localStorage.getItem('ops-theme'); } catch (e) {}
  if (t) document.body.classList.toggle('dark', t === 'dark');
  const set = () => { const b = document.querySelector('#theme-btn');
    if (b) b.textContent = document.body.classList.contains('dark') ? '☀ Light' : '☾ Dark'; else setTimeout(set, 100); };
  set();
}"""

HERO = """
<div id="hero">
  <h1>Old Photo Restoration Studio</h1>
  <p>Upload a scratched, torn or faded photo. It is repaired, colorized and sharpened, and every step is shown.</p>
  <div class="pills">
    <span class="pill"><span class="step-n">1</span>Detect damage · U-Net</span>
    <span class="pill"><span class="step-n">2</span>Repair · tone network + LaMa</span>
    <span class="pill"><span class="step-n">3</span>Colorize · DDColor</span>
    <span class="pill"><span class="step-n">4</span>Enhance · Real-ESRGAN + GFPGAN</span>
  </div>
</div>
"""


# --------------------------------------------------------------------------- layout
with gr.Blocks(title="Old Photo Restoration Studio", fill_width=True) as demo:
    with gr.Row(elem_id="hero-row"):
        gr.HTML(HERO)
        theme_btn = gr.Button("☾ Dark", elem_id="theme-btn", size="sm", variant="secondary", scale=0, min_width=96)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=340):
            photo = gr.Image(type="pil", label="Photo", height=420, sources=["upload", "clipboard"],
                             placeholder="Drop a photo here or click to upload")
            mark_open = gr.State(False)
            marks_synced = gr.State(False)
            with gr.Accordion("Mark damage (optional)", open=False) as mark_accordion:
                gr.HTML("<div id='marks-hint'>Paint over tears or cracks; whatever you paint is always repaired. "
                        "To use a different photo, replace it in the box above.</div>")
                marks = gr.ImageEditor(type="pil", show_label=False, height=420, sources=(), transforms=(), layers=False,
                                       brush=gr.Brush(colors=["#eb4034"], color_mode="fixed", default_size=14),
                                       eraser=gr.Eraser())
            go = gr.Button("Restore photo", variant="primary", elem_id="restore-btn")
            progress = gr.HTML(visible=False, elem_id="progress")
            with gr.Accordion("Settings", open=False):
                stages = gr.CheckboxGroup(STAGE_CHOICES, value=list(ALL_STAGES), label="Steps")
                face_weight = gr.Slider(0.0, 1.0, value=0.7, step=0.1, label="Face restoration strength",
                                        info="Lower keeps more of the original face.")
                fix_fading = gr.Checkbox(value=False, label="Fix fading on color photos",
                                         info="Changes the whole photo. Off: only damaged pixels change.")
                repair_large = gr.Checkbox(value=False, label="Repair large detected regions on color photos",
                                           info="Also stains and blotches. Painted damage is always repaired.")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=photo, label="Try an example", examples_per_page=12)
        with gr.Column(scale=7, min_width=420):
            with gr.Tabs():
                with gr.Tab("Before / after"):
                    compare = gr.ImageSlider(label="Drag to compare", height=560, show_label=False,
                                             buttons=["fullscreen"], interactive=False)
                with gr.Tab("Every step"):
                    gallery = gr.Gallery(show_label=False, columns=3, height=560, object_fit="contain",
                                         buttons=["fullscreen"])
                with gr.Tab("Details"):
                    details = gr.Markdown("Restore a photo to see what each step did.")
                    with gr.Accordion("Models", open=False):
                        models_md = gr.HTML()
            download = gr.DownloadButton("Download full resolution", visible=False, variant="secondary")
    gr.HTML(f'<div id="notice">{NOTICE}<br>AAI-521 · University of San Diego · '
            "Diaesh Antony, Ashok Bhairwal, Sai Krishna Akula</div>")

    photo.change(sync_marks_on_photo, [photo, mark_open, marks_synced], [marks, marks_synced], show_progress="hidden")
    mark_accordion.expand(sync_marks_on_expand, [photo, marks_synced], [mark_open, marks_synced, marks], show_progress="hidden")
    mark_accordion.collapse(lambda: False, None, mark_open, show_progress="hidden", queue=False)
    theme_btn.click(None, None, None, js=THEME_TOGGLE_JS)
    # While a photo is being restored the button says so and a live progress bar sits under it; the result area is not covered.
    go.click(lambda: (gr.Button("Restoring…", interactive=False), gr.HTML(progress_html(0, "Starting…"), visible=True)),
             None, [go, progress], show_progress="hidden", queue=False) \
      .then(restore, [photo, marks, stages, face_weight, fix_fading, repair_large],
            [progress, compare, gallery, details, download], show_progress="hidden") \
      .then(lambda: gr.Button("Restore photo", interactive=True), None, go, show_progress="hidden", queue=False)
    demo.load(models_table, None, models_md)


if __name__ == "__main__":
    get_default_pipeline()                       # load the models before the first visitor arrives
    demo.launch(theme=THEME, css=CSS, js=THEME_INIT_JS, share="--share" in sys.argv)
