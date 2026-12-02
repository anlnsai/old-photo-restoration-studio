"""Gradio demo: upload an old photo, choose the stages, compare every step, download the result.

Run locally or on Hugging Face Spaces:  python app/app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import ALL_STAGES, get_default_pipeline, prepare_image  # noqa: E402

NOTICE = ("Output is AI-restored. Colors are a plausible guess, not the true colors, and restored faces "
          "may differ from the real person. Compare with the input before relying on the result.")


def split_editor_value(value):
    """Gradio ImageEditor value -> (photo, painted-damage mask or None). Also accepts a plain PIL image."""
    if value is None or isinstance(value, Image.Image):
        return value, None
    photo = value.get("background")
    if photo is None:
        return None, None
    marked = None
    for layer in value.get("layers") or []:
        if layer is None:
            continue
        alpha = np.array(layer.convert("RGBA"))[..., 3] > 0
        if alpha.shape == (photo.height, photo.width):
            marked = alpha if marked is None else (marked | alpha)
    return photo, marked


def restore(photo, stages: list, face_weight: float, fix_fading: bool = False,
            repair_large_damage: bool = False):
    photo, marked = split_editor_value(photo)
    if photo is None:
        raise gr.Error("Upload a photo first.")
    if not stages:
        raise gr.Error("Tick at least one stage.")
    image = prepare_image(photo)
    if marked is not None and marked.shape != image.shape[:2]:      # e.g. an EXIF-rotated upload
        marked = np.array(Image.fromarray(marked.astype(np.uint8) * 255).resize(image.shape[1::-1], Image.NEAREST)) > 0
    ordered = [s for s in ALL_STAGES if s in stages]
    result = get_default_pipeline().run(image, ordered, face_weight=face_weight, fix_fading=fix_fading,
                                        repair_large_damage=repair_large_damage, marked=marked)

    gallery = [(result["input"], "Input")]
    if result["mask"] is not None:
        gallery.append(((result["mask"] > 0).astype(np.uint8) * 255, "Damage mask"))
    for key, label, stage in (("repaired", "After repair", "repair"), ("colorized", "After colorization", "colorize")):
        if stage in ordered:
            gallery.append((result[key], label))
    gallery.append((result["output"], "Final output"))

    path = Path(tempfile.mkdtemp()) / "restored.png"
    Image.fromarray(result["output"]).save(path)
    return gallery, "\n".join(result["log"]), str(path)


with gr.Blocks(title="Old Photo Restoration Studio") as demo:
    gr.Markdown("# Old Photo Restoration Studio\nDetect damage, repair, colorize and sharpen an old photo. "
                "Every stage is shown side by side.")
    with gr.Row():
        with gr.Column():
            photo = gr.ImageEditor(type="pil", label="Old photo (optional: paint over tears or cracks to make sure they are repaired)",
                                   brush=gr.Brush(colors=["#ff0000"], color_mode="fixed", default_size=12),
                                   eraser=gr.Eraser(), transforms=(), layers=False, sources=("upload", "clipboard"))
            stages = gr.CheckboxGroup(ALL_STAGES, value=list(ALL_STAGES), label="Stages to run")
            fix_fading = gr.Checkbox(value=False, label="Also fix fading on color photos (changes the whole photo; "
                                                       "off = only damaged pixels change)")
            repair_large = gr.Checkbox(value=False, label="Repair every detected region on color photos, also large ones "
                                                          "that do not look like cracks or tears (stains, blotches)")
            face_weight = gr.Slider(0.0, 1.0, value=0.7, step=0.1,
                                    label="Face restoration strength (lower keeps more of the original face)")
            go = gr.Button("Restore", variant="primary")
        with gr.Column():
            gallery = gr.Gallery(label="Stage by stage", columns=2, height=520)
            log = gr.Textbox(label="What ran", lines=6)
            download = gr.File(label="Download result")
    gr.Markdown(NOTICE)
    go.click(restore, [photo, stages, face_weight, fix_fading, repair_large], [gallery, log, download])

if __name__ == "__main__":
    demo.launch()
