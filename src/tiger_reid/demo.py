"""Local gallery demo. SQLite stores images and normalized embeddings atomically."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import threading

import numpy as np
from PIL import Image, ImageOps

PREPROCESS = "rgb-exif-bicubic224-normalize0.5-v1"


def image_data(value):
    """Return RGB image, decoded-pixel identity, and portable PNG bytes."""
    if value is None:
        raise ValueError("Upload a tiger image first.")
    if isinstance(value, Image.Image):
        im = ImageOps.exif_transpose(value).convert("RGB")
    else:
        with Image.open(value) as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
    digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return im, digest, stream.getvalue()


def normalized(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    length = np.linalg.norm(vector)
    if len(vector) != 128 or not np.isfinite(vector).all() or length <= 0:
        raise ValueError("Expected a finite, nonzero 128-dimensional embedding.")
    return np.asarray(vector / length, dtype="<f4")


class Encoder:
    def __init__(self, checkpoint, device="auto"):
        import torch
        from torchvision import transforms as T
        from .model import TigerViT
        from .data import sha256

        self.checkpoint = Path(checkpoint).resolve()
        self.fingerprint = sha256(self.checkpoint)
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "CUDA unavailable. Use --device cpu or your CUDA PyTorch environment."
            )
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if (
            not isinstance(state, dict)
            or not {"model", "config", "manifest_sha256"} <= state.keys()
        ):
            raise ValueError(
                "Use the study's best.pt checkpoint, not a pickled model or last.pt."
            )
        self.manifest_hash = state["manifest_sha256"]
        self.config = state["config"]
        self.model = TigerViT(
            pretrained=False, blocks=self.config["settings"]["blocks"]
        )
        self.model.load_state_dict(state["model"], strict=True)
        self.model.to(self.device).eval()
        self.transform = T.Compose(
            [
                T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )

    def __call__(self, image):
        import torch

        with torch.inference_mode():
            vector = self.model(self.transform(image).unsqueeze(0).to(self.device))
        return normalized(vector[0].cpu().numpy())


class Gallery:
    def __init__(self, path, encoder):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.encoder = encoder
        self.lock = threading.RLock()
        expected = json.dumps(
            {
                "schema": 1,
                "checkpoint": encoder.fingerprint,
                "preprocess": PREPROCESS,
                "dimension": 128,
            },
            sort_keys=True,
        )
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            old = db.execute(
                "SELECT value FROM metadata WHERE key='signature'"
            ).fetchone()
            if old and old[0] != expected:
                raise ValueError(
                    "Gallery belongs to another checkpoint/preprocessing version. Use a new --database path and re-import images."
                )
            db.execute(
                "INSERT OR IGNORE INTO metadata VALUES ('signature', ?)", (expected,)
            )
            db.execute("""CREATE TABLE IF NOT EXISTS images (
                id INTEGER PRIMARY KEY, identity TEXT NOT NULL, digest TEXT UNIQUE NOT NULL,
                image BLOB NOT NULL, embedding BLOB NOT NULL, source TEXT NOT NULL)""")

    def connect(self):
        # Context-managed wrapper closes connections on Windows as well as committing.
        from contextlib import contextmanager

        @contextmanager
        def connection():
            db = sqlite3.connect(self.path, timeout=60)
            try:
                with db:
                    yield db
            finally:
                db.close()

        return connection()

    def inventory(self):
        with self.connect() as db:
            return [
                list(row)
                for row in db.execute(
                    "SELECT identity, COUNT(*) FROM images GROUP BY identity ORDER BY identity"
                )
            ]

    @staticmethod
    def valid_id(identity):
        identity = str(identity).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", identity):
            raise ValueError(
                "ID must be 1–64 letters, numbers, underscores or hyphens, starting with a letter/number."
            )
        return identity

    def insert(self, db, identity, value, source):
        identity = self.valid_id(identity)
        im, digest, png = image_data(value)
        old = db.execute(
            "SELECT identity FROM images WHERE digest=?", (digest,)
        ).fetchone()
        if old:
            if old[0] != identity:
                raise ValueError(
                    f"This image already belongs to {old[0]}; resolve the label before adding it."
                )
            return False
        vector = normalized(self.encoder(im))
        db.execute(
            "INSERT INTO images(identity,digest,image,embedding,source) VALUES(?,?,?,?,?)",
            (identity, digest, png, vector.tobytes(), source),
        )
        return True

    def enroll(self, value, identity, mode, confirmed):
        if not confirmed:
            raise ValueError(
                "Confirm that you reviewed the matches and identity before saving."
            )
        identity = self.valid_id(identity)
        with self.lock, self.connect() as db:
            exists = db.execute(
                "SELECT 1 FROM images WHERE identity=?", (identity,)
            ).fetchone()
            if mode == "New tiger" and exists:
                raise ValueError(
                    "That ID already exists. Choose 'Existing tiger' to add a reference."
                )
            if mode == "Existing tiger" and not exists:
                raise ValueError(
                    "That ID does not exist. Refresh the gallery or choose 'New tiger'."
                )
            if mode not in {"New tiger", "Existing tiger"}:
                raise ValueError("Invalid enrollment mode.")
            added = self.insert(db, identity, value, "manual enrollment")
        return (
            f"Saved reference for {identity}."
            if added
            else "This reference is already registered; nothing changed."
        )

    def import_manifest(
        self, manifest_path, root, selection, excluded="", progress=None
    ):
        from .data import load_manifest, sha256

        manifest, root, digest = load_manifest(manifest_path, root)
        if digest != self.encoder.manifest_hash:
            raise ValueError(
                "Manifest differs from the one used by this checkpoint. Restore the original manifest unchanged."
            )
        if selection not in {"train", "test-gallery"}:
            raise ValueError("Select train or test-gallery.")
        omit = {x.strip() for x in excluded.split(",") if x.strip()}
        candidates = [
            r
            for r in manifest["records"]
            if (
                r["split"] == "train"
                if selection == "train"
                else r["split"] == "test" and r["role"] == "gallery"
            )
        ]
        missing = omit - {str(r["identity"]) for r in candidates}
        if missing:
            raise ValueError(
                "Excluded IDs are not in this selection: " + ", ".join(sorted(missing))
            )
        rows = [r for r in candidates if str(r["identity"]) not in omit]
        if not rows:
            raise ValueError("No reference images selected.")
        count = 0
        with self.lock, self.connect() as db:
            # Exclusion must never silently claim an already registered ID is unknown.
            registered = {
                r[0] for r in db.execute("SELECT DISTINCT identity FROM images")
            }
            if omit & registered:
                raise ValueError(
                    "An excluded ID is already registered. Delete it first or use a fresh database."
                )
            for i, row in enumerate(rows):
                if progress:
                    progress(
                        i / len(rows), desc=f"Embedding reference {i + 1}/{len(rows)}"
                    )
                path = root / row["path"]
                if sha256(path) != row["sha256"]:
                    raise ValueError("Reference image changed: " + row["path"])
                count += self.insert(
                    db, str(row["identity"]), path, f"{selection}: {row['path']}"
                )
            if progress:
                progress(1, desc="Gallery ready")
        return f"Imported {count} new references; {len(rows) - count} duplicates skipped. Excluded IDs: {', '.join(sorted(omit)) or 'none'}."

    def identify(self, value, threshold):
        threshold = float(threshold)
        if not np.isfinite(threshold) or not -1 <= threshold <= 1:
            raise ValueError("Threshold must be between -1 and 1.")
        im, digest, _ = image_data(value)
        with self.lock:
            with self.connect() as db:
                rows = db.execute(
                    "SELECT identity,digest,image,embedding FROM images ORDER BY id"
                ).fetchall()
            if not rows:
                raise ValueError(
                    "Gallery is empty. Import references or register a tiger first."
                )
            query = normalized(self.encoder(im))
        scores = np.clip(
            np.stack([np.frombuffer(r[3], dtype="<f4") for r in rows]) @ query, -1, 1
        )
        best = {}
        for row, score in zip(rows, scores):
            if row[0] not in best or score > best[row[0]][0]:
                best[row[0]] = (float(score), row[2])
        top = sorted(best.items(), key=lambda pair: (-pair[1][0], pair[0]))[:3]
        accepted = top[0][1][0] >= threshold
        message = (
            f"Candidate match: {top[0][0]}"
            if accepted
            else "No confident match — possibly an unregistered tiger."
        )
        message += f" | Best cosine: {top[0][1][0]:.4f} | Threshold: {threshold:.3f}."
        message += " Scores are similarities, not probabilities. Threshold is exploratory unless calibrated."
        if any(r[1] == digest for r in rows):
            message += " This exact image is already registered: this is a self-match, not a generalization test."
        table, pictures = [], []
        for rank, (identity, (score, blob)) in enumerate(top, 1):
            table.append([rank, identity, round(score, 4)])
            with Image.open(io.BytesIO(blob)) as reference:
                pictures.append(
                    (reference.copy(), f"#{rank}: {identity} · cosine {score:.4f}")
                )
        return message, table, pictures

    def delete(self, identity, confirmed):
        if not confirmed:
            raise ValueError("Confirm deletion first.")
        with self.lock, self.connect() as db:
            result = db.execute("DELETE FROM images WHERE identity=?", (identity,))
            count = result.rowcount
        return f"Deleted {count} references for {identity}."


# Default "same tiger" cut-offs. Similarity scales differ between losses, so one fixed
# number cannot serve all of them. Derived by analysis/demo_thresholds.py from the test
# tigers: sensible demo defaults, NOT calibrated operating points.
THRESHOLDS = {"triplet_hard": 0.79, "multi_similarity": 0.72, "proxy_anchor": 0.89}
FALLBACK_THRESHOLD = 0.85
LOSS_NAMES = {
    "triplet_hard": "Batch-hard Triplet",
    "multi_similarity": "Multi-Similarity",
    "proxy_anchor": "Proxy Anchor",
}

COLORS = {
    "bg": "#14110e",
    "card": "#1e1a16",
    "raised": "#2a241e",
    "line": "#3b332b",
    "text": "#f5eee6",
    "muted": "#b3a698",
    "accent": "#f28c28",
    "match": "#4cc38a",
}

# No web fonts: the demo must look the same without internet access.
CSS = """
.gradio-container { max-width: 1240px !important; width: 100% !important; margin: auto !important; }
.gradio-container main { width: 100% !important; }
#tt-candidates .grid-wrap { min-height: 0 !important; height: auto !important; max-height: none !important; }
#tt-candidates .thumbnail-item { aspect-ratio: 4 / 3 !important; }
footer { display: none !important; }
.tt-head { padding: 1.2rem 0 1rem; border-bottom: 3px solid transparent;
  border-image: repeating-linear-gradient(105deg, #f28c28 0 22px, #14110e 22px 30px) 3; }
.tt-head h1 { font-size: 2rem; font-weight: 700; margin: 0; color: #f5eee6; }
.tt-head h1 span { color: #f28c28; }
.tt-head p { margin: .25rem 0 .8rem; color: #b3a698; font-size: 1.05rem; }
.tt-chips { display: flex; flex-wrap: wrap; gap: .5rem; }
.tt-chips span { background: #2a241e; color: #f5eee6; border-radius: 6px;
  padding: .2rem .65rem; font-size: .9rem; }
.tt-card { background: #1e1a16; border: 1px solid #3b332b; border-radius: 10px;
  padding: 1.2rem 1.4rem; min-height: 19rem; color: #f5eee6; }
.tt-card.empty { display: flex; align-items: center; justify-content: center;
  text-align: center; color: #b3a698; font-size: 1.05rem; }
.tt-card.match { border-color: #4cc38a; }
.tt-card.unknown { border-color: #f28c28; }
.tt-verdict { font-size: 1.05rem; font-weight: 600; }
.match .tt-verdict { color: #4cc38a; }
.unknown .tt-verdict { color: #f28c28; }
.tt-name { font-size: 2.3rem; font-weight: 700; line-height: 1.15; margin: .1rem 0 .3rem;
  overflow-wrap: anywhere; }
.tt-sub { color: #b3a698; margin-bottom: 1.1rem; }
.tt-row { display: grid; grid-template-columns: minmax(5rem, 8rem) 1fr 3.4rem; gap: .8rem;
  align-items: center; margin: .55rem 0; }
.tt-row b { overflow-wrap: anywhere; font-weight: 600; }
.tt-row em { font-style: normal; text-align: right; font-variant-numeric: tabular-nums; }
.tt-bar { position: relative; height: 14px; background: #2a241e; border-radius: 4px; }
.tt-bar i { display: block; height: 100%; border-radius: 4px; background: #7d7062; }
.tt-row.top .tt-bar i { background: #f28c28; }
.match .tt-row.top .tt-bar i { background: #4cc38a; }
.tt-bar u { position: absolute; top: -4px; bottom: -4px; width: 2px; background: #f5eee6; }
.tt-key { color: #b3a698; font-size: .88rem; margin-top: .7rem; }
.tt-note { margin-top: .9rem; padding: .6rem .8rem; border-radius: 6px; background: #2a241e; }
"""


def dark_theme(gr):
    """One fixed palette in both light and dark browser modes."""
    c = COLORS
    values = {
        "body_background_fill": c["bg"],
        "body_text_color": c["text"],
        "body_text_color_subdued": c["muted"],
        "background_fill_primary": c["card"],
        "background_fill_secondary": c["raised"],
        "block_background_fill": c["card"],
        "block_border_color": c["line"],
        "block_label_background_fill": c["raised"],
        "block_label_text_color": c["text"],
        "block_title_text_color": c["text"],
        "block_info_text_color": c["muted"],
        "border_color_primary": c["line"],
        "border_color_accent": c["accent"],
        "color_accent_soft": c["raised"],
        "input_background_fill": c["raised"],
        "input_border_color": c["line"],
        "input_placeholder_color": c["muted"],
        "button_primary_background_fill": c["accent"],
        "button_primary_background_fill_hover": "#ffa24a",
        "button_primary_text_color": c["bg"],
        "button_secondary_background_fill": c["raised"],
        "button_secondary_background_fill_hover": c["line"],
        "button_secondary_text_color": c["text"],
        "checkbox_background_color": c["raised"],
        "checkbox_background_color_selected": c["accent"],
        "checkbox_border_color": c["muted"],
        "checkbox_label_background_fill": c["raised"],
        "checkbox_label_text_color": c["text"],
        "table_even_background_fill": c["card"],
        "table_odd_background_fill": c["raised"],
        "table_text_color": c["text"],
        "slider_color": c["accent"],
    }
    theme = gr.themes.Base(
        primary_hue="orange",
        neutral_hue="stone",
        font=["Segoe UI", "system-ui", "sans-serif"],
        font_mono=["Consolas", "monospace"],
    )
    return theme.set(**values, **{f"{k}_dark": v for k, v in values.items()})


def default_threshold(encoder):
    return THRESHOLDS.get(encoder.config.get("loss"), FALLBACK_THRESHOLD)


def result_card(result, threshold):
    """Verdict, top-three score bars and (when known) the ground truth, as HTML."""
    import html

    if not result:
        return (
            '<div class="tt-card empty">Choose a photo, then press '
            "Identify tiger.</div>"
        )
    rows, truth = result["rows"], result["truth"]
    best, score = rows[0][1], rows[0][2]
    accepted = score >= threshold
    if accepted:
        verdict, name = "Match found", f"Tiger {best}"
        sub = "The closest registered tiger is above the match threshold."
    else:
        verdict, name = "No confident match", "Possibly a new tiger"
        sub = f"The closest registered tiger is {best}, but it is below the threshold."
    bars = "".join(
        f'<div class="tt-row{" top" if rank == 1 else ""}"><b>{html.escape(identity)}</b>'
        f'<div class="tt-bar"><i style="width:{100 * min(1, max(0, value)):.1f}%"></i>'
        f'<u style="left:{100 * min(1, max(0, threshold)):.1f}%"></u></div>'
        f"<em>{value:.3f}</em></div>"
        for rank, identity, value in rows
    )
    notes = ""
    if truth is not None and not result["self_match"]:
        if not result["checkable"]:
            said = "Cannot be checked: the gallery contains tigers under your own names."
        elif result["registered"]:
            right = accepted and best == truth
            said = (
                "Correct."
                if right
                else "Wrong tiger."
                if accepted
                else "Missed: this tiger is registered."
                + (" It was the top candidate." if best == truth else "")
            )
        else:
            said = (
                "Wrong: this tiger is not registered."
                if accepted
                else "Correct: this tiger is not registered."
            )
        notes += (
            f'<div class="tt-note"><b>{said}</b> '
            f"Dataset label: tiger {html.escape(truth)}.</div>"
        )
    if result["self_match"]:
        notes += (
            '<div class="tt-note">This exact photo is already a reference, so this '
            "is a self-match and says nothing about accuracy.</div>"
        )
    return (
        f'<div class="tt-card {"match" if accepted else "unknown"}">'
        f'<div class="tt-verdict">{verdict}</div>'
        f'<div class="tt-name">{html.escape(name)}</div>'
        f'<div class="tt-sub">{html.escape(sub)}</div>{bars}'
        f'<div class="tt-key">Cosine similarity, not a probability. '
        f"White line: match threshold ({threshold:.2f}).</div>{notes}</div>"
    )


def load_samples(manifest, prepared):
    """Held-out (validation/test) photos for the sample buttons, and labels by pixel hash.

    Returns empty collections if the experiment files are absent; the demo still works
    with uploaded photos. Training tigers are left out because the model has seen them.
    """
    try:
        records = json.loads(Path(manifest).read_text(encoding="utf-8"))["records"]
    except (OSError, ValueError, KeyError):
        return [], {}
    truth = {r["decoded_sha256"]: str(r["identity"]) for r in records}
    samples = [
        (str(r["identity"]), Path(prepared) / r["path"])
        for r in records
        if r["split"] != "train" and r["role"] == "query"
    ]
    return [s for s in samples if s[1].is_file()], truth


def build_app(gallery, manifest, prepared):
    """Gradio interface over the unmodified TigerViT encoder and SQLite gallery."""
    import random
    from functools import wraps

    import gradio as gr

    encoder = gallery.encoder
    start_threshold = default_threshold(encoder)
    samples, truth_by_digest = load_samples(manifest, prepared)

    def guarded(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except (ValueError, OSError, RuntimeError) as error:
                raise gr.Error(str(error)) from error

        return wrapped

    def header():
        rows = gallery.inventory()
        loss = encoder.config.get("loss", "unknown")
        chips = [
            f"{LOSS_NAMES.get(loss, loss)} model",
            f"{len(rows)} registered tigers",
            f"{sum(n for _, n in rows)} reference photos",
            f"Running on {getattr(encoder, 'device', 'cpu')}".replace("cuda", "GPU"),
        ]
        return (
            '<div class="tt-head"><h1>Tiger<span>Trace</span></h1>'
            "<p>Identifying individual tigers by their stripes</p>"
            '<div class="tt-chips">'
            + "".join(f"<span>{chip}</span>" for chip in chips)
            + "</div></div>"
        )

    def inventory_rows():
        """Numeric IDs in numeric order, then named tigers."""
        return sorted(
            gallery.inventory(),
            key=lambda r: (not r[0].isdigit(), int(r[0]) if r[0].isdigit() else 0, r[0]),
        )

    def refresh():
        rows = inventory_rows()
        return header(), rows, gr.update(choices=[r[0] for r in rows], value=None)

    def pick_sample(registered):
        known = {r[0] for r in gallery.inventory()}
        pool = [path for identity, path in samples if (identity in known) == registered]
        if not pool:
            raise ValueError(
                "No sample photos available. Prepare the ATRW images (see README), "
                "or upload a photo instead."
            )
        with Image.open(random.choice(pool)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")

    def reference_images(identity, limit=12):
        with gallery.lock, gallery.connect() as db:
            blobs = db.execute(
                "SELECT image FROM images WHERE identity=? ORDER BY id LIMIT ?",
                (identity, limit),
            ).fetchall()
        pictures = []
        for (blob,) in blobs:
            with Image.open(io.BytesIO(blob)) as im:
                pictures.append((im.copy(), f"Tiger {identity}"))
        return pictures

    def identify_photo(value, threshold):
        message, rows, pictures = gallery.identify(value, threshold)
        _, digest, _ = image_data(value)
        truth = truth_by_digest.get(digest)
        known = {r[0] for r in gallery.inventory()}
        labels = set(truth_by_digest.values())
        result = {
            "rows": rows,
            "truth": truth,
            "registered": truth in known,
            # A tiger registered under a custom name has no dataset label to compare with.
            "checkable": rows[0][1] in labels and (truth in known or known <= labels),
            "self_match": "self-match" in message,
        }
        candidates = [
            (picture, f"{rank}. Tiger {identity} ({score:.3f})")
            for (picture, _), (rank, identity, score) in zip(pictures, rows)
        ]
        return (
            result,
            result_card(result, threshold),
            candidates,
            reference_images(rows[0][1]),
        )

    def save_reference(value, identity, reviewed):
        identity = gallery.valid_id(identity)
        known = {r[0] for r in gallery.inventory()}
        mode = "Existing tiger" if identity in known else "New tiger"
        return gallery.enroll(value, identity, mode, reviewed), *refresh(), False

    def build_database(source, excluded, progress=gr.Progress()):
        done = gallery.import_manifest(manifest, prepared, source, excluded, progress)
        return done, *refresh()

    def remove_identity(identity, reviewed):
        if not identity:
            raise ValueError("Choose a tiger to delete first.")
        return gallery.delete(identity, reviewed), *refresh(), False

    def batch_identify(directory, threshold, progress=gr.Progress()):
        root = Path(str(directory or "").strip() or "data/test").expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Folder not found: {root}")
        if not gallery.inventory():
            raise ValueError("Gallery is empty; add reference photos first.")
        paths = sorted(
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if not paths:
            raise ValueError(f"No images found in {root}")
        table = []
        for i, file in enumerate(paths):
            progress(i / len(paths), desc=f"Photo {i + 1} of {len(paths)}")
            name = str(file.relative_to(root))
            try:
                _, rows, _ = gallery.identify(file, threshold)
                _, best, score = rows[0]
                verdict = "Match" if score >= threshold else "Possibly new"
                table.append([name, verdict, best, score])
            except (ValueError, OSError, RuntimeError) as error:
                table.append([name, f"Error: {error}", "", None])
        matches = sum(row[1] == "Match" for row in table)
        return f"{len(table)} photos: {matches} matched to a registered tiger.", table

    with gr.Blocks(title="TigerTrace") as app:
        head = gr.HTML(header())
        state = gr.State(None)

        with gr.Tab("Identify"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    # PNG keeps pixels exact, so labels and self-matches can be recognised.
                    query = gr.Image(
                        label="Tiger photo", type="pil", format="png", height=330
                    )
                    with gr.Row():
                        known_btn = gr.Button("Try a registered tiger")
                        new_btn = gr.Button("Try an unknown tiger")
                    identify_btn = gr.Button(
                        "Identify tiger", variant="primary", size="lg"
                    )
                with gr.Column(scale=1):
                    card = gr.HTML(result_card(None, start_threshold))
                    threshold = gr.Slider(
                        0.5,
                        1.0,
                        value=start_threshold,
                        step=0.01,
                        label="Match threshold",
                        info="Higher: fewer false matches, more missed tigers.",
                    )
            candidates = gr.Gallery(
                label="Three closest tigers",
                columns=3,
                height="auto",
                elem_id="tt-candidates",
                object_fit="contain",
                interactive=False,
            )
            with gr.Accordion("All reference photos of the closest tiger", open=False):
                references = gr.Gallery(
                    show_label=False, columns=4, object_fit="contain", interactive=False
                )
            with gr.Accordion("Register this photo", open=False):
                gr.Markdown(
                    "An existing ID gains another reference photo; an unused ID "
                    "creates a new tiger. The model itself is not retrained."
                )
                with gr.Row():
                    tiger_name = gr.Textbox(
                        label="Tiger ID", placeholder="for example tiger_275", scale=3
                    )
                    save_btn = gr.Button("Save to gallery", scale=1)
                save_confirm = gr.Checkbox(
                    label="I checked the photo and confirm this identity."
                )
                save_status = gr.Textbox(label="Status", interactive=False)

        with gr.Tab("Batch"):
            gr.Markdown(
                "Identify every photo in a folder on this computer, using the match "
                "threshold set on the Identify tab."
            )
            with gr.Row():
                batch_dir = gr.Textbox(
                    label="Folder",
                    value=str(samples[0][1].parent) if samples else "data/test",
                    scale=4,
                )
                batch_btn = gr.Button("Identify all", variant="primary", scale=1)
            batch_status = gr.Textbox(label="Summary", interactive=False)
            batch_table = gr.Dataframe(
                headers=["Photo", "Result", "Closest tiger", "Similarity"],
                interactive=False,
            )

        with gr.Tab("Gallery"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Registered tigers")
                    inventory = gr.Dataframe(
                        value=inventory_rows(),
                        headers=["Tiger ID", "Reference photos"],
                        interactive=False,
                    )
                with gr.Column():
                    gr.Markdown("### Import reference photos")
                    source = gr.Radio(
                        [
                            ("Test tigers (never seen in training)", "test-gallery"),
                            ("Training tigers", "train"),
                        ],
                        value="test-gallery",
                        label="Source",
                    )
                    excluded = gr.Textbox(
                        label="Tiger IDs to leave out (optional)",
                        placeholder="for example 268, 271",
                    )
                    build_btn = gr.Button("Import photos", variant="primary")
                    setup_status = gr.Textbox(label="Status", interactive=False)
                    gr.Markdown("### Delete a tiger")
                    deletion = gr.Dropdown(
                        choices=[r[0] for r in inventory_rows()],
                        value=None,
                        label="Tiger ID",
                    )
                    delete_confirm = gr.Checkbox(
                        label="Remove this tiger and all its reference photos."
                    )
                    delete_btn = gr.Button("Delete tiger", variant="stop")
                    delete_status = gr.Textbox(label="Status", interactive=False)

        with gr.Tab("About"):
            gr.Markdown("""### How it works
1. A Vision Transformer (ViT-Base/16), pretrained on ImageNet and kept frozen, reads the photo.
2. A small trained head turns its output into 128 numbers that describe the tiger.
3. Those numbers are compared with every reference photo. Each tiger is scored by its closest photo.
4. If the best score passes the match threshold, the app reports that tiger. Otherwise the tiger may be new.

### Results on 33 tigers never seen in training
| Loss | Right tiger ranked first | Right tiger in top five | mAP |
|---|---:|---:|---:|
| Batch-hard Triplet | 91.3% | 98.3% | 85.1% |
| Multi-Similarity | 91.8% | 98.0% | 85.4% |
| Proxy Anchor | 91.9% | 97.7% | 84.8% |

Means over three training runs of the head-only models. These measure **ranking**, not the match threshold.

### Keep in mind
- Similarity is not a probability of being right.
- The default threshold differs per loss and was set on the test tigers, so it is a demo setting. Even there it misses some registered tigers and accepts some unknown ones.
- The tigers were photographed in zoos (ATRW dataset, CC BY-NC-SA 4.0). A person should confirm every match.
""")

        catalogue = [head, inventory, deletion]
        identify_btn.click(
            guarded(identify_photo),
            [query, threshold],
            [state, card, candidates, references],
        )
        known_btn.click(guarded(lambda: pick_sample(True)), outputs=query)
        new_btn.click(guarded(lambda: pick_sample(False)), outputs=query)
        query.change(
            lambda t: (None, result_card(None, t), [], [], False, ""),
            threshold,
            [state, card, candidates, references, save_confirm, save_status],
        )
        # Moving the slider only re-reads the stored scores; the model is not run again.
        threshold.change(result_card, [state, threshold], card, show_progress="hidden")
        tiger_name.input(lambda: False, outputs=save_confirm)
        save_btn.click(
            guarded(save_reference),
            [query, tiger_name, save_confirm],
            [save_status, *catalogue, save_confirm],
        )
        batch_btn.click(
            guarded(batch_identify), [batch_dir, threshold], [batch_status, batch_table]
        )
        build_btn.click(
            guarded(build_database), [source, excluded], [setup_status, *catalogue]
        )
        delete_btn.click(
            guarded(remove_identity),
            [deletion, delete_confirm],
            [delete_status, *catalogue, delete_confirm],
        )
        deletion.change(lambda: False, outputs=delete_confirm)
    return app.queue(default_concurrency_limit=1)


def main(project_root=None):
    base = Path(project_root or Path.cwd()).resolve()
    parser = argparse.ArgumentParser(
        description="Local Gradio tiger gallery demo (no training)."
    )
    parser.add_argument(
        "--checkpoint",
        # Proxy Anchor is the recommended loss; seed 43 had its best VALIDATION score.
        default="results/experiments/runs_head_only/proxy_anchor_seed43/best.pt",
        help="Path to an existing run's best.pt (default: %(default)s)",
    )
    parser.add_argument(
        "--database", help="Gallery file (default: one per model in artifacts/demo/)"
    )
    parser.add_argument(
        "--manifest",
        help="Default: artifacts/experiment/manifest.json, else the one in results/",
    )
    parser.add_argument("--prepared-root", default="artifacts/prepared/train")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not open a browser window"
    )
    args = parser.parse_args()

    def resolve(value):
        return (base / value).resolve()

    try:
        import gradio as gr
    except ImportError:
        parser.exit(
            1,
            'Install the optional demo dependency: python -m pip install "gradio>=6,<7"\n',
        )
    manifest = resolve(args.manifest or "artifacts/experiment/manifest.json")
    if not args.manifest and not manifest.is_file():
        manifest = resolve("results/experiments/experiment/manifest.json")
    prepared = resolve(args.prepared_root)
    try:
        print("Loading model...")
        encoder = Encoder(resolve(args.checkpoint), args.device)
        database = args.database or (
            f"artifacts/demo/{encoder.config.get('loss', 'model')}"
            f"_{encoder.fingerprint[:8]}.sqlite3"
        )
        gallery = Gallery(resolve(database), encoder)
        if not gallery.inventory() and prepared.is_dir():
            print("First launch: importing the test tigers' reference photos...")
            try:
                print(gallery.import_manifest(manifest, prepared, "test-gallery"))
            except (OSError, ValueError) as error:
                print(f"Skipped automatic import: {error}")
        app = build_app(gallery, manifest, prepared)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Demo startup failed: {error}\n")
    # Local only; return PIL images rather than exposing dataset/checkpoint directories.
    app.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        inbrowser=not args.no_browser,
        theme=dark_theme(gr),
        css=CSS,
    )


if __name__ == "__main__":
    main()
