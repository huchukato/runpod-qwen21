"""V2 media-patching helpers shared across the ForgeHub workers.

Backward-compatible additions to the legacy sequential media assignment:

- ``media_targets``: explicit ``{"images": ["<node_id>:<widget>"], ...}``
  bindings applied before the sequential fallback (which stays the default
  when no targets are sent, so old jobs keep working).
- ``{{media:images[i]}}`` / ``{{media:video}}`` / ``{{media:audio}}``
  placeholders inside any string widget (e.g. a ``timeline_data`` JSON blob).
- ``prune_unfed_loaders``: remove LoadImage/LoadVideo/LoadAudio nodes no
  upload fed, plus the consumers their removal emptied.
- ``preflight_validate``: fail fast — before the prompt is queued — when the
  graph references custom nodes or combo-listed model files the worker does
  not have.
- ``expand_date_tokens``: ``%date:fmt%`` tokens in string widgets.

Stdlib only: every worker imports this beside ``handler.py``.
"""

import asyncio
import base64
import copy
import json
import re
import time
from typing import Any, Callable

MODEL_ASSET_EXTS = (
    ".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin",
    ".gguf", ".onnx", ".engine", ".trt", ".pkl",
)

MODEL_WIDGET_NAMES = frozenset({
    "ckpt_name", "unet_name", "vae_name", "lora_name", "clip_name",
    "clip_name1", "clip_name2", "clip_name3", "clip_name4",
    "control_net_name", "style_model_name", "gligen_name", "upscale_model",
    "model_name", "bbox_detector", "segm_detector", "sam_model",
    "ipadapter_file", "clip_vision_name", "audio_vae_name",
})

_DATE_FIELDS = {
    "d": None, "dd": None, "M": None, "MM": None,
    "h": None, "hh": None, "H": None, "HH": None,
    "m": None, "mm": None, "s": None, "ss": None,
    "yy": None, "yyyy": None,
}


def set_loader_image(inp: dict[str, Any], name: str) -> None:
    """Point a LoadImage-family node (incl. Pixaroma/Mini state widgets) at an upload."""
    inp["image"] = name
    if "LoadImageMiniState" in inp:
        try:
            state = json.loads(inp["LoadImageMiniState"])
            if isinstance(state, dict):
                state["orig_name"] = name
                inp["LoadImageMiniState"] = json.dumps(state)
            else:
                inp["LoadImageMiniState"] = name
        except Exception:
            inp["LoadImageMiniState"] = name
    if "LoadImagePixState" in inp:
        try:
            state = json.loads(inp["LoadImagePixState"])
            state["orig_name"] = name
            inp["LoadImagePixState"] = json.dumps(state)
        except Exception:
            inp.pop("LoadImagePixState", None)


def apply_media_targets(
    prompt: dict[str, Any],
    targets: dict[str, Any] | None,
    images: list[str],
    video_name: str | None,
    audio_name: str | None,
) -> set[str]:
    """Apply explicit ``<node_id>:<widget>`` media bindings.

    Returns the set of kinds that were bound explicitly ("images", "video",
    "audio") so the caller can skip its sequential fallback for those kinds.
    Unresolvable targets (node missing from the graph) are ignored and fall
    through to the sequential path.
    """
    bound: set[str] = set()
    for kind, uploads in (("images", images), ("video", [video_name]), ("audio", [audio_name])):
        want = [t for t in (targets or {}).get(kind) or [] if isinstance(t, str) and t.strip()]
        if not want or not any(uploads):
            continue
        pairs = []
        for t in want:
            node_id, _, widget = t.strip().rpartition(":")
            if node_id in prompt and widget:
                pairs.append((node_id, widget))
        if not pairs:
            continue
        for (node_id, widget), name in zip(pairs, uploads):
            if name is None:
                continue
            inp = prompt[node_id].setdefault("inputs", {})
            if kind == "images" and widget == "image":
                set_loader_image(inp, name)
            else:
                inp[widget] = name
        bound.add(kind)
    return bound


def replace_media_placeholders(
    prompt: dict[str, Any],
    images: list[str],
    video_name: str | None,
    audio_name: str | None,
) -> None:
    """Replace {{media:images[i]}}, {{media:video}}, {{media:audio}} inside string inputs."""
    def _sub(match: re.Match[str]) -> str:
        token = match.group(1)
        if token == "video":
            return video_name or ""
        if token == "audio":
            return audio_name or ""
        m = re.match(r"^images\[(\d+)\]$", token)
        if m:
            idx = int(m.group(1))
            return images[idx] if 0 <= idx < len(images) else ""
        return match.group(0)

    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for k, v in list(inputs.items()):
            if isinstance(v, str) and "{{media:" in v:
                inputs[k] = re.sub(r"\{\{media:([^}]+)\}\}", _sub, v)


def prune_nodes(prompt: dict[str, Any], node_ids: list[str]) -> None:
    """Remove nodes by id and cascade consumers whose inputs became empty."""
    dead = [str(nid) for nid in node_ids if str(nid) in prompt]
    while dead:
        for nid in dead:
            prompt.pop(nid, None)
        emptied = []
        for nid, n in prompt.items():
            if not isinstance(n, dict):
                continue
            inputs = n.get("inputs", {})
            for k in [k for k, v in inputs.items() if isinstance(v, list) and v and v[0] in dead]:
                del inputs[k]
            if not inputs:
                emptied.append(nid)
        dead = emptied


def prune_unfed_loaders(
    prompt: dict[str, Any],
    images: list[str],
    video_name: str | None,
    audio_name: str | None,
    *,
    aggressive: bool = False,
) -> None:
    """Remove LoadImage/LoadVideo/LoadAudio nodes no upload fed, then cascade.

    Default (safe) mode only drops loaders whose media widget is empty —
    baked loaders pointing at real volume files are kept. ``aggressive=True``
    (opt-in via job["prune_unfed_loaders"]) also drops every loader the job's
    uploads did not feed — for graphs whose loaders are all job-supplied.
    """
    uploaded_images = set(images)
    dead: list[str] = []
    for nid, n in prompt.items():
        if not isinstance(n, dict):
            continue
        ct = str(n.get("class_type") or "")
        inp = n.get("inputs", {})
        if "LoadImage" in ct:
            val = inp.get("image")
            if val in ("", None) or (aggressive and val not in uploaded_images):
                dead.append(nid)
        elif "LoadVideo" in ct:
            val = inp.get("file", inp.get("video"))
            if val in ("", None) or (aggressive and video_name is not None and val != video_name):
                dead.append(nid)
        elif "LoadAudio" in ct:
            val = inp.get("audio")
            if val in ("", None) or (aggressive and audio_name is not None and val != audio_name):
                dead.append(nid)
    prune_nodes(prompt, dead)


def expand_date_tokens(prompt: dict[str, Any]) -> dict[str, Any]:
    """Expand %date:fmt% tokens in string widget values."""
    now = time.localtime()
    fields = {
        "d": now.tm_mday, "dd": f"{now.tm_mday:02d}",
        "M": now.tm_mon, "MM": f"{now.tm_mon:02d}",
        "h": now.tm_hour, "hh": f"{now.tm_hour:02d}",
        "H": now.tm_hour, "HH": f"{now.tm_hour:02d}",
        "m": now.tm_min, "mm": f"{now.tm_min:02d}",
        "s": now.tm_sec, "ss": f"{now.tm_sec:02d}",
        "yy": f"{now.tm_year % 100:02d}", "yyyy": now.tm_year,
    }
    for n in prompt.values():
        if not isinstance(n, dict):
            continue
        for k, v in n.get("inputs", {}).items():
            if isinstance(v, str) and "%date:" in v:
                n["inputs"][k] = re.sub(
                    r"%date:([^%]+)%",
                    lambda m: "".join(
                        str(fields.get(t, t))
                        for t in re.findall(r"dd?|MM?|hh?|HH?|mm?|ss?|yyy?y?|.", m.group(1))
                    ),
                    v,
                )
    return prompt


def extract_combo_choices(spec: Any) -> list[str] | None:
    if not isinstance(spec, list) or not spec:
        return None
    if isinstance(spec[0], list):
        return [str(x) for x in spec[0]]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        opts = spec[1].get("options")
        if isinstance(opts, list):
            return [str(x) for x in opts]
    return None


def is_model_asset_combo(widget: str, val: str, choices: list[str]) -> bool:
    if widget in MODEL_WIDGET_NAMES:
        return True
    if val.lower().endswith(MODEL_ASSET_EXTS):
        return True
    return any(c.lower().endswith(MODEL_ASSET_EXTS) for c in choices)


def preflight_validate(
    prompt: dict[str, Any],
    object_info: dict[str, Any],
    prep_status: dict[str, Any] | None = None,
    *,
    check_models: bool = True,
) -> None:
    """Validate that all custom nodes and COMBO-listed models exist in ComfyUI."""
    if not isinstance(object_info, dict) or not object_info:
        return

    missing_nodes: list[str] = []
    for nid, node in prompt.items():
        if not isinstance(node, dict):
            continue
        ct = node.get("class_type")
        if not ct or ct not in object_info:
            label = f"{ct or '<missing>'} (#{nid})"
            if label not in missing_nodes:
                missing_nodes.append(label)

    if missing_nodes:
        raise ValueError(
            f"Worker is not ready — missing custom node(s) in ComfyUI: {', '.join(missing_nodes)}"
        )

    if not check_models:
        return

    missing_models: list[str] = []
    for nid, node in prompt.items():
        if not isinstance(node, dict):
            continue
        ct = str(node.get("class_type") or "")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        spec_entry = object_info.get(ct) or {}
        input_spec = spec_entry.get("input") or {}
        widget_specs: dict[str, Any] = {}
        for section in ("required", "optional"):
            sec_dict = input_spec.get(section)
            if isinstance(sec_dict, dict):
                widget_specs.update(sec_dict)

        is_media_loader = any(tag in ct for tag in ("LoadImage", "LoadVideo", "LoadAudio"))
        for widget, val in inputs.items():
            if not isinstance(val, str) or val == "" or "{{media:" in val:
                continue
            if is_media_loader and widget in (
                "image", "video", "audio", "file", "LoadImageMiniState", "LoadImagePixState",
            ):
                continue
            choices = extract_combo_choices(widget_specs.get(widget))
            if choices is not None and is_model_asset_combo(widget, val, choices) and val not in choices:
                missing_models.append(f"{ct} (#{nid}).{widget}='{val}'")

    if missing_models:
        msg = f"Worker is not ready — missing model(s) or asset(s): {'; '.join(missing_models)}"
        if isinstance(prep_status, dict):
            failed_models = prep_status.get("failed_models") or []
            if failed_models:
                msg += f" | volume prep ({prep_status.get('status')}): failed downloads: {', '.join(failed_models)}"
            elif prep_status.get("error"):
                msg += f" | volume prep ({prep_status.get('status')}): {prep_status['error']}"
        raise ValueError(msg)


def fetch_object_info(http_get: Callable[[str], bytes], timeout: int = 60) -> dict[str, Any]:
    """Fetch and parse /object_info via the worker's HTTP helper."""
    return json.loads(http_get("/object_info"))


def preflight_or_log(prompt: dict[str, Any], http_get: Callable[[str], bytes]) -> None:
    """Run preflight_validate against a fresh /object_info; log-and-skip on fetch failure."""
    try:
        info = fetch_object_info(http_get)
    except Exception as exc:
        print(f"[handler] preflight skipped — /object_info unavailable: {exc}", flush=True)
        return
    preflight_validate(prompt, info)


# --- Live preview (ModelPreviewOverrideKJ injection + frame reporting) --------

def has_valid_media_magic(data: bytes) -> bool:
    if len(data) < 12:
        return False
    if data[:3] == b"\xff\xd8\xff":
        return True  # JPEG
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return True  # PNG
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True  # WebP
    if data[:4] in (b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide"):
        return True  # MP4-family
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return True  # Matroska/WebM
    return False


def detect_media_mime(data: bytes, hint: str | None = None) -> tuple[str, str]:
    """Best-effort (mime_type, media_type) from magic bytes with an optional hint."""
    mime = (hint or "").strip() or None
    if data[:3] == b"\xff\xd8\xff":
        mime = mime or "image/jpeg"
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        mime = mime or "image/png"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = mime or "image/webp"
    elif data[4:8] == b"ftyp" or data[:4] in (b"moov", b"mdat"):
        mime = mime or "video/mp4"
    elif data[:4] == b"\x1a\x45\xdf\xa3":
        mime = mime or "video/webm"
    mime = mime or "application/octet-stream"
    media_type = "video" if mime.startswith("video/") else "image"
    return mime, media_type


def parse_comfy_binary_preview(raw: bytes) -> tuple[bytes, str, str] | None:
    """Parse a ComfyUI binary WS frame (type 1 PREVIEW_IMAGE, type 4 with metadata)."""
    import struct
    if not raw or len(raw) <= 8:
        return None
    ev_type, second = struct.unpack(">II", raw[:8])
    if ev_type == 1:
        img = raw[8:]
        if not has_valid_media_magic(img):
            return None
        hint = {1: "image/jpeg", 2: "image/png", 3: "image/webp"}.get(second)
        return img, *detect_media_mime(img, hint)
    if ev_type == 4:
        meta_end = 8 + second
        if meta_end >= len(raw):
            return None
        try:
            meta = json.loads(raw[8:meta_end].decode("utf-8", errors="replace"))
        except Exception:
            meta = {}
        img = raw[meta_end:]
        if not has_valid_media_magic(img):
            return None
        return img, *detect_media_mime(img, meta.get("mime_type") if isinstance(meta, dict) else None)
    return None


def inject_live_preview(
    prompt: dict[str, Any],
    live_preview_cfg: dict[str, Any] | None,
    object_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """Non-destructively inject ModelPreviewOverrideKJ in-memory when configured or in auto mode.

    Returns a cloned prompt — the job's own graph is untouched. No-op when the
    node class is missing (image workers, KJNodes not installed) or disabled.
    """
    cloned = copy.deepcopy(prompt)
    if isinstance(live_preview_cfg, dict) and live_preview_cfg.get("enabled") is False:
        return cloned
    mode = str((live_preview_cfg or {}).get("mode") or "auto").strip().lower()
    if mode not in ("auto", "video_kj"):
        return cloned
    if not isinstance(object_info, dict) or "ModelPreviewOverrideKJ" not in object_info:
        if mode == "video_kj":
            print("[handler] ModelPreviewOverrideKJ not in object_info — falling back to default preview", flush=True)
        return cloned

    target_id = str((live_preview_cfg or {}).get("target_node_id") or "").strip()
    model_input = str((live_preview_cfg or {}).get("model_input") or "model").strip()

    def _find_model_holder(nid: str) -> tuple[dict[str, Any], str] | None:
        node = cloned.get(nid)
        if not isinstance(node, dict):
            return None
        ins = node.get("inputs")
        if not isinstance(ins, dict):
            return None
        if isinstance(ins.get(model_input), list):
            return ins, model_input
        guider_link = ins.get("guider")
        if isinstance(guider_link, list) and guider_link:
            g_node = cloned.get(str(guider_link[0]))
            if isinstance(g_node, dict) and isinstance(g_node.get("inputs"), dict):
                g_ins = g_node["inputs"]
                if isinstance(g_ins.get("model"), list):
                    return g_ins, "model"
        return None

    holders: list[tuple[dict[str, Any], str]] = []
    if target_id:
        h = _find_model_holder(target_id)
        if h is not None:
            holders.append(h)
    elif mode == "auto":
        seen_holders: set[tuple[int, str]] = set()
        for nid, node in cloned.items():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            if "Sampler" in ct or ct.startswith("KSampler"):
                h = _find_model_holder(str(nid))
                if h is not None:
                    sig = (id(h[0]), h[1])
                    if sig not in seen_holders:
                        seen_holders.add(sig)
                        holders.append(h)
    if not holders:
        return cloned

    grouped: dict[tuple[Any, ...], list[tuple[dict[str, Any], str]]] = {}
    for h_inputs, h_key in holders:
        link = h_inputs[h_key]
        if isinstance(link, list):
            grouped.setdefault(tuple(link), []).append((h_inputs, h_key))
    if not grouped:
        return cloned

    kj_spec = (object_info.get("ModelPreviewOverrideKJ") or {}).get("input") or {}
    kj_inputs: dict[str, Any] = {}
    prompt_blob = json.dumps(cloned).lower()
    preferred_taehv = str((live_preview_cfg or {}).get("taehv_model") or "").strip()
    if not preferred_taehv:
        preferred_taehv = "taeltx2_3.safetensors" if "ltx" in prompt_blob else "taeh3.safetensors"

    all_kj_fields: set[str] = set()
    for sec in ("required", "optional"):
        sec_dict = kj_spec.get(sec)
        if not isinstance(sec_dict, dict):
            continue
        all_kj_fields.update(sec_dict.keys())
        for wname, wspec in sec_dict.items():
            if wname == "model":
                continue
            choices = extract_combo_choices(wspec)
            if choices is not None:
                if preferred_taehv and preferred_taehv in choices:
                    kj_inputs[wname] = preferred_taehv
                else:
                    stem = preferred_taehv.split(".")[0].lower()
                    matched = next((c for c in choices if stem in c.lower()), None)
                    if matched:
                        kj_inputs[wname] = matched
                    elif sec == "required" and choices:
                        kj_inputs[wname] = choices[0]
            elif isinstance(wspec, list) and len(wspec) >= 2 and isinstance(wspec[1], dict) and "default" in wspec[1]:
                kj_inputs[wname] = wspec[1]["default"]

    if not kj_spec and preferred_taehv:
        kj_inputs["taehv_model"] = preferred_taehv
    else:
        if "preview_frames" in kj_inputs:
            kj_inputs["preview_frames"] = int((live_preview_cfg or {}).get("preview_frames") or 240)
        if "preview_fps" in kj_inputs:
            cfg_fps = (live_preview_cfg or {}).get("preview_fps")
            if cfg_fps:
                kj_inputs["preview_fps"] = int(cfg_fps)
            elif "ltx" in prompt_blob:
                kj_inputs["preview_fps"] = 16 if "vae" in kj_inputs else 3
            elif any(k in prompt_blob for k in ("minimax", "prism", "h3")):
                kj_inputs["preview_fps"] = 7
            else:
                kj_inputs["preview_fps"] = 6
        if "max_resolution" in kj_inputs:
            kj_inputs["max_resolution"] = int((live_preview_cfg or {}).get("max_resolution") or 512)
        if "jpeg_quality" in kj_inputs:
            kj_inputs["jpeg_quality"] = 75
        if "suppress_default_preview" in kj_inputs:
            kj_inputs["suppress_default_preview"] = True
    print(
        f"[handler] injected ModelPreviewOverrideKJ (preview_frames={kj_inputs.get('preview_frames')}, "
        f"preview_fps={kj_inputs.get('preview_fps')}, taehv={preferred_taehv})",
        flush=True,
    )

    for idx, (link_tuple, group_holders) in enumerate(grouped.items(), start=1):
        node_inputs = dict(kj_inputs)
        node_inputs["model"] = list(link_tuple)
        override_id = "_fh_preview_kj" if idx == 1 else f"_fh_preview_kj_{idx}"
        cloned[override_id] = {
            "class_type": "ModelPreviewOverrideKJ",
            "inputs": node_inputs,
        }
        for h_inputs, h_key in group_holders:
            h_inputs[h_key] = [override_id, 0]
    return cloned


class PreviewReporter:
    """Keep-latest (size 1) throttled preview reporter with a 512 KB inline/offload cutoff.

    ``emit(payload, force=True)`` pushes a RunPod progress update; ``emit_file``
    offloads oversized frames (returns {"url": ...} or {"b64": ...}).
    """

    def __init__(self, emit: Callable[..., Any], emit_file: Callable[..., Any] | None = None,
                 *, inline_max: int = 512 * 1024, min_interval: float = 1.0) -> None:
        self.emit = emit
        self.emit_file = emit_file
        self.inline_max = inline_max
        self.min_interval = min_interval
        self.seq = 0
        self._latest: tuple[bytes, str, str, dict[str, Any]] | None = None
        self._last_flush = 0.0
        self._task: asyncio.Task | None = None

    def submit(self, data: bytes, mime_type: str = "image/jpeg",
               media_type: str = "image", meta: dict[str, Any] | None = None) -> None:
        if not data:
            return
        self._latest = (data, mime_type, media_type, dict(meta or {}))
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._flush_loop())

    async def _flush_loop(self) -> None:
        while self._latest is not None:
            wait = self.min_interval - (time.time() - self._last_flush)
            if wait > 0:
                await asyncio.sleep(wait)
            item = self._latest
            self._latest = None
            if item is None:
                break
            data, mime_type, media_type, meta = item
            self.seq += 1
            seq = self.seq
            ext = ("mp4" if "mp4" in mime_type else "webm" if "webm" in mime_type
                   else "webp" if "webp" in mime_type else "png" if "png" in mime_type else "jpg")
            preview_obj: dict[str, Any] = {
                "seq": seq, "media_type": media_type, "mime_type": mime_type,
                "b64": None, "url": None, "updated_at": time.time(),
            }
            if len(data) <= self.inline_max:
                preview_obj["b64"] = base64.b64encode(data).decode()
            elif self.emit_file is not None:
                emitted = await asyncio.to_thread(self.emit_file, f"preview_{seq}.{ext}", data)
                if emitted.get("url"):
                    preview_obj["url"] = emitted["url"]
                elif emitted.get("b64"):
                    preview_obj["b64"] = emitted["b64"]
            payload = {
                "stage": meta.get("stage", "sampling"),
                "node_id": meta.get("node_id"),
                "node_type": meta.get("node_type"),
                "step": meta.get("step"),
                "of": meta.get("total_steps"),
                "pct": meta.get("progress_pct"),
                "message": meta.get("message") or "Preview",
                "preview": preview_obj,
            }
            self.emit(payload, force=True)
            self._last_flush = time.time()

    async def drain(self) -> None:
        if self._task is not None and not self._task.done():
            await self._task
