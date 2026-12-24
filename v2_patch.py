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
