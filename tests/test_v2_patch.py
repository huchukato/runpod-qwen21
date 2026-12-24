import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import v2_patch as v2


def _prompt(*nodes):
    return {nid: {"class_type": ct, "inputs": inp} for nid, ct, inp in nodes}


def test_media_targets_bind_exact_nodes():
    prompt = _prompt(
        ("1", "LoadImage", {"image": "old.png"}),
        ("2", "LoadImage", {"image": "old2.png"}),
    )
    bound = v2.apply_media_targets(prompt, {"images": ["2:image"]}, ["new.png"], None, None)
    assert bound == {"images"}
    assert prompt["2"]["inputs"]["image"] == "new.png"
    assert prompt["1"]["inputs"]["image"] == "old.png"  # untouched


def test_media_targets_missing_node_falls_back():
    prompt = _prompt(("1", "LoadImage", {"image": "old.png"}))
    bound = v2.apply_media_targets(prompt, {"images": ["99:image"]}, ["new.png"], None, None)
    assert bound == set()  # caller runs the sequential fallback


def test_media_targets_custom_widget():
    prompt = _prompt(("1", "NGContextImage", {"image": "old.png", "name": "ref1"}))
    bound = v2.apply_media_targets(prompt, {"images": ["1:context_image"]}, ["new.png"], None, None)
    assert bound == {"images"}
    assert prompt["1"]["inputs"]["context_image"] == "new.png"
    assert prompt["1"]["inputs"]["image"] == "old.png"


def test_placeholders_in_string_widgets():
    prompt = _prompt(
        ("1", "SomeNode", {"timeline_data": '{"ref": "{{media:images[1]}}", "v": "{{media:video}}"}'}),
    )
    v2.replace_media_placeholders(prompt, ["a.png", "b.png"], "vid.mp4", None)
    assert prompt["1"]["inputs"]["timeline_data"] == '{"ref": "b.png", "v": "vid.mp4"}'


def test_prune_empty_value_loaders():
    prompt = _prompt(
        ("1", "LoadImage", {"image": "baked.png"}),
        ("2", "LoadImage", {"image": ""}),
        ("3", "LoadVideo", {"video": "baked.mp4"}),
    )
    v2.prune_unfed_loaders(prompt, [], None, None)
    assert "1" in prompt and "3" in prompt  # baked loaders kept by default
    assert "2" not in prompt


def test_prune_aggressive_drops_unfed():
    prompt = _prompt(
        ("1", "LoadImage", {"image": "fed.png"}),
        ("2", "LoadImage", {"image": "unfed.png"}),
        ("3", "Consumer", {"img": ["2", 0]}),
        ("4", "Consumer2", {"img": ["3", 0]}),
    )
    v2.prune_unfed_loaders(prompt, ["fed.png"], None, None, aggressive=True)
    assert "2" not in prompt and "3" not in prompt and "4" not in prompt
    assert "1" in prompt


def test_prune_aggressive_keeps_baked_video_when_none_uploaded():
    prompt = _prompt(
        ("1", "LoadVideo", {"video": "baked.mp4"}),
        ("2", "VHS_LoadVideo", {"video": "baked2.mp4"}),
        ("3", "LoadImage", {"image": "logo.png"}),
    )
    v2.prune_unfed_loaders(prompt, [], None, None, aggressive=True)
    # no video uploaded → video loaders kept; aggressive drops the unfed image loader
    assert "1" in prompt and "2" in prompt and "3" not in prompt


def test_prune_aggressive_drops_unfed_video_when_uploaded():
    prompt = _prompt(
        ("1", "LoadVideo", {"video": "job_0.mp4"}),
        ("2", "VHS_LoadVideo", {"video": "baked.mp4"}),
    )
    v2.prune_unfed_loaders(prompt, [], "job_0.mp4", None, aggressive=True)
    assert "1" in prompt and "2" not in prompt


def test_prune_nodes_cascades():
    prompt = _prompt(
        ("1", "LoadImage", {"image": "fed.png"}),
        ("2", "Consumer", {"img": ["2", 0], "keep": "x"}),
        ("3", "Consumer2", {"img": ["2", 0]}),
    )
    v2.prune_nodes(prompt, ["2"])
    assert "2" not in prompt
    assert "3" not in prompt  # inputs emptied → cascaded
    assert "1" in prompt
    assert prompt["2" if "2" in prompt else "1"]  # sanity


def test_date_tokens():
    prompt = _prompt(("1", "N", {"name": "out_%date:yyyy%%date:MM%%date:dd%"}))
    v2.expand_date_tokens(prompt)
    import re as _re
    assert _re.fullmatch(r"out_\d{4}\d{2}\d{2}", prompt["1"]["inputs"]["name"])


def test_preflight_missing_node():
    prompt = _prompt(("1", "NotInstalledNode", {"x": 1}))
    try:
        v2.preflight_validate(prompt, {"KSampler": {"input": {}}})
        assert False, "should have raised"
    except ValueError as e:
        assert "NotInstalledNode" in str(e)


def test_preflight_missing_model():
    prompt = _prompt(("1", "CheckpointLoaderSimple", {"ckpt_name": "missing.safetensors"}))
    info = {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["a.safetensors"]]}}}}
    try:
        v2.preflight_validate(prompt, info)
        assert False, "should have raised"
    except ValueError as e:
        assert "missing.safetensors" in str(e)


def test_preflight_media_loader_values_skipped():
    prompt = _prompt(("1", "LoadImage", {"image": "job_upload_0.png"}))
    info = {"LoadImage": {"input": {"required": {"image": [["other.png"]]}}}}
    v2.preflight_validate(prompt, info)  # no raise


def test_preflight_placeholder_values_skipped():
    prompt = _prompt(("1", "SomeNode", {"model": "{{media:images[0]}}"}))
    info = {"SomeNode": {"input": {"required": {"model": [["a.safetensors"]]}}}}
    v2.preflight_validate(prompt, info)  # no raise


def test_set_loader_image_state_widgets():
    inp = {"image": "old.png", "LoadImageMiniState": '{"orig_name": "old.png"}',
           "LoadImagePixState": '{"orig_name": "old.png"}'}
    v2.set_loader_image(inp, "new.png")
    assert inp["image"] == "new.png"
    assert json.loads(inp["LoadImageMiniState"])["orig_name"] == "new.png"
    assert json.loads(inp["LoadImagePixState"])["orig_name"] == "new.png"


def _kj_object_info():
    return {"ModelPreviewOverrideKJ": {"input": {"required": {
        "model": ["MODEL"],
        "tiny_vae": [["taeh3.safetensors", "taeltx2_3.safetensors"]],
        "preview_frames": ["INT", {"default": 240}],
        "preview_fps": ["INT", {"default": 6}],
        "max_resolution": ["INT", {"default": 512}],
    }}}}


def _sampler_graph():
    return {
        "10": {"class_type": "UNETLoader", "inputs": {"unet_name": "x.safetensors"}},
        "11": {"class_type": "KSampler", "inputs": {"model": ["10", 0], "seed": 1}},
    }


def test_inject_preview_auto():
    import v2_patch as v2
    out = v2.inject_live_preview(_sampler_graph(), None, _kj_object_info())
    assert "_fh_preview_kj" in out
    assert out["_fh_preview_kj"]["inputs"]["model"] == ["10", 0]
    assert out["_fh_preview_kj"]["inputs"]["tiny_vae"] == "taeh3.safetensors"
    assert out["11"]["inputs"]["model"] == ["_fh_preview_kj", 0]
    assert out["10"]["inputs"]["unet_name"] == "x.safetensors"  # original untouched


def test_inject_preview_disabled():
    import v2_patch as v2
    out = v2.inject_live_preview(_sampler_graph(), {"enabled": False}, _kj_object_info())
    assert "_fh_preview_kj" not in out


def test_inject_preview_no_kj_node_noop():
    import v2_patch as v2
    out = v2.inject_live_preview(_sampler_graph(), None, {"KSampler": {"input": {}}})
    assert "_fh_preview_kj" not in out


def test_inject_preview_ltx_prefers_taeltx():
    import v2_patch as v2
    g = _sampler_graph()
    g["12"] = {"class_type": "LTXVPreprocess", "inputs": {"x": 1}}
    out = v2.inject_live_preview(g, None, _kj_object_info())
    assert out["_fh_preview_kj"]["inputs"]["tiny_vae"] == "taeltx2_3.safetensors"


def test_parse_binary_preview_jpeg():
    import v2_patch as v2
    import struct
    frame = struct.pack(">II", 1, 1) + b"\xff\xd8\xff" + b"e" * 20
    out = v2.parse_comfy_binary_preview(frame)
    assert out is not None and out[0] == frame[8:] and out[1] == "image/jpeg"


def test_parse_binary_preview_garbage():
    import v2_patch as v2
    import struct
    frame = struct.pack(">II", 1, 1) + b"not-an-image........"
    assert v2.parse_comfy_binary_preview(frame) is None


def test_preview_reporter_throttle_and_emit():
    import asyncio
    import v2_patch as v2
    emitted = []
    rep = v2.PreviewReporter(lambda p, force=False: emitted.append(p), min_interval=0.0)

    async def _run():
        rep.submit(b"\xff\xd8\xff" + b"x" * 10, mime_type="image/jpeg", meta={"stage": "sampling", "step": 3, "total_steps": 9})
        await rep.drain()
    asyncio.run(_run())
    assert len(emitted) == 1
    p = emitted[0]
    assert p["preview"]["b64"] is not None
    assert p["step"] == 3 and p["of"] == 9
    assert p["stage"] == "sampling"


def test_preview_reporter_keep_latest():
    import asyncio
    import v2_patch as v2
    emitted = []
    rep = v2.PreviewReporter(lambda p, force=False: emitted.append(p), min_interval=0.0)

    async def _run():
        rep.submit(b"\xff\xd8\xff" + b"a" * 10)
        rep.submit(b"\xff\xd8\xff" + b"b" * 10)
        await rep.drain()
    asyncio.run(_run())
    assert len(emitted) == 1  # keep-latest: only the second frame survives
    assert "Yg==" in emitted[0]["preview"]["b64"]  # b64 of b"b..." frame
