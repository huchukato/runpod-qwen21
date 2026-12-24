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
