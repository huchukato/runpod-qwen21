![Image Generation — Qwen 2.1 | Krea 2 | Pony | Anima](https://raw.githubusercontent.com/huchukato/runpod-qwen21/main/media/banner.png)

# Image Generation — ComfyUI Serverless Worker

[![Runpod](https://api.runpod.io/badge/huchukato/runpod-qwen21)](https://get.runpod.io/huchukato-wrk-qwen21?sid1=github)
[![Discord](https://img.shields.io/discord/1578889783093231737?style=for-the-badge&logo=discord&logoColor=white&label=Discord&color=5865F2)](https://discord.gg/kFJ26Hvazm) <a href="https://ko-fi.com/S6S21U9QDE"><img src="https://img.shields.io/badge/Support%20me%20on%20Ko--fi-FF5E5B?style=for-the-badge&logo=kofi&logoColor=white" alt="ko-fi"></a>

A production-ready [Runpod Serverless](https://docs.runpod.io/serverless/overview) worker running **Qwen Image 2.1**, **Krea 2** (official Comfy-Org INT8 ConvRot) and **Anima Base** on ComfyUI — text-to-image and image editing with wildcard prompt expansion, an uncensored Qwen3-VL prompt enhancer, and Pony/Illustrious/Anima workflows.

Built for [ForgeHub](https://github.com/huchukato/ForgeHub), a desktop + self-hosted frontend that drives these workflows — but the endpoint speaks plain Runpod API, so anything can call it.

## Get the app

Deployed the endpoint? Drive it with ForgeHub — workflows, wildcard browsing, job queue and outputs included. Paste your API key and it detects the endpoint by itself.

[![Download ForgeHub](https://raw.githubusercontent.com/huchukato/runpod-qwen21/main/media/forgehub-release.jpeg)](https://github.com/huchukato/ForgeHub/releases/latest)

## Workflows included

| Workflow | Description |
| --- | --- |
| `QwenImage21-Turbo-T2I-Wildcards.json` | Text-to-image, wildcard expansion + QwenVL prompt enhancer, detail LoRA |
| `QwenImage21-Turbo-Edit-Wildcards.json` | Instruction-based image editing (1–2 reference images) — enhancer presets: `QWEN › Storyboard` (storyboard stills from a character sheet) / `QWEN › Edit` |
| `PimpMyPony-HiResFix-Detailer.json` | Pony/Illustrious txt2img — wildcards + TagForge, the visual resolution picker (PonyXL buckets), hires fix + face detailer in bypassable groups |
| `PimpMyAnima-HiResFix-Detailer.json` | Anima Base txt2img — Forge nodes (UNET + Qwen3-0.6B TE + Wan VAE), hires fix + face detailer in bypassable groups, diffusion-model + LoRA pickers |
| `Krea2-Turbo-T2I.json` | Krea 2 Turbo text-to-image — QwenVL enhancer (`KREA › Txt2img`) + optional refine pass |
| `Krea2-Turbo-Edit.json` | Krea 2 instruction edit (1–2 refs: scene + subject) — baked v2 edit LoRA toggle + strength, `KREA › Edit` enhancer, grounded encode resolution |

## Requirements

- **GPU**: 48GB class (`ADA_48_PRO` pool — e.g. RTX 6000 Ada / L40S)
- **Network volume**: ≥80GB attached to the endpoint at `/runpod-volume`. On first boot every worker auto-downloads missing models from `models-manifest.txt` (~73GB — the first cold start takes a while; subsequent workers reuse the volume). Disable with `VOLUME_AUTOPOPULATE=false` if you manage the volume yourself.
- **CUDA**: 13.0+ hosts (image is CUDA 13.0)
- **Max workers = 1**: cold start is heavy (model loads after boot), so one warm worker with jobs queued beats N cold workers — Runpod's deploy default is 3, lower it after deploy (endpoint → Edit).

## Models (auto-provisioned)

| File | Source |
| --- | --- |
| `qwen_image_2.1_turbo_int8_convrot.safetensors` | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) |
| `qwen3-vl-8b-heretic-1.3.0-int8convrot.safetensors` | [craftingmod/Qwen3-VL-8B-Heretic-INT8](https://huggingface.co/craftingmod/Qwen3-VL-8B-Heretic-INT8) |
| `qwen_image_2.1_vae_bf16.safetensors` | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) |
| `elusarcas-qwen2-1-detailer-v1.safetensors` | [reverentelusarca/elusarcas-qwen-2.1-detail-enhancer-lora](https://huggingface.co/reverentelusarca/elusarcas-qwen-2.1-detail-enhancer-lora) |
| `bfs_head_v1.1_qwen_2.1.safetensors` (BFS head-swap LoRA) | [Alissonerdx/BFS-Best-Face-Swap](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap) |
| `ilustmix_v111`, `pimpmypony_pmpIncaseStyle` (other Pony/Illustrious ckpts stay on the garage — fetch via the checkpoint panel) | [huchukato/garage](https://huggingface.co/huchukato/garage) |
| `qwen35-9b-heretic-forge-Q6_K.gguf` + `mmproj-BF16.gguf` | [huchukato/qwen35-9b-heretic-forge-GGUF](https://huggingface.co/huchukato/qwen35-9b-heretic-forge-GGUF) |
| `krea2_turbo_int8_convrot.safetensors` + `qwen_image_vae.safetensors` | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) |
| `qwen3-vl-4b-heretic_int8.safetensors` (Krea text encoder) | [DreamFast/Qwen3-VL-4b-Heretic-ComfyUI](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic-ComfyUI) |
| `krea2_identity_edit_v2` + `krea2_general_edit_v2.safetensors` | [conradlocke/krea2-identity-edit](https://huggingface.co/conradlocke/krea2-identity-edit) |
| `anima-base-v1.0.safetensors` + `qwen_3_06b_base.safetensors` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) |
| `pimpmyanimaPMPReforged_v2.safetensors` (Anima LoRA) | [huchukato/garage](https://huggingface.co/huchukato/garage) |

## Job input

```json
{
  "input": {
    "workflow": "QwenImage21-T2I-Wildcards.json",
    "prompt": "a __pmp/prmpt/lctns__ street scene, cinematic light",
    "image_size": "1344x768",
    "seed": 12345,
    "images": ["https://… or base64"]
  }
}
```

- `workflow` — file in `/opt/workflows` (see table above), **or** pass `"prompt_graph": {…}` with a full ComfyUI API-format graph (this is what ForgeHub does)
- `prompt` — patched into every `prompt` widget and `WildcardProcessor` node
- `images` — URLs or base64, mapped to `LoadImage` nodes in id order
- `image_size` — the picked size drives the Qwen workflows' canvas and the Pony loader's SDXL bucket + latent
- `seed`, `params` (`{"node:widget": value}` overrides), `vl_preset`, `enhance`, `model` (`turbo`/`uncensored`; legacy `standard` aliases to uncensored — patches the UNETLoader's `unet_name`)
- `diffusion_model` — rewrites every `unet_name` in the graph (diffusion-model picker, e.g. Anima); `dm_list` / `dm_delete` / `dm_download` ops manage `models/diffusion_models` + `models/unet`
- Krea recipes: `edit_lora` (toggle the baked edit LoRA), `edit_lora_strength`, `grounding_px` (grounded-encode resolution)
- `"action": "health"` — returns `{"status": "ok", "workflows": […], "volume_mounted": bool}` without running a generation

## Custom nodes baked in

`ComfyUI-QwenVL-Mod` · `ComfyUI-TagForge` (wildcards) · `ComfyUI-ForgePack` (ForgeDetailer/ForgeHiRes for the Pony/Anima recipes) · `ComfyUI-Pixaroma` · `ComfyUI-HuggingFace` (powers the `/api/huggingface/*` download ops behind ForgeHub's checkpoint/diffusion-model panels) · `Euler-Smea-Dyn-Sampler` (extra samplers for the Pony recipe) · `comfyui-krea2edit`

## Companion stack

- 🎬 Video sibling: [huchukato/runpod-minimax-h3](https://github.com/huchukato/runpod-minimax-h3) (MiniMax H3 Turbo T2VA/I2VA/FL2VA/R2VA)
- 🎥 Video sibling: [huchukato/runpod-ltx-25](https://github.com/huchukato/runpod-ltx-25) (LTX 2.5 + Director)
- 🎧 TTS sibling: [huchukato/runpod-audiobook](https://github.com/huchukato/runpod-audiobook) (Chatterbox Multilingual V3)
- 🏠 App: [ForgeHub](https://github.com/huchukato/ForgeHub) — one UI for all endpoints
- 📦 Templates + provisioning: [ComfyUI-Garage](https://github.com/huchukato/ComfyUI-Garage)
- 🤗 QwenVL presets + wildcards sync from Garage at boot
