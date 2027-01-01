# Changelog

## v1.3.6

- Models: `bfs_head_v1.1_qwen_2.1.safetensors` added to the manifest — BFS head-swap LoRA for Qwen Image 2.1 (trained on the turbo checkpoint; selectable in the Edit workflow's LoRA slot, strength 1.0)

## v1.3.5

- Models: `pimpmyanima_v2.safetensors` added to `models-deprecated.txt` — replaced by `pimpmyanimaPMPReforged_v2` in v1.3.3; existing volumes now self-clean the stale file on cold boot

## v1.3.4

- Branding: worker renamed to "Image Generation - Qwen | Krea | Pony | Anima" (hub title, README H1); new media banner; Ko-fi badge aligned to shields.io for-the-badge style

## v1.3.3

- Models: PimpMyAnima LoRA swapped to `pimpmyanimaPMPReforged_v2` (retrained on expanded dataset; baked workflow uses it at 0.8)

## v1.3.2

- `/api/view` prefixed endpoint (unprefixed `/view` is deprecated upstream)

## v1.3.1

- TagForge unpinned to `main` (was v2.5.9): the baked node now carries the `Anima` base_model preset, so `WildcardProcessor` no longer rejects `base_model: "Anima"` at prompt validation. Baked-node cleanup: dropped `ComfyUI-Impact-Pack`, `ComfyUI-Impact-Subpack`, `rgthree-comfy`, `ComfyUI-KJNodes` and `ComfyUI-Easy-Use` — no workflow uses them anymore (ForgePack's ForgeDetailer replaced the Impact detectors); the dead `build_sam` patch left by Impact's SAMLoader removed from the entrypoint

## v1.3.0

Anima Base recipe support: `models-manifest.txt` gains the Anima stack (`anima-base-v1.0.safetensors` + `qwen_3_06b_base.safetensors` + `pimpmyanima_v2.safetensors`; the Qwen-Image v1 VAE is already pulled by the Krea block). `handler.py` gains the `dm_list`/`dm_delete`/`dm_download` management ops and the `inputs.diffusion_model` swap — ported from runpod-minimax-h3 — so ForgeHub's diffusion-model box can list/download/pick `unet_name` files on `models/diffusion_models`.

## v1.2.1

- Prompt-trace label renamed to "Qwen Forge Prompt" (was "Final prompt (QwenVL)")

## v1.2.0

Pony recipe migrated to Forge nodes: ComfyUI-ForgePack baked in the image, ForgeDetailer's SAM3 detector (`sam3.1_multiplex_fp16.safetensors` in models/checkpoints) added to the manifest while the Easy-Use/Impact detector models (yolov8m + sam_vit_b) move to models-deprecated for volume GC. `handler.py` now consumes `bypass_nodes` — ForgeHub's enable_<group>=off physically removes the stage (ForgeHiRes/ForgeDetailer) and rewires consumers to the same-index link input, so the hires/facedet toggles finally take effect on serverless jobs.

## v1.1.15

Baked checkpoint lineup is now just `pimpmypony_pmpReforged.safetensors`: `ilustmix_v111` dropped (third-party model, no longer baked or re-downloaded on boot) and `pmpIncaseStyle`/`pmpRealAnime` moved to the commented extras — fetch them on demand from the ForgeHub checkpoint panel.

## v1.1.14

Live preview: binary ws frames (ComfyUI's default TAESD previews) stream to the job status as throttled `preview` objects (keep-latest, 1/s, inline ≤512KB else S3 offload) — ForgeHub's job card shows the image while it generates. Shared `v2_patch.py` also carries the ModelPreviewOverrideKJ injector (unused here — image workers use the default previews).

## v1.1.13

V2 media patching (ported from IVIAI, credited to Marcos Monteiro): `v2_patch.py` adds explicit `media_targets` bindings (`{"images": ["<node_id>:<widget>"]}` — uploads patch the declared nodes instead of walking LoadImage nodes in id order), `{{media:images[i]}}/{{media:video}}/{{media:audio}}` placeholders inside any string widget, unfed-loader pruning (empty-value always; opt-in `prune_unfed_loaders` for job-fed graphs), `%date:` token expansion, and a `/object_info` preflight that fails the job with a clean message when the graph references missing custom nodes or model files. Legacy sequential assignment stays the default — old jobs are unaffected.

## v1.1.12

Dockerfile: TagForge pin bumped v2.3.0 -> v2.5.9 — the WildcardProcessor Pony negative preset in worker-side jobs now carries the full anti-signature set (`watermark, artist name, signature`), plus the wildcard sub-selection and node-resize fixes.


## v1.1.11

Dockerfile: added `Koishi-Star/Euler-Smea-Dyn-Sampler` to baked custom nodes — registers `euler_dy`, `euler_smea_dy` and `sample_Kohaku_LoNyu_Yog` in ComfyUI's `SAMPLER_NAMES`, so the Pony workflow can offer the Dyn/SMEA samplers in its sampler select. No handler changes needed.


## v1.1.10

handler: live execution progress — `_watch_progress` opens a ComfyUI `/ws` channel alongside each job and forwards node/step progress to `runpod.serverless.progress_update` as {pct, stage, step, of, done, total}. Job status polls now carry a real percent (graph nodes done + current node progress), so ForgeHub can show an actual progress bar instead of a shimmer.

## v1.1.9

handler: new `complete` op — proxies the ComfyUI `/qwenvl/complete` route (QwenVL-Mod), a plain system+prompt completion lane for ForgeHub Prompt Assist / `review_output`. Distinct from `chat`, which keeps the ComfyUI copilot protocol.

## v1.1.8

handler: `chat` op now forwards `graph` (workflow snapshot) to `/qwenvl/chat` — the route requires it; defaults to an empty node list so graph-less callers (ForgeHub Prompt Assist, `review_output`) work.

## v1.1.7

handler: new `chat` op — forwards Prompt Assist chat requests to the in-worker ComfyUI's `/qwenvl/chat` route (QwenVL-Mod, Heretic Forge GGUF + mmproj on the volume). Lets ForgeHub use our own VL model as the Prompt Assist backend — sees reference images, uncensored, no external LLM key.

## v1.1.6

populate: `mmproj-BF16.gguf` sat in both the manifest and the deprecated list — every cold boot GC deleted it then populate re-downloaded it. Removed from deprecated; the GC now also skips any entry still present in the manifest so the collision can't recur.

## v1.1.5

Node pack cache-bust (same stale-`dl` layer issue as mmh3 — the image shipped a pre-Heretic-Forge catalog, rejecting `GGUF: qwen35-9b-heretic-forge-Q6_K.gguf` at prompt validation). Worker boot now logs every custom_nodes commit.

## v1.1.4

Enhancer LLM swapped to our own finetune — `qwen35-9b-heretic-forge-Q6_K.gguf`, `mmproj-BF16.gguf` now fetched from `huchukato/qwen35-9b-heretic-forge-GGUF`; both old DavidAU files moved to `models-deprecated.txt` so existing volumes GC them.

## v1.1.3

Volume ops download external URLs: the baked ComfyUI-HuggingFace node (1.1.5) accepts direct links from any host — Civitai `api/download` and Civitai model-page links (`?modelVersionId=` + optional `&token=`) included — so `lora_download`/`ckpt_download`/`dm_download` can pull gated Civitai LoRAs straight to the network volume.

## v1.1.2

Krea edit knobs — `edit_lora_file` job param swaps the LoRA name inside PixaromaLoraLoader's state (lets a recipe pick a different edit LoRA without touching the graph), and `grounding_px` accepts MP values (`"1MP"`) in addition to raw pixels: the handler converts them to a longest-side cap using the output `image_size` aspect ratio (cap 4096), so ForgeHub can expose the encoder resolution in MP filtered by the chosen output size. Plain integers keep working unchanged.

## v1.1.1

Dotted state params — `_apply_node_params` now understands `{nid}:{State}.{field}` keys (writes the field inside the node's state JSON instead of a literal `inputs` key). This makes the `SaveImageState.format` selector actually effective — the jpg/png pill shipped in ForgeHub 0.3.8 was writing a dead key on every recipe with a SaveImage node (Krea, Qwen, Pony). Same syntax covers the other state fields (`quality`, `pattern`, `embedWorkflow`) for free if they ever get exposed.

## v1.1.0

Krea 2 support — the image now ships the Krea 2 Turbo stack alongside Qwen 2.1: `krea2_turbo_int8_convrot` DiT (Comfy-Org), `qwen3-vl-4b-heretic_int8` text encoder (the 4B is required — the 8B is not interchangeable), `qwen_image_vae` (Qwen-Image v1 VAE, distinct from the 2.1 bf16), and the conradlocke v2 edit LoRAs (identity + general edit). Adds the `comfyui-krea2edit` node pack (Krea2EditModelPatch / Krea2EditGroundedEncode). New job params for Krea recipes: `edit_lora` (toggles the baked edit LoRA in PixaromaLoraLoader's state), `edit_lora_strength` (writes `sm`), and `grounding_px` (sets the grounded-encode resolution on every Krea2EditGroundedEncode).

## v1.0.24

Idempotent deletes — `lora_delete`/`ckpt_delete` on an already-absent file return `already_gone: true` instead of raising, so a stale panel list or a retry no longer surfaces a 502.

## v1.0.23

Checkpoint ops on the volume — `ckpt_list`/`ckpt_delete` hit `/runpod-volume/models/checkpoints` directly (no ComfyUI cold start), `ckpt_repo`/`ckpt_download` go through the HF node (garage `checkpoints/` browse + download). Jobs can pass `checkpoint` to swap the base model: every `ckpt_name` input in the graph is rewritten — no workflow edit needed. Also slims the image manifest: only 2 Pony/Illustrious ckpts auto-download (ilustmix + pmpIncaseStyle), the other three stay on the HF garage for on-demand fetch, and the non-turbo step90000 DiT is out now that all Qwen workflows are turbo.

## v1.0.22

LoRA management + injection: ships the ComfyUI-HuggingFace node in custom_nodes and handler ops to manage the volume's loras dir — `lora_list`/`lora_delete` hit `/runpod-volume/models/loras` directly (no ComfyUI cold start), `lora_repo`/`lora_download` go through the node's API (HF repo browse + download onto the volume). Jobs can now also pass `loras: [{name, weight}]` — the handler injects a LoraLoader/LoraLoaderModelOnly chain after the model loaders and rewires consumers, so any workflow gains optional LoRA support without baking loader nodes into the graph.

## v1.0.21

Add the deprecated-model GC to populate (models-deprecated.txt allowlist + orphan .tmp/.tmp_hf_* partial cleanup) — the same self-healing the MMH3 worker got, on the same shared volume. First entries retire the pre-ConvRot stdit R0300 DiT and the non-turbo int8 ConvRot DiT.


## v1.0.19

entrypoint: drop the hardcoded sam_vit_b byte-size check (repair for a historical corrupt download — all volumes already repaired; hardcoded sizes drift and can force pointless re-downloads)

## v1.0.18

Fix AttributeError crash on Qwen jobs: the job.model UNETLoader branch patched sampler/steps/tau from MINIMAX_CONFIGS even when job.config is absent (cfg=None) — sampler overrides now guarded by cfg is not None, Qwen jobs keep the workflow template's own sampler settings

## v1.0.17

Fast worker registration: entrypoint materialization/volume-populate moved to a background subshell — handler.py starts immediately and ComfyUI boot waits on a prep-done marker, so cold starts and the Hub test deadline no longer include image prep

## v1.0.0

Lazy ComfyUI boot + restrict Hub test to CUDA 13.x hosts
hub.json: listing title
Qwen Image 2.1 serverless worker — initial Hub release


## v1.0.1

_(no changes)_


## v1.0.2

Fix missing threading import breaking worker startup


## v1.0.3

Dockerfile: repo-local name and build command
Sync with serverless repo: TagForge v2.3.0 pin, dynmc wildcard, single-save Pony wf, Singularity handler presets
Manifest: garage-hosted detectors + upscalers + TRT engines; unified Pony wf
hub.json: drop endpointType LB so only Serverless endpoint deploy is offered
FaceDet support: Easy-Use + Impact Pack + detector models + workflow
Move ForgeHub CTA under the intro
Drop redundant ForgeHub link from companion stack (CTA banner below)
Replace ForgeHub CTA with slim 3.6:1 banner
Slim ForgeHub CTA banner (960x404, 103KB)
Cap ForgeHub CTA banner at 640px
Add ForgeHub download CTA banner
Link VAE source repo in models table


## v1.0.4

Fix Face Detailer chain in entrypoint


## v1.0.5

S3 offload for large outputs (s3Config -> presigned URL, ~20MB gateway cap) + boto3
Drop negative prompt from Qwen Image 2.1 workflows (cfg=1 ignores it)


## v1.0.6

_(no changes)_


## v1.0.7

Fix manifest: qwen21-only models (was a copy of the mmh3 manifest)


## v1.0.8

Disable xet in volume populate: chunk cache overflows 30GB container disk (EDQUOT)


## v1.0.9

handler: boot-sync workflows from ForgeHub; manifest: add pmpIncaseStyle; README: absolute image URLs
Dockerfile: drop baked wildcard wget — wildcards ship via TagForge boot-sync from Garage


## v1.0.10

Drop CUDA 12.9 from allowedCudaVersions — image is CUDA 13.0 only


## v1.0.11

hub test: 4090 -> 5090 — the 4090 pool is empty and the 5090 is the only CUDA-13-capable type with stock right now
hub test: the smoke test's GPU is a MIG 24GB slice — the 4090 pool is empty (the test would burn on deployment the same way mmh3's did)
image_size: the easy fullLoader branch — the Pony workflow's resolution picker (space-format SDXL buckets + latent w/h); the branch was briefly in the mmh3 handler by mistake


## v1.0.12

remove the Hub smoke test entirely — every test deployment burned on the GPU supply drought
skip the Hub smoke test: rename tests.json -> tests_.json — the test GPU allocation burned the release on the supply drought; reversible when the supply returns


## v1.0.13

tests.json: align with ltx-25 (4090, no autopopulate env)
restore Hub smoke test — RunPod may require tests.json for indexing now
handler: passthrough follows the enhance flag in both directions; pin runpod<2
Dockerfile: NODES_BUST cache-bust arg for custom node re-clones
README: Requirements now say Max workers = 1 (Runpod deploy default is 3; one warm worker with queued jobs beats N cold starts on this stack)
README: the Edit workflow's Storyboard/Edit preset menu, the Pony resolution picker, the image_size job field semantics and the full baked node list


## v1.0.14

drop baked workflows-api (ForgeHub sync is the only source), manifest: turbo + uncensored step90000 + elusarcas on garage
manifest: swap pmpInCaseEnhanced for pmpRealAnime, add realism_stable_yogi_illustrious_v55
manifest: qwen 2.1 turbo (8-step) — the Turbo workflow needs it


## v1.0.15

handler: job.model select patches UNETLoader unet_name (standard/turbo/uncensored)
Drop empty HF_TOKEN env var (warning noise; all manifest models are public)


## v1.0.16

handler: URL-encode workflow sync paths (filenames with spaces broke the whole sync)
