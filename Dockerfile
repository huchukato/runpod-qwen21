# runpod-qwen21 — Qwen Image 2.1 serverless worker (CUDA 13.0)
#
# - Qwen Image 2.1 official INT8 ConvRot DiT + Qwen3-VL-8B Heretic INT8 TE +
#   bf16 VAE + detailer LoRA, loaded from the network volume (~30GB on top
#   of the shared stack; needs a 48GB GPU)
# - Missing volume files are auto-downloaded at worker boot from
#   models-manifest.txt (populate-volume.sh, VOLUME_AUTOPOPULATE=false to skip)
# - runpod serverless handler drives ComfyUI per-job (handler.py)
#
# Build (from repo root):
#   docker build -t huchukato/comfyui-runpod-serverless:qwen21 .

FROM huchukato/comfyui-base:cu130

# ──────────────────────────────────────────────────────────────────────────────
# Custom nodes — image-edit stack only (no VHS / TensorRT)
# ──────────────────────────────────────────────────────────────────────────────
# NODES_BUST: bump (--build-arg NODES_BUST=<n>) to re-clone the nodes when a
# custom node repo changed but this RUN's command didn't.
# Cache-bust: these feeds change only when the repo's branch moves,
# so Docker re-clones a node repo exactly when it actually updated.
ADD https://github.com/huchukato/ComfyUI-QwenVL-Mod/commits/main.atom /tmp/head-ComfyUI-QwenVL-Mod.atom
ADD https://github.com/huchukato/ComfyUI-HuggingFace/commits/main.atom /tmp/head-ComfyUI-HuggingFace.atom
ARG NODES_BUST=0
ENV GIT_TERMINAL_PROMPT=0
RUN echo "nodes bust: ${NODES_BUST}" && dl() { \
    local user="$1" repo="$2" branch="${3:-main}" dir="$4"; \
    echo "Cloning $user/$repo ($branch) -> $dir"; \
    git clone --depth 1 --branch "$branch" "https://github.com/$user/$repo.git" "/opt/comfyui-baked/custom_nodes/$dir"; \
  } && \
    cd /opt/comfyui-baked/custom_nodes && \
    dl rgthree rgthree-comfy main rgthree-comfy && \
    dl huchukato ComfyUI-QwenVL-Mod main ComfyUI-QwenVL-Mod && \
    dl huchukato ComfyUI-TagForge v2.5.20 ComfyUI-TagForge && \
    dl huchukato ComfyUI-ForgePack main ComfyUI-ForgePack && \
    dl pixaroma ComfyUI-Pixaroma main ComfyUI-Pixaroma && \
    dl kijai ComfyUI-KJNodes main ComfyUI-KJNodes && \
    dl Koishi-Star Euler-Smea-Dyn-Sampler main Euler-Smea-Dyn-Sampler && \
    dl yolain ComfyUI-Easy-Use main ComfyUI-Easy-Use && \
    dl ltdrdata ComfyUI-Impact-Pack Main ComfyUI-Impact-Pack && \
    dl ltdrdata ComfyUI-Impact-Subpack main ComfyUI-Impact-Subpack && \
    dl huchukato ComfyUI-HuggingFace main ComfyUI-HuggingFace && \
    dl lbouaraba comfyui-krea2edit main comfyui-krea2edit


# ──────────────────────────────────────────────────────────────────────────────
# Requirements + runpod serverless SDK
# ──────────────────────────────────────────────────────────────────────────────
RUN bash -c 'cd /opt/comfyui-baked/custom_nodes && for node_dir in */; do \
        if [ -f "$node_dir/requirements.txt" ]; then \
            echo "Installing requirements for $node_dir..." && \
            pip install --no-cache-dir -r "$node_dir/requirements.txt" || echo "Failed to install requirements for $node_dir"; \
        fi; \
    done' && \
    pip install --no-cache-dir --no-deps "transformers>=5.2.0" && \
    pip install --no-cache-dir 'runpod>=1.12,<2' requests boto3 "huggingface_hub[cli]" hf_transfer && \
    pip cache purge

# ──────────────────────────────────────────────────────────────────────────────
# Model dirs (empty — real models come from the network volume via
# extra_model_paths.yaml written by the entrypoint)
# ──────────────────────────────────────────────────────────────────────────────
RUN mkdir -p /opt/comfyui-baked/models/{vae,vae_approx,diffusion_models,unet,text_encoders,clip_projections,loras,checkpoints,LLM,clip,clip_vision,ultralytics/bbox,sams}


# ──────────────────────────────────────────────────────────────────────────────
# Serverless entrypoint + handler + workflow templates (API format)
# ──────────────────────────────────────────────────────────────────────────────
COPY handler.py /opt/serverless/handler.py
COPY v2_patch.py /opt/serverless/v2_patch.py
COPY serverless-entrypoint.sh /opt/serverless/entrypoint.sh
COPY populate-volume.sh /opt/serverless/populate-volume.sh
COPY models-manifest.txt /opt/serverless/models-manifest.txt
COPY models-deprecated.txt /opt/serverless/models-deprecated.txt
RUN chmod +x /opt/serverless/entrypoint.sh /opt/serverless/populate-volume.sh

ENV COMFYUI_DIR="/workspace/runpod-slim/ComfyUI" \
    WORKFLOWS_DIR="/opt/workflows" \
    JOB_TIMEOUT_S="1800" \
    VENV_SUFFIX="cu130"

# Base image carries ENTRYPOINT ["/start.sh"] (pod mode) — a bare CMD would be
# passed to it as args and the runpod handler would never start. Override the
# entrypoint so the container runs the serverless handler directly.
ENTRYPOINT ["/opt/serverless/entrypoint.sh"]
