#!/bin/bash
# Downloads every file listed in models-manifest.txt onto the network volume.
# Idempotent (skips existing files) and safe for concurrent workers: a flock
# on $VOL_ROOT/.populate.lock serializes the pass, so cold workers racing to
# populate a fresh volume queue up instead of downloading in parallel.
#
# Env:
#   VOL_ROOT   mount point of the network volume   (default /runpod-volume)
#   MANIFEST   path to models-manifest.txt         (default: next to this script)
#   HF_TOKEN   optional Hugging Face token for gated repos
set -uo pipefail

VOL_ROOT="${VOL_ROOT:-/runpod-volume}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${MANIFEST:-$SCRIPT_DIR/models-manifest.txt}"
M="$VOL_ROOT/models"

if [ ! -d "$VOL_ROOT" ]; then
    echo "populate: $VOL_ROOT not mounted — nothing to do"
    exit 0
fi
if [ ! -f "$MANIFEST" ]; then
    echo "populate: manifest not found at $MANIFEST" >&2
    exit 1
fi

# Serialize concurrent populators on the shared volume
exec 9>"$VOL_ROOT/.populate.lock"
flock 9

# ── Deprecated-model GC: remove files listed in models-deprecated.txt ──
# Runs BEFORE populate so a full volume self-heals: free the old models'
# space first, then download the replacements. Explicit allowlist only
# (never touches user files); runs inside the flock.
DEPRECATED="${DEPRECATED:-$SCRIPT_DIR/models-deprecated.txt}"
if [ -f "$DEPRECATED" ]; then
    while IFS=$'\t' read -r sub name; do
        case "$sub" in ''|\#*) continue;; esac
        if grep -qF "$sub"$'\t'"$name"$'\t' "$MANIFEST"; then
            echo "populate: gc skip $sub/$name (still in manifest)"
            continue
        fi
        dest="$M/$sub/$name"
        if [ -f "$dest" ]; then
            sz=$(du -h "$dest" | awk '{print $1}')
            rm -f "$dest"
            echo "populate: gc removed deprecated $sub/$name (freed $sz)"
        fi
    done < "$DEPRECATED"
else
    echo "populate: WARNING no deprecated-model list at $DEPRECATED — GC skipped" >&2
fi

# Orphan partials: a .tmp/.tmp_hf_* whose final file left the manifest can never
# complete — it only holds quota space hostage.
while IFS= read -r -d '' tmp; do
    base="$(basename "$tmp")"
    case "$base" in
        .tmp_hf_*) target="${base#.tmp_hf_}";;
        *.tmp)     target="${base%.tmp}";;
        *)         continue;;
    esac
    if ! grep -qF "$target" "$MANIFEST"; then
        sz=$(du -sh "$tmp" 2>/dev/null | awk '{print $1}')
        rm -rf "$tmp"
        echo "populate: gc removed orphan partial $base (freed $sz)"
    fi
done < <(find "$M" -mindepth 2 \( -name '*.tmp' -o -name '.tmp_hf_*' \) -print0 2>/dev/null)

echo "populate: free space on $VOL_ROOT: $(df -h "$VOL_ROOT" | awk 'NR==2{print $4" of "$2}')"
total=$(grep -vc '^\s*\(#\|$\)' "$MANIFEST")
done_n=0
mkdir -p "$M"

while IFS=$'\t' read -r sub name url; do
    case "$sub" in ''|\#*) continue;; esac
    done_n=$((done_n + 1))
    dest="$M/$sub/$name"
    if [ -f "$dest" ]; then
        echo "populate: [$done_n/$total] skip $name (present)"
        continue
    fi
    echo "populate: [$done_n/$total] downloading $name -> models/$sub/"
    mkdir -p "$M/$sub"
    ok=0
    if command -v hf >/dev/null 2>&1 && [[ "$url" =~ ^https://huggingface\.co/ ]]; then
        # hf_transfer HTTP path — xet stages chunks on the container disk
        # (30GB cap) and dies with EDQUOT on multi-GB files.
        repo_id=$(echo "$url" | awk -F/ '{print $4"/"$5}')
        repo_path=$(echo "$url" | sed -E 's#https?://[^/]+/[^/]+/[^/]+/resolve/[^/]+/(.+)#\1#')
        tmp_dir="$M/$sub/.tmp_hf_$name"
        rm -rf "$tmp_dir"; mkdir -p "$tmp_dir"
        export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=1
        if hf download "$repo_id" "$repo_path" --local-dir "$tmp_dir" && [ -f "$tmp_dir/$repo_path" ]; then
            mv -f "$tmp_dir/$repo_path" "$dest"; ok=1
        fi
        rm -rf "$tmp_dir"
    fi
    if [ "$ok" = 0 ]; then
        hdr=()
        [ -n "${HF_TOKEN:-}" ] && hdr=(--header="Authorization: Bearer $HF_TOKEN")
        if wget -q --continue --tries=5 --timeout=60 "${hdr[@]}" -O "$dest.tmp" "$url"; then
            mv "$dest.tmp" "$dest"; ok=1
        else
            echo "populate: FAILED $name (kept .tmp for resume) — free space: $(df -h "$M" | awk 'NR==2{print $4}')" >&2
        fi
    fi
done < "$MANIFEST"

echo "populate: done — $M"
