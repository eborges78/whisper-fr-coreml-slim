#!/usr/bin/env bash
# publish.sh — push a verified bundle to the two distribution channels:
#   1. HuggingFace model hub: `eborges78/whisper-{size}-fr-coreml-slim`
#      (audience: ML community, indexable, free hosting)
#   2. models.vocaread.com CDN: serves the iOS app under
#      `https://models.vocaread.com/<bundle-name>/` so production
#      iOS clients fetch from a stable URL with low latency
#
# Idempotent: re-running with the same bundle re-uploads (HF dedups by
# hash; the CDN sync overwrites).
#
# Usage:
#   pipelines/publish.sh dist/whisper-tiny-fr-coreml-slim
#
# Requires:
#   - HF_TOKEN env var (or huggingface-cli login already done)
#   - VOCAREAD_CDN_RSYNC_TARGET env var (e.g. user@host:/var/www/models.vocaread.com/)
#     or skip the CDN sync via --no-cdn

set -euo pipefail

BUNDLE_DIR="${1:?usage: publish.sh <bundle-dir>}"
NO_HF=0
NO_CDN=0

shift || true
for arg in "$@"; do
    case "$arg" in
        --no-hf)  NO_HF=1 ;;
        --no-cdn) NO_CDN=1 ;;
        *) echo "unknown flag: $arg" >&2; exit 2 ;;
    esac
done

[[ -d "$BUNDLE_DIR" ]] || { echo "bundle dir not found: $BUNDLE_DIR" >&2; exit 1; }
BUNDLE_NAME=$(basename "$BUNDLE_DIR")
echo "▶ Publishing $BUNDLE_NAME"

# --- 1. HuggingFace ---
if [[ "$NO_HF" != "1" ]]; then
    HF_REPO="eborges78/$BUNDLE_NAME"
    echo "▶ Pushing to HuggingFace: $HF_REPO"
    huggingface-cli upload "$HF_REPO" "$BUNDLE_DIR" . \
        --repo-type model \
        --commit-message "Update bundle from local build ($(date -u +%Y-%m-%dT%H:%M:%SZ))"
else
    echo "▶ Skipping HF push (--no-hf)"
fi

# --- 2. CDN ---
if [[ "$NO_CDN" != "1" ]]; then
    : "${VOCAREAD_CDN_RSYNC_TARGET:?set VOCAREAD_CDN_RSYNC_TARGET=user@host:/path/ or pass --no-cdn}"
    echo "▶ Rsync to CDN: $VOCAREAD_CDN_RSYNC_TARGET$BUNDLE_NAME/"
    rsync -avz --delete "$BUNDLE_DIR/" "$VOCAREAD_CDN_RSYNC_TARGET$BUNDLE_NAME/"
else
    echo "▶ Skipping CDN sync (--no-cdn)"
fi

echo "✅ Done."
