#!/usr/bin/env bash
# Run as the service owner: scripts/setup-models.sh [private-data-directory]
# Requires a C++ compiler, CMake, make, curl, tar and ffmpeg (e.g. on Ubuntu 22.04).
set -euo pipefail
umask 077

root=$(realpath -m -- "${1:-${INTELLIGENCE_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/intelligence}}")
checkout=$(realpath -- "$(dirname -- "$0")/..")
if [[ $root == "$checkout" || $root == "$checkout/"* ]]; then
    echo 'Choose a private data directory outside the checkout.' >&2
    exit 1
fi
for tool in cmake c++ make curl tar sha256sum ffmpeg; do
    command -v "$tool" >/dev/null || { echo "Missing dependency: $tool" >&2; exit 1; }
done
mkdir -p -- "$root"
if [[ ! -O $root || $(stat -c '%a' -- "$root") != 700 ]]; then
    echo 'The data directory must be owned by the current user with mode 0700.' >&2
    exit 1
fi
mkdir -p -- "$root/bin" "$root/models"
work=$(mktemp -d "$root/.setup.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

fetch() {
    local url=$1 file=$2 hash=$3
    curl --fail --location --proto '=https' --output "$file" "$url"
    printf '%s  %s\n' "$hash" "$file" | sha256sum --check
}

build() {
    local repo=$1 tag=$2 hash=$3 target=$4
    shift 4
    fetch "https://codeload.github.com/ggml-org/$repo/tar.gz/refs/tags/$tag" "$work/$repo.tgz" "$hash"
    mkdir "$work/$repo"
    tar xzf "$work/$repo.tgz" --strip-components=1 -C "$work/$repo"
    cmake -S "$work/$repo" -B "$work/$repo-build" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF "$@"
    cmake --build "$work/$repo-build" --target "$target" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
    install -m 700 "$work/$repo-build/bin/$target" "$work/$target"
    mv -f -- "$work/$target" "$root/bin/$target"
}

# Build locally instead of relying on a prebuilt binary with a newer glibc.
build llama.cpp b9670 050d989b52f99f3fefae0903846607f669ab6054320a1b937f7849f50ccd86d7 llama-server \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
build whisper.cpp v1.8.3 870ba21409cdf66697dc4db15ebdb13bc67037d76c7cc63756c81471d8f1731a whisper-cli \
    -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF -DWHISPER_BUILD_EXAMPLES=ON

model() {
    local base=$1 name=$2 hash=$3
    if printf '%s  %s\n' "$hash" "$root/models/$name" | sha256sum --check --status 2>/dev/null; then
        return
    fi
    fetch "$base/$name" "$work/$name" "$hash"
    mv -f -- "$work/$name" "$root/models/$name"
}

qwen=https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523
model "$qwen" Qwen3.5-4B-Q4_K_M.gguf 00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4
model "$qwen" mmproj-F16.gguf cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864
model https://huggingface.co/ggerganov/whisper.cpp/resolve/main ggml-base.bin \
    60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe
