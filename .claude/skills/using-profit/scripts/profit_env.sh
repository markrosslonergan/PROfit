#!/usr/bin/env bash
# Locate a PROfit binary, its version, a ROOT installation, and the caches in the cwd.
# Usage: profit_env.sh [path/to/PROfit] [TAG]
# Read-only: it runs nothing that writes files.

set -u
BIN="${1:-}"
TAG="${2:-}"

find_bin() {
    [ -n "$BIN" ] && [ -x "$BIN" ] && { echo "$BIN"; return; }
    [ -n "${PROFIT_BIN:-}" ] && [ -x "$PROFIT_BIN" ] && { echo "$PROFIT_BIN"; return; }
    command -v PROfit 2>/dev/null && return
    local d="$PWD"
    while [ "$d" != "/" ]; do
        [ -x "$d/build/bin/PROfit" ] && { echo "$d/build/bin/PROfit"; return; }
        d="$(dirname "$d")"
    done
}

B="$(find_bin)"
echo "== PROfit binary"
if [ -z "$B" ]; then
    echo "  not found (pass a path, set PROFIT_BIN, or build: cmake -S . -B build && cmake --build build --target PROfit)"
else
    echo "  $B  ($(du -h "$B" 2>/dev/null | cut -f1), modified $(date -r "$B" '+%Y-%m-%d %H:%M' 2>/dev/null))"
    pcm="$(dirname "$B")/PROfit_dict_rdict.pcm"
    [ -f "$pcm" ] || echo "  note: no PROfit_dict_rdict.pcm next to the binary -> harmless TCling::LoadPCM errors in logs"
    repo="$(cd "$(dirname "$B")/../.." 2>/dev/null && pwd)"
    if [ -f "$repo/CMakeLists.txt" ]; then
        ver=$(grep -A6 '^ *project *(' "$repo/CMakeLists.txt" | grep -o 'VERSION *[0-9][0-9.]*' | head -1 | awk '{print $2}')
        suf=$(grep -m1 'PROFIT_VERSION_SUFFIX' "$repo/CMakeLists.txt" | grep -o '"[^"]*"' | tr -d '"')
        echo "  source version (CMakeLists.txt): v${ver}${suf}"
        if git -C "$repo" rev-parse --git-dir >/dev/null 2>&1; then
            echo "  git: $(git -C "$repo" rev-parse --abbrev-ref HEAD) @ $(git -C "$repo" log -1 --format='%h %cd' --date=short)"
            newest_src=$(find "$repo/src" "$repo/inc" "$repo/bin" -newer "$B" -name '*.[ch]*' 2>/dev/null | head -3)
            [ -n "$newest_src" ] && echo "  WARNING: sources newer than the binary (rebuild?):" && echo "$newest_src" | sed 's/^/    /'
        fi
        [ -f "$repo/CLAUDE.md" ] && echo "  repo orientation file: $repo/CLAUDE.md (read it)"
        [ -f "$repo/docs/tutorials/PROfit_Tutorial_v2.md" ] && echo "  tutorial: $repo/docs/tutorials/PROfit_Tutorial_v2.md"
    fi
    echo "  (the run-time version is the 'PROfit version v...' line at the top of every log)"
fi

echo "== ROOT"
if command -v root-config >/dev/null 2>&1; then
    echo "  root-config on PATH: $(root-config --version) at $(root-config --prefix)"
else
    echo "  root-config NOT on PATH"
    for c in /usr/local/root/root /usr/local/root /opt/root "$HOME/root" /cvmfs/larsoft.opensciencegrid.org; do
        [ -x "$c/bin/root-config" ] && echo "  found: $c  (source $c/bin/thisroot.sh)"
    done
    if [ -n "$B" ] && command -v ldd >/dev/null 2>&1; then
        lib=$(ldd "$B" 2>/dev/null | grep -m1 'libCore' | awk '{print $3}')
        [ -n "$lib" ] && echo "  binary links ROOT from: $(dirname "$(dirname "$lib")")"
    fi
fi

echo "== Caches in $PWD"
shopt -s nullglob
files=( ${TAG:+${TAG}_}*_prop.bin ${TAG:+${TAG}_}*_syst.bin *_data*.bin *_detvar_props.bin *_overlap_*.bin *_mesh.bin *_bank.bin *_brazil.bin *_PROjector_constraint.bin )
if [ ${#files[@]} -eq 0 ]; then
    echo "  none (PROfit creates <tag>_prop.bin/_syst.bin on first use; run from where they live)"
else
    for f in "${files[@]}"; do printf '  %-60s %8s  %s\n' "$f" "$(du -h "$f" | cut -f1)" "$(date -r "$f" '+%Y-%m-%d %H:%M')"; done
fi

echo "== Resources"
command -v nproc >/dev/null && echo "  cores: $(nproc)"
[ -r /proc/meminfo ] && awk '/MemTotal|MemAvailable/ {printf "  %s %.1f GB\n", $1, $2/1048576}' /proc/meminfo
df -h /tmp 2>/dev/null | awk 'NR==2 {print "  /tmp: " $1 " (" $2 " total) - avoid big files here if tmpfs"}'
