#!/bin/sh
# Called by zig build dist with explicit artifacts; no checkout is put in the archive.
set -eu
version=$1
platform=$2
binary=$3
license=$4
notice=$5
runtime=$6
license_dir=$7
third_party=$8
output=$9
shift 9
# then optionally a CUDA capture directory, and --overlay=DIR: files copied into the archive's tree (libtfgrammar)
capture=
overlay=
qwen4_tokenizer=
dsv41_binary=
path_checker=
build_root=
for extra in "$@"; do
    case "$extra" in
        --overlay=*) overlay=${extra#--overlay=} ;;
        --qwen4-tokenizer=*) qwen4_tokenizer=${extra#--qwen4-tokenizer=} ;;
        --dsv41-binary=*) dsv41_binary=${extra#--dsv41-binary=} ;;
        --path-checker=*) path_checker=${extra#--path-checker=} ;;
        --build-root=*) build_root=${extra#--build-root=} ;;
        *) capture=$extra ;;
    esac
done
[ -n "$path_checker" ] && [ -n "$build_root" ] || { echo 'release packaging requires its privacy checker and build root' >&2; exit 2; }
name="tensorfold-$version-$platform"
mkdir -p "$output"
# Each invocation owns a fresh stage, including reruns of the same version/platform.
staging=$(mktemp -d "$output/../tensorfold-stage.XXXXXX")
stage="$staging/$name"
mkdir -p "$stage/bin" "$stage/lib" "$stage/LICENSES"
cp "$binary" "$stage/bin/tensorfold-native"
chmod 755 "$stage/bin/tensorfold-native"
if [ -n "$dsv41_binary" ]; then
    [ -f "$dsv41_binary" ] && [ ! -L "$dsv41_binary" ] || {
        echo 'dsv41 binary input must be a regular file' >&2
        exit 1
    }
    cp "$dsv41_binary" "$stage/bin/tensorfold-dsv41"
    chmod 755 "$stage/bin/tensorfold-dsv41"
fi
cp "$license" "$stage/LICENSE"
cp "$notice" "$stage/NOTICE"
cp -R "$license_dir/." "$stage/LICENSES/"
cp "$third_party" "$stage/THIRD_PARTY_NOTICES.md"
cp "$runtime" "$stage/RUNTIME.md"
printf '%s\n' "$version" > "$stage/VERSION"
if [ -n "$overlay" ]; then
    [ -z "$(find "$overlay" -type l -print)" ] || { echo 'overlay input must not contain symlinks' >&2; exit 1; }
    cp -R "$overlay/." "$stage/"
fi
sha() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}
if [ -n "$qwen4_tokenizer" ]; then
    qwen4_stage="$stage/share/tensorfold/tokenizers/qwen4-ultra"
    mkdir -p "$qwen4_stage"
    for file in tokenizer.json chat_template.jinja LICENSE.qwen-tokenizer provenance.json; do
        [ -f "$qwen4_tokenizer/$file" ] && [ ! -L "$qwen4_tokenizer/$file" ] || {
            echo "missing regular Qwen4 release asset: $file" >&2
            exit 1
        }
        cp "$qwen4_tokenizer/$file" "$qwen4_stage/$file"
        case "$file" in
            tokenizer.json) expected=acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e ;;
            chat_template.jinja) expected=33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0 ;;
            LICENSE.qwen-tokenizer) expected=bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a ;;
            provenance.json) expected=4dd2585c73d0ee8b1640dd6c6524cb9265ca2b0f8a30d3726173df7f5dc861a1 ;;
        esac
        actual=$(sha "$qwen4_stage/$file")
        [ "${actual%% *}" = "$expected" ] || {
            echo "unexpected Qwen4 release asset checksum: $file" >&2
            exit 1
        }
    done
fi
if [ -n "$capture" ]; then
    [ -z "$(find "$capture" -type l -print)" ] || { echo 'CUDA capture input must not contain symlinks' >&2; exit 1; }
    found=0
    for sm_dir in "$capture"/sm[0-9]*; do
        [ -d "$sm_dir" ] || continue
        sm=$(basename "$sm_dir")
        case "${sm#sm}" in ''|*[!0-9]*) echo "invalid CUDA capture directory: $sm" >&2; exit 1 ;; esac
        [ -f "$sm_dir/aot.json" ] || { echo "missing $sm/aot.json" >&2; exit 1; }
        mkdir -p "$stage/share/tensorfold/cuda/$sm/cubins"
        cp "$sm_dir/aot.json" "$stage/share/tensorfold/cuda/$sm/aot.json"
        cubins=0
        for cubin in "$sm_dir"/cubins/*.cubin; do
            [ -f "$cubin" ] || continue
            cp "$cubin" "$stage/share/tensorfold/cuda/$sm/cubins/"
            cubins=$((cubins + 1))
        done
        [ "$cubins" -gt 0 ] || { echo "missing $sm/cubins/*.cubin" >&2; exit 1; }
        found=$((found + 1))
    done
    [ "$found" -gt 0 ] || { echo 'CUDA capture input requires sm<capability>/aot.json and cubins/*.cubin' >&2; exit 1; }
fi
case "$platform" in
    *-host-only|*-host-only-myelin) printf '%s\n' 'CPU verification only. This binary has no embedded CUDA kernels and cannot run inference.' > "$stage/HOST-ONLY" ;;
esac
# The walk (refuse symlinks, check every regular file, require a real directory)
# runs inside the checker, so it behaves the same on every host.
"$path_checker" "$build_root" --tree "$stage"
# Hash every shipped file; keep relative paths so checks survive relocation.
(cd "$stage"; find . -type f ! -path './SHA256SUMS' | LC_ALL=C sort | while IFS= read -r file; do sha "$file"; done) > "$stage/SHA256SUMS"
# no macOS metadata or builder identity in the entries (Linux tar warned once per entry)
if tar --version 2>/dev/null | grep -q bsdtar; then owner="--no-xattrs --no-mac-metadata --uid 0 --gid 0 --uname root --gname root"; else owner="--owner=0 --group=0 --numeric-owner"; fi
# shellcheck disable=SC2086
COPYFILE_DISABLE=1 tar $owner -czf "$staging/$name.tar.gz" -C "$staging" "$name"
python3 "$(dirname "$0")/check_archive.py" "$path_checker" "$build_root" "$staging/$name.tar.gz"
mv "$staging/$name.tar.gz" "$output/$name.tar.gz"
(cd "$output"; sha "$name.tar.gz") > "$output/$name.tar.gz.sha256"
# Install only the final archive and checksum, never the staging tree.
# Fresh stages stay in the build cache for inspection.
