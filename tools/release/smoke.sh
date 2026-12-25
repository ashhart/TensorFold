#!/bin/sh
# Run on each archive's OS and CPU. No Python, model, GPU, network or checkout is needed.
set -eu
[ "$#" -eq 2 ] || { echo 'usage: smoke.sh ARCHIVE MAJOR.MINOR.PATCH' >&2; exit 2; }
archive=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
version=$2
scratch=$(mktemp -d "${TMPDIR:-/tmp}/tensorfold-smoke.XXXXXX")
# Keep the receipt directory for inspection instead of deleting it.
mkdir "$scratch/unpacked" "$scratch/empty" "$scratch/home"
if command -v sha256sum >/dev/null 2>&1; then checker='sha256sum'; else checker='shasum -a 256'; fi
(cd "$(dirname "$archive")"; $checker -c "$(basename "$archive").sha256")
tar -xzf "$archive" -C "$scratch/unpacked"
root="$scratch/unpacked/$(basename "$archive" .tar.gz)"
(cd "$root"; $checker -c SHA256SUMS)
# One test per file: set -e ignores a failure before the last command of an && list.
for file in LICENSE NOTICE THIRD_PARTY_NOTICES.md \
        LICENSES/MIT.txt LICENSES/Apache-2.0.txt LICENSES/MiaAI-Lab-MIT.txt; do
    [ -f "$root/$file" ] || { echo "missing legal file: $file" >&2; exit 1; }
done
case "$(basename "$archive")" in
    *-macos-*.tar.gz)
        [ -f "$root/bin/tensorfold-dsv41" ] && [ -x "$root/bin/tensorfold-dsv41" ] || {
            echo 'missing executable bin/tensorfold-dsv41 in macOS archive' >&2
            exit 1
        }
        ;;
esac
if [ "$(uname -s)" = Darwin ]; then
    nm -m "$root/bin/tensorfold-native" > "$scratch/memcpy-symbols.txt"
    grep -q 'external _memcpy (from libSystem)' "$scratch/memcpy-symbols.txt" || {
        echo 'tensorfold-native does not import memcpy from libSystem' >&2
        exit 1
    }
    if [ -e "$root/bin/tensorfold-dsv41" ]; then
        nm -m "$root/bin/tensorfold-dsv41" > "$scratch/dsv41-memcpy-symbols.txt"
        grep -q 'external _memcpy (from libSystem)' "$scratch/dsv41-memcpy-symbols.txt" || {
            echo 'tensorfold-dsv41 does not import memcpy from libSystem' >&2
            exit 1
        }
    fi
fi
cd "$scratch/empty"
actual=$(env -i PATH=/usr/bin:/bin HOME="$scratch/home" "$root/bin/tensorfold-native" --version)
[ "$actual" = "tensorfold-native $version" ]
env -i PATH=/usr/bin:/bin HOME="$scratch/home" "$root/bin/tensorfold-native" --help > "$scratch/help.txt"
env -i PATH=/usr/bin:/bin HOME="$scratch/home" "$root/bin/tensorfold-native" serve --help > "$scratch/serve-help.txt"
grep -q 'serve MODEL' "$scratch/help.txt"
grep -q 'usage: tensorfold serve' "$scratch/serve-help.txt"
if [ -e "$root/bin/tensorfold-dsv41" ]; then
    [ -x "$root/bin/tensorfold-dsv41" ] || { echo 'bin/tensorfold-dsv41 is not executable' >&2; exit 1; }
    dsv41_actual=$(env -i PATH=/usr/bin:/bin HOME="$scratch/home" "$root/bin/tensorfold-dsv41" --version)
    [ "$dsv41_actual" = "tensorfold-native $version" ]
    env -i PATH=/usr/bin:/bin HOME="$scratch/home" "$root/bin/tensorfold-dsv41" serve --help > "$scratch/dsv41-serve-help.txt"
    grep -q 'usage: tensorfold serve' "$scratch/dsv41-serve-help.txt"
fi
archive_base=$(basename "$archive")
case "$archive_base" in
    *-myelin.tar.gz|*-myelin-*.tar.gz)
        env -i PATH=/usr/bin:/bin HOME="$scratch/home" "$root/bin/tensorfold-native" settings hive status --json > "$scratch/hive-status.json"
        grep -q '"schema":"tensorfold.myelin.hive.v1"' "$scratch/hive-status.json"
        grep -q '"mode":"off"' "$scratch/hive-status.json"
        env -i PATH=/usr/bin:/bin HOME="$scratch/home" "$root/bin/tensorfold-native" settings hive --help > "$scratch/hive-help.txt"
        for sub in status contribute fetch sync off; do
            grep -q "$sub" "$scratch/hive-help.txt"
        done
        ;;
    *)
        if env -i PATH=/usr/bin:/bin HOME="$scratch/home" "$root/bin/tensorfold-native" settings hive status > "$scratch/hive-refuse.out" 2> "$scratch/hive-refuse.err"; then
            echo 'standard zero-Myelin archive unexpectedly accepted settings hive status' >&2
            exit 1
        fi
        ;;
esac
printf 'PASS %s: version/help from empty cwd, clean environment; receipt %s\n' "$(basename "$archive")" "$scratch"
