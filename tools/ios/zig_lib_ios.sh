#!/bin/sh
# Make a Zig 0.17 lib dir whose std compiles std.Io.Threaded for iOS: Threaded's null-file struct gives iOS (and
# the other Apple embedded OSes) the POSIX `fd` field that its Darwin process-spawn path reads; upstream gives
# them the field-less WASI struct, so any iOS build that touches Io.Threaded fails to compile.
# usage: tools/ios/zig_lib_ios.sh ZIG_LIB_DIR OUT_DIR    (then: zig build qwen4-app-lib -Dios-zig-lib=OUT_DIR)
set -eu
src=$1; out=$2
[ -f "$src/std/std.zig" ] || { echo "not a zig lib dir: $src" >&2; exit 1; }
mkdir -p "$out"
for e in "$src"/*; do
  n=$(basename "$e")
  [ "$n" = std ] && continue
  [ -e "$out/$n" ] || ln -s "$e" "$out/$n"
done
rm -rf "$out/std.tmp"; cp -R "$src/std" "$out/std.tmp"
f="$out/std.tmp/Io/Threaded.zig"
grep -q '^    .wasi, .ios, .tvos, .visionos, .watchos => struct {$' "$f" || { echo "Threaded.zig changed: patch does not apply" >&2; exit 1; }
sed -i '' 's/^    \.wasi, \.ios, \.tvos, \.visionos, \.watchos => struct {$/    .wasi => struct {/' "$f"
rm -rf "$out/std"; mv "$out/std.tmp" "$out/std"
echo "$out"
