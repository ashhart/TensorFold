#!/usr/bin/env bash
# From the repo root on Spark: bash zig/tests/cuda/joint_lex_abi.sh [old-joint_schema.fatbin]
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
src=zig/kernels/cuda/joint_schema.cu
nvcc=("${NVCC:-nvcc}" -Izig/kernels/cuda -fatbin -arch=sm_121 -O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
"${nvcc[@]}" "$src" -o "$tmp/current.fatbin"
old=${1:-"$tmp/old.fatbin"}
if (( $# == 0 )); then
    # The last unversioned image differs only in the exported lexical name.
    "${nvcc[@]}" -Dtf_js_lex_sums_v2=tf_js_lex_sums "$src" -o "$old"
fi

cat > "$tmp/probe.zig" <<'ZIG'
const std = @import("std");
const cuda = @import("cuda");
const Fns = @import("launcher").Fns;

pub fn main() !void {
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var f = Fns.load(&d) catch |err| {
        if (@import("kernel_options").stale and err == error.NotFound) return;
        return err;
    };
    defer f.unload();
    if (@import("kernel_options").stale) return error.StaleImageAccepted;

    var stream = try cuda.Stream.init(&d, false);
    defer stream.deinit();
    var table: [64 * 64]u16 = @splat(0);
    @memset(table[64..128], 0x4000); // BF16 row 1 is 2.0, all other rows are zero.
    var sums: [64]f32 = @splat(1);
    var lane = try cuda.DeviceBuffer.fromHost(&d, std.mem.asBytes(&table));
    defer lane.free();
    var ids = try cuda.DeviceBuffer.fromHost(&d, std.mem.asBytes(&[_]i32{1}));
    defer ids.free();
    var spans = try cuda.DeviceBuffer.fromHost(&d, std.mem.asBytes(&[_]i32{ 0, 1 }));
    defer spans.free();
    var out = try cuda.DeviceBuffer.fromHost(&d, std.mem.asBytes(&sums));
    defer out.free();
    try f.lexSums(stream, lane.ptr, ids.ptr, 64, spans.ptr, 1, out.ptr, true);
    try stream.synchronize();
    try out.download(0, std.mem.asBytes(&sums));
    for (sums) |x| if (x != 3) return error.BadLexicalSum;
}
ZIG

probe() {
    cat > "$tmp/options.zig" <<ZIG
pub const stale = $1;
pub const with_kernels = true;
pub const built_sm: ?u32 = 121;
pub const sms: []const u32 = &.{121};
pub const flashnext_qwen4_moe = false;
ZIG
    "${ZIG:-zig}" run -lc --dep cuda --dep launcher --dep kernel_options -Mroot="$tmp/probe.zig" \
        --dep cuda -Mlauncher=zig/src/cuda/joint_schema/launch.zig \
        --dep sys --dep gpu_memory --dep stagger --dep kernel_options --dep fatbin_joint_schema \
        -Mcuda=zig/src/cuda/root.zig -Mkernel_options="$tmp/options.zig" -Mfatbin_joint_schema="$2" \
        --dep sys -Mgpu_memory=zig/src/gpu_memory.zig --dep sys -Mstagger=zig/src/core/stagger.zig \
        -Msys=zig/src/platform/sys.zig
}

probe true "$old" 2>&1 | tee "$tmp/stale.log"
grep -Fq 'cuModuleGetFunction: CUDA_ERROR_NOT_FOUND (500)' "$tmp/stale.log"
grep -Fq 'kernel symbol not in module: tf_js_lex_sums_v2' "$tmp/stale.log"
probe false "$tmp/current.fatbin"
echo "PASS stale lexical image refused at symbol lookup and current image produced 64 exact sums"
