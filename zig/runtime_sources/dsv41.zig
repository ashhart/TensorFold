//! DeepSeek's complete libraries reuse the nested expert include assembler.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources").dsv41;
const Set = @import("set.zig").Set;
const xm = @import("../src/families/deepseek_v41/metal/experts_mma.zig");
pub fn add(s: *Set, device: mtl.Device) !void {
    inline for (.{ "fp8_mma", "fp8_rows", "fp8_tile", "csa2_attn_dec", "csa2_sgmm", "dspark_attn", "topk512", "topk512_bounded", "glue", "glue_tmp", "fused", "fold", "compress", "mv", "gate_fast", "cand", "index", "engram", "hc", "pocket" }) |name| {
        const text = @field(ks, name);
        if (comptime std.mem.eql(u8, name, "csa2_attn_dec"))
            try s.rawFrom("deepseek-v41", "csa2_attn", &.{ ks.segs_h, ks.csa2_attn, text }, text)
        else if (comptime std.mem.eql(u8, name, "csa2_sgmm") or std.mem.eql(u8, name, "fused") or std.mem.eql(u8, name, "compress") or std.mem.eql(u8, name, "cand") or std.mem.eql(u8, name, "index"))
            try s.rawFrom("deepseek-v41", name, &.{ ks.segs_h, text }, text)
        else
            try s.raw("deepseek-v41", name, text);
    }
    try s.rawFrom("deepseek-v41", "experts", &.{ ks.experts_kimi, ks.experts }, try @import("../src/families/deepseek_v41/metal/experts.zig").source(s.a, "", &.{}));
    try s.rawFrom("deepseek-v41", "expert-mma", &.{ ks.experts_kimi, ks.experts, ks.xmma }, try xm.source(s.a, "", &.{}, false));
    if (expertUnits(device)) try s.rawFrom("deepseek-v41", "expert-mma-units", &.{ ks.experts_kimi, ks.experts, ks.xmma, ks.xunits }, try xm.source(s.a, "", &.{}, true));
    if (device.tensorUnits()) {
        try s.rawFrom("deepseek-v41", "csa2_nax", &.{ ks.segs_h, ks.csa2_nax }, ks.csa2_nax);
        try s.rawFrom("deepseek-v41", "index_i8", &.{ ks.segs_h, ks.index_i8 }, ks.index_i8);
        try s.rawFrom("deepseek-v41", "fp8_mma_nax", &.{ks.fp8_mma}, "#define TF_DSV41_NAX_QUALIFIED 1\n" ++ ks.fp8_mma);
        try s.raw("deepseek-v41", "xnax", ks.xnax);
        try s.raw("deepseek-v41", "xdec", ks.xdec);
        try s.raw("deepseek-v41", "fp8_nax_dec", ks.fp8_nax_dec);
        try s.raw("deepseek-v41", "fp8_dec_turbo", ks.fp8_dec_turbo);
        try s.raw("deepseek-v41", "decode_turbo", ks.decode_turbo);
        try s.rawFrom("deepseek-v41", "decode_fused", &.{ ks.segs_h, ks.decode_fused }, ks.decode_fused);
        try s.raw("deepseek-v41", "prefill_fused", ks.prefill_fused);
    }
    try s.raw("deepseek-v41", "tfq6", ks.tfq6);
    for ([_][2]u32{ .{ 256, 8 }, .{ 128, 4 } }) |shape| {
        try s.rawFrom("deepseek-v41", "route", &.{ks.route}, try @import("../src/families/deepseek_v41/metal/pipelines.zig").routeSource(s.a, shape[0], shape[1]));
        try s.rawFrom("deepseek-v41", "route_turbo", &.{ ks.route, ks.route_turbo }, try @import("../src/families/deepseek_v41/metal/pipelines.zig").routeTurboSource(s.a, shape[0], shape[1]));
    }
}

pub fn expertUnits(device: mtl.Device) bool {
    const eligible = device.tensorUnits() and device.generation() == 17;
    if (device.os_major) |major| return eligible and major >= 27;
    if (@import("builtin").target.os.tag == .macos) return xm.units(device);
    return eligible;
}
