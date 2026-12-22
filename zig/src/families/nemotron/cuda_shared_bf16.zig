//! A ModelOpt checkpoint's shared experts where its `ignore` list left them bf16 beside NVFP4 routed experts.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const W = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");
const modelopt = @import("cuda_modelopt.zig");
const Config = @import("config.zig").Config;

const Bf16 = cuda.experts.Bf16Experts;

/// Whether the first MoE layer's shared expert is stored bf16; the load refuses a layer or a projection that differs.
pub fn stored(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: Config) !bool {
    if (c.format != .modelopt or c.latent > 0 or c.salm) return false;
    const i = std.mem.indexOfScalar(@import("config.zig").Kind, c.kinds[0..c.layers], .moe) orelse return false;
    var b: [192]u8 = undefined;
    const up = try std.fmt.bufPrint(&b, "{s}{s}{d}.mixer.shared_experts.up_proj.weight", .{ c.prefix(), c.layerStem(), i });
    var ck = try core.Checkpoint.openModelPrefix(gpa, io, dir, up);
    defer ck.close();
    return ck.has(up) and (try ck.get(up)).dtype == .bf16;
}

/// The two halves as experts E and E + 1, the ids every plan gives them, of a table that holds no others.
pub fn load(L: *W.Loader, ck: *core.Checkpoint, label: []const u8, pre: []const u8, c: Config) !kern.Experts {
    const k = &(L.ops.k.bf16x orelse return error.Bf16ExpertsNotLoaded);
    const w = c.expert_width;
    const D = c.hidden;
    const one = Bf16.bytes(1, w, D);
    var layer: kern.Experts = .{ .format = .bf16, .up = 0, .down = 0, .width = w, .dims = D, .experts = c.experts + 2, .relu2 = true };
    var a: [128]u8 = undefined;
    var b: [192]u8 = undefined;
    for ([2]bool{ true, false }) |up| {
        const s = try modelopt.part(ck, try std.fmt.bufPrint(&b, "{s}shared_experts.{s}", .{ pre, if (up) "up_proj" else "down_proj" }));
        if (s.kind != .bf16 or s.n != (if (up) 2 * w else D) or s.k != (if (up) D else 2 * w)) return error.SharedExpertWidth;
        const base = try L.tmp(s.w.bytes.len);
        try L.src.upload(base, s.w.bytes);
        const out = try L.alloc(try std.fmt.bufPrint(&a, "{s}.shared.{s}", .{ label, if (up) "up" else "down" }), 2 * one);
        try L.src.flush();
        try pack(k, L.ops.s, base, up, out, w, D);
        const first = out -% c.experts * one; // where expert 0 would sit: the kernels index the table by id
        if (up) layer.up = first else layer.down = first;
    }
    return layer;
}

/// `rows` rows' picks with the routed slots at -1, written once at load: a plan of them holds the halves alone.
pub fn initPicks(ops: kern.Ops, picks: u64, c: Config, rows: usize) !void {
    const row = c.slots() * 4;
    try ops.fill32(picks, 0xffff_ffff, c.top_k);
    for (0..2) |h| try ops.fill32(picks + (c.top_k + h) * 4, @intCast(c.experts + h), 1);
    var n: usize = 1;
    while (n < rows) : (n *= 2) try ops.copy(picks + n * row, picks, @min(n, rows - n) * row);
}

/// A shared projection's halves, up [2W, D] cut by rows or down [D, 2W] by columns, into two experts' blocks at `dst`.
pub fn pack(k: *const Bf16, s: cuda.Stream, src: u64, up: bool, dst: u64, w: usize, D: usize) !void {
    for (0..2) |h| {
        const from: Bf16.Source = if (up) .{ .ld = D, .n0 = h * w, .in_out = false } else .{ .ld = 2 * w, .k0 = h * w, .in_out = false };
        try k.pack(s, src, from, dst + h * Bf16.bytes(1, w, D), 1, if (up) w else D, if (up) D else w);
    }
}
