//! Host selection and launch geometry for a BF16 act between two 32-row A8 projections.
const moe = @import("tfq6_moe.zig");
const plan = @import("tfq6_moe_plan.zig");
const tfq6 = @import("tfq3_format.zig").tfq6;
const xqm = @import("tfq6_moe_xq.zig");
const base = @import("tfq6.zig");
const launch = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const Function = @import("module.zig").Function;

/// The fewest rows that take the strip. A decode call, 8 rows at most, stays with the 16-row tiles.
pub const min_rows = 64;

pub const Request = struct {
    layer: moe.MoeLayer,
    kind: plan.MoeDispatchKind,
    take: usize,
    top_k: u32,
    mode: tfq6.MoeActMode,
    input_f32: bool,
    act_f32: bool,
    output_f32: bool,
    ahead: bool,

    pub fn use32(r: Request) bool {
        const l = r.layer;
        return r.ahead and r.kind == .batch_a8 and l.prefers_a8 and l.has_gate and
            !r.input_f32 and !r.act_f32 and r.output_f32 and r.mode == .swiglu_softcap and
            r.take >= min_rows and r.top_k == 10 and l.dims == 2048 and l.inter == 2048 and l.total_experts == 512;
    }
};

pub const Functions = struct {
    gu: Function,
    down: Function,

    pub fn load(k: *const base.Kernels) !Functions {
        return .{
            .gu = try k.mod.function("tf_tfq6_moe_gu_a8_strip_32"),
            .down = try k.mod.function("tf_tfq6_moe_down_a8_strip_32"),
        };
    }
};

/// A single expert bucket plan used by both projections. The column block varies fastest.
pub const Batch = struct {
    tiles: u64,
    slots: u64,
    count: u32,

    pub fn make(k: *const base.Kernels, s: Stream, l: moe.MoeLayer, picks: u64, rows: u32, top: u32, stride: u32, tiles: u64, slots: u64) !Batch {
        const count = try moe.maxTiles(rows, top, l.experts, 32);
        try moe.launchBucketTokens(k, s, picks, tiles, slots, rows, top, stride, l.experts, 32, count);
        return .{ .tiles = tiles, .slots = slots, .count = count };
    }

    fn submit(b: Batch, s: Stream, f: Function, l: moe.MoeLayer, a: *launch.Args, side: enum { gu, down }) !void {
        const width = if (side == .gu) l.inter else l.dims;
        try launch.launch(f, .{ .grid = .{ .x = width >> 7, .y = b.count }, .block = .{ .x = 256 } }, s, a);
    }

    pub fn gu(b: Batch, s: Stream, f: Function, l: moe.MoeLayer, q: [4]u64, act: u64, mode: tfq6.MoeActMode, p0: f32, p1: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas }) |v| a.add(v);
        for (q) |v| a.add(v);
        inline for (.{ b.tiles, b.slots, act, l.dims, l.inter, l.experts, @as(u32, @backingInt(mode)), p0, p1 }) |v| a.add(v);
        try b.submit(s, f, l, &a, .gu);
    }

    pub fn down(b: Batch, s: Stream, f: Function, l: moe.MoeLayer, q: u64, qs: u64, ey: u64, top: u32, stride: u32, f32_out: bool) !void {
        var a: launch.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas, q, qs, b.tiles, b.slots, ey }) |v| a.add(v);
        inline for (.{ l.dims, l.inter, l.experts, top, stride, @as(u32, @intFromBool(f32_out)) }) |v| a.add(v);
        try b.submit(s, f, l, &a, .down);
    }
};

pub fn run(k: *const base.Kernels, stream: Stream, f: Functions, r: Request, x: u64, x_stride: usize, picks: u64, pick_stride: u32, act: u64, ey: u64, out_stride: u32, p0: f32, p1: f32) !void {
    const l = r.layer;
    const q = xqm.regions(k);
    const tiles = k.moe_batch.?.ptr;
    const slots = tiles + try moe.tilesRegionBytes(k.moe_batch_slots);
    const b = try Batch.make(k, stream, l, picks, @intCast(r.take), r.top_k, pick_stride, tiles, slots);
    try moe.launchPrepXA8Pf(k, stream, l, x, picks, q.gate, q.gate_sc, q.up, q.up_sc, r.take, r.top_k, pick_stride, x_stride, false);
    try b.gu(stream, f.gu, l, q.args(), act, r.mode, p0, p1);
    try xqm.launchA8Xq(k, stream, l, act, false, picks, r.top_k, pick_stride, q.gate, q.gate_sc, @intCast(r.take * r.top_k));
    try b.down(stream, f.down, l, q.gate, q.gate_sc, ey, r.top_k, out_stride, true);
}
