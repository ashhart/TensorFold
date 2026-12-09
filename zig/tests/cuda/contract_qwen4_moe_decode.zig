//! Exact replacement of the A8 batched pipeline, comparing both BF16 boundaries and all guards.
const std = @import("std");
const cuda = @import("cuda");
const ct = @import("core").contract;
const direct = @import("qwen4").family.cuda_tfq6_decode.Kernels(cuda);
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const H = 2048;
const I = 512;
const served = [_]ct.spec.Shape{ .{ .rows = 1, .n = 1, .k = H }, .{ .rows = 1, .n = 8, .k = H } };
fn depth(_: ct.spec.Shape) usize {
    return 0;
}
pub const Case = struct {
    rig: Rig,
    candidate: *direct,
    old: *cuda.tfq6.Kernels,
    symbol: []const u8,
    bad_words: bool = false,
    layer: cuda.tfq6.MoeLayer = undefined,
    x: u64 = 0,
    picks: u64 = 0,
    act: u64 = 0,
    out: u64 = 0,
    base_act: u64 = 0,
    base_out: u64 = 0,
    slots: u32 = 0,
    base: std.ArrayList(u8) = .empty,
    pub fn deinit(c: *Case) void {
        c.rig.deinit();
        c.base.deinit(c.rig.gpu.gpa);
    }
    pub fn kernel(c: *Case) ct.gates.Kernel {
        const vt = ct.gates.hooks(Case);
        return .{ .spec = .{ .name = c.symbol, .accum = .none, .depth = depth, .out = .raw, .nan = .{ .stated = "the old A8 batched pipeline's exact BF16 bytes, including non-finite rows" }, .replaces = "tfq6 batched A8 GU then down, BF16 scratch and output", .served = &served }, .ctx = c, .vt = &vt, .control = if (c.bad_words) .shapes else null };
    }
    pub fn prepare(c: *Case, shape: ct.spec.Shape, fill: ct.gates.Fill, seed: u64) !bool {
        if ((fill != .nonfinite and shape.rows != 1) or (shape.n != 1 and shape.n != 8) or shape.k != H) return false;
        c.rig.reset();
        const a = c.rig.gpu.gpa;
        const rate: u32 = @intCast(3 + seed % 10);
        const per = H * I * rate / 64;
        const words = try a.alloc(u32, per * 3 * 8);
        defer a.free(words);
        var random: std.Random.DefaultPrng = .init(seed);
        for (words) |*w| w.* = random.random().int(u32);
        var scales: [192 * 8]u16 = @splat(0x2400);
        var calibration: [3 * (H + I)]u16 = @splat(0x3c00);
        var input: [H]u16 = undefined;
        for (&input) |*v| {
            const bits: u32 = @bitCast(random.random().float(f32) * 4 - 2);
            v.* = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        }
        if (fill == .nonfinite) {
            input[0] = 0x7fc1;
            input[128] = 0x7f80;
            input[256] = 0xff80;
        }
        const Meta = cuda.tfq6_format.ExpertMeta;
        const m: Meta = .{ .gate_word_off = 0, .up_word_off = per, .down_word_off = 2 * per, .gate_sc_off = 0, .up_sc_off = 64, .down_sc_off = 128, .gate_su_off = 0, .gate_sv_off = H, .up_su_off = H + I, .up_sv_off = 2 * H + I, .down_su_off = 2 * (H + I), .down_sv_off = 2 * (H + I) + I, .gate_rate_x2 = rate, .up_rate_x2 = rate, .down_rate_x2 = rate, .flags = if (seed & 1 == 0) 0 else 63, .pad0 = 0 };
        var metas: [256]Meta = undefined;
        for (&metas, 0..) |*entry, j| {
            entry.* = m;
            const expert: u32 = @intCast(j % 8);
            entry.gate_word_off += expert * 3 * per;
            entry.up_word_off += expert * 3 * per;
            entry.down_word_off += expert * 3 * per;
            entry.gate_sc_off += expert * 192;
            entry.up_sc_off += expert * 192;
            entry.down_sc_off += expert * 192;
        }
        c.layer = .{ .words = try c.rig.input(std.mem.sliceAsBytes(words)), .scales = try c.rig.input(std.mem.sliceAsBytes(&scales)), .su_sv = try c.rig.input(std.mem.sliceAsBytes(&calibration)), .metas = try c.rig.input(std.mem.sliceAsBytes(&metas)), .dims = H, .inter = I, .experts = if (shape.n == 1) 1 else 256, .prefers_a8 = true };
        c.x = try c.rig.input(std.mem.sliceAsBytes(&input));
        var ids: [8]i32 = undefined;
        for (&ids, 0..) |*v, j| v.* = if (shape.n == 1) 0 else if (seed % 3 == 0) 255 else @intCast(j % (if (seed % 3 == 1) @as(usize, 3) else 8));
        c.slots = @intCast(shape.n);
        c.picks = try c.rig.input(std.mem.sliceAsBytes(ids[0..c.slots]));
        c.act = try c.rig.output(c.slots * I * 2);
        c.out = try c.rig.output(c.slots * H * 2);
        c.base_act = try c.rig.scratch(c.slots * I * 2);
        c.base_out = try c.rig.scratch(c.slots * H * 2);
        return true;
    }
    pub fn run(c: *Case) !void {
        var layer = c.layer;
        if (c.bad_words) layer.words += 4;
        try c.candidate.encode(c.rig.s, layer, c.x, c.picks, c.act, c.out, c.slots);
        try c.rig.s.synchronize();
    }
    pub fn replaced(c: *Case) ![]const u8 {
        try c.old.moeBf16(c.rig.s, c.layer, c.x, c.picks, c.base_out, 1, c.slots, c.base_act, c.slots * I);
        try c.rig.s.synchronize();
        try c.base.resize(c.rig.gpu.gpa, c.count());
        const split = c.slots * I * 2;
        @memcpy(c.base.items[0..split], try c.rig.bytes(c.base_act, split));
        @memcpy(c.base.items[split..], try c.rig.bytes(c.base_out, c.slots * H * 2));
        return c.base.items;
    }
    pub fn check(c: *Case, _: ct.gates.Gate) !?[]const u8 {
        const a = c.rig.gpu.gpa;
        const actual = try a.dupe(u8, try c.rig.outputBytes());
        defer a.free(actual);
        if (!std.mem.eql(u8, actual, try c.replaced())) return "direct expert pipeline differs from batched A8";
        return null;
    }
    pub fn count(c: *const Case) usize {
        return c.slots * (I + H) * 2;
    }
    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
};
pub const Suite = struct {
    candidate: direct,
    old: cuda.tfq6.Kernels,
    stream: cuda.Stream,
    cases: [4]Case,
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(ct.gates.Kernel)) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        s.* = .{ .candidate = try direct.load(gpu.d, cuda.kernels.qwen4_moe_decode), .old = undefined, .stream = stream, .cases = undefined };
        errdefer s.candidate.deinit();
        s.old = try cuda.tfq6.Kernels.load(gpu.d);
        errdefer s.old.unload();
        try s.old.reserveMoeBatch(8);
        for (&s.cases, [_][]const u8{ "qwen4_moe_decode q4_moe_decode_gu", "qwen4_moe_decode q4_moe_decode_down", "qwen4_moe_decode GU bad_words", "qwen4_moe_decode down bad_words" }, 0..) |*c, name, i|
            c.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .candidate = &s.candidate, .old = &s.old, .symbol = name, .bad_words = i >= 2 };
        errdefer for (&s.cases) |*c| c.deinit();
        for (&s.cases) |*c| try out.append(a, c.kernel());
        return s;
    }
    pub fn destroy(s: *Suite, a: std.mem.Allocator) void {
        s.stream.synchronize() catch return;
        for (&s.cases) |*c| c.deinit();
        s.old.unload();
        s.candidate.deinit();
        a.destroy(s);
    }
};
