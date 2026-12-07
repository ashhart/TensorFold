//! Real grouped TFQ5 production phases, all uniform rates and mixed experts, on guarded synthetic weights.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const fast = tf.glm_dsa.layer.tf5f;
const tf5 = @import("tfq3_format").tfq5;
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
const reference_ = @import("metal_glm_dsa_moe_ref.zig");
const D = reference_.width;
fn depth(_: c.Shape) usize {
    return 1024;
}
pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    rate: u32,
    prompt: bool,
    bad: bool,
    /// The opt-in INT8 prompt arm; the default prompt arm keeps the stored LUT and FP16 activations on every GPU.
    int8: bool = false,
    name: []const u8,
    pipes: ?fast.FastPipelines = null,
    rows: usize = 0,
    words: rig_.Ref = undefined,
    scales: rig_.Ref = undefined,
    ss: rig_.Ref = undefined,
    metas: rig_.Ref = undefined,
    lut: rig_.Ref = undefined,
    x: rig_.Ref = undefined,
    picks: rig_.Ref = undefined,
    weights: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    tiles: rig_.Ref = undefined,
    dispatch: rig_.Ref = undefined,
    partials: rig_.Ref = undefined,
    act: rig_.Ref = undefined,
    xrot: rig_.Ref = undefined,
    meta: rig_.Ref = undefined,
    gu: rig_.Ref = undefined,
    decoded: []f64 = &.{},
    lut_scale: f64 = 1,
    pub fn deinit(p: *Probe) void {
        if (p.pipes) |*pipes| pipes.deinit();
        p.a.free(p.decoded);
        p.rig.deinit();
    }
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = .{ .name = p.name, .accum = .f32, .out = .f32, .depth = depth, .served = if (p.prompt) &.{ .{ .rows = 17, .n = D, .k = D }, .{ .rows = 33, .n = D, .k = D }, .{ .rows = 65, .n = D, .k = D }, .{ .rows = 97, .n = D, .k = D }, .{ .rows = 129, .n = D, .k = D }, .{ .rows = 257, .n = D, .k = D } } else &.{ .{ .rows = 1, .n = D, .k = D }, .{ .rows = 2, .n = D, .k = D }, .{ .rows = 4, .n = D, .k = D }, .{ .rows = 5, .n = D, .k = D }, .{ .rows = 8, .n = D, .k = D }, .{ .rows = 16, .n = D, .k = D } }, .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "Mixed half staging and explicit INT32 dot products are checked as a composition" } }, .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null };
    }
    const vt = g.hooks(Probe);
    fn val(p: *Probe, comptime T: type, b: rig_.Ref, n: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, p.rig.bytes(b, n * @sizeOf(T))));
    }
    fn buffer(p: *Probe, comptime T: type, n: usize, value: T) !rig_.Ref {
        const data = try p.a.alloc(T, n);
        defer p.a.free(data);
        @memset(data, value);
        return p.rig.input(std.mem.sliceAsBytes(data));
    }
    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.n != D or s.k != D) return false;
        p.rig.reset();
        p.a.free(p.decoded);
        p.decoded = &.{};
        p.rows = s.rows;
        if (p.pipes == null) p.pipes = try fast.FastPipelines.load(p.a, p.rig.device, p.int8);
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        var words: std.ArrayList(u32) = .empty;
        defer words.deinit(p.a);
        var metas: [2]tf5.ExpertMeta = undefined;
        for (&metas, 0..) |*m, expert| {
            const rates = [3]u32{ if (p.rate != 0) p.rate else 3 + @as(u32, @intCast(expert)), if (p.rate != 0) p.rate else 6, if (p.rate != 0) p.rate else 10 };
            var offsets: [3]u64 = undefined;
            for (rates, &offsets) |rate, *off| {
                off.* = @intCast(words.items.len);
                for (0..try tf5.tensorU32Words(D, D, rate)) |_| try words.append(p.a, random.int(u32));
            }
            m.* = .{ .gate_word_off = offsets[0], .up_word_off = offsets[1], .down_word_off = offsets[2], .gate_sc_off = 0, .up_sc_off = 0, .down_sc_off = 0, .gate_su_off = 0, .gate_sv_off = 0, .up_su_off = 0, .up_sv_off = 0, .down_su_off = 0, .down_sv_off = 0, .gate_rate_x2 = rates[0], .up_rate_x2 = rates[1], .down_rate_x2 = rates[2], .flags = 0 };
        }
        p.words = try p.rig.input(std.mem.sliceAsBytes(words.items));
        p.scales = try p.buffer(u16, 1, @bitCast(@as(f16, 0.0625)));
        p.ss = try p.buffer(u16, D, @bitCast(@as(f16, 1)));
        p.metas = try p.rig.input(std.mem.asBytes(&metas));
        const table = tf5.buildCanonicalPwV5();
        p.lut = try p.rig.input(std.mem.asBytes(&table.lut_fp16));
        var lut = table.lut_fp16;
        p.lut_scale = 1;
        const int8 = p.int8;
        if (int8) {
            var maximum: f64 = 0;
            for (lut) |h| maximum = @max(maximum, @abs(@as(f16, @bitCast(h))));
            const inv: f32 = 127 / @as(f32, @floatCast(maximum));
            p.lut_scale = @as(f32, @floatCast(maximum)) * @as(f32, 1.0 / 127.0);
            for (&lut) |*h| h.* = @bitCast(@as(f16, @floatCast(reference_.nearest(@as(f32, @floatCast(@as(f16, @bitCast(h.*)))) * inv))));
        }
        p.decoded = try p.a.alloc(f64, 2 * 3 * D * D);
        for (metas, 0..) |m, e| for ([_]u64{ m.gate_word_off, m.up_word_off, m.down_word_off }, [_]u32{ m.gate_rate_x2, m.up_rate_x2, m.down_rate_x2 }, 0..) |off, rate, projection| {
            try reference_.decode(words.items[@intCast(off)..], rate, &lut, p.decoded[(e * 3 + projection) * D * D ..][0 .. D * D]);
        };
        p.x = try p.buffer(f32, s.rows * D, 0);
        for (p.val(f32, p.x, s.rows * D)) |*v| v.* = @as(f32, @floatFromInt(random.intRangeAtMost(i8, -32, 32))) / 128;
        if (fill == .nonfinite) p.val(f32, p.x, s.rows * D)[0] = std.math.nan(f32);
        p.picks = try p.buffer(i32, s.rows * 2, 0);
        for (p.val(i32, p.picks, s.rows * 2), 0..) |*v, i| v.* = @intCast(i % 2);
        p.weights = try p.buffer(f32, s.rows * 2, 0.5);
        p.y = try p.rig.output(s.rows * D * 4);
        // Disjoint guarded scratch holds the runtime's complete indirect grids, LUT, tiles and all bucket slots.
        p.tiles = try p.rig.scratch(6 * 512 * 80);
        p.dispatch = try p.rig.scratch(64 * 4 + 2048 + 256);
        p.meta = try p.rig.scratch(s.rows * 2 * 12 + 4096);
        p.partials = try p.rig.scratch(s.rows * 2 * 2 * D * 4 * 4);
        p.xrot = try p.rig.scratch(s.rows * 2 * 2 * D * 4 + 4096);
        p.gu = try p.rig.scratch(s.rows * 2 * 2 * D * 4);
        p.act = try p.rig.scratch(s.rows * 2 * D * 4 + 4096);
        return true;
    }
    fn view(b: rig_.Ref) fast.Ref {
        return .{ .buf = b.buf, .off = b.off };
    }
    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const layer: fast.MoeLayer = .{ .words = view(p.words), .scales = view(p.scales), .su_sv = view(p.ss), .metas = view(p.metas), .lut_fp16 = view(p.lut), .num_experts = 2, .dims = D, .inter = D, .uniform_rate_x2 = p.rate };
        const rows: u32 = @intCast(p.rows);
        var destination = view(p.y);
        if (p.bad) destination.off += 4;
        if (p.prompt) try fast.encodePromptNax(&p.pipes.?, pass.e, layer, view(p.x), D, view(p.picks), 2, view(p.weights), destination, .{ .meta = view(p.meta), .tiles = view(p.tiles), .dispatch = view(p.dispatch), .xrot_dn = view(p.xrot), .gu = view(p.gu), .act_rot = view(p.act) }, rows, 2, .swiglu_plain, 0, 0, false) else try fast.encodeDecodeFast(&p.pipes.?, pass.e, layer, view(p.x), D, view(p.picks), 2, view(p.weights), destination, .{ .tiles = view(p.tiles), .dispatch = view(p.dispatch), .partials = view(p.partials), .act = view(p.act) }, rows, 2, .swiglu_plain, 0, 0, false);
        try p.rig.finish(pass);
    }
    pub fn count(p: *Probe) usize {
        return p.rows * D;
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const x = p.val(f32, p.x, p.rows * D);
        for (0..p.rows) |r| {
            var input: [D]f64 = undefined;
            for (&input, x[r * D ..][0..D]) |*v, f| v.* = f;
            var result: [D]f64 = @splat(0);
            var magnitude: [D]f64 = @splat(0);
            if (for (input) |v| {
                if (!std.math.isFinite(v)) break true;
            } else false) {
                @memset(want[r * D ..][0..D], std.math.nan(f64));
                @memset(mag[r * D ..][0..D], 0);
                continue;
            }
            for (0..2) |e| {
                var out: [D]f64 = undefined;
                var m: [D]f64 = undefined;
                const base = e * 3 * D * D;
                reference_.expert(.{ p.decoded[base..][0 .. D * D], p.decoded[base + D * D ..][0 .. D * D], p.decoded[base + 2 * D * D ..][0 .. D * D] }, &input, 0.0625 * p.lut_scale, p.prompt, p.int8, &out, &m);
                for (&result, &magnitude, out, m) |*v, *mv, f, mf| {
                    v.* += 0.5 * f;
                    mv.* += 0.5 * mf;
                }
            }
            @memcpy(want[r * D ..][0..D], &result);
            @memcpy(mag[r * D ..][0..D], &magnitude);
        }
    }
    pub fn bounds(_: *Probe, want: []const f64, mag: []const f64, allowed: []f64) !void {
        // Two half-staged projections and the nonlinear middle; INT8 rounding is already in the independent formula.
        for (want, mag, allowed) |v, m, *a| a.* = c.gamma(1024, c.unit(.f32)) * m + 8 * c.unit(.f16) * m + c.unit(.f32) * @abs(v) + 0x1p-24;
    }
    pub fn simulate(p: *Probe, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try p.a.alloc(f64, out.len);
        defer p.a.free(mag);
        try p.reference(out, mag);
    }
};
pub const Suite = struct {
    probes: std.ArrayList(*Probe) = .empty,
    pub fn collect(s: *Suite, a: std.mem.Allocator, d: mtl.Device, q: mtl.Queue, only: ?[]const u8, kernels: *std.ArrayList(g.Kernel)) !void {
        // decode, the default prompt arm, and the opt-in INT8 prompt arm where the GPU has tensor units
        for (0..9) |rate_index| for ([_][]const u8{ "decode", "prompt", "prompt int8" }, 0..) |arm, arm_index| for ([_]bool{ false, true }) |bad| {
            const prompt = arm_index != 0;
            const int8 = arm_index == 2;
            if (int8 and !d.tensorUnits()) continue;
            const rate: u32 = if (rate_index == 0) 0 else @intCast(rate_index + 2);
            const name = try std.fmt.allocPrint(a, "{s}glm dsa tfq5 rate{d} {s}", .{ if (bad) "control: " else "", rate, arm });
            if (only) |filter| if (std.mem.indexOf(u8, name, filter) == null) {
                a.free(name);
                continue;
            };
            try s.probes.ensureUnusedCapacity(a, 1);
            try kernels.ensureUnusedCapacity(a, 1);
            const p = try a.create(Probe);
            p.* = .{ .a = a, .rig = .{ .a = a, .device = d, .queue = q }, .rate = rate, .prompt = prompt, .bad = bad, .int8 = int8, .name = name };
            s.probes.appendAssumeCapacity(p);
            kernels.appendAssumeCapacity(p.kernel());
        };
    }
    pub fn deinit(s: *Suite, a: std.mem.Allocator) void {
        for (s.probes.items) |p| {
            a.free(p.name);
            p.deinit();
            a.destroy(p);
        }
        s.probes.deinit(a);
    }
};
