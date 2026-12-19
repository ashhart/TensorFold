//! Exact activation contracts run the three production projections against a fixed-mode shader replay.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("kernel_sources").tfq6;
const rig = @import("rig.zig");
const c = contract.spec;
const g = contract.gates;
const Ref = rig.Ref;
const Params = src.Params;
const Desc = extern struct { word_off: u64, sc_off: u32, su_off: u32 = 0xffffffff, sv_off: u32 = 0xffffffff, rate_x2: u32 = 6, flags: u32 = 8, rb_rates_off: u32 = 0, rb_woffs_off: u32 = 0, pad0: u32 = 0 };
const Tile = extern struct { expert: u32, off: u32, nb: u32, pad: u32 = 0 };
pub const symbols = [_][]const u8{ "tfq6_moe_gate_up_silu_bf16", "tfq6_moe_gu_swiglu_batched", "tfq6_moe_gu_swiglu_batched_a8" };
pub const Fault = enum { none, mode, caps, abi32 };
const fixed_plain =
    \\inline float tfq6m_activate(float g, float u, uint, float, float) {
    \\    return (g / (1.0f + exp(-g))) * u;
    \\}
;
const fixed_softcap =
    \\inline float tfq6m_activate(float g, float u, uint, float, float) {
    \\    float raw = float(bfloat(g)), up = float(bfloat(u));
    \\    float gate = 4.0f * metal::precise::tanh(metal::precise::divide(raw, 4.0f));
    \\    float value = 25.0f * metal::precise::tanh(metal::precise::divide(up, 25.0f));
    \\    float sigmoid = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-raw));
    \\    return (gate * sigmoid) * value;
    \\}
;

const boundary_source =
    \\kernel void tfq6_contract_activation(const device float2* pairs [[buffer(0)]], device bfloat* out [[buffer(1)]], constant Tfq6MoeParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    \\    if (i < 32) out[i] = bfloat(tfq6m_activate(pairs[i].x, pairs[i].y, p.act_mode, p.cap0, p.cap1));
    \\}
;
const production = src.source ++ boundary_source;

fn replay(a: std.mem.Allocator, mode: u32) ![]u8 {
    const start = std.mem.indexOf(u8, src.source, "inline float tfq6m_activate(") orelse return error.MissingActivation;
    const end = std.mem.indexOfPos(u8, src.source, start, "\nunion Tfq6NaxTg16") orelse return error.MissingActivationEnd;
    return std.mem.concat(a, u8, &.{ src.source[0..start], if (mode == 1) fixed_plain else fixed_softcap, src.source[end..] });
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig_: rig.Rig,
    pipe: mtl.Pipeline,
    oracle: mtl.Pipeline,
    boundary: mtl.Pipeline,
    boundary_oracle: mtl.Pipeline,
    boundary_input: Ref = undefined,
    projection_bytes: usize = 0,
    label: []u8,
    which: usize,
    mode: u32,
    fault: Fault,
    refs: [10]Ref = undefined,
    out: Ref = undefined,
    expected: Ref = undefined,
    params: Params = undefined,
    len: usize = 0,
    tile_count: usize = 0,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, which: usize, mode: u32, fault: Fault, fallback: bool) !Probe {
        const options: mtl.CompileOptions = if (!fallback) mtl.CompileOptions.mlx() else .{ .language = mtl.types.languageVersion(3, 1) };
        const lib = try mtl.Library.fromSource(device, production, options);
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, symbols[which], false);
        errdefer pipe.deinit();
        const text = try replay(a, mode);
        defer a.free(text);
        const replay_text = try std.mem.concat(a, u8, &.{ text, boundary_source });
        defer a.free(replay_text);
        const ref_lib = try mtl.Library.fromSource(device, replay_text, options);
        defer ref_lib.deinit();
        const oracle = try mtl.Pipeline.init(device, ref_lib, symbols[which], false);
        errdefer oracle.deinit();
        const boundary = try mtl.Pipeline.init(device, lib, "tfq6_contract_activation", false);
        errdefer boundary.deinit();
        const boundary_oracle = try mtl.Pipeline.init(device, ref_lib, "tfq6_contract_activation", false);
        errdefer boundary_oracle.deinit();
        for ([_]mtl.Pipeline{ pipe, oracle, boundary, boundary_oracle }) |pipeline| if (pipeline.maxThreads() < 256) return error.ContractThreadLimit;

        return .{ .a = a, .rig_ = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .oracle = oracle, .boundary = boundary, .boundary_oracle = boundary_oracle, .label = try std.fmt.allocPrint(a, "{s}TFQ6 {s} mode {d} {t} {s}", .{ if (fault == .none) "metal " else "control: ", if (fallback) "fallback" else "tensor", mode, fault, symbols[which] }), .which = which, .mode = mode, .fault = fault };
    }
    pub fn deinit(p: *Probe) void {
        p.rig_.deinit();
        p.pipe.deinit();
        p.oracle.deinit();
        p.boundary.deinit();
        p.boundary_oracle.deinit();
        p.a.free(p.label);
    }
    fn depth(_: c.Shape) usize {
        return 0;
    }
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .ctx = p, .control = if (p.fault == .none) null else .shapes, .spec = .{
            .name = p.label,
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .replaces = "identical stored projection with an explicit fixed plain or BF16 softcap activation",
            .nan = .{ .stated = "all output bytes match the fixed-mode replay, including nonfinite encodings" },
            .served = &.{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 16, .n = 128, .k = 256 }, .{ .rows = 17, .n = 256, .k = 128 }, .{ .rows = 1, .n = 2304, .k = 4608 }, .{ .rows = 256, .n = 2304, .k = 4608 } },
            .sums = .{ .why = "projection sums are unchanged; this contract checks the activation and encoder replacement exactly" },
        }, .vt = &vt };
    }
    fn of(ctx: *anyopaque) *Probe {
        return @ptrCast(@alignCast(ctx));
    }
    fn prepare(ctx: *anyopaque, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const p = of(ctx);
        if (shape.rows == 0 or shape.rows > 256 or shape.n == 0 or shape.n % 128 != 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        p.rig_.reset();
        var arena = std.heap.ArenaAllocator.init(p.a);
        defer arena.deinit();
        const a = arena.allocator();
        var rng = std.Random.DefaultPrng.init(seed);
        const rnd = rng.random();
        const words_per = shape.n * shape.k / 256 * 24;
        const words = try a.alloc(u32, words_per * 2);
        for (words) |*w| w.* = rnd.int(u32);
        p.refs[0] = try p.rig_.input(std.mem.sliceAsBytes(words));
        const scales_per = shape.n * shape.k / 16384;
        const scales = try a.alloc(f16, scales_per * 2);
        @memset(scales[0..scales_per], 0.015625);
        @memset(scales[scales_per..], 0.03125);
        p.refs[1] = try p.rig_.input(std.mem.sliceAsBytes(scales));
        for (2..5) |i| p.refs[i] = try p.rig_.input(&@as([16]u8, @splat(0)));
        const gate: [8]Desc = @splat(.{ .word_off = 0, .sc_off = 0 });
        const up: [8]Desc = @splat(.{ .word_off = @intCast(words_per), .sc_off = @intCast(scales_per) });
        p.refs[5] = try p.rig_.input(std.mem.asBytes(&gate));
        p.refs[6] = try p.rig_.input(std.mem.asBytes(&up));
        const x = try a.alloc(u16, shape.rows * shape.k);
        for (x) |*v| {
            const value: f32 = rnd.float(f32) * 4 - 2;
            const bits: u32 = @bitCast(value);
            v.* = @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        }
        if (fill == .nonfinite) x[0] = 0x7fc0;
        p.refs[7] = try p.rig_.input(std.mem.sliceAsBytes(x));
        const ids = try a.alloc(u32, shape.rows * 8);
        for (ids, 0..) |*id, i| id.* = @intCast(i % 8);
        const slots = try a.alloc(u32, ids.len);
        var tiles: std.ArrayList(Tile) = .empty;
        for (0..8) |expert| {
            var row: usize = 0;
            while (row < shape.rows) : (row += 16) {
                const off = expert * shape.rows + row;
                const nb = @min(16, shape.rows - row);
                for (0..nb) |j| slots[off + j] = @intCast((row + j) * 8 + expert);
                try tiles.append(a, .{ .expert = @intCast(expert), .off = @intCast(off), .nb = @intCast(nb) });
            }
        }
        p.tile_count = tiles.items.len;
        p.refs[8] = try p.rig_.input(if (p.which == 0) std.mem.sliceAsBytes(ids) else std.mem.sliceAsBytes(tiles.items));
        p.refs[9] = try p.rig_.input(std.mem.sliceAsBytes(slots));
        p.params = .{ .rows = @intCast(shape.rows), .top_k = 8, .n = @intCast(shape.n), .k = @intCast(shape.k), .orig_n = @intCast(shape.n), .orig_k = @intCast(shape.k), .act_mode = p.mode, .cap0 = if (p.mode == 2) 4 else 0, .cap1 = if (p.mode == 2) 25 else 0 };
        const seams = [_]u32{ 0, 0x80000000, 0x3f807fff, 0x3f808000, 0x3f808001, 0xbf807fff, 0xbf808000, 0xbf808001, 0x407fffff, 0x40800000, 0x40800001, 0x41c7ffff, 0x41c80000, 0x41c80001, 0x42a00000, 0xc2a00000 };
        var pairs: [64]f32 = undefined;
        for (0..32) |i| {
            pairs[2 * i] = @bitCast(seams[i % seams.len]);
            pairs[2 * i + 1] = @bitCast(seams[(i * 7 + 3) % seams.len]);
        }
        if (fill == .nonfinite) pairs[0] = std.math.nan(f32);
        p.boundary_input = try p.rig_.input(std.mem.asBytes(&pairs));
        p.projection_bytes = shape.rows * 8 * shape.n * 2;
        p.len = p.projection_bytes + 32 * 2;
        p.out = try p.rig_.output(p.len);
        p.expected = try p.rig_.scratch(p.len);
        return true;
    }
    fn launch(p: *Probe, pipe: mtl.Pipeline, out: Ref, args: Params) !void {
        const pass = p.rig_.begin();
        const e = pass.e;
        e.setPipeline(pipe);
        for (p.refs[0..if (p.which == 0) @as(usize, 9) else 10], 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setBuffer(out.buf, out.off, if (p.which == 0) 9 else 10);
        e.setBytes(src.encoderBytes(&args), if (p.which == 0) 10 else 11);
        e.dispatchGroups(if (p.which == 0) .{ .width = args.n / 128, .height = 8, .depth = args.rows } else .{ .width = p.tile_count, .height = args.n / 128 }, .{ .width = 256 });
        e.barrier();
        e.setPipeline(if (pipe.id == p.oracle.id) p.boundary_oracle else p.boundary);
        e.setBuffer(p.boundary_input.buf, p.boundary_input.off, 0);
        e.setBuffer(out.buf, out.off + p.projection_bytes, 1);
        e.setBytes(src.encoderBytes(&args), 2);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        try p.rig_.finish(pass);
    }
    fn run(ctx: *anyopaque) !void {
        const p = of(ctx);
        try p.launch(p.oracle, p.expected, p.params);
        var args = p.params;
        switch (p.fault) {
            .none => {},
            .mode => args.act_mode = if (p.mode == 1) 2 else 1,
            .caps => {
                args.cap0 = 1;
                args.cap1 = 1;
                args.act_mode = 2;
            },
            .abi32 => {
                args.act_mode = 0;
                args.cap0 = 0;
                args.cap1 = 0;
            },
        }
        try p.launch(p.pipe, p.out, args);
    }
    fn output(ctx: *anyopaque) ![]const u8 {
        const p = of(ctx);
        return p.rig_.bytes(p.out, p.len);
    }
    fn inputs(ctx: *anyopaque) ![]const u8 {
        return of(ctx).rig_.inputBytes();
    }
    fn intact(ctx: *anyopaque) !bool {
        return of(ctx).rig_.intact();
    }
    fn overlap(_: *anyopaque) bool {
        return false;
    }
    fn count(ctx: *anyopaque) usize {
        return of(ctx).len;
    }
    fn reference(_: *anyopaque, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    fn replaced(ctx: *anyopaque) ![]const u8 {
        const p = of(ctx);
        return p.rig_.bytes(p.expected, p.len);
    }
    fn check(ctx: *anyopaque, _: g.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, try output(ctx), try replaced(ctx))) null else "TFQ6 activation or encoder differs from the fixed-mode replay";
    }
    const vt: g.VTable = .{ .prepare = prepare, .run = run, .output = output, .inputs = inputs, .intact = intact, .overlap = overlap, .count = count, .reference = reference, .check = check, .replaced = replaced };
};

/// Owns every TFQ6 probe variant collected under `only` until the contract runner finishes.
pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        var buf: [160]u8 = undefined;
        for ([_]bool{ true, false }) |fallback| for (0..symbols.len) |which| for ([_]u32{ 1, 2 }) |mode| for (std.enums.values(Fault)) |fault| {
            if (!fallback and !device.tensorUnits()) continue;
            if (mode == 1 and fault == .abi32) continue;
            const name = std.fmt.bufPrint(&buf, "{s}TFQ6 {s} mode {d} {t} {s}", .{ if (fault == .none) "metal " else "control: ", if (fallback) "fallback" else "tensor", mode, fault, symbols[which] }) catch unreachable;
            if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) continue;
            const probe = try a.create(Probe);
            probe.* = Probe.init(a, device, queue, which, mode, fault, fallback) catch |err| {
                a.destroy(probe);
                return err;
            };
            try s.probes.append(a, probe);
            try kernels.append(a, probe.kernel());
        };
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |probe| {
            probe.deinit();
            s.a.destroy(probe);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
