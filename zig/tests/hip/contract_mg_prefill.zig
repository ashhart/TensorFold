//! Muse Glimmer's lossless NVFP4 W4A16 prompt GEMMs under the contract: float64, SwiGLU, byte checks and controls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const controls = @import("hip_controls");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_mg_prefill_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mg = hip.mg_prefill;

pub const Layout = enum { native, records };
/// The byte checks: identical bytes across native vs records layouts, and 512-row tall vs 256-row blocks.
pub const Check = enum { layouts, short };

/// A registration: epilogue, tile height, layout, output, a byte baseline, and a control's symbol and gate.
pub const Reg = struct {
    name: []const u8,
    pair: bool = false,
    /// The 512-row block, which `gemm` and `swiglu` launch from 4096 rows; here at every shape.
    tall: bool = false,
    layout: Layout = .native,
    f32_out: bool = false,
    bytes: bool = false,
    check: ?Check = null,
    control: ?struct { symbol: [:0]const u8, gate: g.Gate } = null,
};

const base = "hip mg_prefill ";
pub const registrations = [_]Reg{
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (checkpoint layout, fp32 out)", .f32_out = true },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (checkpoint layout, bf16 out)" },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (records, fp32 out)", .layout = .records, .f32_out = true },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (records, bf16 out)", .layout = .records },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16 (checkpoint layout)", .pair = true },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16 (records)", .pair = true, .layout = .records },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16 == gemm_bf16 then tf_silu_mul", .pair = true, .bytes = true },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (fp32 out): checkpoint layout == records bytes", .f32_out = true, .check = .layouts },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (bf16 out): checkpoint layout == records bytes", .check = .layouts },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16: checkpoint layout == records bytes", .pair = true, .check = .layouts },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16_tall (checkpoint layout, fp32 out)", .tall = true, .f32_out = true },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16_tall (records, bf16 out)", .tall = true, .layout = .records },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16_tall (records)", .tall = true, .pair = true, .layout = .records },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16_tall == gemm_bf16 bytes (records, fp32 out)", .tall = true, .layout = .records, .f32_out = true, .check = .short },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16_tall == gemm_bf16 bytes (checkpoint layout, bf16 out)", .tall = true, .check = .short },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16_tall == swiglu_bf16 bytes (records)", .tall = true, .pair = true, .layout = .records, .check = .short },
    .{ .name = "control: mg_prefill gemm without its LDS barriers", .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_unordered", .gate = .shapes } },
    .{ .name = "control: mg_prefill gemm without its last K step", .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill gemm summed in bf16", .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_bf16_sums", .gate = .sums } },
    .{ .name = "control: mg_prefill gemm storing NaN as 0", .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_drop_nan", .gate = .nonfinite } },
    .{ .name = "control: mg_prefill swiglu without its last K step", .pair = true, .control = .{ .symbol = "tf_ctl_mg_pre_swiglu_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill swiglu on the unrounded gate product", .pair = true, .bytes = true, .control = .{ .symbol = "tf_ctl_mg_pre_swiglu_unrounded", .gate = .shapes } },
    .{ .name = "control: mg_prefill records gemm without its last K step", .check = .layouts, .control = .{ .symbol = "tf_ctl_mg_pre_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill tall gemm without its last K step", .tall = true, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_tall_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill tall swiglu without its last K step", .tall = true, .pair = true, .layout = .records, .control = .{ .symbol = "tf_ctl_mg_pre_tall_swiglu_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill 256-row baseline without its last K step", .tall = true, .layout = .records, .check = .short, .control = .{ .symbol = "tf_ctl_mg_pre_short_tail", .gate = .shapes } },
};

/// The `mg_prefill` contract entry (contract_families.zig): every registration, then the controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var mod = try hip.Module.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.mg_prefill)]);
    defer mod.unload();
    const fns = try mg.Kernels.load(mod, hip.kernels.arch);
    if (!fns.gfx12) {
        std.debug.print("N/A  hip mg_prefill: not served off gfx12\n", .{});
        return .{};
    }
    var ops = try hip.Module.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.ops)]);
    defer ops.unload();
    var ctl = try hip.Module.load(&r, &controls.bytes);
    defer ctl.unload();
    var cases: [registrations.len]Case = undefined;
    for (&cases, registrations) |*x, reg| x.* = .{ .rig = .{ .a = a, .r = &r, .s = s }, .fns = &fns, .reg = reg, .profile = profile, .arena = .init(a), .silu_mul = try ops.function("tf_silu_mul") };
    defer for (&cases) |*x| x.deinit();
    var list: [registrations.len]g.Kernel = undefined;
    for (&cases, &list) |*x, *k| {
        if (x.reg.control) |ct| x.planted = try ctl.function(ct.symbol);
        k.* = x.kernel();
    }
    var t: g.Tally = .{};
    try g.runAll(a, &list, 0x6d67, &t);
    return t;
}

fn depth(s: c.Shape) usize {
    return s.k;
}

// Served shapes cut for the float64 reference: q|k|v|gate as 512/128/128/512, o/down K, 1-row to 256-row tails.
const plain_served = [_]c.Shape{
    .{ .rows = 40, .n = 256, .k = 256 },   .{ .rows = 300, .n = 1280, .k = 256 }, .{ .rows = 1300, .n = 512, .k = 256 },
    .{ .rows = 77, .n = 384, .k = 512 },   .{ .rows = 64, .n = 256, .k = 6656 },  .{ .rows = 33, .n = 128, .k = 19968 },
    .{ .rows = 8192, .n = 128, .k = 256 }, .{ .rows = 1, .n = 256, .k = 6656 },   .{ .rows = 7, .n = 128, .k = 19968 },
};
const pair_served = [_]c.Shape{
    .{ .rows = 40, .n = 256, .k = 256 },  .{ .rows = 300, .n = 512, .k = 256 },  .{ .rows = 1300, .n = 256, .k = 256 },
    .{ .rows = 64, .n = 256, .k = 6656 }, .{ .rows = 33, .n = 128, .k = 19968 }, .{ .rows = 8192, .n = 128, .k = 256 },
    .{ .rows = 1, .n = 256, .k = 6656 },
};
const bytes_served = [_]c.Shape{
    .{ .rows = 40, .n = 256, .k = 256 },  .{ .rows = 300, .n = 512, .k = 256 },  .{ .rows = 1300, .n = 256, .k = 256 },
    .{ .rows = 64, .n = 256, .k = 6656 }, .{ .rows = 33, .n = 256, .k = 19968 }, .{ .rows = 8192, .n = 256, .k = 256 },
    .{ .rows = 1, .n = 256, .k = 6656 },
};

fn served(reg: Reg, profile: Profile) []const c.Shape {
    const all: []const c.Shape = if (reg.bytes) &bytes_served else if (reg.pair) &pair_served else &plain_served;
    return if (profile == .smoke or reg.control != null) all[0..2] else all;
}

fn spec(reg: Reg, profile: Profile) c.Spec {
    const k_tile: c.Tile = if (reg.check != null) .{ .size = 512, .step = 256, .min = 256 } else switch (reg.layout) {
        .records => .{ .size = 512, .step = 256, .min = 256 },
        .native => .{ .size = 128, .step = 64, .min = 64 },
    };
    const n_unit: usize = if (reg.bytes) 256 else 128;
    return .{
        .name = reg.name,
        .accum = .f32,
        .depth = depth,
        .ops = 1,
        .out = if (reg.f32_out) .f32 else .bf16,
        .replaces = if (reg.check) |ch| switch (ch) {
            .layouts => "its run (records layout)",
            .short => "tf_mg_pre_gemm_bf16 or tf_mg_pre_swiglu_bf16 (256-row blocks)",
        } else if (reg.bytes) "tf_mg_pre_gemm_bf16 (gate, up) then tf_silu_mul (bf16)" else null,
        .served = served(reg, profile),
        .tiles = .{ .{ .size = 256 }, .{ .size = n_unit, .step = n_unit, .min = n_unit }, k_tile },
    };
}

/// One registration's buffers and host side on one stream.
pub const Case = struct {
    rig: Rig,
    fns: *const mg.Kernels,
    reg: Reg,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    silu_mul: hip.Function,
    planted: ?hip.Function = null,
    host: ?ref.Host = null,
    args: mg.Args = undefined,
    x: u64 = 0,
    rec_w: [4]u64 = @splat(0),

    pub fn deinit(t: *Case) void {
        t.arena.deinit();
        t.rig.deinit();
    }

    const vt = g.hooks(Case);

    pub fn kernel(t: *Case) g.Kernel {
        return .{ .spec = spec(t.reg, t.profile), .ctx = t, .vt = &vt, .control = if (t.reg.control) |ct| ct.gate else null };
    }

    fn mode(t: *const Case) mg.Mode {
        return .{ .pair = t.reg.pair, .tall = t.reg.tall };
    }

    pub fn prepare(t: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const step: usize = if (t.reg.layout == .records or t.reg.check != null) 256 else 64;
        const unit: usize = if (t.reg.bytes) 256 else 128;
        if (shape.rows == 0 or shape.n == 0 or shape.n % unit != 0 or shape.k == 0 or shape.k % step != 0) return false;
        t.rig.reset();
        _ = t.arena.reset(.retain_capacity);
        const a = t.arena.allocator();
        t.host = try ref.build(a, shape, t.reg.pair, fill, seed);
        const h = &t.host.?;
        const rows, const k = .{ shape.rows, shape.k };
        t.x = try t.rig.input(std.mem.sliceAsBytes(h.x));
        var args: mg.Args = .{ .x = t.x, .seg = undefined, .ldx = @intCast(k), .m = @intCast(rows), .n = @intCast(shape.n), .k = @intCast(k), .nseg = @intCast(h.w.len), .y_f32 = @intFromBool(t.reg.f32_out), .rec = @intFromBool(t.reg.layout == .records) };
        @memset(&args.seg, .{ .w = 0, .y = 0, .s2 = 0, .ldy = 0, .n0 = 0, .n = 0 });
        var n0: usize = 0;
        for (h.w, args.seg[0..h.w.len]) |w, *sg| {
            const codes = if (t.reg.layout == .records) try ref.records(a, w, k) else w.codes;
            sg.* = .{ .w = try t.rig.input(codes), .s2 = w.s2, .y = 0, .ldy = @intCast(w.n), .n0 = if (t.reg.pair) 0 else @intCast(n0), .n = @intCast(w.n) };
            if (t.reg.layout == .native) sg.s = try t.rig.input(w.scales);
            n0 += w.n;
        }
        if (t.reg.check == .layouts) for (h.w, t.rec_w[0..h.w.len]) |w, *rw| {
            rw.* = try t.rig.input(try ref.records(a, w, k));
        };
        const elem: usize = if (t.reg.f32_out) 4 else 2;
        if (t.reg.pair) {
            args.seg[0].y = try t.rig.output(rows * h.w[0].n * 2);
        } else for (h.w, args.seg[0..h.w.len]) |w, *sg| {
            sg.y = try t.rig.output(rows * w.n * elem);
        }
        t.args = args;
        return true;
    }

    pub fn run(t: *Case) !void {
        const h = t.rig.s.handle;
        const fns = t.fns;
        const served_f = fns.function(t.mode());
        // a byte check's control is planted in its baseline run (again)
        const f = if (t.reg.check != null) served_f else t.planted orelse served_f;
        try fns.with(t.rig.r, f, t.args, t.mode(), h);
        try t.rig.s.synchronize();
    }

    pub fn count(t: *Case) usize {
        return t.host.?.count();
    }

    pub fn reference(t: *Case, want: []f64, mag: []f64) !void {
        try ref.outputs(&t.host.?, t.arena.allocator(), want, mag, null);
    }

    pub fn simulate(t: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        _ = order; // each output sums one chain in k order
        try ref.outputs(&t.host.?, t.arena.allocator(), out, null, acc);
    }

    /// SwiGLU's allowance from its rounding points (contract_mg_prefill_ref.pairAllow); the plain products' the spec's.
    pub fn bounds(t: *Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        const h = &t.host.?;
        const sp = spec(t.reg, t.profile);
        for (allow, want, mag, 0..) |*l, w, m, o| l.* = if (h.pair) ref.pairAllow(h, o, w) else if (h.fill == .stress) c.boundExact(sp, w) else c.bound(sp, h.shape, w, m);
    }

    /// gemm_bf16 on gate and up, then tf_silu_mul; a control's once the served kernel gives those bytes too.
    pub fn replaced(t: *Case) ![]const u8 {
        if (t.reg.check) |ch| return t.again(ch);
        const h = t.rig.s.handle;
        const f = t.host.?.w[0].n;
        const rows: usize = @intCast(t.args.m);
        var a = t.args;
        a.seg[1].n0 = @intCast(f);
        a.seg[0].y = try t.rig.scratch(rows * f * 2);
        a.seg[1].y = try t.rig.scratch(rows * f * 2);
        try t.fns.gemm(t.rig.r, a, h);
        const out = try t.rig.scratch(rows * f * 2);
        var args: hip.launch.Args = .{};
        try args.add(a.seg[0].y);
        try args.add(a.seg[1].y);
        try args.add(out);
        try args.add(@as(c_int, 2));
        try args.add(@as(c_longlong, @intCast(rows * f)));
        const blocks: u32 = @intCast((rows * f + 255) / 256);
        try hip.launch.launch(t.silu_mul, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, t.rig.s, &args);
        const want = try t.arena.allocator().dupe(u8, try t.rig.bytes(out, rows * f * 2));
        if (t.planted == null) return want;
        var plain = t.args;
        plain.seg[0].y = try t.rig.scratch(want.len);
        try t.fns.swiglu(t.rig.r, plain, h);
        if (!std.mem.eql(u8, want, try t.rig.bytes(plain.seg[0].y, want.len))) return error.ServedDiffersFromBaseline;
        return want;
    }

    /// The exact kernel's bytes again: on the records layout or on 256-row blocks.
    fn again(t: *Case, check: Check) ![]const u8 {
        const h = t.rig.s.handle;
        const fns = t.fns;
        var a = t.args;
        const nseg: usize = @intCast(a.nseg);
        if (check == .layouts) {
            a.rec = 1;
            for (a.seg[0..nseg], t.rec_w[0..nseg]) |*sg, w| sg.* = .{ .w = w, .s2 = sg.s2, .y = 0, .ldy = sg.ldy, .n0 = sg.n0, .n = sg.n };
        }
        var base_mode = t.mode();
        if (check == .short) base_mode.tall = false;
        try t.scratchOutputs(&a);
        try fns.with(t.rig.r, t.planted orelse fns.function(base_mode), a, base_mode, h);
        var out: std.ArrayList(u8) = .empty;
        for (a.seg[0..if (t.reg.pair) 1 else nseg]) |sg| try out.appendSlice(t.arena.allocator(), try t.rig.bytes(sg.y, t.outLen(sg)));
        return out.items;
    }

    fn outLen(t: *const Case, sg: mg.Seg) usize {
        const elem: usize = if (t.reg.f32_out) 4 else 2;
        return @as(usize, @intCast(t.args.m)) * @as(usize, @intCast(sg.n)) * elem;
    }

    fn scratchOutputs(t: *Case, a: *mg.Args) !void {
        for (a.seg[0..if (t.reg.pair) 1 else @as(usize, @intCast(a.nseg))]) |*sg| sg.y = try t.rig.scratch(t.outLen(sg.*));
    }
};
