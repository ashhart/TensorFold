//! TFQ blocks against Metal 3.1 and, on tensor-capable chips, the production M5 NAX baseline at 1 to 33 rows.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const controls = family.metal_tfq6_block_controls;
const qualification = family.metal_tfq6_qualification;
const Control = controls.Control;
const c = ct.spec;
const g = ct.gates;
const rig_ = @import("rig.zig");

const top = 8;
const routed = 11; // routed experts; the shared expert is id 11
const ids = routed + 1;
const hidden = 512;
const inter = 384;
const bm = 16;
const no_vec: u32 = 0xffffffff;
const Desc = extern struct { word_off: u64, sc_off: u32, su_off: u32, sv_off: u32, rate_x2: u32, flags: u32, rb_rates_off: u32 = 0, rb_woffs_off: u32 = 0, pad0: u32 = 0 };
const Blocks = extern struct { rows: u32, top: u32 = top, experts: u32 = routed, shared: u32 = routed, hidden: u32 = hidden, inter: u32 = inter, stage: u32, tiles: u32 };
const Bucket = extern struct { rows: u32, top_k: u32, experts: u32, tile_bm: u32 = bm };
const Moe = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32 = 0, eps: f32 = 0 };
const Tfq6 = extern struct { rows: u32 = 1, n: u32, k: u32, orig_n: u32, orig_k: u32, ldx: u32, ldo: u32, rate_x2: u32 = 0, has_su: u32, has_sv: u32 = 0, is_mixed: u32 = 0, add_res: u32 = 0, n_experts: u32 = 1, row_off: u32 = 0, k_off: u32 = 0, pad0: u32 = 0 };
comptime {
    if (@sizeOf(Desc) != 40 or @sizeOf(Blocks) != 32 or @sizeOf(Moe) != 32 or @sizeOf(Tfq6) != 64) @compileError("TFP6 launch ABI changed");
}

pub const Kind = enum { quant, gate_up, down };
const Proj = enum { gate, up, down };
fn shapesOf(n: usize, k: usize) [5]c.Shape {
    var out: [5]c.Shape = undefined;
    for ([_]usize{ 1, 2, 16, 32, 33 }, &out) |rows, *s| s.* = .{ .rows = rows, .n = n, .k = k };
    return out;
}
const up_shapes = shapesOf(inter, hidden);
const down_shapes = shapesOf(hidden, inter);
fn scheduleShapes(n: usize, k: usize) [16]c.Shape {
    var out: [16]c.Shape = undefined;
    for (&out, 1..) |*shape, rows| shape.* = .{ .rows = rows, .n = n, .k = k };
    return out;
}
const schedule_up = scheduleShapes(inter, hidden);
const schedule_down = scheduleShapes(hidden, inter);
fn none(_: c.Shape) usize {
    return 0;
}
/// Every rate 3-12 on every projection, gate and up at different rates for one expert.
fn rate(p: Proj, e: usize) u32 {
    const shift: usize = switch (p) {
        .gate => 0,
        .up => 5,
        .down => 3,
    };
    return @intCast(3 + (e + shift) % 10);
}
fn dims(p: Proj) [2]usize {
    return if (p == .down) .{ hidden, inter } else .{ inter, hidden };
}
fn ceil(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}
fn f16Bits(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

/// What a control breaks, which probe carries it and the gate it must turn red.
fn plan(control: Control) struct { kind: Kind, gate: ?g.Gate } {
    return switch (control) {
        .production => .{ .kind = .quant, .gate = null },
        .quant_scale => .{ .kind = .quant, .gate = .shapes },
        .dot_index, .dot_one, .gate_up_order, .gate_up_scales => .{ .kind = .gate_up, .gate = .shapes },
        .down_order, .expert_bound => .{ .kind = .down, .gate = .shapes },
        .nan_zero, .nan_payload => .{ .kind = .gate_up, .gate = .nonfinite },
    };
}

/// The replaced production pipelines, with an additional actual NAX baseline on tensor-capable chips.
pub const Base = struct {
    bucket: mtl.Pipeline,
    shared: mtl.Pipeline,
    gate_up: mtl.Pipeline,
    down: mtl.Pipeline,
    quant: mtl.Pipeline,
    nax: bool = false,
    fn init(device: mtl.Device, nax: bool, runtime: bool) !Base {
        const options: mtl.CompileOptions = if (runtime and device.tensorUnits()) mtl.CompileOptions.mlx() else .{ .language = mtl.types.languageVersion(3, 1) };
        const lib = try mtl.Library.fromSource(device, family.metal_tfq6_sources.source, options);
        defer lib.deinit();
        var pipes: [4]mtl.Pipeline = undefined;
        if (nax) {
            if (!family.metal_tfq6.pipelines.nax(mtl, device, &pipes)) return error.Qwen4BlockNaxUnavailable;
        } else try family.metal_tfq6.pipelines.build(mtl, device, lib, 0, &pipes, false);
        errdefer for (pipes) |p| p.deinit();
        const quant = try mtl.Pipeline.init(device, lib, "tfq6_fwht128_x_a8_bf16", false);
        errdefer quant.deinit();
        if (runtime) for (pipes ++ .{quant}) |pipe| {
            if (pipe.maxThreads() < 256 or pipe.simdWidth() != 32) return error.Qwen4SchedulePipelineLimit;
        };
        return .{ .bucket = pipes[0], .shared = pipes[1], .gate_up = pipes[2], .down = pipes[3], .nax = nax, .quant = quant };
    }
    fn deinit(b: *Base) void {
        inline for (.{ "bucket", "shared", "gate_up", "down", "quant" }) |field| @field(b, field).deinit();
    }
};

const Bad = enum { width, height, depth, threads };

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    base: *const Base,
    kind: Kind,
    control: Control,
    scheduling: bool = false,
    omit_work: bool = false,
    label: [96]u8 = undefined,
    pipes: [4]mtl.Pipeline,
    arena: ?std.heap.ArenaAllocator = null,
    rows: usize = 0,
    picks_host: []const i32 = &.{},
    descs_host: [3][ids]Desc = undefined,
    words: rig_.Ref = undefined,
    scales: rig_.Ref = undefined,
    vecs: rig_.Ref = undefined,
    descs: [3]rig_.Ref = undefined,
    x: rig_.Ref = undefined,
    x_shared: rig_.Ref = undefined,
    picks: rig_.Ref = undefined,
    out: [2]rig_.Ref = undefined,
    lens: [2]usize = .{ 0, 0 },
    xq: rig_.Ref = undefined,
    xsc: rig_.Ref = undefined,
    dot: rig_.Ref = undefined,
    tiles: [2]rig_.Ref = undefined,
    slots: [2]rig_.Ref = undefined,
    orig: [2]rig_.Ref = undefined,
    baseline: std.ArrayList(u8) = .empty,
    block_launches: usize = 0,
    nax_words: usize = 0,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, base: *const Base, kind: Kind, control: Control) !Probe {
        const text = try controls.text(a, control);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, .{ .language = mtl.types.languageVersion(3, 1) });
        defer lib.deinit();
        var pipes: [4]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        for ([_][]const u8{ "tfq6_block_quant", "tfq6_block_dot", "tfq6_block_gate_up", "tfq6_block_down" }, &pipes) |name, *p| {
            p.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .base = base, .kind = kind, .control = control, .pipes = pipes };
    }
    fn drop(p: *Probe) void {
        p.rig.reset();
        if (p.arena) |*arena| arena.deinit();
        p.arena = null;
    }
    pub fn deinit(p: *Probe) void {
        p.drop();
        p.rig.deinit();
        p.baseline.deinit(p.a);
        for (p.pipes) |pipe| pipe.deinit();
    }
    const vt = g.hooks(Probe);
    pub fn kernel(p: *Probe) g.Kernel {
        const what = switch (p.kind) {
            .quant => "tfq6_block_quant",
            .gate_up => "tfq6_block_quant, tfq6_block_dot, tfq6_block_gate_up",
            .down => "tfq6_block_quant, tfq6_block_dot, tfq6_block_down",
        };
        const name = if (p.scheduling)
            std.fmt.bufPrint(&p.label, "{s}qwen4 tfp6 schedule {t}", .{ if (p.omit_work) "control: " else "", p.kind }) catch unreachable
        else if (p.control == .production)
            std.fmt.bufPrint(&p.label, "qwen4 blocks {s}{t}", .{ if (p.base.nax) "M5 NAX " else "", p.kind }) catch unreachable
        else
            std.fmt.bufPrint(&p.label, "control: qwen4 blocks {t}, {t}", .{ p.kind, p.control }) catch unreachable;
        return .{ .ctx = p, .vt = &vt, .control = if (p.omit_work) .shapes else plan(p.control).gate, .spec = .{
            .name = name,
            .accum = .none,
            .depth = none,
            .out = .raw,
            .served = if (p.scheduling) (if (p.kind == .down) &schedule_down else &schedule_up) else (if (p.kind == .down) &down_shapes else &up_shapes),
            .replaces = switch (p.kind) {
                .quant => "tfq6_fwht128_x_a8_bf16",
                .gate_up => if (p.base.nax) "M5 NAX tfq6_moe_gu_swiglu_batched_a8" else "tfq6_moe_gu_swiglu_batched_a8",
                .down => if (p.base.nax) "M5 NAX tfq6_moe_down_batched_a8_bf16" else "tfq6_moe_down_batched_a8_bf16",
            },
            .nan = .{ .stated = "non-finite scales and inputs reach the same outputs as the batched kernels'" },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = what },
        } };
    }

    fn stage(p: *const Probe) u32 {
        return @intFromBool(p.kind == .down);
    }
    fn routedTiles(p: *const Probe) usize {
        return ceil(p.rows * top, bm) + (if (p.scheduling) @as(usize, 256) else routed);
    }
    fn params(p: *const Probe) Blocks {
        return .{ .rows = @intCast(p.rows), .stage = p.stage(), .tiles = if (p.rows == 1) 0 else @intCast(@min(p.routedTiles(), p.rows * top)) };
    }
    fn units(p: *const Probe) usize {
        return p.rows * (top + 1);
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        const want = if (p.kind == .down) down_shapes[0] else up_shapes[0];
        if (s.rows == 0 or s.rows > 33 or s.n != want.n or s.k != want.k) return false;
        p.drop();
        p.arena = .init(p.a);
        const a = p.arena.?.allocator();
        p.rows = s.rows;
        p.block_launches = 0;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // Weights: random codes at every rate, signed block scales, su and sv on some experts only.
        var counts = [3]usize{ 0, 0, 0 };
        for (std.enums.values(Proj)) |proj| for (0..ids) |e| {
            const nk = dims(proj);
            counts[0] += nk[0] / 128 * (nk[1] / 128) * 64 * 4 * rate(proj, e);
            counts[1] += nk[0] / 128 * (nk[1] / 128);
            counts[2] += nk[0] + nk[1];
        };
        const words = try a.alloc(u32, counts[0]);
        const scales = try a.alloc(u16, counts[1]);
        const vecs = try a.alloc(u16, counts[2]);
        for (words) |*w| w.* = rng.int(u32);
        for (scales) |*v| v.* = f16Bits((0.25 + @as(f32, @floatFromInt(rng.uintLessThan(u8, 64))) / 64) * (if (rng.boolean()) @as(f32, -1) else 1));
        for (vecs) |*v| v.* = f16Bits((0.5 + @as(f32, @floatFromInt(rng.uintLessThan(u8, 32))) / 32) * (if (rng.boolean()) @as(f32, -1) else 1));
        var at = [3]usize{ 0, 0, 0 };
        for (std.enums.values(Proj), 0..) |proj, pi| for (0..ids) |e| {
            const nk = dims(proj);
            const su: u32 = if (e % 4 == 3) no_vec else @intCast(at[2]);
            const sv: u32 = if (e % 4 == 3 or e % 4 == 1) no_vec else @intCast(at[2] + nk[1]);
            const flags: u32 = 8 | @as(u32, @intFromBool(su != no_vec)) | (@as(u32, @intFromBool(sv != no_vec)) << 1);
            p.descs_host[pi][e] = .{ .word_off = at[0], .sc_off = @intCast(at[1]), .su_off = su, .sv_off = sv, .rate_x2 = rate(proj, e), .flags = flags };
            at[0] += nk[0] / 128 * (nk[1] / 128) * 64 * 4 * rate(proj, e);
            at[1] += nk[0] / 128 * (nk[1] / 128);
            at[2] += nk[0] + nk[1];
        };
        if (fill == .nonfinite) {
            scales[p.descs_host[0][2].sc_off] = 0x7e00; // NaN gate block scale
            scales[p.descs_host[1][5].sc_off + 1] = 0x7c00; // +Inf up block scale
            scales[p.descs_host[2][4].sc_off + 2] = 0xfc00; // -Inf down block scale
        }
        // Inputs: rows of BF16 with an all-zero row, and the activations the down stage reads.
        const width: usize = if (p.kind == .down) inter else hidden;
        const x = try a.alloc(u16, p.rows * @as(usize, if (p.kind == .down) top else 1) * width);
        const x_shared = try a.alloc(u16, p.rows * width);
        for ([_][]u16{ x, x_shared }) |buf| for (buf, 0..) |*v, i| {
            v.* = if ((i / width) % 7 == 3) 0 else c.toBf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i16, -64, 64))) / 16);
        };
        if (fill == .nonfinite and p.rows > 2) {
            x[width + 3] = 0x7f80;
            x[2 * width + 200] = 0x7fc0;
            x_shared[5] = 0xff80;
        }
        // Picks: valid routed IDs, repeats allowed, and IDs the bucketing skips (the shared ID, -1, 0x7fffffff).
        const picks = try a.alloc(i32, p.rows * top);
        for (picks, 0..) |*v, i| {
            const row = i / top;
            const slot = i % top;
            if (p.scheduling) {
                // Eight experts each hold exactly rows slots; companion order rotates without changing occupancy.
                v.* = @intCast((slot + row + seed % top) % top);
            } else {
                v.* = @intCast(rng.uintLessThan(u32, routed));
                if (row % 5 == 0 and slot == 7) v.* = routed;
                if (row % 5 == 2 and slot == 3) v.* = -1;
                if (row % 5 == 4 and slot == 6) v.* = std.math.maxInt(i32);
            }
        }
        // Row 0 picks the experts whose block scales the non-finite fill plants.
        if (!p.scheduling) {
            picks[0] = 2;
            picks[1] = 5;
            picks[2] = 4;
            // Rate 9 on gate, up and down respectively, even in the one-row fixture.
            if (p.rows == 1) {
                picks[3] = 6;
                picks[4] = 1;
                picks[5] = 3;
            }
        }
        p.picks_host = picks;
        const r = &p.rig;
        p.words = try r.input(std.mem.sliceAsBytes(words));
        p.scales = try r.input(std.mem.sliceAsBytes(scales));
        p.vecs = try r.input(std.mem.sliceAsBytes(vecs));
        for (&p.descs, &p.descs_host) |*ref, *list| ref.* = try r.input(std.mem.sliceAsBytes(list));
        p.x = try r.input(std.mem.sliceAsBytes(x));
        p.x_shared = try r.input(std.mem.sliceAsBytes(x_shared));
        p.picks = try r.input(std.mem.sliceAsBytes(picks));
        const n_out: usize = if (p.kind == .down) hidden else inter;
        p.lens = if (p.kind == .quant) .{ p.units() * 2 * hidden, p.units() * 2 * (hidden / 128) * 4 } else .{ p.rows * top * n_out * 2, p.rows * n_out * 2 };
        for (&p.out, &p.orig, p.lens) |*o, *b, len| {
            o.* = try r.output(len);
            b.* = try r.scratch(len);
        }
        const sizes = family.metal_tfq6_plan.blockBytes(p.rows, hidden, inter);
        p.xq = try r.scratch(sizes[0]);
        p.xsc = try r.scratch(sizes[1]);
        p.dot = try r.scratch(sizes[2]);
        p.tiles = .{ try r.scratch(p.routedTiles() * 16), try r.scratch(ceil(p.rows, bm) * 16) };
        p.slots = .{ try r.scratch(p.rows * top * 4), try r.scratch(p.rows * 4) };
        return true;
    }
    pub fn count(p: *Probe) usize {
        return p.lens[0] + p.lens[1];
    }

    fn set(e: mtl.ComputeEncoder, refs: []const rig_.Ref) void {
        for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
    }
    fn grid(want: mtl.Size, threads: usize, bad: ?Bad) [2]mtl.Size {
        var groups = want;
        var size = mtl.Size.of(threads, 1, 1);
        if (bad) |b| switch (b) {
            .width => groups.width += 1,
            .height => groups.height += 1,
            .depth => groups.depth += 1,
            .threads => size.width = threads / 2,
        };
        return .{ groups, size };
    }
    /// One block launch as blockPass encodes it: 0 quant, 1 dot, 2 gate_up or down; `bad` breaks its grid.
    fn block(p: *Probe, e: mtl.ComputeEncoder, which: usize, bad: ?Bad) void {
        if (which == 1 and bad == null) p.block_launches += 1;
        const blocks = p.params();
        const down = p.kind == .down;
        const projs: usize = if (down) 1 else 2;
        const k: usize = if (down) inter else hidden;
        const n: usize = if (down) hidden else inter;
        const first = p.descs[if (down) 2 else 0];
        const second = p.descs[if (down) 2 else 1];
        const jobs = if (blocks.tiles == 0) p.units() else blocks.tiles + ceil(p.rows, bm);
        var at: usize = 0;
        const shape = switch (which) {
            0 => blk: {
                e.setPipeline(p.pipes[0]);
                const xsc: rig_.Ref = if (p.kind == .quant) p.out[1] else p.xsc;
                set(e, &.{ p.vecs, first, second, p.x, if (down) p.x_shared else p.x, p.picks, p.xq, xsc });
                at = 8;
                break :blk grid(mtl.Size.of(k / 128, p.units() * projs, 1), 32, bad);
            },
            1 => blk: {
                e.setPipeline(p.pipes[1]);
                set(e, &.{ p.words, first, second, p.picks, p.tiles[0], p.slots[0], p.xq, p.dot });
                at = 8;
                break :blk grid(mtl.Size.of(k / 128, n / 128, jobs * projs), 128, bad);
            },
            else => blk: {
                e.setPipeline(p.pipes[if (down) 3 else 2]);
                if (down) set(e, &.{ p.scales, p.vecs, first, p.picks, p.dot, p.xsc, p.out[0], p.out[1] }) else set(e, &.{ p.scales, p.vecs, first, second, p.picks, p.dot, p.xsc, p.out[0], p.out[1] });
                at = if (down) 8 else 9;
                break :blk grid(mtl.Size.of(n / 128, p.units(), 1), 32, bad);
            },
        };
        e.setBytes(std.mem.asBytes(&blocks), at);
        e.dispatchGroups(shape[0], shape[1]);
        e.barrier();
    }
    fn bucket(p: *Probe, e: mtl.ComputeEncoder) void {
        const params_: Bucket = .{ .rows = @intCast(p.rows), .top_k = top, .experts = if (p.scheduling) 256 else routed };
        e.setPipeline(p.base.bucket);
        set(e, &.{ p.picks, p.tiles[0], p.slots[0] });
        e.setBytes(std.mem.asBytes(&params_), 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
    }
    pub fn run(p: *Probe) !void {
        if (p.scheduling) {
            const pass = p.rig.begin();
            p.batched(pass.e, p.out, true);
            try p.rig.finish(pass);
            return;
        }
        if (p.kind == .quant) @memset(p.rig.bytes(p.xq, p.lens[0] * 4), 0xff);
        const pass = p.rig.begin();
        if (p.kind != .quant and p.rows > 1) p.bucket(pass.e);
        p.block(pass.e, 0, null);
        if (p.kind != .quant) {
            p.block(pass.e, 1, null);
            p.block(pass.e, 2, null);
        }
        try p.rig.finish(pass);
        // The quantizer stores each int8 as FP32 for the dot kernel; its contract is over the int8 those words hold.
        if (p.kind == .quant) controls.quantBytes(@alignCast(std.mem.bytesAsSlice(u32, p.rig.bytes(p.xq, p.lens[0] * 4))), p.rig.bytes(p.out[0], p.lens[0]));
    }

    /// The batched kernels' bytes on the prepared inputs, laid out as the block outputs.
    pub fn replaced(p: *Probe) ![]const u8 {
        for (p.orig, p.lens) |ref, len| @memset(p.rig.bytes(ref, len), 0xff);
        const pass = p.rig.begin();
        const e = pass.e;
        if (p.kind == .quant) {
            for (0..p.units()) |u| for (0..2) |proj| {
                const expert = p.expertOf(u) orelse continue;
                const d = p.descs_host[proj][expert];
                const has_su = d.flags & 1 != 0 and d.su_off != no_vec;
                const row = if (u < p.rows * top) u / top else u - p.rows * top;
                const slot = u * 2 + proj;
                e.setPipeline(p.base.quant);
                e.setBuffer(p.x.buf, p.x.off + row * hidden * 2, 0);
                e.setBuffer(p.vecs.buf, p.vecs.off + if (has_su) @as(usize, d.su_off) * 2 else 0, 1);
                e.setBuffer(p.orig[0].buf, p.orig[0].off + slot * hidden, 2);
                e.setBuffer(p.orig[1].buf, p.orig[1].off + slot * (hidden / 128) * 4, 3);
                const params_: Tfq6 = .{ .n = hidden, .k = hidden, .orig_n = hidden, .orig_k = hidden, .ldx = hidden, .ldo = hidden, .has_su = @intFromBool(has_su) };
                e.setBytes(std.mem.asBytes(&params_), 4);
                e.dispatchGroups(mtl.Size.of(hidden / 128, 1, 1), mtl.Size.of(32, 1, 1));
            };
        } else {
            p.batched(e, p.orig, false);
        }
        try p.rig.finish(pass);
        p.baseline.clearRetainingCapacity();
        for (p.orig, p.lens) |ref, len| try p.baseline.appendSlice(p.a, p.rig.bytes(ref, len));
        if (p.base.nax) {
            const words = try qualification.requireEqual(try p.rig.outputBytes(), p.baseline.items, p.base.nax, p.block_launches);
            p.nax_words += words.total;
        }
        return p.baseline.items;
    }
    fn batched(p: *Probe, e: mtl.ComputeEncoder, outputs: [2]rig_.Ref, tight: bool) void {
        p.bucket(e);
        const shared: Bucket = .{ .rows = @intCast(p.rows), .top_k = 1, .experts = ids };
        e.setPipeline(p.base.shared);
        set(e, &.{ p.tiles[1], p.slots[1] });
        e.setBytes(std.mem.asBytes(&shared), 2);
        e.dispatchThreads(mtl.Size.of(p.rows, 1, 1), mtl.Size.of(64, 1, 1));
        e.barrier();
        const down = p.kind == .down;
        const n: usize = if (down) hidden else inter;
        const k: usize = if (down) inter else hidden;
        for (0..2) |i| {
            const moe: Moe = .{ .rows = @intCast(p.rows), .top_k = if (i == 0) top else 1, .n = @intCast(n), .k = @intCast(k), .orig_n = @intCast(n), .orig_k = @intCast(k) };
            const capacity = if (i == 0) p.routedTiles() else ceil(p.rows, bm);
            const tiles = if (tight and p.omit_work and i == 0) 1 else family.metal_tfq6_schedule.gridTiles(capacity, p.rows, if (i == 0) top else 1, tight);
            const input = if (i == 1 and down) p.x_shared else p.x;
            e.setPipeline(if (down) p.base.down else p.base.gate_up);
            // rb_rates and rb_woffs are never read for uniform-rate experts
            if (down) set(e, &.{ p.words, p.scales, p.vecs, p.vecs, p.vecs, p.descs[2], input, p.tiles[i], p.slots[i], outputs[i] }) else set(e, &.{ p.words, p.scales, p.vecs, p.vecs, p.vecs, p.descs[0], p.descs[1], input, p.tiles[i], p.slots[i], outputs[i] });
            e.setBytes(std.mem.asBytes(&moe), if (down) 10 else 11);
            e.dispatchGroups(mtl.Size.of(tiles, n / 128, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
        }
    }
    fn expertOf(p: *const Probe, unit: usize) ?usize {
        if (unit >= p.rows * top) return if (unit < p.units()) routed else null;
        const e: u32 = @bitCast(p.picks_host[unit]);
        return if (e < routed) e else null;
    }
    pub fn reference(_: *Probe, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    /// Non-finite inputs must match every bit of the batched kernels and reach some output.
    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        const got = try p.a.dupe(u8, try p.rig.outputBytes());
        defer p.a.free(got);
        return controls.compare(got, try p.replaced(), if (p.kind == .quant) p.lens[0] else null);
    }

    /// Each launch the probe makes, with a grid axis or its group size wrong, must leave its outputs as poisoned.
    pub fn badLaunches(p: *Probe) !void {
        if (!try p.prepare((if (p.kind == .down) down_shapes else up_shapes)[1], .random, 7)) return error.Qwen4BlockFixture;
        defer p.drop();
        const steps: []const usize = if (p.kind == .quant) &.{0} else &.{ 1, 2 };
        for (steps) |which| for (std.enums.values(Bad)) |bad| {
            if (bad == .depth and which != 1) continue;
            const targets: []const rig_.Ref = switch (which) {
                0 => &.{ p.xq, p.out[1] },
                1 => &.{p.dot},
                else => &.{ p.out[0], p.out[1] },
            };
            const lens: []const usize = switch (which) {
                0 => &.{ p.lens[0] * 4, p.lens[1] },
                1 => &.{family.metal_tfq6_plan.blockBytes(p.rows, hidden, inter)[2]},
                else => &p.lens,
            };
            for (targets, lens) |ref, len| @memset(p.rig.bytes(ref, len), 0xff);
            const pass = p.rig.begin();
            p.block(pass.e, which, bad);
            try p.rig.finish(pass);
            for (targets, lens) |ref, len| for (p.rig.bytes(ref, len)) |byte| if (byte != 0xff) return error.Qwen4BlockBadLaunchWrote;
            if (!try p.rig.intact()) return error.Qwen4BlockBadLaunchGuard;
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    base: Base,
    schedule_base: ?Base = null,
    nax_base: ?Base = null,
    probes: std.ArrayList(Probe) = .empty,
    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        const base = Base.init(device, false, false) catch |err| {
            a.destroy(s);
            return err;
        };
        s.* = .{ .a = a, .base = base };
        errdefer s.destroy();
        if (device.tensorUnits()) s.nax_base = try Base.init(device, true, false);
        try s.probes.ensureTotalCapacity(a, std.enums.values(Control).len + 8);
        for (std.enums.values(Control)) |control| {
            const kinds: []const Kind = if (control == .production) &.{ .quant, .gate_up, .down } else &.{plan(control).kind};
            for (kinds) |kind| {
                s.probes.appendAssumeCapacity(try Probe.init(a, device, queue, &s.base, kind, control));
                const probe = &s.probes.items[s.probes.items.len - 1];
                if (control == .production) try probe.badLaunches();
                const k = probe.kernel();
                if (only == null or std.mem.indexOf(u8, k.spec.name, only.?) != null) try out.append(a, k);
            }
        }
        if (only == null or std.mem.indexOf(u8, "qwen4 tfp6 schedule", only.?) != null) {
            s.schedule_base = try Base.init(device, false, true);
            for ([_]Kind{ .gate_up, .down }) |kind| for ([_]bool{ false, true }) |omit| {
                s.probes.appendAssumeCapacity(try Probe.init(a, device, queue, &s.schedule_base.?, kind, .production));
                const probe = &s.probes.items[s.probes.items.len - 1];
                probe.scheduling = true;
                probe.omit_work = omit;
                try out.append(a, probe.kernel());
            };
        }
        if (s.nax_base) |*nax| for ([_]Kind{ .gate_up, .down }) |kind| {
            s.probes.appendAssumeCapacity(try Probe.init(a, device, queue, nax, kind, .production));
            const probe = &s.probes.items[s.probes.items.len - 1];
            const k = probe.kernel();
            if (only == null or std.mem.indexOf(u8, k.spec.name, only.?) != null) try out.append(a, k);
        };
        return s;
    }
    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |*p| {
            if (p.base.nax and p.nax_words != 0) std.log.info("qwen4 blocks M5 NAX {t}: 0 of {d} words differ", .{ p.kind, p.nax_words });
            p.deinit();
        }
        s.probes.deinit(s.a);
        if (s.schedule_base) |*base| base.deinit();
        if (s.nax_base) |*base| base.deinit();
        s.base.deinit();
        s.a.destroy(s);
    }
};
