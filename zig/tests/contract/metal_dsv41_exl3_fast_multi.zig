//! Narrow32, each coalesced bucket and the halves-5 mcg rows kernels: gates, narrow16 replacement bytes, controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const planner = @import("metal_dsv41_exl3_fast_plan.zig");
const rows_planner = @import("metal_dsv41_exl3_fast_rows_plan.zig");
const c = contract.spec;
const g = contract.gates;
const fast = tf.exl3_fast;
const fmt = tf.exl3_projection.format;
const experts = 8;
const stress_x: f16 = 512;
/// `one` and `r1` to `r4`: the halves-5 mcg table's one-width launch and its planned jobs of that many rows.
const Mode = enum { narrow32, singleton, h6, h5, h8, other, one, r1, r2, r3, r4 };
const Fault = enum { clean, nonfinite, shapes, sums, repeat };
const Variant = struct { mode: Mode, halves: u16 = 4, book: fmt.Codebook = .mul1, shifted: bool = false, tail: bool = false };
const symbols = [_][]const u8{
    "tf_exl3_fast_routed_narrow32", "tf_exl3_fast_moe_multi_r1_32", "tf_exl3_fast_moe_multi_h6_r4",
    "tf_exl3_fast_moe_multi_h5_r4", "tf_exl3_fast_moe_multi_h8_r4", "tf_exl3_fast_moe_multi_other",
    "tf_exl3_fast_routed_h5mcg32",  "tf_exl3_fast_moe_rows_r1",     "tf_exl3_fast_moe_rows_r2",
    "tf_exl3_fast_moe_rows_r3",     "tf_exl3_fast_moe_rows_r4",
};
/// Rows an expert takes in a rows-kernel mode's routes, or 0 for the other modes.
fn perJob(mode: Mode) usize {
    return switch (mode) {
        .one, .r1 => 1,
        .r2 => 2,
        .r3 => 3,
        .r4 => 4,
        else => 0,
    };
}
const served = [_]c.Shape{
    .{ .rows = 8, .n = 128, .k = 5120 },
    .{ .rows = 1, .n = 256, .k = 512 },
    .{ .rows = 2, .n = 256, .k = 512 },
    .{ .rows = 3, .n = 256, .k = 512 },
    .{ .rows = 4, .n = 256, .k = 512 },
    .{ .rows = 5, .n = 256, .k = 512 },
    .{ .rows = 6, .n = 256, .k = 512 },
    .{ .rows = 7, .n = 256, .k = 512 },
    .{ .rows = 8, .n = 2304, .k = 5120 },
    .{ .rows = 8, .n = 5120, .k = 2304 },
    .{ .rows = 128, .n = 128, .k = 128 },
};
/// The rows planner takes 108 picks at most.
const served_rows: []const c.Shape = served[0 .. served.len - 1] ++ [_]c.Shape{.{ .rows = 108, .n = 128, .k = 128 }};

fn depth(s: c.Shape) usize {
    return s.k + 16;
}

pub fn controlSource(a: std.mem.Allocator, fault: Fault) ![]u8 {
    if (fault == .nonfinite) {
        const needle = "const float r = fma(x, w, acc);";
        if (std.mem.count(u8, sources.core_exl3_fast, needle) != 1) return error.ControlSourceChanged;
        return std.mem.replaceOwned(u8, a, sources.core_exl3_fast, needle, "const float r = fma(isfinite(x) ? x : 0.0f, w, acc);");
    }
    const ctl: u8 = if (fault == .shapes) 2 else if (fault == .sums) 3 else 0;
    return std.fmt.allocPrint(a, "#define TF_FAST_CTL {d}\n{s}", .{ ctl, sources.core_exl3_fast });
}

/// The rows planner with a down grid one threadgroup too wide.
fn rowsPlanControl(a: std.mem.Allocator) ![]u8 {
    const needle = "plans[0].ind[k][0] = live * (a.dn_n / t16);";
    if (std.mem.count(u8, sources.core_exl3_fast, needle) != 1) return error.ControlSourceChanged;
    return std.mem.replaceOwned(u8, a, sources.core_exl3_fast, needle, "plans[0].ind[k][0] = live * (a.dn_n / t16 + 1u);");
}

const Probe = struct {
    rig: rig_.Rig,
    pipes: *const fast.Pipelines,
    baseline: *const fast.Pipelines,
    v: Variant,
    fault: Fault,
    name: []const u8,
    shape: c.Shape = undefined,
    words: [experts][]i16 = @splat(&.{}),
    weights: [experts][]f16 = @splat(&.{}),
    trellis: [experts]rig_.Ref = undefined,
    desc_h: [experts]fast.ExpertDescriptor = undefined,
    xh: []f16 = &.{},
    routes_h: []u32 = &.{},
    x: rig_.Ref = undefined,
    routes: rig_.Ref = undefined,
    descs: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    ref: rig_.Ref = undefined,
    plan: rig_.Ref = undefined,

    fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = .{
                .name = p.name,
                .accum = .f32,
                .depth = depth,
                .out = .f32,
                .replaces = "tf_exl3_fast_routed_narrow",
                .tiles = .{ .{ .size = 4 }, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } },
                .served = if (perJob(p.v.mode) != 0) served_rows else &served,
            },
            .ctx = p,
            .vt = &vt,
            .control = switch (p.fault) {
                .clean => null,
                .nonfinite => .nonfinite,
                .shapes => .shapes,
                .sums => .sums,
                .repeat => .repeat,
            },
        };
    }

    const vt = g.hooks(Probe);

    fn drop(p: *Probe) void {
        for (0..experts) |i| {
            p.rig.a.free(p.words[i]);
            p.rig.a.free(p.weights[i]);
            p.words[i] = &.{};
            p.weights[i] = &.{};
        }
        p.rig.a.free(p.xh);
        p.rig.a.free(p.routes_h);
        p.xh = &.{};
        p.routes_h = &.{};
        p.rig.reset();
    }

    fn deinit(p: *Probe) void {
        p.drop();
        p.rig.deinit();
        p.rig.a.free(p.name);
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 128 or s.n % 128 != 0 or s.k % 128 != 0) return false;
        const per = perJob(p.v.mode);
        if (per != 0 and s.rows > fast.moe_rows_max_slots) return false;
        p.drop();
        p.shape = s;
        const a = p.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..experts) |i| {
            const halves: u16 = switch (p.v.mode) {
                .narrow32 => ([_]u16{ 6, 5, 8, 4, 10, 12, 3, 6 })[i],
                .singleton => ([_]u16{ 6, 5, 8, 4 })[i % 4],
                .h6 => 6,
                .h5 => 5,
                .h8 => 8,
                .other => p.v.halves,
                .one, .r1, .r2, .r3, .r4 => 5,
            };
            const width = fmt.Width{ .halves = halves };
            p.words[i] = try a.alloc(i16, (s.k / 16) * (s.n / 16) * width.tileWords());
            for (p.words[i]) |*w| w.* = if (fill == .stress) -1 else rng.int(i16);
            const pad: usize = if (p.v.shifted) 2 else 0;
            const padded = try a.alloc(u8, pad + p.words[i].len * 2);
            defer a.free(padded);
            @memset(padded[0..pad], 0);
            @memcpy(padded[pad..], std.mem.sliceAsBytes(p.words[i]));
            p.trellis[i] = try p.rig.input(padded);
            var d = std.mem.zeroes(fast.ExpertDescriptor);
            d.trellis = p.trellis[i].buf.gpuAddress() + p.trellis[i].off + pad;
            if (d.trellis % 4 != pad) return error.TrellisAlignment;
            d.halves = halves;
            d.codebook = @backingInt(p.v.book);
            d.tile_n_stride = width.tileWords() * 2;
            d.tile_k_stride = (s.n / 16) * d.tile_n_stride;
            d.reserved = if (p.v.tail and i % 2 == 0) @intCast(s.n - 16) else 0;
            p.desc_h[i] = d;
        }
        p.xh = try a.alloc(f16, s.rows * s.k);
        for (p.xh) |*x| x.* = if (fill == .stress) stress_x else @floatCast(rng.float(f32) * 2 - 1);
        if (fill == .nonfinite) {
            p.xh[3] = std.math.nan(f16);
            p.xh[s.k + 5] = std.math.inf(f16);
            p.xh[2 * s.k + 7] = -std.math.inf(f16);
            p.xh[3 * s.k + 1] = std.math.inf(f16);
            p.xh[3 * s.k + 9] = -std.math.inf(f16);
        }
        p.routes_h = try a.alloc(u32, s.rows);
        for (p.routes_h, 0..) |*r, i| r.* = @intCast(switch (p.v.mode) {
            .narrow32, .singleton => i % experts,
            .one, .r1, .r2, .r3, .r4 => i / per % experts,
            else => if (s.rows < 4) 0 else i % 2,
        });
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.xh));
        p.routes = try p.rig.input(std.mem.sliceAsBytes(p.routes_h));
        p.descs = try p.rig.input(std.mem.sliceAsBytes(&p.desc_h));
        p.y = try p.rig.output(s.rows * s.n * 4);
        @memset(p.rig.bytes(p.y, s.rows * s.n * 4), 0);
        p.ref = try p.rig.scratch(s.rows * s.n * 4);
        @memset(p.rig.bytes(p.ref, s.rows * s.n * 4), 0);
        p.plan = try p.rig.scratch(2 * @sizeOf(rows_planner.Plan));
        @memset(p.rig.bytes(p.plan, 2 * @sizeOf(rows_planner.Plan)), 0xff);
        return true;
    }

    fn args(p: *Probe) fast.FastArgs {
        var a = std.mem.zeroes(fast.FastArgs);
        a.k = @intCast(p.shape.k);
        a.n = @intCast(p.shape.n);
        a.rows = @intCast(p.shape.rows);
        a.experts = experts;
        a.splits = 1;
        return a;
    }

    fn bind(p: *Probe, e: mtl.ComputeEncoder, ids: rig_.Ref, y: rig_.Ref, pipes: *const fast.Pipelines) void {
        for (p.trellis) |tr| e.useResource(tr.buf, mtl.ResourceUsage.read);
        e.setBuffer(p.x.buf, p.x.off, 0);
        e.setBuffer(p.descs.buf, p.descs.off, 1);
        e.setBuffer(ids.buf, ids.off, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(p.args(), 4);
        e.setBuffer(pipes.codebook_table, 0, 5);
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        var y = p.y;
        if (p.fault == .repeat) y.off += 4;
        if (p.v.mode == .narrow32 or p.v.mode == .one) {
            pass.e.setPipeline(if (p.v.mode == .one) p.pipes.routed_h5mcg32 else p.pipes.routed_narrow32);
            p.bind(pass.e, p.routes, y, p.pipes);
            pass.e.dispatchGroups(.{ .width = p.shape.n / 32, .height = p.shape.rows }, .{ .width = 256 });
        } else if (perJob(p.v.mode) != 0) {
            // the down plan alone: this table holds no up matrices for the gate/up plan's jobs
            const n: u32 = @intCast(p.shape.n);
            pass.e.setPipeline(p.baseline.moe_rows_plan);
            pass.e.setBuffer(p.routes.buf, p.routes.off, 0);
            pass.e.setBuffer(p.plan.buf, p.plan.off, 1);
            pass.e.setValue(fast.RowsPlanArgs{ .slots = @intCast(p.shape.rows), .experts = experts, .gu_n = n, .dn_n = n }, 2);
            pass.e.dispatchGroups(.{ .width = 1 }, .{ .width = 128 });
            pass.e.barrier();
            for (p.pipes.moe_rows, 0..) |pipe, b| {
                pass.e.setPipeline(pipe);
                p.bind(pass.e, p.plan, y, p.pipes);
                pass.e.dispatchIndirect(p.plan.buf, p.plan.off + b * 16, .{ .width = 256 });
            }
        } else {
            pass.e.setPipeline(p.baseline.moe_multi_plan);
            pass.e.setBuffer(p.routes.buf, p.routes.off, 0);
            pass.e.setBuffer(p.descs.buf, p.descs.off, 1);
            pass.e.setBuffer(p.plan.buf, p.plan.off, 2);
            pass.e.setValue(p.args(), 3);
            pass.e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
            pass.e.barrier();
            for (p.pipes.moe_multi_buckets, 0..) |pipe, b| {
                pass.e.setPipeline(pipe);
                p.bind(pass.e, p.plan, y, p.pipes);
                pass.e.dispatchIndirect(p.plan.buf, p.plan.off + b * 16, .{ .width = 256 });
            }
        }
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        const pass = p.rig.begin();
        pass.e.setPipeline(p.baseline.routed_narrow);
        p.bind(pass.e, p.routes, p.ref, p.baseline);
        pass.e.dispatchGroups(.{ .width = p.shape.n / 16, .height = p.shape.rows }, .{ .width = 256 });
        try p.rig.finish(pass);
        return p.rig.bytes(p.ref, p.count() * 4);
    }

    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.shape.n;
    }

    fn outputs(p: *Probe, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const s = p.shape;
        const terms = try p.rig.a.alloc(f64, s.k);
        defer p.rig.a.free(terms);
        for (0..s.rows) |r| {
            const ei = p.routes_h[r];
            if (p.weights[ei].len == 0) {
                p.weights[ei] = try p.rig.a.alloc(f16, s.k * s.n);
                fmt.unpack(.{ .halves = @intCast(p.desc_h[ei].halves) }, p.v.book, p.words[ei], s.k / 16, s.n / 16, p.weights[ei]);
            }
            const width = if (p.desc_h[ei].reserved == 0) s.n else p.desc_h[ei].reserved;
            for (0..s.n) |j| {
                var total: f64 = 0;
                var magnitude: f64 = 0;
                if (j < width) for (terms, 0..) |*t, k| {
                    t.* = @as(f64, p.xh[r * s.k + k]) * @as(f64, p.weights[ei][k * s.n + j]);
                    total += t.*;
                    magnitude += @abs(t.*);
                };
                want[r * s.n + j] = if (j < width and acc != null) contract.rows.sumIn(acc.?, order, terms) else total;
                if (mag) |m| m[r * s.n + j] = magnitude;
            }
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.outputs(out, null, acc, order);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    pipes: [4]?fast.Pipelines = @splat(null),
    probes: std.ArrayList(*Probe) = .empty,
    plans: std.ArrayList(*planner.Probe) = .empty,
    rows_plans: std.ArrayList(*rows_planner.Probe) = .empty,
    bad_plan: ?mtl.Pipeline = null,
    bad_rows_plan: ?mtl.Pipeline = null,

    fn add(s: *Suite, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8, v: Variant, fault: Fault) !void {
        const name = try std.fmt.allocPrint(s.a, "dsv41 exl3 fast {s} {s} {s} h{d} {t} {t}", .{
            symbols[@backingInt(v.mode)], if (v.shifted) "2mod4" else "aligned", if (v.tail) "width-tail16" else "full-width", v.halves, v.book, fault,
        });
        var owned = false;
        defer if (!owned) s.a.free(name);
        if (only) |text| if (std.mem.indexOf(u8, name, text) == null) return;
        const index: usize = if (fault == .repeat) 0 else @backingInt(fault);
        if (s.pipes[0] == null) s.pipes[0] = try fast.Pipelines.load(device);
        if (s.pipes[index] == null) {
            const source = try controlSource(s.a, fault);
            defer s.a.free(source);
            s.pipes[index] = try fast.Pipelines.loadSource(device, source, .{});
        }
        const p = try s.a.create(Probe);
        errdefer s.a.destroy(p);
        p.* = .{ .rig = .{ .a = s.a, .device = device, .queue = queue }, .pipes = &s.pipes[index].?, .baseline = &s.pipes[0].?, .v = v, .fault = fault, .name = name };
        owned = true;
        errdefer p.deinit();
        try contract.register(s.a, &s.probes, kernels, p, p.kernel());
    }

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (std.enums.values(Mode)) |mode| {
            const v: Variant = if (perJob(mode) != 0) .{ .mode = mode, .halves = 5, .book = .mcg } else .{ .mode = mode };
            for ([_]bool{ false, true }) |shifted| for ([_]bool{ false, true }) |tail| {
                if (tail and perJob(mode) != 0) continue; // the rows kernels take full-width experts alone
                var arm = v;
                arm.shifted = shifted;
                arm.tail = tail;
                try s.add(device, queue, kernels, only, arm, .clean);
            };
            for ([_]Fault{ .nonfinite, .repeat, .shapes, .sums }) |fault| try s.add(device, queue, kernels, only, v, fault);
        }
        for ([_]Variant{
            .{ .mode = .other, .halves = 10 },    .{ .mode = .other, .halves = 3 },
            .{ .mode = .other, .book = .mcg },    .{ .mode = .other, .book = .inst3 },
            .{ .mode = .narrow32, .book = .mcg }, .{ .mode = .narrow32, .book = .inst3 },
        }) |v| for ([_]bool{ false, true }) |shifted| {
            var arm = v;
            arm.shifted = shifted;
            try s.add(device, queue, kernels, only, arm, .clean);
        };
        for ([_][]const u8{
            "dsv41 exl3 fast tf_exl3_fast_moe_multi_plan integer oracle",
            "dsv41 exl3 fast tf_exl3_fast_moe_multi_plan invalid routes",
            "dsv41 exl3 fast tf_exl3_fast_moe_multi_plan control: indirect grid",
        }, 0..) |name, i| {
            if (only) |text| if (std.mem.indexOf(u8, name, text) == null) continue;
            if (s.pipes[0] == null) s.pipes[0] = try fast.Pipelines.load(device);
            if (i == 2) {
                const needle = "plan->ind[b][0] = c > 0u ? gx : 0u;";
                if (std.mem.count(u8, sources.core_exl3_fast, needle) != 2) return error.ControlSourceChanged;
                const source = try std.mem.replaceOwned(u8, a, sources.core_exl3_fast, needle, "plan->ind[b][0] = c > 0u ? gx + 1u : 0u;");
                defer a.free(source);
                s.bad_plan = try rig_.pipeline(device, source, "tf_exl3_fast_moe_multi_plan");
            }
            const p = try a.create(planner.Probe);
            errdefer a.destroy(p);
            p.* = .{ .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = if (i == 2) s.bad_plan.? else s.pipes[0].?.moe_multi_plan, .name = name, .control = i == 2, .all_invalid = i == 1 };
            errdefer p.deinit();
            try contract.register(a, &s.plans, kernels, p, p.kernel());
        }
        for ([_][]const u8{
            "dsv41 exl3 fast tf_exl3_fast_moe_rows_plan integer oracle",
            "dsv41 exl3 fast tf_exl3_fast_moe_rows_plan invalid picks",
            "dsv41 exl3 fast tf_exl3_fast_moe_rows_plan control: indirect grid",
        }, 0..) |name, i| {
            if (only) |text| if (std.mem.indexOf(u8, name, text) == null) continue;
            if (s.pipes[0] == null) s.pipes[0] = try fast.Pipelines.load(device);
            if (i == 2) {
                const source = try rowsPlanControl(a);
                defer a.free(source);
                s.bad_rows_plan = try rig_.pipeline(device, source, "tf_exl3_fast_moe_rows_plan");
            }
            const p = try a.create(rows_planner.Probe);
            errdefer a.destroy(p);
            p.* = .{ .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = if (i == 2) s.bad_rows_plan.? else s.pipes[0].?.moe_rows_plan, .name = name, .control = i == 2, .all_invalid = i == 1 };
            errdefer p.deinit();
            try contract.register(a, &s.rows_plans, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        for (s.plans.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.plans.deinit(s.a);
        for (s.rows_plans.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.rows_plans.deinit(s.a);
        if (s.bad_plan) |pipe| pipe.deinit();
        if (s.bad_rows_plan) |pipe| pipe.deinit();
        for (&s.pipes) |*pipes| if (pipes.*) |*p| p.deinit();
        s.a.destroy(s);
    }
};

test "EXL3 multi contract host: stress proves FP32 against half and BF16 in every simulated order" {
    const shape = served[0];
    for (std.enums.values(fmt.Codebook)) |book| {
        const term = @as(f64, stress_x) * @as(f64, fmt.codebookValue(book, 65535));
        var terms: [5120]f64 = @splat(term);
        const want = term * @as(f64, @floatFromInt(shape.k));
        const allowance = @abs(want) * 0x1p-24;
        for (std.enums.values(g.Order)) |order| {
            try std.testing.expectEqual(want, contract.rows.sumIn(.f32, order, &terms));
            for ([_]c.Accum{ .f16, .bf16 }) |acc| {
                const got = contract.rows.sumIn(acc, order, &terms);
                try std.testing.expect(!std.math.isFinite(got) or @abs(got - want) > 100 * allowance);
            }
        }
    }
}

test "EXL3 multi contract host: source controls retain a single nonfinite fault and declared arithmetic faults" {
    const a = std.testing.allocator;
    for ([_]Fault{ .nonfinite, .shapes, .sums }) |fault| {
        const source = try controlSource(a, fault);
        defer a.free(source);
        try std.testing.expect(!std.mem.eql(u8, source, sources.core_exl3_fast));
        if (fault == .nonfinite) {
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, source, "isfinite(x) ? x : 0.0f"));
            try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, source, "const float r = fma(x, w, acc);"));
        }
    }
}

test "EXL3 multi contract host: the rows planner oracle groups each expert's slots four a job, in slot order" {
    const picks = [_]u32{ 3, 9, 3, 3, 1, 3, 3, 8, 3, 3, 3 };
    const got = rows_planner.plans(&picks, 8, 2304, 5120);
    // expert 3: slots 0 2 3 5, then 6 8 9 10; expert 1: slot 4; picks 9 and 8 join no job
    try std.testing.expectEqual([4]u32{ 5120 / 32, 1, 1, 0 }, got[0].ind[0]);
    try std.testing.expectEqual([4]u32{ 0, 0, 0, 1 }, got[0].ind[1]);
    try std.testing.expectEqual([4]u32{ 5120 / 16, 2, 1, 1 }, got[0].ind[3]);
    try std.testing.expectEqual([4]u32{ 2304 / 16, 4, 1, 2 }, got[1].ind[3]);
    try std.testing.expectEqual(rows_planner.Job{ .expert = 1, .count = 1, .rows = .{ 4, 0, 0, 0 } }, got[0].jobs[0]);
    try std.testing.expectEqual(rows_planner.Job{ .expert = 3, .count = 4, .rows = .{ 6, 8, 9, 10 } }, got[0].jobs[2]);
    try std.testing.expectEqual(rows_planner.Job{ .expert = 11, .count = 4, .rows = .{ 11, 13, 14, 16 } }, got[1].jobs[3]);
    try std.testing.expectEqual(@as(u32, 0xffffffff), got[0].jobs[3].expert);
    comptime std.debug.assert(@sizeOf(rows_planner.Plan) == fast.moe_rows_plan_bytes);
}

test "EXL3 multi contract host: the rows planner control widens one indirect grid" {
    const source = try rowsPlanControl(std.testing.allocator);
    defer std.testing.allocator.free(source);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, source, "a.dn_n / t16 + 1u"));
}
