//! Every raw weight format reaches the production Metal projection owner through guarded contract buffers.
const std = @import("std");
const metal = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const common = tf.weight_only_contract;
const api = tf.weight_only_metal_adapter(tf.weight_only, metal);
const Backend = struct {
    pub const name = "metal";
    pub const Rig = rig_.Rig;
    kernels: *api.Kernels,
    fast: bool = false,
    /// TF_WO_SPLIT's 1-128 row kernels, compared byte for byte with production on the same inputs.
    split: bool = false,
    /// Split cases with order-sensitive inputs write as columns `col0..` of rows `pad` wider, as Qwen4's pack does.
    columns: bool = false,
    /// A control case writes plain rows, so its gates see only the planted fault.
    controlled: bool = false,
    /// The split kernel a control case swaps for its group-dropping fault.
    fault: Fault = .split,
    baseline: api.View = undefined,
    views: [5]api.View = undefined,
    const pad = 5;
    const col0 = 2;
    const Fault = enum { split, tile, tile_parts, parts_sum };
    /// Main's served shapes, then TF_WO_SPLIT's past 8 rows: slice and tile edges, a 128-row pass, partial tiles.
    pub const served: []const contract.spec.Shape = &.{
        .{ .rows = 3, .n = 7, .k = 128 },      .{ .rows = 1, .n = 4, .k = 20480 },   .{ .rows = 8, .n = 5120, .k = 128 },
        .{ .rows = 9, .n = 33, .k = 128 },     .{ .rows = 65, .n = 31, .k = 256 },   .{ .rows = 128, .n = 200, .k = 8192 },
        .{ .rows = 72, .n = 2050, .k = 2048 }, .{ .rows = 72, .n = 260, .k = 4096 },
    };
    pub fn label(b: *const Backend) []const u8 {
        if (!b.split) return if (b.fast) name ++ " fast" else name;
        return switch (b.fault) {
            .split => name ++ " split",
            .tile => name ++ " split tile",
            .tile_parts => name ++ " split tile_parts",
            .parts_sum => name ++ " split parts_sum",
        };
    }
    pub fn bind(b: *Backend, r: *Rig, f: common.Fixture) !void {
        // Widths the split kernels refuse keep production's rows, as Qwen4's pack falls back to a copy for them.
        if (@mod(f.p.k, 64) != 0 or b.controlled) b.columns = false;
        for ([_][]const u8{ std.mem.sliceAsBytes(f.x), f.weight, f.scales, f.biases }, 0..) |bytes, i| {
            const ref = try r.input(bytes);
            b.views[i] = .{ .buffer = ref.buf, .offset = ref.off, .len = bytes.len };
        }
        const size = (try tf.weight_only.validate(f.p)).out;
        const wide = if (b.columns) size / @as(usize, @intCast(f.p.n)) * @as(usize, @intCast(f.p.n + pad)) else size;
        const ref = try r.output(wide);
        b.views[4] = .{ .buffer = ref.buf, .offset = ref.off, .len = wide };
        if (b.fast or b.split) {
            const base = try r.scratch(size);
            b.baseline = .{ .buffer = base.buf, .offset = base.off, .len = size };
        }
    }
    /// Split cases compare bytes with production, so their random inputs must make summation order visible.
    pub fn orderSensitive(b: *const Backend) bool {
        return b.split;
    }
    pub fn launch(b: *Backend, r: *Rig, p: tf.weight_only.Params, control: common.Control, repetition: c_int) !void {
        const pass = r.begin();
        const kernels = b.kernels;
        // As production's encode routes it: the split kernel where its plan takes the shape, else the tile kernel.
        const result = if (b.split)
            b.launchSplit(pass.e, p, control, repetition)
        else if (b.fast)
            kernels.testEncodeFast(pass.e, p, b.views[0], b.views[1], b.views[2], b.views[3], b.views[4], @fromBackingInt(@backingInt(control)), repetition)
        else
            kernels.testEncode(pass.e, p, b.views[0], b.views[1], b.views[2], b.views[3], b.views[4], @fromBackingInt(@backingInt(control)), repetition);
        result catch |err| {
            // Even refused encodes finish the command-buffer lifetime before the rig can release buffers.
            try r.finish(pass);
            return err;
        };
        try r.finish(pass);
    }
    fn launchSplit(b: *Backend, enc: metal.ComputeEncoder, p: tf.weight_only.Params, control: common.Control, repetition: c_int) !void {
        const k = b.kernels;
        var pipes = k.splitSet() orelse return error.SplitNotLoaded;
        if (control != .production) {
            if (control != .sums and control != .tail) return error.WeightOnlyControl;
            const bad = k.split_bad_groups orelse return error.SplitNotLoaded;
            switch (b.fault) {
                .split => pipes.split = bad.split,
                .tile => pipes.tile = bad.tile,
                .tile_parts => pipes.tile_parts = bad.tile_parts,
                .parts_sum => pipes.parts_sum = bad.parts_sum,
            }
        }
        const out = b.views[4];
        const columns: api.View = .{ .buffer = out.buffer, .offset = out.offset + col0 * 2, .len = out.len - col0 * 2 };
        const taken = if (b.columns)
            try k.encodeSplit(pipes, enc, p, b.views[0], b.views[1], b.views[2], b.views[3], columns, @intCast(p.n + pad))
        else
            try k.encodeSplit(pipes, enc, p, b.views[0], b.views[1], b.views[2], b.views[3], out, 0);
        // These guarded fixtures are aligned; supported shapes must select a split kernel, all others fall back.
        const tiled = p.rows > 8 and p.n >= tf.weight_only.split.tile_min_cols;
        const expected = p.rows >= 1 and p.rows <= 128 and p.group == 64 and p.k > 0 and @mod(p.k, 64) == 0 and
            (tiled or @as(i64, @divTrunc(p.k, 64)) * @min(p.rows, 8) <= 4096) and (p.format == .bf16 or p.format == .mlx4 or p.format == .mlx8);
        if (taken != expected) return error.WeightOnlySplitPathNotObserved;
        if (!taken) try k.testEncode(enc, p, b.views[0], b.views[1], b.views[2], b.views[3], out, .production, repetition);
    }
};
pub const Case = common.Case(contract, Backend);
/// Split formats: production, a split fault on the sums gate, and tile, tile-parts and parts-sum faults on shapes.
const split_variants = blk: {
    var n: usize = 0;
    for (common.variants) |v| if (splits(v)) {
        n += 1;
    };
    break :blk n;
};
fn splits(v: common.Variant) bool {
    return v.group == 64 and (v.format == .bf16 or v.format == .mlx4 or v.format == .mlx8);
}
const split_cases = [_]struct { control: common.Control, fault: Backend.Fault }{
    .{ .control = .production, .fault = .split }, .{ .control = .sums, .fault = .split },
    .{ .control = .tail, .fault = .tile },        .{ .control = .tail, .fault = .tile_parts },
    .{ .control = .tail, .fault = .parts_sum },
};
pub const count = 2 * common.variants.len * std.enums.values(common.Control).len + split_cases.len * split_variants;
pub const Kernels = api.Kernels;
pub fn text(a: std.mem.Allocator) ![]u8 {
    return api.source(a, sources.core_weight_only_body, sources.core_weight_only ++ sources.core_weight_only_split, true);
}
pub fn collect(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, kernels: *api.Kernels, cases: *[count]Case, out: *std.ArrayList(contract.gates.Kernel), only: ?[]const u8) !usize {
    var i: usize = 0;
    for ([_]bool{ false, true }) |fast| for (common.variants) |variant| for (std.enums.values(common.Control)) |control| {
        if (fast and variant.format == .f16) continue;
        cases[i] = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .kernels = kernels, .fast = fast }, .format = variant.format, .group = variant.group, .scale_kind = variant.scale_kind, .control = control };
        i += 1;
    };
    for (common.variants) |variant| if (splits(variant)) for (split_cases) |sc| {
        cases[i] = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .kernels = kernels, .split = true, .controlled = sc.control != .production, .fault = sc.fault }, .format = variant.format, .group = variant.group, .scale_kind = variant.scale_kind, .control = sc.control };
        i += 1;
    };
    for (cases[0..i]) |*case| {
        const kernel = registered(case);
        if (only) |needle| if (std.mem.indexOf(u8, kernel.spec.name, needle) == null) continue;
        try out.append(a, kernel);
    }
    return i;
}

const fast_vt = blk: {
    var table = contract.gates.hooks(Case);
    table.replaced = replaced;
    break :blk table;
};
fn registered(case: *Case) contract.gates.Kernel {
    var kernel = case.kernel();
    if (case.backend.fast or case.backend.split) {
        kernel.spec.replaces = if (case.control == .production) "metal weight-only projection" else null;
        kernel.vt = &fast_vt;
    }
    return kernel;
}
fn replaced(ctx: *anyopaque) anyerror![]const u8 {
    const case: *Case = @ptrCast(@alignCast(ctx));
    const output = case.backend.views[4];
    defer case.backend.views[4] = output;
    const fast = case.backend.fast;
    const split = case.backend.split;
    const columns = case.backend.columns;
    case.backend.views[4] = case.backend.baseline;
    case.backend.fast = false;
    case.backend.split = false;
    case.backend.columns = false;
    defer case.backend.fast = fast;
    defer case.backend.split = split;
    defer case.backend.columns = columns;
    try case.backend.launch(&case.rig, case.fixture.p, .production, 0);
    const base = case.backend.baseline.buffer.contents()[case.backend.baseline.offset..][0..case.backend.baseline.len];
    if (!columns) return base;
    // Production's rows laid out as the columns output: untouched padding keeps the rig's 0xff.
    const n: usize = @intCast(case.fixture.p.n);
    const wide = try case.arena.?.allocator().alloc(u8, output.len);
    @memset(wide, 0xff);
    for (0..@as(usize, @intCast(case.fixture.p.rows))) |row| @memcpy(wide[(row * (n + Backend.pad) + Backend.col0) * 2 ..][0 .. n * 2], base[row * n * 2 ..][0 .. n * 2]);
    return wide;
}

/// Every weight-only case with the split kernels loaded, and the frozen-main cases with them off.
pub const Suite = struct {
    a: std.mem.Allocator,
    kernels: Kernels,
    cases: [count]Case = undefined,
    made: usize = 0,
    off: *@import("metal_weight_only_off.zig").Suite,
    pub fn create(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, out: *std.ArrayList(contract.gates.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        const source = try text(a);
        defer a.free(source);
        s.* = .{ .a = a, .kernels = try Kernels.loadWithOptions(device, source, true, .{ .fast = true, .fused_argmax = true, .wo = .{ .split = true } }), .off = undefined };
        errdefer s.kernels.deinit();
        s.made = try collect(a, device, queue, &s.kernels, &s.cases, out, only);
        errdefer for (s.cases[0..s.made]) |*case| case.deinit();
        s.off = try @import("metal_weight_only_off.zig").Suite.create(a, device, queue, out, only);
        return s;
    }
    pub fn destroy(s: *Suite) void {
        s.off.destroy();
        for (s.cases[0..s.made]) |*case| case.deinit();
        s.kernels.deinit();
        s.a.destroy(s);
    }
};
