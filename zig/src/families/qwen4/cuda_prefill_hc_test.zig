//! Exercise the real CUDA launch wrappers against a stream that records arguments without a device.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const C = struct {
    pub const Driver = struct { id: u8 = 0 };
    pub const Module = struct { d: *const Driver };
    pub const DeviceBuffer = struct { d: *const Driver, ptr: u64, len: usize };
    pub const Stream = struct { d: *const Driver, log: *Log };
    pub const Function = enum { sum, norm, mix, act, activation, pointwise, dense, wide, narrow, tiny, bf16_m1, fp8_m1, scalar, prepare, recur, finish, branch_norm };
    const Grid = struct { x: u32, y: u32 = 1, z: u32 = 1 };
    pub const Config = struct { grid: Grid, block: Grid };
    pub const Args = struct {
        values: [12]u64 = undefined,
        n: usize = 0,
        pub fn add(a: *@This(), v: anytype) void {
            a.values[a.n] = if (@TypeOf(v) == core.weight_only.Params) @intCast(v.rows) else if (@TypeOf(v) == f32) @as(u32, @bitCast(v)) else @intCast(v);
            a.n += 1;
        }
    };
    const Log = struct {
        n: usize = 0,
        args: [128]Args = undefined,
        last: Function = undefined,
        grid_x: u32 = 0,
        grid_y: u32 = 0,
        pub fn launch(f: Function, conf: Config, s: Stream, a: *Args) !void {
            s.log.last = f;
            s.log.grid_x = conf.grid.x;
            s.log.grid_y = conf.grid.y;
            if (f == .prepare or f == .recur or f == .finish) {
                try t.expectEqual(([_]Function{ .prepare, .recur, .finish })[s.log.n % 3], f);
                try t.expectEqual(@as(usize, if (f == .recur) 5 else 9), a.n);
                try t.expectEqual(@as(u32, if (f == .recur) 64 else 128), conf.block.x);
                const grid = switch (f) {
                    .prepare => a.values[6] * 9 / 4,
                    .recur => 512,
                    .finish => a.values[5] * 32,
                    else => unreachable,
                };
                try t.expectEqual(grid, conf.grid.x);
            } else if (f == .bf16_m1 or f == .fp8_m1 or f == .scalar) {
                try t.expectEqual(128, conf.block.x);
                try t.expectEqual(1, conf.grid.y);
                try t.expectEqual(7, a.n);
                try t.expectEqual(1, a.values[5]);
                try t.expectEqual(0, a.values[6]);
            } else if (f == .wide or f == .narrow or f == .tiny) {
                try t.expectEqual(@as(u32, if (f == .wide) 256 else 128), conf.block.x);
                try t.expectEqual(7, a.n);
            } else if (f == .branch_norm) {
                try t.expectEqual(256, conf.block.x);
                try t.expectEqual(4, conf.grid.y);
                try t.expectEqual(7, a.n);
            } else if (f == .dense) {
                try t.expectEqual(256, conf.block.x);
                try t.expectEqual(7, a.n);

                try t.expectEqual((a.values[5] + 127) / 128, conf.grid.y);
            } else {
                try t.expectEqual(256, conf.block.x);
                if (f != .activation and f != .pointwise) try t.expect(conf.grid.x <= 128);
            }
            s.log.args[s.log.n] = a.*;
            s.log.n += 1;
        }
    };
    pub const launch = Log;
};
const Hc = @import("cuda_prefill_hc.zig").Adapter(C);
const Backend = struct {
    pub const Buffer = C.DeviceBuffer;
    stream: C.Stream,
};
const G = struct {
    c: *const @import("config.zig").Config,
    backend: *Backend,
    last_state_only: bool = true,
    rounding: core.hc_pointwise.Rounding = .hf,
    hc: ?@import("cuda_hc.zig").Kernels(C),
    activation: ?core.hc_activation_cuda_adapter(core.hc_activation, C).Kernels,
    pointwise: ?core.hc_pointwise_cuda_adapter(core.hc_pointwise, C).Kernels,
};

test "Qwen4 lanes: wide HC tails keep each stride and the original rounding and module bindings" {
    const driver: C.Driver = .{};
    var log: C.Log = .{};
    var b: Backend = .{ .stream = .{ .d = &driver, .log = &log } };
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    const module: C.Module = .{ .d = &driver };
    var g: G = .{
        .c = &c,
        .backend = &b,
        .hc = .{ .module = module, .geometry = .{ .hidden = c.hidden, .streams = c.streams }, .f = .{ .sum, .norm, .mix, .act }, .dense_bound = true },
        .activation = .{ .module = module, .fns = @splat(.activation), .controls = false },
        .pointwise = .{ .module = module, .f = @splat(.pointwise), .controls = false },
    };
    const weight: C.DeviceBuffer = .{ .ptr = 4096, .d = &driver, .len = 4096 };
    const base = 1 << 20;
    var a: @import("arena.zig").Arena(Backend) = .{ .backend = &b, .buffer = .{ .d = &driver, .ptr = base, .len = 1 << 30 }, .capacity = 1 << 30, .used = 16 };
    for ([_]usize{ 1, 16, 17, 127, 128, 129, 2048, 8192 }) |n| {
        try a.rewind(16);
        const x = try a.take(n, c.wide(), .bf16);
        const up = try a.take(n, c.wide(), .bf16);
        const branch = try a.take(n, c.hidden, .bf16);
        const inj = try a.take(n, c.streams, .bf16);
        const sums = try a.take(n, c.wide() / 256, .f32);
        const partials = try a.take(n, c.hidden / 32, .f32);
        const projections = try a.take(n, 1280, .bf16);
        const attn = try a.take(n, 256, .bf16);
        const out = try a.take(n, 256, .bf16);
        const calls = (n + 127) / 128;
        const first = (calls - 1) * 128;
        log.n = 0;
        try Hc.hcNorm(&g, struct { prepared: bool, buffer: C.DeviceBuffer }{ .prepared = true, .buffer = weight }, x, sums, up, c.eps);
        try t.expectEqual(calls * 2, log.n);
        try t.expectEqual(base + sums.offset + first * sums.width * 4, log.args[log.n - 1].values[1]);
        try t.expectEqual(weight.ptr, log.args[log.n - 1].values[2]);
        log.n = 0;
        try Hc.hcActivation(&g, inj, inj, c.streams, true);
        try t.expectEqual(calls, log.n);
        try t.expectEqual(n - first, log.args[calls - 1].values[2]);
        log.n = 0;
        try Hc.hcMix(&g, up, x, branch, partials);
        try t.expectEqual(calls, log.n);
        try t.expectEqual(base + partials.offset + first * partials.width * 4, log.args[calls - 1].values[3]);
        log.n = 0;
        try Hc.writeback(&g, x, branch, inj, x);
        try t.expectEqual(calls, log.n);
        try t.expectEqual(base + inj.offset + first * c.streams * 2, log.args[calls - 1].values[2]);
        log.n = 0;
        try Hc.swiglu(&g, branch, attn, out);
        try t.expectEqual(calls, log.n);
        log.n = 0;
        var view = .{ .buffer = &attn.buffer, .offset = attn.offset, .len = try attn.bytes() };
        try Hc.outputGate(&g, view, projections, &weight, out);
        try t.expectEqual(calls, log.n);
        const tail = log.args[calls - 1].values;
        try t.expectEqual(base + attn.offset + first * 512, tail[0]);
        try t.expectEqual(base + projections.offset + first * 2560, tail[1]);
        try t.expectEqual(weight.ptr, tail[2]);
        try t.expectEqual(n - first, tail[4]);
        try t.expectEqual(1, tail[8]);
        try t.expectEqual(1280, tail[9]);
        try t.expectEqual(256, tail[10]);
        view.len -= 2;
        try t.expectError(error.Qwen4HcBuffer, Hc.outputGate(&g, view, projections, &weight, out));
        var short = inj;
        short.allocation_bytes -= 2;
        try t.expectError(error.Qwen4HcBuffer, Hc.writeback(&g, x, branch, short, x));
        if (n > 128) {
            var shifted = x;
            shifted.offset += 128 * x.width * 2;
            try t.expectError(error.Qwen4HcAlias, Hc.hcActivation(&g, x, shifted, c.streams, false));
        }
        g.last_state_only = false;
        if (n > 128) try t.expectError(error.Qwen4HcShape, Hc.hcMix(&g, up, x, branch, partials));
        try t.expectEqual(calls, log.n);
        g.last_state_only = true;
    }
}

test "Qwen4 lanes: CUDA prompt writes packed projections in one launch through tails, refusing partial spans" {
    const d: C.Driver = .{};
    var log: C.Log = .{};
    const backend = .{ .driver = &d, .stream = C.Stream{ .d = &d, .log = &log } };
    var kernel: @import("cuda_prompt.zig").Kernels(C) = undefined;
    kernel.project = .dense;
    kernel.tiles = .{ .wide = .wide, .narrow = .narrow, .tiny = .tiny };
    kernel.single = .{ .bf16_m1, .bf16_m1, .bf16_m1, .bf16_m1, .fp8_m1 };
    kernel.scalar = .scalar;
    const none: C.DeviceBuffer = .{ .d = &d, .len = 0, .ptr = 0 };
    const w: @import("model.zig").Model(Backend).Matrix = .{
        .params = core.weight_only.Params{ .rows = 1, .n = 513, .k = 2048, .group = 64, .format = .bf16, .scale_kind = .bf16 },
        .weight = C.DeviceBuffer{ .d = &d, .ptr = 1 << 28, .len = 513 * 2048 * 2 },
        .scales = none,
        .biases = none,
        .exl3_halves = 0,
    };
    const Tensor = @import("arena.zig").Arena(Backend).Tensor;
    for ([_]usize{ 1, 2, 15, 16, 17, 127, 128, 129, 512, 1024, 2048, 4096, 8192 }) |n| {
        const x: Tensor = .{ .rows = n, .kind = .bf16, .width = 2048, .offset = 0, .buffer = .{ .d = &d, .ptr = 4096, .len = n * 4096 } };
        var y: Tensor = .{ .rows = n, .kind = .bf16, .width = 769, .offset = 16, .buffer = .{ .d = &d, .ptr = 1 << 27, .len = n * 1538 + 16 } };
        log.n = 0;
        try kernel.encode(backend, w, x, y, 256);
        try t.expectEqual(1, log.n);
        try t.expectEqual(y.buffer.ptr + 16 + 512, log.args[0].values[4]);
        try t.expectEqual(n, log.args[0].values[5]);
        try t.expectEqual(if (n == 1) C.Function.bf16_m1 else C.Function.dense, log.last);
        try t.expectEqual(@as(u32, if (n == 1) 65 else 17), log.grid_x);
        try t.expectEqual(@as(u64, if (n == 1) 0 else 769), log.args[0].values[6]);
        try t.expectError(error.Qwen4ProjectionShape, kernel.encode(backend, w, x, y, 257));
        y.allocation_bytes = n * 1538 - 1;
        try t.expectError(error.WeightOnlyBuffer, kernel.encode(backend, w, x, y, 256));
        y.allocation_bytes += 1;
        y.buffer.ptr = x.buffer.ptr;
        try t.expectError(error.WeightOnlyAlias, kernel.encode(backend, w, x, y, 256));
        try t.expectEqual(1, log.n);
    }
    // Packed stride and destination do not require alignment. Both input pointers do.
    const Case = struct { usize, usize, C.Function, u32, u32, usize, usize };
    for ([_]Case{
        .{ 2048, 8192, .wide, 128, 16, 0, 0 },
        .{ 128, 640, .wide, 10, 1, 0, 0 },
        .{ 512, 32, .narrow, 1, 8, 0, 0 },
        .{ 2048, 4, .tiny, 1, 512, 0, 0 },
        .{ 65, 1, .tiny, 1, 17, 0, 0 },
        .{ 64, 64, .dense, 2, 1, 0, 0 },
        .{ 63, 64, .dense, 2, 1, 0, 0 },
        .{ 65, 64, .dense, 2, 1, 0, 0 },
        .{ 128, 64, .dense, 2, 1, 2, 0 },
        .{ 128, 64, .dense, 2, 1, 0, 2 },
        .{ 128, 33, .dense, 2, 1, 0, 0 },
    }) |case| {
        const rows, const width, const fun, const gx, const gy, const dx, const dw = case;
        var matrix = w;
        matrix.params.n = @intCast(width);
        matrix.weight.ptr += dw;
        matrix.weight.len = width * 4096;
        const src: Tensor = .{ .rows = rows, .kind = .bf16, .width = 2048, .offset = dx, .buffer = .{ .d = &d, .ptr = 4096, .len = rows * 4096 + dx } };
        const dst: Tensor = .{ .rows = rows, .kind = .bf16, .width = width + 3, .offset = 0, .buffer = .{ .d = &d, .ptr = 1 << 27, .len = rows * (width + 3) * 2 } };
        log.n = 0;
        try kernel.encode(backend, matrix, src, dst, 1);
        try t.expectEqual(1, log.n);
        try t.expectEqual(fun, log.last);
        try t.expectEqual(gx, log.grid_x);
        try t.expectEqual(gy, log.grid_y);
        try t.expectEqual(dst.buffer.ptr + 2, log.args[0].values[4]);
        try t.expectEqual(width + 3, log.args[0].values[6]);
        if (fun != .dense) {
            const saved = kernel.tiles;
            kernel.tiles = null;
            try kernel.encode(backend, matrix, src, dst, 1);
            try t.expectEqual(C.Function.dense, log.last);
            kernel.tiles = saved;
            matrix.params.format = .fp8;
            matrix.weight.len /= 2;
            try kernel.encode(backend, matrix, src, dst, 1);
            try t.expectEqual(C.Function.dense, log.last);
        }
    }
    // Final head over just the last hidden row, including a nonzero input offset.
    const x: Tensor = .{ .rows = 1, .kind = .bf16, .width = 2048, .offset = 2047 * 4096, .buffer = .{ .d = &d, .ptr = 4096, .len = 2048 * 4096 } };
    const y: Tensor = .{ .rows = 1, .kind = .bf16, .width = 248320, .offset = 0, .buffer = .{ .d = &d, .ptr = 1 << 27, .len = 248320 * 2 } };
    var head = w;
    head.params.n = 248320;
    inline for (.{ .bf16, .fp8, .f16 }, .{ C.Function.bf16_m1, C.Function.fp8_m1, C.Function.scalar }) |format, expected| {
        head.params.format = format;
        head.weight.len = 248320 * 2048 * (if (format == .fp8) 1 else 2);
        log.n = 0;
        try kernel.encode(backend, head, x, y, 0);
        try t.expectEqual(1, log.n);
        try t.expectEqual(expected, log.last);
        try t.expectEqual(if (format == .bf16) 31040 else 62080, log.grid_x);
        try t.expectEqual(x.buffer.ptr + x.offset, log.args[0].values[0]);
        try t.expectEqual(y.buffer.ptr, log.args[0].values[4]);
    }
}

test "Qwen4 lanes: CUDA prompt GDN reuses checked scratch across complete and partial strips" {
    const wide = @import("cuda_gdn_wide.zig");
    const gdn = @import("cuda_gdn.zig");
    const f: wide.Kernels(C) = .{ .prepare = .prepare, .recur = .recur, .finish = .finish };
    var driver: C.Driver = .{};
    var log: C.Log = .{};
    const stream: C.Stream = .{ .d = &driver, .log = &log };
    const Range = core.weight_only.Range;
    const tmp: Range = .{ .address = 11 << 28, .len = 25427968 };
    try t.expectEqual(tmp.len, wide.strip * wide.words * 4);
    var p: gdn.Params = .{ .rows = 2048, .keys = 16, .values = 32, .eps = 1e-6, .gate = .sigmoid, .weight_flags = 11, .final_only = true };
    var a: [10]Range = undefined;
    for ([_]usize{ 8, 128, 1016, 1024, 1032, 2048, 8192 }) |rows| {
        p.rows = rows;
        const z = try gdn.sizes(p);
        for (&a, [_]usize{ z.projection, z.conv_state, z.conv_weight, z.state, z.scalar, z.scalar, z.norm, z.output, z.sums, z.snapshots }, 0..) |*r, size, i|
            r.* = .{ .address = (i + 1) << 28, .len = size };
        log.n = 0;
        try t.expect(try f.encode(stream, p, a, tmp));
        try t.expectEqual(3 * ((rows + 1023) / 1024), log.n);
        for (0..log.n / 3) |strip| {
            const r = strip * 1024;
            const n = @min(1024, rows - r);
            try t.expectEqualSlices(u64, &.{ a[0].address, a[1].address, a[2].address, a[4].address, a[5].address, tmp.address, n, 11, r }, log.args[3 * strip].values[0..9]);
            try t.expectEqualSlices(u64, &.{ tmp.address, if (r == 0) a[3].address else a[9].address, a[9].address, a[7].address + r * 8192, n }, log.args[3 * strip + 1].values[0..5]);
            try t.expectEqualSlices(u64, &.{ a[0].address, a[6].address, a[7].address + r * 8192, a[8].address + r * 512, @as(u32, @bitCast(p.eps)), n, 1, 11, r }, log.args[3 * strip + 2].values[0..9]);
        }
    }
    log.n = 0;
    try t.expect(!try f.encode(stream, p, a, .{ .address = tmp.address, .len = tmp.len - 1 }));
    try t.expect(!try f.encode(stream, p, a, .{ .address = tmp.address + 4, .len = tmp.len }));
    try t.expectError(error.Qwen4GdnAlias, f.encode(stream, p, a, .{ .address = a[7].address, .len = tmp.len }));
    a[3].address += 4;
    try t.expect(!try f.encode(stream, p, a, tmp));
    a[3].address -= 4;
    a[9].len -= 1;
    try t.expectError(error.Qwen4GdnBuffer, f.encode(stream, p, a, tmp));
    a[9].len += 1;
    p.rows = 129;
    try t.expect(!try f.encode(stream, p, a, tmp));
    p.rows = 128;
    p.keys = 8;
    try t.expect(!try f.encode(stream, p, a, tmp));
    p.keys = 16;
    p.final_only = false;
    try t.expect(!try f.encode(stream, p, a, tmp));
    try t.expectEqual(0, log.n);
}

test "Qwen4 lanes: CUDA prompt branch and MLP norm share one launch with full span checks" {
    const driver: C.Driver = .{};
    var log: C.Log = .{};
    var b: Backend = .{ .stream = .{ .d = &driver, .log = &log } };
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.hidden = 2048;
    c.streams = 4;
    var g: G = .{ .c = &c, .backend = &b, .hc = null, .activation = null, .pointwise = null };
    const base = 1 << 20;
    var a: @import("arena.zig").Arena(Backend) = .{ .backend = &b, .buffer = .{ .d = &driver, .ptr = base, .len = 1 << 30 }, .capacity = 1 << 30, .used = 16 };
    var norm: struct { prepared: bool, buffer: C.DeviceBuffer } = .{ .prepared = true, .buffer = .{ .d = &driver, .ptr = 4096, .len = 8192 * 4 } };
    for ([_]usize{ 1, 127, 128, 129, 2048 }) |n| {
        try a.rewind(16);
        const h = try a.take(n, 8192, .bf16);
        const branch = try a.take(n, 2048, .bf16);
        const inj = try a.take(n, 4, .bf16);
        const out = try a.take(n, 8192, .bf16);
        for ([_]core.hc_pointwise.Rounding{ .native, .hf }) |mode| {
            g.rounding = mode;
            log.n = 0;
            try Hc.branchNorm(&g, .branch_norm, h, branch, inj, norm, out, c.eps);
            try t.expectEqual(1, log.n);
            try t.expectEqual(n, log.grid_x);
            try t.expectEqual(C.Function.branch_norm, log.last);
            const expected = [_]u64{ base + h.offset, base + branch.offset, base + inj.offset, norm.buffer.ptr, base + out.offset, @as(u32, @bitCast(c.eps)), @intCast(@backingInt(mode)) };
            try t.expectEqualSlices(u64, &expected, log.args[0].values[0..7]);
        }
        var shifted = out;
        shifted.offset = h.offset + try h.bytes() - 2;
        try t.expectError(error.Qwen4HcAlias, Hc.branchNorm(&g, .branch_norm, h, branch, inj, norm, shifted, c.eps));
        var short = inj;
        short.allocation_bytes -= 2;
        try t.expectError(error.Qwen4HcBuffer, Hc.branchNorm(&g, .branch_norm, h, branch, short, norm, out, c.eps));
        norm.buffer.len -= 1;
        try t.expectError(error.Qwen4HcBuffer, Hc.branchNorm(&g, .branch_norm, h, branch, inj, norm, out, c.eps));
        norm.buffer.len += 1;
        g.last_state_only = false;
        try t.expectError(error.Qwen4HcShape, Hc.branchNorm(&g, .branch_norm, h, branch, inj, norm, out, c.eps));
        g.last_state_only = true;
        try t.expectEqual(1, log.n);
    }
}

test "Qwen4 lanes: CUDA carries the next attention or readout norm across one layer rewind" {
    const Arena = @import("arena.zig").Arena(Backend);
    const Tensor = Arena.Tensor;
    const Model = @import("model.zig").Model(Backend);
    const Mock = struct {
        pub const Storage = Backend;
        g: *G,
        plain: usize = 0,
        norms: usize = 0,
        readout: ?usize = null,
        pub fn canPromptBranchNorm(m: *@This()) bool {
            return m.g.last_state_only;
        }
        pub fn promptBranchNorm(m: *@This(), h: Tensor, branch: Tensor, inj: Tensor, norm: Model.Norm, out: Tensor, eps: f32) !void {
            try Hc.branchNorm(m.g, .branch_norm, h, branch, inj, norm, out, eps);
        }
        pub fn writeback(m: *@This(), _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {
            m.plain += 1;
        }
        pub fn hcNorm(m: *@This(), _: Model.Norm, _: Tensor, _: Tensor, _: Tensor, _: f32) !void {
            m.norms += 1;
        }
        fn keep(ptr: *anyopaque, index: usize, view: Tensor) !void {
            const m: *@This() = @ptrCast(@alignCast(ptr));
            try t.expectEqual(0, index);
            m.readout = view.offset;
        }
        fn emit(_: *anyopaque, _: []const u8, _: C.DeviceBuffer, _: usize, _: usize, _: usize, _: @import("node_trace.zig").Kind, _: usize) !void {}
    };
    const driver: C.Driver = .{};
    var log: C.Log = .{};
    var b: Backend = .{ .stream = .{ .d = &driver, .log = &log } };
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.hidden = 2048;
    c.streams = 4;
    c.layers = 40;
    var g: G = .{ .c = &c, .backend = &b, .hc = null, .activation = null, .pointwise = null };
    var model: Model = undefined;
    model.c = &c;
    model.layers = try t.allocator.alloc(Model.Layer, c.layers);
    defer t.allocator.free(model.layers);
    const bytes = 8192 * 4;
    for (model.layers, 0..) |*l, i| {
        l.attention.norm = .{ .buffer = .{ .d = &driver, .ptr = (2 * i + 1) * bytes, .len = bytes }, .centered = false };
        l.mlp.norm = .{ .buffer = .{ .d = &driver, .ptr = (2 * i + 2) * bytes, .len = bytes }, .centered = false };
    }
    model.readout.norm = .{ .buffer = .{ .d = &driver, .ptr = 81 * bytes, .len = bytes }, .centered = false };
    const base = 1 << 24;
    for ([_]usize{ 1, 127, 128, 129, 2048 }) |n| {
        log.n = 0;
        var a: Arena = .{ .backend = &b, .buffer = .{ .d = &driver, .ptr = base, .len = 1 << 30 }, .capacity = 1 << 30, .alignment = 256 };
        const h = try a.take(n, 8192, .bf16);
        const mark = a.used;
        var mock: Mock = .{ .g = &g };
        var o: @import("gpu_ops.zig").Ops(Mock) = .{
            .gpu = &mock,
            .model = &model,
            .scratch = &a,
            .host = t.allocator,
            .problem = &p,
            .hidden = h,
            .layer_mark = mark,
            .taps = .{ .ptr = &mock, .readout = true, .layers = &.{}, .keep = Mock.keep },
        };
        for (0..c.layers) |i| {
            const attn = try o.hcNorm(i, .attention, h, c.hidden, c.eps);
            try t.expectEqual(i, o.trace_layer.?);
            if (i != 0 and i != 2) try t.expectEqual(mark, attn.offset);
            const inj = try a.take(n, 4, .bf16);
            try t.expect(inj.offset >= attn.offset + attn.allocation_bytes);
            const y = try a.take(n, c.hidden, .bf16);
            _ = try o.writebackNext(h, y, inj, i, .mlp);
            try t.expectEqual(model.layers[i].mlp.norm.buffer.ptr, log.args[log.n - 1].values[3]);
            _ = try o.hcNorm(i, .mlp, h, c.hidden, c.eps);
            const gate = try a.take(n, 4, .bf16);
            const z = try a.take(n, c.hidden, .bf16);
            if (i == 1) {
                // The graph uses plain writeback immediately before PLE.
                _ = try o.writeback(h, z, gate);
                try o.finishLayer(h);
                try t.expectEqual(mark, a.used);
                _ = try a.take(n, 2048, .bf16);
                continue;
            }
            const last = i + 1 == c.layers;
            _ = try o.writebackNext(h, z, gate, if (last) 0 else i + 1, if (last) .readout else .attention);
            const scale = if (last) model.readout.norm else model.layers[i + 1].attention.norm;
            try t.expectEqual(scale.buffer.ptr, log.args[log.n - 1].values[3]);
            try t.expectEqual(base + mark, log.args[log.n - 1].values[4]);
            try o.finishLayer(h);
            try t.expectEqual(mark + h.allocation_bytes, a.used);
        }
        try t.expectError(error.Qwen4HcBoundary, o.hcNorm(0, .attention, h, c.hidden, c.eps));
        const final = try o.hcNorm(0, .readout, h, c.hidden, c.eps);
        try t.expectEqual(mark, final.offset);
        try t.expectEqual(mark, mock.readout.?);
        try t.expect(o.next_norm == null and o.trace_layer == null);
        try t.expectEqual(40, o.finished);
        try t.expectEqual(79, log.n);
        try t.expectEqual(1, mock.plain);
        try t.expectEqual(2, mock.norms);
        const gate = try a.take(n, 4, .bf16);
        const y = try a.take(n, c.hidden, .bf16);
        // A live input in the proposed destination must fail before launch.
        try t.expectError(error.Qwen4HcAlias, o.writebackNext(h, .{ .buffer = h.buffer, .rows = n, .width = c.hidden, .offset = mark, .kind = .bf16 }, gate, 1, .attention));
        o.trace = .{ .ctx = &mock, .emit = Mock.emit };
        _ = try o.writebackNext(h, y, gate, 1, .attention);
        o.trace = null;
        g.last_state_only = false;
        _ = try o.writebackNext(h, y, gate, 0, .readout);
        g.last_state_only = true;
        try t.expectEqual(3, mock.plain);
        try t.expectEqual(79, log.n);
    }
}
