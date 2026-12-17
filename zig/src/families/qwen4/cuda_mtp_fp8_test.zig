//! Exercise the split MTP loader and decode path without a CUDA driver.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
const arena = @import("arena.zig");
const sf = @import("cuda_safetensors_experts.zig");
const fixture = @import("reader_fixture.zig");
const Reader = @import("reader.zig").Reader;
const moe = @import("moe_geometry.zig");
const Experts = sf.Experts(C);
const hidden = 256;
const width = 128;
const one = hidden * width;

// Independent Fp8Experts scatter into [n/32][k/32][projection][lane][half][tile].
const Fp8 = struct {
    fn scatter(out: []u32, src: []const u8, n: usize, k: usize, count: usize, proj: usize) void {
        std.debug.assert(src.len == n * k and out.len == count * n * k / 4);
        for (0..n) |row| for (0..k / 4) |word| {
            const block = row / 32 * (k / 32) + word / 8;
            const lane = row % 8 * 4 + word % 4;
            const at = ((block * count + proj) * 32 + lane) * 8 + (word / 4 % 2) * 4 + row / 8 % 4;
            out[at] = std.mem.readInt(u32, src[row * k + word * 4 ..][0..4], .little);
        };
    }

    pub fn packGateUp(_: std.mem.Allocator, out: []u32, gate: []const u8, up: []const u8, n: usize, k: usize) !void {
        scatter(out, gate, n, k, 2, 0);
        scatter(out, up, n, k, 2, 1);
    }

    pub fn packOne(out: []u32, down: []const u8, n: usize, k: usize) void {
        scatter(out, down, n, k, 1, 0);
    }
};

const Device = struct {
    live: usize = 0,
    fail_at: ?usize = null,
};

const Buffer = struct {
    device: *Device,
    bytes: []u8,
    ptr: u64,

    pub fn alloc(driver: *const C.Driver, len: usize) !Buffer {
        const d = driver.device;
        if (d.fail_at == d.live) return error.OutOfDeviceMemory;
        const bytes = try a.alloc(u8, len);
        d.live += 1;
        return .{ .device = d, .bytes = bytes, .ptr = @intFromPtr(bytes.ptr) };
    }

    pub fn upload(b: Buffer, offset: usize, bytes: []const u8) !void {
        @memcpy(b.bytes[offset..][0..bytes.len], bytes);
    }

    pub fn fromHost(driver: *const C.Driver, bytes: []const u8) !Buffer {
        const b = try alloc(driver, bytes.len);
        @memcpy(b.bytes, bytes);
        return b;
    }

    pub fn free(b: *Buffer) void {
        a.free(b.bytes);
        b.device.live -= 1;
        b.* = undefined;
    }
};

const C = struct {
    pub const Driver = struct { device: *Device };
    pub const DeviceBuffer = Buffer;
    pub const Module = void;
    pub const Function = enum { route, group, up, down_bf16, mix };
    pub const Stream = *Trace;
    pub const Args = struct {
        pub fn add(_: *Args, _: anytype) void {}
    };
    pub const launch = Trace;
    pub const grouped = struct {
        pub const Plan = usize;
        pub const Router = struct {
            pub fn route(_: Router, s: Stream, _: u64, pairs: usize, count: usize, span: usize, plan: Plan) !void {
                try t.expectEqual(moe.experts, count);
                try t.expectEqual(moe.top, pairs);
                try t.expectEqual(sf.tile, span);
                try t.expectEqual(17, plan);
                s.record(.group);
            }
        };
        pub fn maxItems(pairs: usize, count: usize, span: usize) usize {
            return @min(pairs, count) + pairs / span;
        }
    };
    pub const experts = struct {
        pub const Nvfp4Experts = void;
        pub const Bf16Experts = void;
        pub const Fp8Experts = Fp8;
        pub const Layer = struct {
            format: enum { fp8g, bf16 },
            up: u64,
            down: u64,
            up_scale: u64,
            down_scale: u64,
            width: usize,
            dims: usize,
            experts: usize,
        };
        pub const Rows = struct { x: u64, stride: usize, slots: usize };
        pub const Grouped = struct {
            fp8g: ?*const Fp8 = null,
            nvfp4: ?*const void = null,
            bf16: ?*const void = null,

            pub fn decode(g: Grouped, s: Stream, op: Function, in: Rows, l: Layer, plan: usize, _: u64, items: usize, pairs: usize, span: usize, skip: i32) !void {
                try t.expect(g.fp8g != null);
                try t.expectEqual(s.up, l.up);
                try t.expectEqual(17, plan);
                try t.expectEqual(moe.top, items);
                try t.expectEqual(moe.top, pairs);
                try t.expectEqual(sf.tile, span);
                try t.expectEqual(-1, skip);
                try t.expectEqual(if (op == .up) @as(usize, hidden) else width, in.stride);
                s.record(op);
            }

            pub fn prompt(_: Grouped, _: Stream, _: Function, _: Rows, _: Layer, _: usize, _: u64, _: usize, _: usize, _: usize, _: i32) !void {
                return error.UnexpectedWideMtp;
            }
        };
    };
};

const Trace = struct {
    up: u64,
    calls: [5]C.Function = undefined,
    len: usize = 0,
    const Dim = struct { x: u32, y: u32 = 1 };
    const Grid = struct { grid: Dim, block: Dim };

    fn record(s: *Trace, op: C.Function) void {
        s.calls[s.len] = op;
        s.len += 1;
    }

    pub fn launch(op: C.Function, _: Grid, s: C.Stream, _: *C.Args) !void {
        s.record(op);
    }
};

fn target() Experts {
    var e: Experts = undefined;
    e.kernels = .{ .fp8g = .{} };
    e.experts = moe.experts;
    e.hidden = hidden;
    e.intermediate = width;
    e.max_rows = 8;
    e.layers = &.{};
    e.route_fn = .route;
    e.mix_fn = .mix;
    e.router = .{};
    e.plan = 17;
    return e;
}

fn config() cfg.Config {
    var c: cfg.Config = undefined;
    c.top_k = moe.top;
    c.experts = moe.experts;
    c.hidden = hidden;
    c.intermediate = width;
    c.layers = 12;
    return c;
}

fn code(e: usize, proj: usize, i: usize) u8 {
    return @truncate(e * 23 + proj * 61 + i * 13 + i / 128);
}

fn scales(e: usize, proj: usize) [2]f32 {
    const base: f32 = @floatFromInt(e + 1);
    return switch (proj) {
        0 => .{ base, base * 2 },
        1 => .{ base + 0.125, base + 0.375 },
        else => .{ base * 4, base * 8 },
    };
}

fn checkpoint(dir: std.Io.Dir, count: usize) !Reader {
    var pool = std.heap.ArenaAllocator.init(a);
    defer pool.deinit();
    const mem = pool.allocator();
    var items: std.ArrayList(fixture.Item) = .empty;
    for (0..count) |e| for (@import("safetensors_moe.zig").projections, 0..) |name, proj| {
        const stem = try std.fmt.allocPrint(mem, "mtp.layers.0.mlp.experts.{d}.{s}.weight", .{ e, name });
        const n: usize = if (proj == 2) hidden else width;
        const k: usize = if (proj == 2) width else hidden;
        const bytes = try mem.alloc(u8, one);
        for (bytes, 0..) |*b, i| b.* = code(e, proj, i);
        try items.append(mem, .{
            .name = stem,
            .shape = .{ .rank = 2, .dims = .{ n, k, 1 } },
            .dtype = "F8_E4M3",
            .bytes = bytes,
        });
        const f32_scale = proj == 1;
        const data = try mem.alloc(u8, if (f32_scale) 8 else 4);
        for (scales(e, proj), 0..) |v, i| {
            const bits: u32 = @bitCast(v);
            if (f32_scale) {
                std.mem.writeInt(u32, data[4 * i ..][0..4], bits, .little);
            } else {
                std.mem.writeInt(u16, data[2 * i ..][0..2], @intCast(bits >> 16), .little);
            }
        }
        try items.append(mem, .{
            .name = try std.fmt.allocPrint(mem, "{s}_scale_inv", .{stem}),
            .shape = .{ .rank = 2, .dims = .{ n / 128, k / 128, 1 } },
            .dtype = if (f32_scale) "F32" else "BF16",
            .bytes = data,
        });
    };
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = try fixture.image(mem, items.items, null) });
    const path = try dir.realPathFileAlloc(t.io, ".", mem);
    const ck = try @import("core").checkpoint.Checkpoint.openModelLazy(a, t.io, path);
    return .{ .a = a, .checkpoint = ck, .lazy = true, .header = .empty, .namespace = .causal, .stats = .{ .routed = .fp8_block128 } };
}

test "Qwen4 MTP split FP8 packs gate/up tiles and down blocks with expert-major F32 scales" {
    if (comptime !@import("core").safetensors.File.Lazy.supported) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var r = try checkpoint(tmp.dir, moe.experts);
    defer r.close();
    var d: Device = .{};
    const driver: C.Driver = .{ .device = &d };
    const c = config();
    const e = target();
    var p: cfg.Problem = .{};
    {
        var b = try e.loadMtpFp8(a, &driver, &r, &c, &p);
        defer b.deinit();
        try t.expectEqual(4, d.live);
        try t.expectEqual(0, r.checkpoint.files.items[0].lazy.?.views.count());
        try t.expect(b.view.format == .fp8g);
        try t.expectEqual(b.up.ptr, b.view.up);
        try t.expectEqual(b.down.ptr, b.view.down);
        try t.expectEqual(b.up_scale.ptr, b.view.up_scale);
        try t.expectEqual(b.down_scale.ptr, b.view.down_scale);
        const total = try sf.mtpFp8Bytes(&c);
        try t.expectEqual(moe.experts * 3 * (one + 2 * 4), total);
        try t.expectEqual(total, b.up.bytes.len + b.down.bytes.len + b.up_scale.bytes.len + b.down_scale.bytes.len);
        for (0..moe.experts) |i| {
            const up = scales(i, 0) ++ scales(i, 1);
            const down = scales(i, 2);
            try t.expectEqualSlices(u8, std.mem.asBytes(&up), b.up_scale.bytes[16 * i ..][0..16]);
            try t.expectEqualSlices(u8, std.mem.asBytes(&down), b.down_scale.bytes[8 * i ..][0..8]);
            // Column block 1, k-group 2, lane 23, half 1, tile 2 reads row 53, word 23.
            for (0..3) |proj| {
                const k: usize = if (proj == 2) width else hidden;
                const block = k / 32 + 2;
                const tile_index = if (proj == 2) block else block * 2 + proj;
                const data = if (proj == 2) b.down.bytes[i * one ..] else b.up.bytes[i * 2 * one ..];
                const at = (tile_index * 256 + 23 * 8 + 4 + 2) * 4;
                for (0..4) |j| try t.expectEqual(code(i, proj, 53 * k + 23 * 4 + j), data[at + j]);
            }
        }
    }
    try t.expectEqual(0, d.live);
    // The last allocation fails after both code buffers and the gate/up scales have been uploaded.
    d.fail_at = 3;
    try t.expectError(error.OutOfDeviceMemory, e.loadMtpFp8(a, &driver, &r, &c, &p));
    try t.expectEqual(0, d.live);
}

test "Qwen4 MTP split FP8 rejects malformed and nonfinite scale bytes and frees partial uploads" {
    if (comptime !@import("core").safetensors.File.Lazy.supported) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var r = try checkpoint(tmp.dir, 2);
    defer r.close();
    var d: Device = .{};
    const driver: C.Driver = .{ .device = &d };
    const c = config();
    const e = target();
    var p: cfg.Problem = .{};
    const up = "mtp.layers.0.mlp.experts.1.up_proj.weight_scale_inv";
    const down = "mtp.layers.0.mlp.experts.1.down_proj.weight_scale_inv";
    const Case = struct { name: []const u8, bytes: []const u8 };
    for ([_]Case{
        .{ .name = up, .bytes = &.{ 0, 0, 128, 63, 0, 0, 192, 127 } },
        .{ .name = down, .bytes = &.{ 128, 63, 128, 255 } },
        .{ .name = up, .bytes = &.{ 0, 0, 128, 63 } },
        .{ .name = down, .bytes = &.{ 128, 63, 0 } },
    }) |case| {
        var copies: std.StringHashMapUnmanaged([]const u8) = .empty;
        defer copies.deinit(a);
        try copies.put(a, case.name, case.bytes);
        r.checkpoint.copies = &copies;
        defer r.checkpoint.copies = null;
        try t.expectError(error.UnsupportedQwen4, e.loadMtpFp8(a, &driver, &r, &c, &p));
        try t.expectEqualStrings(case.name, p.name());
        try t.expectEqual(0, r.checkpoint.files.items[0].lazy.?.views.count());
        try t.expectEqual(0, d.live);
    }
}

test "Qwen4 MTP split FP8 requires matching kernels and geometry before allocation" {
    var d: Device = .{ .fail_at = 0 };
    const driver: C.Driver = .{ .device = &d };
    var r: Reader = undefined;
    var c = config();
    var e = target();
    var p: cfg.Problem = .{};
    e.kernels = .{ .bf16 = {} };
    try t.expectError(error.Qwen4RoutedLayer, e.loadMtpFp8(a, &driver, &r, &c, &p));
    e = target();
    c.hidden *= 2;
    try t.expectError(error.Qwen4RouterGeometry, e.loadMtpFp8(a, &driver, &r, &c, &p));
    c = config();
    c.top_k -= 1;
    try t.expectError(error.Qwen4RouterGeometry, e.loadMtpFp8(a, &driver, &r, &c, &p));
    c = config();
    c.intermediate -= 1;
    try t.expectError(error.Qwen4RouterGeometry, sf.mtpFp8Bytes(&c));
}

const Backend = struct {
    pub const Buffer = struct {
        len: usize,
        pub fn at(_: @This(), offset: usize) !u64 {
            return offset;
        }
    };
    stream: C.Stream,
};

fn tensor(cols: usize, kind: arena.Kind) arena.Arena(Backend).Tensor {
    const bytes = cols * kind.bytes();
    return .{
        .buffer = .{ .len = bytes },
        .offset = 0,
        .allocation_bytes = bytes,
        .rows = 1,
        .width = cols,
        .kind = kind,
    };
}

test "Qwen4 MTP split FP8 uses the target plan for one decode row even in wide prompt mode" {
    const e = target();
    var b: Experts.LayerBuffers = undefined;
    b.view = .{ .format = .fp8g, .up = 11, .down = 12, .up_scale = 13, .down_scale = 14, .width = width, .dims = hidden, .experts = moe.experts };
    var trace: Trace = .{ .up = b.view.up };
    var backend: Backend = .{ .stream = &trace };
    const g = .{ .backend = &backend, .last_state_only = true };
    var x = tensor(hidden, .bf16);
    const scores = tensor(moe.experts, .bf16);
    const gate = tensor(1, .bf16);
    const picks = tensor(moe.top, .i32);
    const weights = tensor(moe.top, .bf16);
    const acts = tensor(moe.top * width, .bf16);
    const out = tensor(moe.top * hidden, .bf16);
    x.rows = 2;
    try t.expectError(error.Qwen4RouterShape, e.forwardMtp(&g, &b, x, scores, gate, x, picks, weights, acts, out, x));
    try t.expectEqual(0, trace.len);
    x.rows = 1;
    try e.forwardMtp(&g, &b, x, scores, gate, x, picks, weights, acts, out, x);
    try t.expectEqualSlices(C.Function, &.{ .route, .group, .up, .down_bf16, .mix }, trace.calls[0..trace.len]);
}
