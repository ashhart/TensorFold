//! Each barrier-free HC encoder records the barriered encoder's exact calls with only its closing barrier left out.
const std = @import("std");
const wo = @import("core").weight_only;
const Bf16 = @import("metal_bf16.zig");
const NoBarrier = @import("metal_gpu_nobarrier.zig");
const t = std.testing;

/// A Metal stand-in that records every encoder call: pipeline names, bindings, argument bytes, grids and barriers.
const Rec = struct {
    pub const Event = union(enum) {
        pipe: []const u8,
        buffer: [3]usize,
        bytes: struct { data: [64]u8, len: usize, index: usize },
        dispatch: [6]usize,
        barrier,
    };
    pub const Log = struct {
        events: [64]Event = undefined,
        n: usize = 0,
        fn add(l: *Log, e: Event) void {
            l.events[l.n] = e;
            l.n += 1;
        }
        fn slice(l: *const Log) []const Event {
            return l.events[0..l.n];
        }
    };
    pub const Size = struct {
        v: [3]usize,
        pub fn of(gx: usize, gy: usize, gz: usize) Size {
            return .{ .v = .{ gx, gy, gz } };
        }
    };
    pub const Buffer = struct {
        id: usize,
        pub fn deviceId(_: Buffer) usize {
            return 1;
        }
        pub fn length(_: Buffer) usize {
            return 8192;
        }
        pub fn gpuAddress(b: Buffer) usize {
            return b.id * 16384;
        }
    };
    pub const Device = struct {
        id: usize = 1,
        units: bool = false,
        pub fn tensorUnits(d: Device) bool {
            return d.units;
        }
    };
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
            return .{};
        }
        pub fn fromSourceNoLog(_: Device, _: []const u8, _: CompileOptions) !Library {
            return .{};
        }
        pub fn deinit(_: Library) void {}
    };
    pub const Pipeline = struct {
        name: []const u8,
        pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            return .{ .name = name };
        }
        pub fn initOptional(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            return .{ .name = name };
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
        pub fn maxThreads(_: Pipeline) usize {
            return 1024;
        }
        pub fn deinit(_: Pipeline) void {}
    };
    pub const ComputeEncoder = struct {
        log: *Log,
        pub fn deviceId(_: ComputeEncoder) usize {
            return 1;
        }
        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.log.add(.{ .pipe = p.name });
        }
        pub fn setBuffer(e: ComputeEncoder, b: Buffer, offset: usize, index: usize) void {
            e.log.add(.{ .buffer = .{ b.id, offset, index } });
        }
        pub fn setBytes(e: ComputeEncoder, bytes: []const u8, index: usize) void {
            var data: [64]u8 = @splat(0);
            @memcpy(data[0..bytes.len], bytes);
            e.log.add(.{ .bytes = .{ .data = data, .len = bytes.len, .index = index } });
        }
        pub fn dispatchGroups(e: ComputeEncoder, groups: Size, threads: Size) void {
            e.log.add(.{ .dispatch = groups.v ++ threads.v });
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.log.add(.barrier);
        }
    };
};
const K = Bf16.Kernels(Rec);
const E = NoBarrier.Encoders(Rec);

/// The barriered calls end in their one barrier; the barrier-free calls are everything before it.
fn expectTwin(with: *const Rec.Log, without: *const Rec.Log) !void {
    const w = with.slice();
    try t.expect(w.len > 1);
    try t.expect(w[w.len - 1] == .barrier);
    for (w[0 .. w.len - 1]) |e| try t.expect(e != .barrier);
    try t.expectEqual(w.len - 1, without.n);
    for (w[0 .. w.len - 1], without.slice()) |a, b| try expectCall(a, b);
}

fn expectCall(a: Rec.Event, b: Rec.Event) !void {
    try t.expectEqual(std.meta.activeTag(a), std.meta.activeTag(b));
    switch (a) {
        .pipe => |name| try t.expectEqualStrings(name, b.pipe),
        .buffer => |v| try t.expectEqual(v, b.buffer),
        .bytes => |v| {
            try t.expectEqual(v.index, b.bytes.index);
            try t.expectEqualSlices(u8, v.data[0..v.len], b.bytes.data[0..b.bytes.len]);
        },
        .dispatch => |v| try t.expectEqual(v, b.dispatch),
        .barrier => unreachable,
    }
}

fn kernels(nax: bool) !K {
    return K.load(.{ .units = nax }, nax);
}
const h: Rec.Buffer = .{ .id = 1 };
const nw: Rec.Buffer = .{ .id = 2 };
const y: Rec.Buffer = .{ .id = 3 };
const br: Rec.Buffer = .{ .id = 4 };
const inj: Rec.Buffer = .{ .id = 5 };
const wt: Rec.Buffer = .{ .id = 6 };
const wi: Rec.Buffer = .{ .id = 7 };

test "Qwen4 in-frame MTP: HC norm, writeback-norm and embed broadcast twins drop only the closing barrier" {
    for ([_]bool{ false, true }) |nax| {
        var k = try kernels(nax);
        defer k.deinit();
        for ([_]usize{ 1, 3, 16, 40 }) |rows| {
            var a: Rec.Log = .{};
            var b: Rec.Log = .{};
            k.hcNormFused(.{ .log = &a }, rows, 64, 4, 1e-6, h, 16, nw, y, 32);
            E.hcNormFused(&k, .{ .log = &b }, rows, 64, 4, 1e-6, h, 16, nw, y, 32);
            try expectTwin(&a, &b);
            a = .{};
            b = .{};
            k.hcWritebackNorm(.{ .log = &a }, rows, 64, 4, 1, 1e-6, h, 0, br, 8, inj, 24, nw, y);
            E.hcWritebackNorm(&k, .{ .log = &b }, rows, 64, 4, 1, 1e-6, h, 0, br, 8, inj, 24, nw, y);
            try expectTwin(&a, &b);
            a = .{};
            b = .{};
            k.embedBroadcast(.{ .log = &a }, h, 16, y, 48, rows, 2048, 4);
            E.embedBroadcast(&k, .{ .log = &b }, h, 16, y, 48, rows, 2048, 4);
            try expectTwin(&a, &b);
        }
    }
}

test "Qwen4 in-frame MTP: HC up-mix twins match every row tier with and without NAX" {
    for ([_]bool{ false, true }) |nax| {
        var k = try kernels(nax);
        defer k.deinit();
        for ([_]usize{ 1, 2, 4, 5, 8, 9, 16, 31, 32, 64 }) |rows| for ([_]usize{ 16, 64, 2048 }) |hidden| {
            var a: Rec.Log = .{};
            var b: Rec.Log = .{};
            k.hcUpMix(.{ .log = &a }, rows, hidden, 64, 4, h, 16, wt, nw, 32, y, 48);
            try t.expect(E.hcUpMix(&k, .{ .log = &b }, rows, hidden, 64, 4, h, 16, wt, nw, 32, y, 48));
            try expectTwin(&a, &b);
            const nax_pipe = std.mem.eql(u8, b.events[0].pipe, "qwen4_hc_up_mix_nax");
            try t.expectEqual(nax and rows >= 32 and hidden >= 32, nax_pipe);
        };
    }
}

fn params(rows: usize, n: usize, kdim: usize) wo.Params {
    var p: wo.Params = undefined;
    p.rows = @intCast(rows);
    p.n = @intCast(n);
    p.k = @intCast(kdim);
    return p;
}

test "Qwen4 in-frame MTP: HC down-inject twins match the NAX, k-split and paired-projection paths" {
    for ([_]bool{ false, true }) |nax| {
        var k = try kernels(nax);
        defer k.deinit();
        const shapes = [_][2]usize{ .{ 256, 1024 }, .{ 1024, 512 }, .{ 64, 2048 }, .{ 700, 4096 } };
        for ([_]usize{ 1, 4, 8, 16, 32, 64 }) |rows| for (shapes) |shape| for ([_]usize{ 4, 80 }) |n_inj| for ([_]usize{ 0, 4 }) |skew| {
            var a: Rec.Log = .{};
            var b: Rec.Log = .{};
            const dp = params(rows, shape[0], shape[1]);
            const ip = params(rows, n_inj, shape[1]);
            k.encodeHcDownInject(.{ .log = &a }, dp, ip, h, 16, wt, wi, y, 32 + skew, shape[0], inj, 64, n_inj, 4);
            try t.expect(E.hcDownInject(&k, .{ .log = &b }, dp, ip, h, 16, wt, wi, y, 32 + skew, shape[0], inj, 64, n_inj, 4));
            try expectTwin(&a, &b);
        };
    }
}

test "Qwen4 in-frame MTP: with a Q8 cache present the twins encode nothing and defer to the barriered encoders" {
    var k = try kernels(false);
    defer k.deinit();
    k.q8 = .{ .device = .{}, .a = t.allocator };
    var b: Rec.Log = .{};
    try t.expect(!E.hcUpMix(&k, .{ .log = &b }, 4, 64, 64, 4, h, 16, wt, nw, 32, y, 48));
    try t.expect(!E.hcDownInject(&k, .{ .log = &b }, params(4, 256, 1024), params(4, 4, 1024), h, 16, wt, wi, y, 32, 256, inj, 64, 4, 4));
    try t.expectEqual(@as(usize, 0), b.n);
    // NAX still takes wide rows ahead of the cache, as the barriered encoder does
    var n = try kernels(true);
    defer n.deinit();
    n.q8 = .{ .device = .{}, .a = t.allocator };
    try t.expect(E.hcUpMix(&n, .{ .log = &b }, 32, 64, 64, 4, h, 16, wt, nw, 32, y, 48));
    try t.expectEqualStrings("qwen4_hc_up_mix_nax", b.events[0].pipe);
}

test "Qwen4 packed wide projection: preserve ordered arguments and keep a single final barrier" {
    const A = @import("core").weight_only_wide.Adapter(wo, Rec);
    var k: A.Kernels = .{ .scalar = .{ .device = .{} }, .count = 1 };
    k.pipes[0] = .{ .name = A.names[0] };
    const x: A.View = .{ .buffer = h, .len = 64 };
    const out: A.View = .{ .buffer = y, .offset = 16, .len = 92 };
    var products: [4]A.Product = undefined;
    var separate: Rec.Log = .{};
    var bundled: Rec.Log = .{};
    var slice = out;
    for ([_]c_int{ 16, 1, 20, 9 }, 0..) |n, i| {
        const p: wo.Params = .{ .rows = 1, .n = n, .k = 32, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        products[i] = .{ .p = p, .w = .{ .buffer = wt, .offset = i * 1024, .len = 4096 }, .s = .{ .buffer = nw, .len = 0 }, .b = .{ .buffer = nw, .len = 0 } };
        slice.len = @as(usize, @intCast(n)) * 2;
        const product = products[i];
        try k.testEncode(.{ .log = &separate }, .wide, p, x, product.w, product.s, product.b, slice, .production, 0);
        slice.offset += slice.len;
    }
    try t.expect(try k.encodePackedWide(.{ .log = &bundled }, .wide, x, out, &products));
    try t.expectEqual(separate.n - products.len + 1, bundled.n);
    try t.expect(bundled.events[bundled.n - 1] == .barrier);
    var seen: usize = 0;
    var barriers: usize = 0;
    for (separate.slice()) |event| {
        if (event == .barrier) {
            barriers += 1;
            continue;
        }
        try expectCall(event, bundled.events[seen]);
        seen += 1;
    }
    try t.expectEqual(products.len, barriers);
    try t.expectEqual(bundled.n - 1, seen);

    bundled = .{};
    const e: Rec.ComputeEncoder = .{ .log = &bundled };
    try t.expect(!try k.encodePackedWide(e, .scalar, x, out, &products));
    products[3].w.offset += 2;
    try t.expect(!try k.encodePackedWide(e, .wide, x, out, &products));
    products[3].w.offset -= 2;
    products[3].w.len = 2;
    try t.expectError(error.WeightOnlyBuffer, k.encodePackedWide(e, .wide, x, out, &products));
    products[3].w = .{ .buffer = y, .offset = out.offset, .len = 4096 };
    try t.expectError(error.WeightOnlyAlias, k.encodePackedWide(e, .wide, x, out, &products));
    try t.expectEqual(@as(usize, 0), bundled.n);
}
