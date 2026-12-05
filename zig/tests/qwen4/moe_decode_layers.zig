//! Fake loads prepare real expert owners; requests execute their production shared/forward methods.
const std = @import("std");
const a = std.testing.allocator;
const decode = @import("../../src/families/qwen4/cuda_tfq6_decode.zig");
const arena = @import("../../src/families/qwen4/arena.zig");
const Mock = struct {
    pub const Driver = struct {};
    pub const Function = u32;
    pub const Stream = struct { d: *const Driver };
    pub const Module = struct {
        d: *const Driver,
        pub fn load(d: *const Driver, image: []const u8) !@This() {
            if (!std.mem.eql(u8, image, "decode")) return error.MockImage;
            module_loads += 1;
            return .{ .d = d };
        }
        pub fn function(_: @This(), name: [:0]const u8) !Function {
            if (std.mem.eql(u8, name, "q4_moe_decode_gu")) return 101;
            if (std.mem.eql(u8, name, "q4_moe_decode_down")) return 102;
            return error.MockSymbol;
        }
        pub fn unload(_: @This()) void {}
    };
    pub const DeviceBuffer = struct {
        ptr: u64 = 0,
        len: usize = 0,
        pub fn at(b: @This(), off: usize) !u64 {
            if (off > b.len) return error.MockExtent;
            return b.ptr + off;
        }
        pub fn free(_: *@This()) void {}
    };
    pub const kernels = struct {
        pub const qwen4_moe_decode = "decode";
    };
    pub const tfq6_format = struct {
        pub const ExpertMeta = extern struct { bytes: [80]u8 };
    };
    pub const tfq6_moe_layout = struct {};
    pub const tfq6 = struct {
        pub const MoeLayer = struct {
            words: u64 = 1,
            scales: u64 = 2,
            su_sv: u64 = 3,
            metas: u64 = 4,
            dims: u32 = 2048,
            inter: u32 = 512,
            experts: u32 = 256,
            prefers_a8: bool = true,
            has_gate: bool = true,
        };
        pub const Kernels = struct {
            pub fn moeBf16(_: *const @This(), _: Stream, l: MoeLayer, _: u64, _: u64, _: u64, rows: usize, slots: u32, _: u64, _: u32) !void {
                try record(.{ .kind = .batched, .metas = l.metas, .rows = rows, .slots = slots });
            }
            pub fn unload(_: *@This()) void {}
        };
    };
    pub const Args = struct {
        v: [10]u64 = undefined,
        n: usize = 0,
        pub fn add(s: *@This(), v: anytype) void {
            s.v[s.n] = @intCast(v);
            s.n += 1;
        }
    };
    const Dim = struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 };
    const Grid = struct { grid: Dim, block: Dim };
    pub const launch = struct {
        pub fn launch(f: Function, grid: Grid, _: Stream, args: *Args) !void {
            try record(.{ .kind = switch (f) {
                101 => .gu,
                102 => .down,
                201 => .route,
                202 => .mix,
                else => return error.MockFunction,
            }, .metas = if (f < 200) args.v[3] else 0, .rows = 1, .slots = grid.grid.x });
        }
    };
    const Kind = enum { gu, down, route, mix, batched };
    const Call = struct { kind: Kind, metas: u64, rows: usize, slots: u32 };
    var calls: [256]Call = undefined;
    var n: usize = 0;
    var module_loads: usize = 0;
    fn record(call: Call) !void {
        if (n == calls.len) return error.MockTooManyCalls;
        calls[n] = call;
        n += 1;
    }
    fn count(metas: u64, kind: Kind) usize {
        var result: usize = 0;
        for (calls[0..n]) |call| if (call.metas == metas and call.kind == kind) {
            result += 1;
        };
        return result;
    }
};
const Owner = @import("../../src/families/qwen4/cuda_tfq6_experts.zig").Experts(Mock);
const Pack = @import("../../src/families/qwen4/cuda_tfq6_pack.zig").Pack(Mock);
const Storage = struct {
    pub const Buffer = Mock.DeviceBuffer;
};
const Tensor = arena.Arena(Storage).Tensor;
const driver: Mock.Driver = .{};
const Spec = struct { top: u32 = 8, inter: u32 = 512, shared_a8: bool = true, gate: bool = true };
const Fixture = struct {
    owner: Owner,
    specs: []const Spec,
    next: u64 = 4096,
    fn load(specs: []const Spec, requested: bool) !Fixture {
        Mock.n = 0;
        Mock.module_loads = 0;
        const layers = try a.alloc(Pack, specs.len);
        errdefer a.free(layers);
        var f: Fixture = .{ .owner = .{ .a = a, .kernels = .{}, .direct = null, .shared_picks = .{}, .route = 201, .mix = 202, .layers = layers, .rows = 2 }, .specs = specs };
        errdefer if (f.owner.direct) |*k| k.deinit();
        // The pre-fix head made one global choice before reading any layer descriptor.
        if (!@hasDecl(Owner, "prepareLayer") and requested) f.owner.direct = try decode.Kernels(Mock).load(&driver, "decode");
        for (layers, specs, 0..) |*layer, spec, i| {
            layer.* = .{ .payload = .{}, .descriptors = .{}, .routed = .{ .metas = 1000 + i, .inter = spec.inter, .has_gate = spec.gate }, .shared = .{ .metas = 2000 + i, .inter = spec.inter, .experts = 1, .prefers_a8 = spec.shared_a8 } };
            if (@hasDecl(Owner, "prepareLayer")) try Owner.prepareLayer(&driver, layer, spec.top, requested, &f.owner.direct);
        }
        return f;
    }
    fn deinit(f: *Fixture) void {
        f.owner.deinit();
    }
    fn tensor(f: *Fixture, rows: usize, width: usize, kind: arena.Kind) Tensor {
        const bytes = rows * width * kind.bytes();
        defer f.next += (bytes + 15) & ~@as(u64, 15);
        return .{ .buffer = .{ .ptr = f.next, .len = bytes }, .offset = 0, .rows = rows, .width = width, .kind = kind, .allocation_bytes = bytes };
    }
    fn requests(f: *Fixture, rows: usize) !void {
        Mock.n = 0;
        for (f.specs, 0..) |spec, i| {
            const Config = struct { hidden: usize = 2048, intermediate: usize };
            const c: Config = .{ .intermediate = spec.inter };
            const Backend = struct { stream: Mock.Stream };
            const backend: Backend = .{ .stream = .{ .d = &driver } };
            const Gpu = struct { c: *const Config, backend: *const Backend };
            const gpu: Gpu = .{ .c = &c, .backend = &backend };
            // Before the fix forward used the fixed admitted top-8; plans now retain their loaded top-k.
            const top = if (@hasField(Pack, "plan")) spec.top else 8;
            const x = f.tensor(rows, 2048, .bf16);
            f.owner.shared(gpu, i, x, f.tensor(rows, spec.inter, .bf16), f.tensor(rows, 2048, .bf16)) catch |err| {
                std.debug.print("layer {d} shared request returned {s}\n", .{ i, @errorName(err) });
                return err;
            };
            try f.owner.forward(gpu, i, x, f.tensor(rows, 256, .bf16), f.tensor(rows, 1, .bf16), f.tensor(rows, 2048, .bf16), f.tensor(rows, top, .i32), f.tensor(rows, top, .bf16), f.tensor(rows, top * spec.inter, .bf16), f.tensor(rows, top * 2048, .bf16), f.tensor(rows, 2048, .bf16));
        }
    }
    fn expectLayer(_: *Fixture, i: usize, direct: bool) !void {
        for ([_]u64{ 1000 + i, 2000 + i }) |id| {
            try std.testing.expectEqual(@as(usize, if (direct) 0 else 1), Mock.count(id, .batched));
            try std.testing.expectEqual(@as(usize, if (direct) 1 else 0), Mock.count(id, .gu));
            try std.testing.expectEqual(@as(usize, if (direct) 1 else 0), Mock.count(id, .down));
        }
    }
};
test "Qwen4 MoE decode layers: loaded top-k10 falls back beside covered layers without request shape errors" {
    const specs = [_]Spec{ .{}, .{ .top = 10 }, .{} };
    var f = try Fixture.load(&specs, true);
    defer f.deinit();
    try f.requests(1);
    try f.expectLayer(0, true);
    try f.expectLayer(1, false);
    try f.expectLayer(2, true);
    for (Mock.calls[0..Mock.n]) |call| if (call.kind == .batched and call.metas == 1001) try std.testing.expectEqual(@as(u32, 10), call.slots);
    try std.testing.expectEqual(@as(usize, 1), Mock.module_loads);
}
test "Qwen4 MoE decode layers: loaded inter704 falls back beside covered layers without request shape errors" {
    const specs = [_]Spec{ .{}, .{ .inter = 704 }, .{} };
    var f = try Fixture.load(&specs, true);
    defer f.deinit();
    try f.requests(1);
    try f.expectLayer(0, true);
    try f.expectLayer(1, false);
    try f.expectLayer(2, true);
}
test "Qwen4 MoE decode layers: shared eligibility and all-uncovered sets keep the batched module" {
    const specs = [_]Spec{ .{ .shared_a8 = false }, .{ .top = 10 }, .{ .inter = 704 }, .{ .gate = false } };
    var f = try Fixture.load(&specs, true);
    defer f.deinit();
    try f.requests(1);
    for (specs, 0..) |_, i| try f.expectLayer(i, false);
    try std.testing.expectEqual(@as(usize, 0), Mock.module_loads);
}
test "Qwen4 MoE decode layers: all 40 Ultra layers stay direct, disabled and multi-row stay batched" {
    const specs: [40]Spec = @splat(.{});
    for ([_]bool{ true, false }) |requested| {
        var f = try Fixture.load(&specs, requested);
        defer f.deinit();
        try std.testing.expectEqual(@as(usize, @intFromBool(requested)), Mock.module_loads);
        try f.requests(1);
        for (specs, 0..) |_, i| try f.expectLayer(i, requested);
        try f.requests(2);
        for (specs, 0..) |_, i| try f.expectLayer(i, false);
    }
}
