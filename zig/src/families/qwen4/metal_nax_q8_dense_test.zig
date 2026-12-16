//! Host checks for the NAX u8 dense engine and BF16->Q8 packer: packing, load cleanup, and MSL bindings.
const std = @import("std");
const t = std.testing;
const dense = @import("metal_nax_q8_dense.zig");
const pack_mod = @import("metal_nax_q8_pack.zig");

const Fake = struct {
    var tensor_units = true;
    var fail_pipe: ?usize = null;
    var pipes_live: usize = 0;
    var libs_live: usize = 0;

    pub const ResourceOptions = struct {
        pub const shared: usize = 0;
        pub const untracked: usize = 1 << 8;
    };
    pub const Buffer = struct {
        mem: []align(16) u8,
        pub fn deinit(b: Buffer) void {
            t.allocator.free(b.mem);
        }
        pub fn slice(b: Buffer, comptime T: type, len: usize) []T {
            return @as([*]T, @ptrCast(b.mem.ptr))[0..len];
        }
        pub fn length(b: Buffer) usize {
            return b.mem.len;
        }
    };
    pub const Device = struct {
        pub fn buffer(_: Device, n: usize, _: usize) !Buffer {
            return .{ .mem = try t.allocator.alignedAlloc(u8, .@"16", n) };
        }
        pub fn tensorUnits(_: Device) bool {
            return tensor_units;
        }
    };
    pub const types = struct {
        pub fn languageVersion(major: u32, minor: u32) usize {
            return (@as(usize, major) << 16) + minor;
        }
    };
    pub const CompileOptions = struct {
        language: usize = 0,
        math_functions: enum { fast, precise } = .fast,
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, src: []const u8, o: CompileOptions) !Library {
            if (src.len == 0 or o.math_functions != .precise or o.language != 4 << 16) return error.WrongLibraryOptions;
            libs_live += 1;
            return .{};
        }
        pub fn deinit(_: Library) void {
            libs_live -= 1;
        }
    };
    pub const Pipeline = struct {
        name: []const u8,
        pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            if (fail_pipe) |k| if (pipes_live == k) return error.PipeLoadFailed;
            pipes_live += 1;
            return .{ .name = name };
        }
        pub fn deinit(_: Pipeline) void {
            pipes_live -= 1;
        }
    };
    pub const Size = struct {
        w: usize,
        h: usize,
        d: usize,
        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .w = w, .h = h, .d = d };
        }
    };
    pub const Dispatch = struct { pipe: []const u8, grid: Size, tg: Size, bufs: usize };
    pub const ComputeEncoder = struct {
        last: *Dispatch,
        barriers: *usize,
        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.last.* = .{ .pipe = p.name, .grid = Size.of(0, 0, 0), .tg = Size.of(0, 0, 0), .bufs = 0 };
        }
        pub fn setBuffer(e: ComputeEncoder, _: Buffer, _: usize, _: usize) void {
            e.last.bufs += 1;
        }
        pub fn setValue(_: ComputeEncoder, _: anytype, _: usize) void {}
        pub fn dispatchGroups(e: ComputeEncoder, grid: Size, tg: Size) void {
            e.last.grid = grid;
            e.last.tg = tg;
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.barriers.* += 1;
        }
    };
};

test "Qwen4 NAX q8: dense load refuses non-tensor devices and cleans up on partial failure" {
    const E = dense.Engine(Fake);
    Fake.tensor_units = false;
    Fake.fail_pipe = null;
    Fake.pipes_live = 0;
    Fake.libs_live = 0;
    try t.expectError(error.Unsupported, E.load(.{}));
    try t.expectEqual(@as(usize, 0), Fake.libs_live);

    Fake.tensor_units = true;
    for (0..dense.pipe_names.len) |fail_at| {
        Fake.fail_pipe = fail_at;
        try t.expectError(error.PipeLoadFailed, E.load(.{}));
        try t.expectEqual(@as(usize, 0), Fake.pipes_live);
        try t.expectEqual(@as(usize, 0), Fake.libs_live);
    }
    Fake.fail_pipe = null;
    var eng = try E.load(.{});
    try t.expectEqual(dense.pipe_names.len, Fake.pipes_live);
    try t.expectEqual(@as(usize, 0), Fake.libs_live);
    eng.deinit();
    try t.expectEqual(@as(usize, 0), Fake.pipes_live);
}

test "Qwen4 NAX q8: packBf16ConcatToQ8 validates shapes and round-trips tiled weights" {
    const P = pack_mod.Pack(Fake);
    try t.expectError(error.InvalidNaxPack, P.packBf16ConcatToQ8(.{}, &.{}, 64));
    const tiny: [32 * 64 * 2]u8 = @splat(0);
    try t.expectError(error.InvalidNaxPack, P.packBf16ConcatToQ8(.{}, &.{.{ .bytes = &tiny, .n = 32 }}, 32));
    try t.expectError(error.InvalidNaxPack, P.packBf16ConcatToQ8(.{}, &.{.{ .bytes = &tiny, .n = 16 }}, 64));

    var raw: [32 * 64 * 2]u8 = undefined;
    for (0..32) |r| {
        for (0..64) |c| {
            const v: f32 = @as(f32, @floatFromInt(c)) * 0.25 - 4.0 + @as(f32, @floatFromInt(r)) * 0.125;
            const bits: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
            std.mem.writeInt(u16, raw[(r * 64 + c) * 2 ..][0..2], bits, .little);
        }
    }
    const w = try P.packBf16ConcatToQ8(.{}, &.{.{ .bytes = &raw, .n = 32 }}, 64);
    defer w.deinit();
    try t.expectEqual(@as(u32, 32), w.n);
    try t.expectEqual(@as(u32, 64), w.k);
    try t.expectEqual(@as(u32, 32), w.n_tile);
    const q = w.words.slice(u8, 32 * 64);
    const sb = w.sb.slice(u16, 32 * 2);
    for (0..32) |r| {
        const s: f32 = @bitCast(@as(u32, sb[r * 2]) << 16);
        const b: f32 = @bitCast(@as(u32, sb[r * 2 + 1]) << 16);
        for (0..64) |c| {
            const got = @as(f32, @floatFromInt(q[r * 64 + c])) * s + b;
            const raw_b = std.mem.readInt(u16, raw[(r * 64 + c) * 2 ..][0..2], .little);
            const want: f32 = @bitCast(@as(u32, raw_b) << 16);
            try t.expect(@abs(got - want) <= 0.12);
        }
    }
}

test "Qwen4 NAX q8: dense, SwiGLU and HC up-mix encoders reject wrong tile storage and bind expected slots" {
    const E = dense.Engine(Fake);
    Fake.tensor_units = true;
    Fake.fail_pipe = null;
    var eng = try E.load(.{});
    defer eng.deinit();

    const dev: Fake.Device = .{};
    const w_n32_w = try dev.buffer(64 * 1024, 0);
    const w_n32_sb = try dev.buffer((1024 / 64) * 64 * 4, 0);
    const w_n32: E.Weight = .{ .words = w_n32_w, .sb = w_n32_sb, .n = 64, .k = 1024, .n_tile = 32 };
    defer w_n32.deinit();
    const w_n16_w = try dev.buffer(32 * 256, 0);
    const w_n16_sb = try dev.buffer((256 / 64) * 32 * 4, 0);
    const w_n16: E.Weight = .{ .words = w_n16_w, .sb = w_n16_sb, .n = 32, .k = 256, .n_tile = 16 };
    defer w_n16.deinit();
    const buf = try dev.buffer(4096, 0);
    defer buf.deinit();

    var last: Fake.Dispatch = undefined;
    var barriers: usize = 0;
    const enc: Fake.ComputeEncoder = .{ .last = &last, .barriers = &barriers };
    try t.expectError(error.InvalidNaxPack, eng.encodeDense(enc, w_n16, buf, 0, buf, 0, 4, 32, true));
    try eng.encodeDense(enc, w_n32, buf, 0, buf, 0, 4, 64, true);
    try t.expectEqualStrings("tf_nax_u8_n16_m8_s8", last.pipe);
    try t.expectEqual(@as(usize, 4), last.bufs);
    try t.expectEqual(@as(usize, 1), barriers);

    try eng.encodeGuSwiglu(enc, w_n32, buf, 0, buf, 0, 4, true);
    try t.expectEqualStrings("tf_nax_u8_gu_swiglu_m8_s4", last.pipe);
    try t.expectEqual(@as(usize, 4), last.bufs);

    try t.expectError(error.InvalidNaxPack, eng.encodeHcUpMix(enc, w_n32, buf, 0, buf, 0, buf, 0, 4, 32, 4, true));
    try eng.encodeHcUpMix(enc, w_n16, buf, 0, buf, 0, buf, 0, 4, 32, 4, true);
    try t.expectEqualStrings("tf_nax_u8_hc_upmix_128_m8", last.pipe);
    try t.expectEqual(@as(usize, 5), last.bufs);
}

test "Qwen4 NAX q8 dense and MR TFQ MoE: registered in Metal contract runner and Gate 5 limits" {
    const main = @embedFile("../../../tests/contract/metal_qwen4_main.zig");
    const lims = @embedFile("../../../tests/contract/metal_limits_all.zig");
    const dense_suite = @embedFile("../../../tests/contract/metal_qwen4_nax_q8_dense.zig");
    const mr_ref = @embedFile("../../../tests/contract/metal_qwen4_nax_mr_ref.zig");
    try t.expect(std.mem.indexOf(u8, main, "metal_qwen4_nax_q8_dense.zig") != null);
    try t.expect(std.mem.indexOf(u8, main, "metal_qwen4_nax_mr.zig") != null);
    try t.expect(std.mem.indexOf(u8, lims, "metal_qwen4_nax_q8_dense.zig") != null);
    try t.expect(std.mem.indexOf(u8, lims, "metal_qwen4_nax_mr.zig") != null);
    for (dense.pipe_names) |kname| try t.expect(std.mem.indexOf(u8, dense_suite, kname) != null);
    for ([_][]const u8{
        "tfq6_mr_gu_nax_i8_rb1",
        "tfq6_mr_gu_nax_i8_rb2",
        "tfq6_mr_gu_nax_i8_rb4",
        "tfq6_mr_gu_reduce_preq_i8_64",
        "tfq6_mr_down_nax_i8_k4",
        "tfq6_mr_down_reduce_k4",
        "tfq6_mr_down_reduce_mix_wb_norm_k4",
        "tfq6_mr_gu_nax_i8_shared",
        "tfq6_mr_down_nax_i8_k4_shared",
        "tfq6_m1_gu_k16_rb2",
        "tfq6_mr_gu_reduce_preq_64",
        "tfq6_m1_down_preq_1024_w14",
        "q4_router_bucket_fused_nax16_m8_bf16",
        "q4_router_bucket_fused_nax16_m16_bf16",
        "q4_router_bucket_fused_nax16_rt_m8_bf16",
        "q4_router_bucket_fused_nax16_rt_m16_bf16",
        "q4_router_route_fused_32tg_bf16",
    }) |kname| try t.expect(std.mem.indexOf(u8, mr_ref, kname) != null);
}
