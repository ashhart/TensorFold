//! Host unit tests for qmmf.zig tile geometry, symbols, prompt selection, and dependent launches.
const std = @import("std");
const abi = @import("abi.zig");
const driver = @import("driver.zig");
const module = @import("module.zig");
const stream_ = @import("stream.zig");
const qmmf = @import("qmmf.zig");

const Driver = driver.Driver;
const Function = module.Function;
const Stream = stream_.Stream;
const Lane = qmmf.Lane;
const Weight = qmmf.Weight;
const Out = qmmf.Out;
const packBf16 = qmmf.packBf16;
const sharedBytes = qmmf.sharedBytes;
const splitK = qmmf.splitK;
const bucket = qmmf.bucket;
const plan = qmmf.plan;
const planFor = qmmf.planFor;
const pinned = qmmf.pinned;
const slices = qmmf.slices;
const symbol = qmmf.symbol;
const promptEligible = qmmf.promptEligible;
const prompt_rows = qmmf.prompt_rows;
const prompt_shared = qmmf.prompt_shared;
const prompt_k32_shared = qmmf.prompt_k32_shared;

test "bf16 packing puts each lane's b0 and b1 pairs where the m16n8k16 B fragment reads them" {
    const gpa = std.testing.allocator;
    const n = 70;
    const k = 128;
    const w = try gpa.alloc(u16, n * k);
    defer gpa.free(w);
    for (w, 0..) |*x, i| x.* = @truncate(i * 7 + 3);
    const out = try gpa.alloc(u16, 128 * k);
    defer gpa.free(out);
    packBf16(out, w, n, k);
    // tile 0, group 1, n8 tile 5, k16 step 2, lane 13: row 40 + 3 = 43, k0 = 64 + 32 + 2 * 1 = 98
    const at = (((1 * 8 + 5) * 4 + 2) * 32 + 13) * 4;
    try std.testing.expectEqualSlices(u16, &.{ w[43 * k + 98], w[43 * k + 99], w[43 * k + 106], w[43 * k + 107] }, out[at..][0..4]);
    try std.testing.expectEqual(w[63 * k + 6], out[(((0 * 8 + 7) * 4 + 0) * 32 + 31) * 4]); // row 56 + 7 = 63
    try std.testing.expectEqual(@as(u16, 0), out[(((2 * 8 + 1) * 4 + 0) * 32 + 31) * 4]); // row 64 + 8 + 7: padding
}

/// packBf16's layout as one index formula per output word: the oracle every packing path must match bit for bit.
pub fn packBf16Oracle(out: []u16, w: []const u16, n: usize, k: usize) void {
    const group = qmmf.group;
    for (out, 0..) |*o, i| {
        const e = i % 4;
        const lane = (i / 4) % 32;
        const kt = (i / 128) % 4;
        const jj = (i / 512) % 8;
        const tg = i / 4096;
        const row = (tg / (k / group)) * 64 + jj * 8 + lane / 4;
        const col = (tg % (k / group)) * group + kt * 16 + 2 * (lane % 4) + (e & 1) + 8 * (e >> 1);
        o.* = if (row < n) w[row * k + col] else 0;
    }
}

// splitmix64 of the word index, top 16 bits kept: no period, so no two rows or tiles hold the same words
fn mix(i: usize) u64 {
    var z = @as(u64, i) *% 0x9E3779B97F4A7C15 +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Packs a mixed [n, k] with `pack(out, w, n, k, extra...)` and checks every word against packBf16Oracle.
pub fn expectPackBf16(n: usize, k: usize, pack: anytype, extra: anytype) !void {
    const gpa = std.testing.allocator;
    const w = try gpa.alloc(u16, n * k);
    defer gpa.free(w);
    for (w, 0..) |*x, i| x.* = @truncate(mix(i) >> 48);
    const want = try gpa.alloc(u16, (n + 127) / 128 * 128 * k);
    defer gpa.free(want);
    const got = try gpa.alloc(u16, want.len);
    defer gpa.free(got);
    packBf16Oracle(want, w, n, k);
    for (got, want) |*g, v| g.* = ~v; // a word the packer skips keeps its complement and fails the compare
    @call(.auto, pack, .{ got, w, n, k } ++ extra);
    try std.testing.expectEqualSlices(u16, want, got);
}

test "bf16 packing matches the serial oracle on empty, odd, threaded and model shapes" {
    const shapes = [_][2]usize{
        .{ 0, 64 },    .{ 0, 0 },      .{ 64, 0 },    .{ 1, 64 },     .{ 3, 64 },      .{ 63, 64 },
        .{ 64, 64 },   .{ 65, 64 },    .{ 70, 128 },  .{ 127, 64 },   .{ 128, 64 },    .{ 129, 128 },
        .{ 257, 512 }, .{ 1001, 192 }, .{ 65, 4096 }, .{ 1025, 512 }, .{ 3072, 3072 }, .{ 4096, 1024 },
    };
    for (shapes) |s| try expectPackBf16(s[0], s[1], packBf16, .{});
}

test "tile shared bytes, slices and row tiles as the Python host picks them" {
    try std.testing.expectEqual(@as(u32, 25600), sharedBytes(.fp8g, 16));
    try std.testing.expectEqual(@as(u32, 33792), sharedBytes(.fp8g, 32));
    try std.testing.expectEqual(@as(u32, 50176), sharedBytes(.fp8g, 64));
    try std.testing.expectEqual(@as(u32, 25088), sharedBytes(.mxfp8, 16));
    try std.testing.expectEqual(@as(u32, 33280), sharedBytes(.mxfp8, 32));
    try std.testing.expectEqual(@as(u32, 49664), sharedBytes(.mxfp8, 64));
    try std.testing.expectEqual(@as(u32, 17408), sharedBytes(.fp4, 16));
    try std.testing.expectEqual(@as(u32, 25600), sharedBytes(.fp4, 32));
    try std.testing.expectEqual(@as(u32, 41984), sharedBytes(.fp4, 64));
    try std.testing.expectEqual(@as(u32, 24576), sharedBytes(.fp8, 16)); // no scale tile: 4 x (2048 + 4096)
    try std.testing.expectEqual(@as(u32, 40960), sharedBytes(.bf16, 16)); // 4 x (2048 + 8192)
    try std.testing.expectEqual(@as(u32, 65536), sharedBytes(.bf16, 64));
    try std.testing.expectEqual(@as(u32, 2), splitK(7168, 2560)); // values from qmm.split_k itself
    try std.testing.expectEqual(@as(u32, 8), splitK(2560, 6144));
    try std.testing.expectEqual(@as(u32, 4), splitK(512, 2560));
    try std.testing.expectEqual(@as(u32, 1), splitK(2560, 512));
    try std.testing.expectEqual(@as(u32, 1), splitK(32768, 2560));
    try std.testing.expectEqual(@as(u32, 16), bucket(1));
    try std.testing.expectEqual(@as(u32, 32), bucket(17));
    try std.testing.expectEqual(@as(u32, 64), bucket(300));
    const p = plan(300, 2560, 6144, true);
    try std.testing.expect(p.fused and p.bm == 64 and !p.cluster and !p.reduce);
    const q = plan(3, 2560, 6144, true);
    try std.testing.expect(!q.fused and q.cluster and q.bm == 16 and q.sk == 8);
    const r = plan(3, 2560, 6144, false);
    try std.testing.expect(r.reduce and !r.cluster);
}

test "instance names are qmmf.cu's" {
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.bf16, 64, false, true, true));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.mxfp8, 16, true, false, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp8g, 16, true, false, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp4, 64, false, true, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp4, 32, true, false, true));
}

test "large BF16 tiles preserve pinned slices and leave decode and other formats unchanged" {
    const w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 8240, .k = 2560, .npad = 8320 }, 1);
    for ([_]usize{ 1, 16, 64, 65, 511, 512, 1536, 4218 }) |m| {
        try std.testing.expectEqual(m >= prompt_rows, promptEligible(m, w));
        try std.testing.expectEqual(@as(u32, 1), planFor(m, w, true).sk);
    }
    var other = w;
    other.mode = .fp8;
    try std.testing.expect(!promptEligible(4218, other));
    try std.testing.expectEqual(@as(u32, 98432), prompt_shared);
    const hc_up: Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 10240, .k = 320, .npad = 10240 };
    try std.testing.expect(promptEligible(512, hc_up));
    try std.testing.expect(!promptEligible(511, hc_up));
    var narrow_up = hc_up;
    narrow_up.n = 5120;
    narrow_up.npad = 5120;
    try std.testing.expect(!promptEligible(512, narrow_up));
    const out = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 3072, .npad = 2560 }, 4);
    const p = planFor(4218, out, true);
    try std.testing.expect(promptEligible(4218, out) and p.fused and p.sk == 4 and !p.reduce and !p.cluster);
}

test "the prompt tile runs only where its blocks fill more than half the SMs" {
    const f: Function = .{ .d = undefined, .handle = @ptrFromInt(1) };
    var lane: Lane = .{ .mod = undefined, .fns = undefined, .f32_fns = undefined, .reduce = undefined, .half = undefined, .prompt = @splat(@splat(f)), .prompt_sms = 48, .clusters = false };
    const hc_down = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 324, .k = 10240, .npad = 384 }, 8);
    const gate_up = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 640, .k = 2560, .npad = 640 }, 4);
    const gdn = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 16480, .k = 2560, .npad = 16512 }, 1);
    for ([_]struct { w: Weight, m: usize, want: bool }{
        .{ .w = hc_down, .m = 1024, .want = false }, .{ .w = hc_down, .m = 1025, .want = true },
        .{ .w = gate_up, .m = 512, .want = false },  .{ .w = gate_up, .m = 513, .want = true },
        .{ .w = gdn, .m = 512, .want = true },
    }) |c| try std.testing.expectEqual(c.want, lane.usesPrompt(c.m, c.w));
    lane.prompt_sms = 0; // a mocked lane without a device: no floor
    try std.testing.expect(lane.usesPrompt(512, hc_down));
}

test "prompt dispatch changes CTA geometry and output instance without changing slices" {
    const Trace = struct {
        var calls: usize = 0;
        var grid: u32 = 0;
        var block: u32 = 0;
        var shared: u32 = 0;
        var id: usize = 0;
        var sk: i32 = 0;
        fn run(f: abi.Function, gx: c_uint, _: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            grid = gx;
            block = bx;
            shared = sm;
            id = @intFromPtr(f);
            sk = @as(*const i32, @ptrCast(@alignCast(args.?[9].?))).*;
            return if (gz == 1) abi.success else 1;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.run;
    const base: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    const fast: Function = .{ .d = &d, .handle = @ptrFromInt(20) };
    const fused: Function = .{ .d = &d, .handle = @ptrFromInt(21) };
    const wide: Function = .{ .d = &d, .handle = @ptrFromInt(23) };
    const k32: Function = .{ .d = &d, .handle = @ptrFromInt(30) };
    const k32_wide: Function = .{ .d = &d, .handle = @ptrFromInt(31) };
    var lane: Lane = .{
        .mod = undefined,
        .fns = @splat(@splat(base)),
        .f32_fns = @splat(@splat(base)),
        .reduce = @splat(base),
        .half = @splat(@splat(@splat(base))),
        .half_below = 0,
        .prompt = .{ .{ fast, fused }, .{ fast, wide } },
        .prompt_k32 = .{ k32, k32_wide },
        .clusters = false,
    };
    const s: Stream = .{ .d = &d, .handle = null };
    var w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 8240, .k = 2560, .npad = 8320 }, 1);
    for ([_]usize{ 1, 65, 511, 512, 4218 }) |m| {
        Trace.calls = 0;
        try lane.matmul(s, 0, w.k, m, w, 0, 0);
        const fast_path = m >= prompt_rows;
        const bm: usize = if (fast_path) 128 else bucket(m);
        const cols: usize = if (fast_path) 128 else 64;
        try std.testing.expectEqual(@as(usize, 1), Trace.calls);
        try std.testing.expectEqual(@as(usize, if (fast_path) 30 else 10), Trace.id);
        try std.testing.expectEqual(@as(u32, if (fast_path) 256 else 128), Trace.block);
        try std.testing.expectEqual(if (fast_path) prompt_k32_shared else sharedBytes(.bf16, @intCast(bm)), Trace.shared);
        try std.testing.expectEqual((m + bm - 1) / bm * ((w.n + cols - 1) / cols), Trace.grid);
        try std.testing.expectEqual(@as(i32, 1), Trace.sk);
    }
    w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 3072, .npad = 2560 }, 4);
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 23), Trace.id);
    try std.testing.expectEqual(@as(i32, 4), Trace.sk);
    try std.testing.expectEqual(prompt_shared, Trace.shared);
    for ([_]u32{ 2, 4, 8 }) |sk| {
        w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 6144, .npad = 2560 }, sk);
        for ([_]bool{ false, true }) |clusters| for ([_]Out{ .bf16, .f32 }) |out| for ([_]usize{ 512, 1536, 4218 }) |m| {
            lane.clusters = clusters;
            Trace.calls = 0;
            try lane.matmulOut(s, 0, w.k, m, w, 0, out, 0);
            try std.testing.expectEqual(@as(usize, 1), Trace.calls);
            try std.testing.expectEqual(@as(usize, if (out == .f32) 23 else 21), Trace.id);
            try std.testing.expectEqual(prompt_shared, Trace.shared);
            try std.testing.expectEqual((m + 127) / 128 * 20, Trace.grid);
            try std.testing.expectEqual(@as(i32, @intCast(sk)), Trace.sk);
        };
    }
    w = try pinned(w, 1);
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 31), Trace.id);
    try std.testing.expectEqual(prompt_k32_shared, Trace.shared);
    lane.prompt_k32 = null;
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 20), Trace.id);
    try std.testing.expectEqual(prompt_shared, Trace.shared);
    w = try pinned(w, 4);
    lane.prompt = null;
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 10), Trace.id);
    try std.testing.expectEqual(@as(i32, 4), Trace.sk);
}

test "a dependent lane launches its decode tile and reduce dependent, its prompt tile plain" {
    const Seen = struct {
        var plain: usize = 0;
        var dependent: usize = 0;
        fn run(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn ex(c: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| if (at.id == .programmatic_stream_serialization and at.value.int == 1) {
                dependent += 1;
                return abi.success;
            };
            plain += 1;
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Seen.run;
    d.api.cuLaunchKernelEx = Seen.ex;
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    var lane: Lane = .{ .mod = undefined, .fns = @splat(@splat(f)), .f32_fns = @splat(@splat(f)), .reduce = @splat(f), .half = @splat(@splat(@splat(f))), .half_below = 0, .prompt = .{ .{ f, f }, .{ f, f } }, .prompt_k32 = .{ f, f }, .clusters = false, .pdl = true };
    const s: Stream = .{ .d = &d, .handle = null };
    const w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 6144, .npad = 2560 }, 4);
    try lane.matmulOut(s, 0, w.k, 1, w, 0, .bf16, 0x1000);
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 0), Seen.plain);
    try lane.matmulOut(s, 0, w.k, 4218, w, 0, .bf16, 0x1000);
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 1), Seen.plain);
    lane.pdl = false;
    try lane.matmulOut(s, 0, w.k, 1, w, 0, .bf16, 0x1000);
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 3), Seen.plain);
}

test "a cut weight pinned to the whole weight's K slices plans as the whole one at every row count" {
    const whole: Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 16480, .k = 2560, .npad = 16512 };
    var cut = whole;
    cut.n = 8240;
    cut.npad = 8320;
    try std.testing.expectEqual(@as(u32, 1), splitK(whole.n, whole.k));
    try std.testing.expectEqual(@as(u32, 2), splitK(cut.n, cut.k));
    const kept = try pinned(cut, splitK(whole.n, whole.k));
    for ([_]usize{ 1, 16, 64, 1536 }) |m| for ([_]bool{ false, true }) |cl| {
        try std.testing.expectEqual(plan(m, whole.n, whole.k, cl), planFor(m, kept, cl));
        try std.testing.expectEqual(plan(m, cut.n, cut.k, cl), planFor(m, cut, cl));
    };
    try std.testing.expect(planFor(1536, cut, false).sk != planFor(1536, kept, false).sk);
    try std.testing.expectEqual(splitK(whole.n, whole.k), slices(kept));
    try std.testing.expectEqual(splitK(cut.n, cut.k), slices(cut));
    try std.testing.expectEqual(@as(u32, 4), (try pinned(cut, 4)).sk);
    for ([_]u32{ 0, 3, 8, 16 }) |bad| try std.testing.expectError(error.BadSplit, pinned(cut, bad));
}

test "bf16 tail dispatch guards narrow8 non-reducing, narrow48 N=41/48, large-N/K prompt_k64, and matmulCols" {
    const Fake = struct {
        var last_fn: usize = 0;
        var last_grid_x: u32 = 0;
        var last_grid_y: u32 = 0;
        var count: usize = 0;
        fn launch(h: abi.Function, gx: c_uint, gy: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            last_fn = @intFromPtr(h);
            last_grid_x = gx;
            last_grid_y = gy;
            count += 1;
            return abi.success;
        }
        fn fun(d: *const Driver, id: usize) Function {
            return .{ .d = d, .handle = @ptrFromInt(id) };
        }
    };
    var d: Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const base_f = Fake.fun(&d, 10);
    var l: Lane = .{
        .mod = .{ .d = &d, .handle = @ptrFromInt(1) },
        .fns = @splat(@splat(base_f)),
        .f32_fns = @splat(@splat(base_f)),
        .reduce = @splat(Fake.fun(&d, 11)),
        .reduce_cols = null,
        .half = @splat(@splat(@splat(base_f))),
        .half_below = 0,
        .bf16_narrow8 = Fake.fun(&d, 20),
        .bf16_narrow48_wk4 = Fake.fun(&d, 21),
        .bf16_narrow48_wk2 = Fake.fun(&d, 22),
        .bf16_prompt_k64 = Fake.fun(&d, 23),
        .clusters = false,
    };
    const s: Stream = .{ .d = &d, .handle = null };

    // narrow48 at N=41 (ceil(41/8)=6 n8 tiles, npad=64) dispatches wk4 when fused sk=4
    Fake.count = 0;
    const w41 = try pinned(.{ .mode = .bf16, .codes = 0x100, .scales = 0, .n = 41, .k = 2560, .npad = 64 }, 4);
    try std.testing.expect(planFor(256, w41, false).fused);
    try l.matmulOut(s, 0x100, w41.k, 256, w41, 0x200, .bf16, 0);
    try std.testing.expectEqual(@as(usize, 1), Fake.count);
    try std.testing.expectEqual(@as(usize, 21), Fake.last_fn);

    // narrow48 rejects npad < 64 (falls back to base qmmf_kernel)
    Fake.count = 0;
    const w41_bad = try pinned(.{ .mode = .bf16, .codes = 0x100, .scales = 0, .n = 41, .k = 2560, .npad = 32 }, 4);
    try l.matmulOut(s, 0x100, w41_bad.k, 256, w41_bad, 0x200, .bf16, 0);
    try std.testing.expectEqual(@as(usize, 1), Fake.count);
    try std.testing.expectEqual(@as(usize, 10), Fake.last_fn);

    // prompt_k64 large-N, large-K dispatches within 65535 grid limit and falls back above it
    Fake.count = 0;
    const w_big = try pinned(.{ .mode = .bf16, .codes = 0x100, .scales = 0, .n = 16384, .k = 10240, .npad = 16384 }, 2);
    try std.testing.expect(planFor(256, w_big, false).fused);
    try l.matmulOut(s, 0x100, w_big.k, 256, w_big, 0x200, .bf16, 0);
    try std.testing.expectEqual(@as(usize, 1), Fake.count);
    try std.testing.expectEqual(@as(usize, 23), Fake.last_fn);
    try std.testing.expectEqual(@as(u32, 4 * 128), Fake.last_grid_x);

    Fake.count = 0;
    const w_huge = try pinned(.{ .mode = .bf16, .codes = 0x100, .scales = 0, .n = 32768, .k = 2560, .npad = 32768 }, 2);
    try std.testing.expect(planFor(16384, w_huge, false).fused);
    try l.matmulOut(s, 0x100, w_huge.k, 16384, w_huge, 0x200, .bf16, 0);
    try std.testing.expectEqual(@as(usize, 1), Fake.count);
    try std.testing.expectEqual(@as(usize, 10), Fake.last_fn); // rt*ct=65536 -> safe fallback

    // matmulCols distinguishes missing reduce_cols (error) from non-reducing plan (false)
    const w_red: Weight = .{ .mode = .bf16, .codes = 0x100, .scales = 0, .n = 2560, .k = 6144, .npad = 2560 };
    try std.testing.expect(planFor(1, w_red, false).reduce);
    try std.testing.expectError(error.MissingReduceCols, l.matmulCols(s, 0x100, w_red.k, 1, w_red, 0x200, 2560, 0x300));
    try std.testing.expectEqual(false, try l.matmulCols(s, 0x100, w_big.k, 256, w_big, 0x200, w_big.n, 0));
    l.reduce_cols = Fake.fun(&d, 24);
    try std.testing.expectError(error.InvalidLdy, l.matmulCols(s, 0x100, w_red.k, 1, w_red, 0x200, w_red.n - 1, 0x300));
    Fake.count = 0;
    try std.testing.expectEqual(true, try l.matmulCols(s, 0x100, w_red.k, 3, w_red, 0x200, w_red.n + 64, 0x300));
    try std.testing.expectEqual(@as(usize, 2), Fake.count);
    try std.testing.expectEqual(@as(usize, 24), Fake.last_fn);
    try std.testing.expectEqual(@as(u32, (2560 + 255) / 256), Fake.last_grid_x);
    try std.testing.expectEqual(@as(u32, 3), Fake.last_grid_y);
}

test "bf16 quarter tiles and narrow-N prompt cluster-K unfuse guard half_below == 0" {
    const Fake = struct {
        var last_fn: usize = 0;
        var grid: [3]u32 = .{ 0, 0, 0 };
        var block_x: u32 = 0;
        var shared: u32 = 0;
        var cluster_z: u32 = 0;
        var sk: i32 = 0;
        fn run(h: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            last_fn = @intFromPtr(h);
            grid = .{ gx, gy, gz };
            block_x = bx;
            shared = sm;
            cluster_z = 0;
            sk = @as(*const i32, @ptrCast(@alignCast(args.?[9].?))).*;
            return abi.success;
        }
        fn ex(c: *const abi.LaunchConfig, h: abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            last_fn = @intFromPtr(h);
            grid = .{ c.grid_x, c.grid_y, c.grid_z };
            block_x = c.block_x;
            shared = c.shared_bytes;
            cluster_z = 0;
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| if (at.id == .cluster_dimension) {
                cluster_z = at.value.cluster_dim.z;
            };
            sk = @as(*const i32, @ptrCast(@alignCast(args.?[9].?))).*;
            return abi.success;
        }
        fn fun(d: *const Driver, id: usize) Function {
            return .{ .d = d, .handle = @ptrFromInt(id) };
        }
    };
    var d: Driver = undefined;
    d.api.cuLaunchKernel = Fake.run;
    d.api.cuLaunchKernelEx = Fake.ex;
    const base_f = Fake.fun(&d, 10);
    const cl64_f = Fake.fun(&d, 15);
    const half_f = Fake.fun(&d, 20);
    const qtr_f = Fake.fun(&d, 30);
    const qtr_cl = Fake.fun(&d, 31);
    var l: Lane = .{
        .mod = .{ .d = &d, .handle = @ptrFromInt(1) },
        .fns = @splat(@splat(base_f)),
        .f32_fns = @splat(@splat(base_f)),
        .reduce = @splat(base_f),
        .half = @splat(@splat(@splat(half_f))),
        .half_below = qmmf.half_below_wide,
        .quarter = .{ .{ qtr_f, qtr_cl }, .{ qtr_f, qtr_cl } },
        .quarter_below = qmmf.quarter_below_default,
        .clusters = true,
    };
    l.fns[4][5] = cl64_f; // BF16 BM=64 cluster
    const s: Stream = .{ .d = &d, .handle = null };

    // Narrow BF16 decode takes 16-col quarter tile (2 warps, 16384 B shared, cluster z=sk)
    const w_q = try pinned(.{ .mode = .bf16, .codes = 0x100, .scales = 0, .n = 48, .k = 5120, .npad = 128 }, 8);
    try l.matmul(s, 0x100, w_q.k, 1, w_q, 0x200, 0);
    try std.testing.expectEqual(@as(usize, 31), Fake.last_fn);
    try std.testing.expectEqual([3]u32{ 3, 1, 8 }, Fake.grid);
    try std.testing.expectEqual(@as(u32, 64), Fake.block_x);
    try std.testing.expectEqual(@as(u32, 16384), Fake.shared);
    try std.testing.expectEqual(@as(u32, 8), Fake.cluster_z);

    // Narrow-N prompt with clusters unfuses with identical p.sk (bit-exact cluster reduction)
    const w_p = try pinned(.{ .mode = .bf16, .codes = 0x100, .scales = 0, .n = 256, .k = 5120, .npad = 256 }, 8);
    try l.matmul(s, 0x100, w_p.k, 256, w_p, 0x200, 0);
    try std.testing.expectEqual(@as(usize, 15), Fake.last_fn);
    try std.testing.expectEqual([3]u32{ 16, 1, 8 }, Fake.grid);
    try std.testing.expectEqual(@as(u32, 8), Fake.cluster_z);
    try std.testing.expectEqual(@as(i32, 8), Fake.sk);

    // Low-SM GPUs (< 96 SMs, e.g. 48-SM GB10) keep quarter_below == 0 and pdl == false, so prompt unfuse stays off
    l.half_below = qmmf.half_below_default;
    l.quarter_below = 0;
    try std.testing.expect(!l.pdl);
    try l.matmul(s, 0x100, w_p.k, 256, w_p, 0x200, 0);
    try std.testing.expectEqual(@as(usize, 10), Fake.last_fn);
    try std.testing.expectEqual(@as(u32, 0), Fake.cluster_z);

    // half_below == 0 disables both quarter tiles and prompt unfuse even with non-zero quarter_below
    l.quarter_below = qmmf.quarter_below_default;
    l.half_below = 0;
    try l.matmul(s, 0x100, w_q.k, 1, w_q, 0x200, 0);
    try std.testing.expectEqual(@as(usize, 10), Fake.last_fn);
    try std.testing.expectEqual(@as(u32, 128), Fake.block_x);
    try l.matmul(s, 0x100, w_p.k, 256, w_p, 0x200, 0);
    try std.testing.expectEqual(@as(usize, 10), Fake.last_fn);
    try std.testing.expectEqual(@as(u32, 0), Fake.cluster_z);

    // bf16_prompt_k64 yields to cluster-K unfuse only when quarter_below != 0 (not on < 96 SM GPUs)
    l.bf16_prompt_k64 = Fake.fun(&d, 40);
    l.half_below = qmmf.half_below_wide;
    l.quarter_below = qmmf.quarter_below_default;
    try l.matmul(s, 0x100, w_p.k, 256, w_p, 0x200, 0);
    try std.testing.expectEqual(@as(usize, 15), Fake.last_fn);
    l.half_below = qmmf.half_below_default;
    l.quarter_below = 0;
    try l.matmul(s, 0x100, w_p.k, 256, w_p, 0x200, 0);
    try std.testing.expectEqual(@as(usize, 40), Fake.last_fn);
}
