//! Actual Metal 4 prompt DeltaNet steps on the CPU: any cut of a prompt gives the unchunked pass's bits.

// Runs gdn_fast.metal step_split and r1_split under CPU SIMD/barrier instruments to verify bit-exact chunk cuts.

const std = @import("std");

extern fn tf_q4_gdn_fast_cpu0(in: [*]const [*]const u8, out: [*]u8, cso: [*]u8, so: [*]u8, args: *const anyopaque) void;
extern fn tf_q4_gdn_fast_cpu1(in: [*]const [*]const u8, out: [*]u8, cso: [*]u8, so: [*]u8, args: *const anyopaque) void;

/// gdn_fast.metal's Qwen4GdnFastArgs.
pub const Args = extern struct {
    nk: u32,
    nv: u32,
    rows: u32,
    is_sigmoid: u32,
    norm_round: u32,
    conv_round: u32,
    eps: f32,
    last_only: u32,
    state_stride: u64,
};

pub const nk = 1;
pub const nv = 2;
const dk = 128;
pub const dv = 128;
const channels = (2 * nk + nv) * dk;
pub const width = channels + nv * dv + 2 * nv;
const state_len = nv * dv * dk;
const taps = 3 * channels;

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

pub const Inputs = struct {
    rows: usize,
    p: []u16,
    cs: []u16,
    s: []align(16) f32,
    cw: []align(16) f32,
    alog: [nv]f32,
    dt: [nv]f32,

    pub fn make(a: std.mem.Allocator, count: usize, seed: u64) !Inputs {
        var random = std.Random.DefaultPrng.init(seed);
        const r = random.random();
        const in: Inputs = .{
            .rows = count,
            .p = try a.alloc(u16, count * width),
            .cs = try a.alloc(u16, taps),
            .s = try a.alignedAlloc(f32, .@"16", state_len),
            .cw = try a.alignedAlloc(f32, .@"16", channels * 4),
            .alog = .{ -0.5, 0.25 },
            .dt = .{ 0.125, -0.75 },
        };
        for (in.p) |*v| v.* = bf16(r.float(f32) * 2 - 1);
        for (in.cs) |*v| v.* = bf16(r.float(f32) * 2 - 1);
        for (in.s) |*v| v.* = (r.float(f32) * 2 - 1) * 0.25;
        for (in.cw) |*v| v.* = (r.float(f32) * 2 - 1) * 0.5;
        return in;
    }

    pub fn deinit(in: Inputs, a: std.mem.Allocator) void {
        a.free(in.p);
        a.free(in.cs);
        a.free(in.s);
        a.free(in.cw);
    }
};

/// What a prompt pass leaves: every row's output, then the last chunk's state and conv taps.
pub const Result = struct {
    out: []u16,
    so: []align(16) f32,
    cso: []u16,

    pub fn deinit(r: Result, a: std.mem.Allocator) void {
        a.free(r.out);
        a.free(r.so);
        a.free(r.cso);
    }
};

/// How one chunk's state reaches the next: as the kernels store it, or rounded to bf16 (a planted fault).
pub const Carry = enum { exact, bf16_state };

/// Runs the prompt in chunks of `cut` rows, each on the kernel metal_gdn.zig picks for its row count.
pub fn run(a: std.mem.Allocator, in: Inputs, cut: []const usize, base: Args, carry: Carry) !Result {
    const out = try a.alloc(u16, in.rows * nv * dv);
    @memset(out, 0);
    const so = try a.alignedAlloc(f32, .@"16", state_len);
    const cso = try a.alloc(u16, taps);
    const s_in = try a.alignedAlloc(f32, .@"16", state_len);
    defer a.free(s_in);
    const cs_in = try a.alloc(u16, taps);
    defer a.free(cs_in);
    @memcpy(s_in, in.s);
    @memcpy(cs_in, in.cs);
    var r0: usize = 0;
    for (cut) |n| {
        var args = base;
        args.rows = @intCast(n);
        const inputs = [_][*]const u8{
            std.mem.sliceAsBytes(in.p[r0 * width ..]).ptr,
            std.mem.sliceAsBytes(cs_in).ptr,
            std.mem.sliceAsBytes(s_in).ptr,
            std.mem.sliceAsBytes(in.cw).ptr,
            std.mem.asBytes(&in.alog),
            std.mem.asBytes(&in.dt),
        };
        const dst = std.mem.sliceAsBytes(out[r0 * nv * dv ..]).ptr;
        const kernel = if (n == 1) &tf_q4_gdn_fast_cpu1 else &tf_q4_gdn_fast_cpu0;
        kernel(&inputs, dst, std.mem.sliceAsBytes(cso).ptr, std.mem.sliceAsBytes(so).ptr, &args);
        for (s_in, so) |*d, v| d.* = switch (carry) {
            .exact => v,
            .bf16_state => @bitCast(@as(u32, bf16(v)) << 16),
        };
        @memcpy(cs_in, cso);
        r0 += n;
    }
    std.debug.assert(r0 == in.rows);
    return .{ .out = out, .so = so, .cso = cso };
}

pub fn same(x: Result, y: Result) bool {
    return std.mem.eql(u16, x.out, y.out) and std.mem.eql(u16, x.cso, y.cso) and
        std.mem.eql(u8, std.mem.sliceAsBytes(x.so), std.mem.sliceAsBytes(y.so));
}

const rows = 40;
/// Cuts across the kernel's 16-row staging groups and its 3-row conv window, one-row chunks included.
const cuts = [_][]const usize{
    &.{ 1, 39 },      &.{ 39, 1 },         &.{ 16, 24 },      &.{ 17, 23 }, &.{ 2, 38 }, &.{ 3, 37 },
    &.{ 13, 14, 13 }, &.{ 8, 8, 8, 8, 8 }, &.{ 1, 2, 1, 36 },
};

test "Qwen4 prefill invariant: actual fast DeltaNet prompt steps give the one-pass bits at every cut" {
    const a = std.testing.allocator;
    const in = try Inputs.make(a, rows, 0x9d1);
    defer in.deinit(a);
    for ([_][2]u32{ .{ 0, 0 }, .{ 1, 1 } }) |variant| {
        const base: Args = .{ .nk = nk, .nv = nv, .rows = 0, .is_sigmoid = variant[0], .norm_round = 1, .conv_round = variant[1], .eps = 1e-6, .last_only = 1, .state_stride = 0 };
        const whole = try run(a, in, &.{rows}, base, .exact);
        defer whole.deinit(a);
        // the outputs are live: a cut that skipped rows or zeroed the state would not match by accident
        try std.testing.expect(std.mem.indexOfNone(u16, whole.out, &.{0}) != null);
        for (cuts) |cut| {
            const got = try run(a, in, cut, base, .exact);
            defer got.deinit(a);
            if (!same(whole, got)) std.debug.print("GDN_CUT_MISMATCH {any} variant {any}\n", .{ cut, variant });
            try std.testing.expect(same(whole, got));
        }
        // every row on its own: the one-row kernel's per-row arithmetic is the split kernel's
        const ones: [rows]usize = @splat(1);
        const singles = try run(a, in, &ones, base, .exact);
        defer singles.deinit(a);
        try std.testing.expect(same(whole, singles));
    }
}

test "Qwen4 prefill invariant: a chunk carry that rounds the DeltaNet state is caught" {
    const a = std.testing.allocator;
    const in = try Inputs.make(a, rows, 0x9d2);
    defer in.deinit(a);
    const base: Args = .{ .nk = nk, .nv = nv, .rows = 0, .is_sigmoid = 0, .norm_round = 1, .conv_round = 0, .eps = 1e-6, .last_only = 1, .state_stride = 0 };
    const whole = try run(a, in, &.{rows}, base, .exact);
    defer whole.deinit(a);
    const rounded = try run(a, in, &.{ 16, 24 }, base, .bf16_state);
    defer rounded.deinit(a);
    try std.testing.expect(!same(whole, rounded));
}

test "Qwen4 prefill invariant long: 4K, 8K and 16K chunks of a 32K prompt give the one-pass DeltaNet bits" {
    const a = std.testing.allocator;
    const long = 32768;
    const in = try Inputs.make(a, long, 0x9d3);
    defer in.deinit(a);
    const base: Args = .{ .nk = nk, .nv = nv, .rows = 0, .is_sigmoid = 0, .norm_round = 1, .conv_round = 0, .eps = 1e-6, .last_only = 1, .state_stride = 0 };
    const whole = try run(a, in, &.{long}, base, .exact);
    defer whole.deinit(a);
    for ([_]usize{ 4096, 8192, 16384 }) |chunk| {
        var cut: [long / 4096]usize = undefined;
        for (cut[0 .. long / chunk]) |*n| n.* = chunk;
        const got = try run(a, in, cut[0 .. long / chunk], base, .exact);
        defer got.deinit(a);
        if (!same(whole, got)) std.debug.print("GDN_LONG_CUT_MISMATCH chunk {d}\n", .{chunk});
        try std.testing.expect(same(whole, got));
    }
    // a 2K prompt (one chunk at any of these sizes) against its own 128-row cuts: the cold short-prompt case
    const short = 2048;
    const head: Inputs = .{ .rows = short, .p = in.p[0 .. short * width], .cs = in.cs, .s = in.s, .cw = in.cw, .alog = in.alog, .dt = in.dt };
    const one = try run(a, head, &.{short}, base, .exact);
    defer one.deinit(a);
    const tiles: [short / 128]usize = @splat(128);
    const cut128 = try run(a, head, &tiles, base, .exact);
    defer cut128.deinit(a);
    try std.testing.expect(same(one, cut128));
}
