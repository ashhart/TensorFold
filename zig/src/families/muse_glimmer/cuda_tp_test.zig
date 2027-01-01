//! Host tests for Muse-Glimmer at --tp: each rank's share, refusals, the cuts it packs and its device bytes.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const nv = @import("cuda_nvfp4.zig");
const nv_fwd = @import("cuda_nvfp4_forward.zig");
const native = @import("cuda_native.zig");
const fwd = @import("cuda_forward.zig");
const wts = @import("cuda_weights.zig");
const kv_mod = @import("cuda_kv.zig");
const fake_gpu = @import("cuda_fake_gpu_test.zig");
const tp = @import("cuda_tp.zig");
const t = std.testing;

fn glimmer(quant: cfg_mod.Quant) cfg_mod.Config {
    var c: cfg_mod.Config = .{
        .layers = 52,
        .hidden = 6656,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .intermediate = 19968,
        .vocab = 202048,
        .max_position = 1048576,
        .sliding_window = 2048,
        .quant = quant,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 1,
        .output_multiplier = 1,
        .final_logit_softcapping = 20,
    };
    for (0..52) |i| c.layer_kind[i] = if (i % 4 == 3) .full else .sliding;
    return c;
}

test "muse_glimmer tp: rank 0 and rank 1 hold half the heads, one KV head and half the MLP rows" {
    const full = glimmer(.modelopt_nvfp4);
    for ([_]u32{ 0, 1 }) |r| {
        const two = try full.local(.{ .rank = r, .world = 2 });
        try t.expectEqual(@as(usize, 16), two.heads);
        try t.expectEqual(@as(usize, 1), two.kv_heads);
        try t.expectEqual(@as(usize, 9984), two.intermediate);
        try t.expectEqual(@as(usize, 6656), two.hidden);
        try t.expectEqual(@as(usize, r), two.tp.kvHead0(full.kv_heads));
    }
    const one = try full.local(.{});
    try t.expectEqual(full.heads, one.heads);
}

test "muse_glimmer tp: worlds other than 1 and 2, non-NVFP4 and shares of part of a packed block are refused" {
    const full = glimmer(.modelopt_nvfp4);
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 1, .world = 1 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 0, .world = 3 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 0, .world = 4 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 2, .world = 2 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 0, .world = 8 }));
    try t.expectError(error.TpNeedsNvfp4, glimmer(.none).local(.{ .rank = 0, .world = 2 }));
    try t.expectError(error.TpNeedsNvfp4, glimmer(.fractional_q4).local(.{ .rank = 1, .world = 2 }));
    inline for (.{ "hidden", "intermediate", "head_dim" }) |name| {
        var odd = full;
        @field(odd, name) += if (comptime std.mem.eql(u8, name, "head_dim")) 4 else 128; // half: no whole block
        try t.expectError(error.UnsupportedTp, odd.local(.{ .rank = 0, .world = 2 }));
    }
}

test "muse_glimmer tp: each rank packs its heads, its KV head, its MLP rows and its half of the o and down rows" {
    const full = glimmer(.modelopt_nvfp4);
    const r1 = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 0);
    try t.expectEqual(@as(usize, 2048), r1.row0);
    try t.expectEqual(@as(?usize, 2048), r1.rows);
    const k0 = nv.cutOf(&full, .{ .rank = 0, .world = 2 }, 1);
    try t.expectEqual(@as(usize, 0), k0.row0);
    try t.expectEqual(@as(?usize, 128), k0.rows);
    const k1 = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 2);
    try t.expectEqual(@as(usize, 128), k1.row0);
    for ([_]usize{ 4, 7 }) |which| for ([_]u32{ 0, 1 }) |r| {
        const c = nv.cutOf(&full, .{ .rank = r, .world = 2 }, which);
        try t.expectEqual(@as(usize, r) * 3328, c.row0);
        try t.expectEqual(@as(?usize, 3328), c.rows);
    };
    const up = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 6);
    try t.expectEqual(@as(usize, 9984), up.row0);
    const whole = nv.cutOf(&full, .{}, 7);
    try t.expectEqual(@as(?usize, null), whole.rows);
}

test "muse_glimmer tp: rank 0 alone holds the lm_head; the ranks' layer bytes add up to one GPU's" {
    const full = glimmer(.modelopt_nvfp4);
    const one = try layout.textWeightBytes(&full);
    const head = try layout.nvfp4MatrixBytes(full.vocab, full.hidden);
    const embed = full.vocab * (full.hidden / 2 + full.hidden / 16);
    const r0 = try layout.textWeightBytes(&(try full.local(.{ .rank = 0, .world = 2 })));
    const r1 = try layout.textWeightBytes(&(try full.local(.{ .rank = 1, .world = 2 })));
    try t.expectEqual(head, r0 - r1);
    const norms = full.hidden * 2 * (1 + 4 * full.layers);
    try t.expectEqual(one - embed - head - norms, (r0 - embed - head - norms) + (r1 - embed - norms));
}

test "muse_glimmer tp: the ranks serve the fewest streams; a --parallel some rank cannot fit is refused" {
    try t.expectEqual(@as(usize, 4), try tp.served(4, 4, true));
    try t.expectError(error.ParallelPastMemory, tp.served(4, 3, true));
    try t.expectEqual(@as(usize, 3), try tp.served(4, 3, false));
    try t.expectError(error.NoStreamFits, tp.served(4, 0, false));
    try t.expectError(error.ParallelPastMemory, tp.served(4, 0, true));
}

test "muse_glimmer tp: --vision at --tp is refused by name; one GPU keeps it" {
    try tp.textOnly(1, true);
    try tp.textOnly(2, false);
    try t.expectError(error.TpNeedsTextOnly, tp.textOnly(2, true));
    try t.expectError(error.TpNeedsTextOnly, tp.textOnly(4, true));
}

test "muse_glimmer tp: rank 1's scratch holds no logits rows" {
    const full = glimmer(.modelopt_nvfp4);
    const r0 = try layout.scratchBytes(&(try full.local(.{ .rank = 0, .world = 2 })), 1024);
    const r1 = try layout.scratchBytes(&(try full.local(.{ .rank = 1, .world = 2 })), 1024);
    try t.expect(r0 - r1 >= layout.max_logit_rows * full.vocab * @sizeOf(f32));
}

test "muse_glimmer tp: a forward step's header carries the pass options so every rank runs the same pass" {
    // ForwardOptions flags and tap_mask cross the TP wire so every rank runs the same pass and post-norm path.
    try t.expect(@hasField(tp.Header, "write_taps"));
    try t.expect(@hasField(tp.Header, "kv_only"));
    try t.expect(@hasField(tp.Header, "tap_mask"));
    const d: tp.Header = .{ .op = @backingInt(tp.Op.forward) };
    try t.expectEqual(@as(u32, 0), d.write_taps);
    try t.expectEqual(@as(u32, 0), d.kv_only);
    try t.expectEqual(@as(u64, 0), d.tap_mask);
    const taps: u64 = (@as(u64, 1) << 1) | (@as(u64, 1) << 49);
    const h: tp.Header = .{ .op = @backingInt(tp.Op.forward), .prompt = 1, .write_taps = 0, .kv_only = 1, .tap_mask = taps };
    var buf: [@sizeOf(tp.Header)]u8 = undefined;
    @memcpy(&buf, std.mem.asBytes(&h));
    var back: tp.Header = undefined;
    @memcpy(std.mem.asBytes(&back), &buf);
    try t.expectEqual(@as(u32, 1), back.prompt);
    try t.expectEqual(@as(u32, 0), back.write_taps);
    try t.expectEqual(@as(u32, 1), back.kv_only);
    try t.expectEqual(taps, back.tap_mask);
    try t.expectEqual(@as(usize, 64), @sizeOf(tp.Header));
    try t.expect(@sizeOf(tp.Header) + 1024 * 4 + tp.max_chains * @sizeOf(tp.ChainWire) <= tp.frame_bytes);
}

test "muse_glimmer tp: every projection a rank packs keeps the K slices one GPU sums it in" {
    const full = glimmer(.modelopt_nvfp4);
    var names = nv.ModuleNames.init(&full);
    _ = names.next(); // the embedding table and the lm_head are not cut
    _ = names.next();
    for (0..nv.ModuleNames.suffixes.len) |_| {
        const m = names.next().?;
        const c = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, m.which);
        const one = cuda.nvfp4.weight(0, 0, 1.0, m.n, m.k);
        const shard = try nv.sliced(cuda.nvfp4.weight(0, 0, 1.0, c.rows.?, m.k), m.n);
        try t.expectEqual(@as(usize, 2) * c.rows.?, m.n);
        try t.expectEqual(cuda.qmmf.slices(one), cuda.qmmf.slices(shard));
        try t.expectEqual(one.sk, (try nv.sliced(one, m.n)).sk);
    }
}

test "muse_glimmer tp: rendezvous errors have user-facing explanations" {
    for ([_]anyerror{ error.NoCommId, error.RendezvousDisagree, error.MasterTooLong, error.RankNeverSentId, error.RankNeverReady }) |err| {
        try t.expect(native.explain(null, err) != null);
    }
}

test "muse_glimmer tp: post-norm dispatch matches single-rank and aligns rank 0 and rank 1 via tap_mask" {
    const mask: u64 = (@as(u64, 1) << 1) | (@as(u64, 1) << 13) | (@as(u64, 1) << 49);
    try t.expect(!nv_fwd.useFusedPostNorm(0, -1, 0, 0));
    try t.expect(!nv_fwd.useFusedPostNorm(0, -1, mask, 0));
    try t.expect(nv_fwd.useFusedPostNorm(0, 0, 0, 1));
    try t.expect(nv_fwd.useFusedPostNorm(0, -1, mask, 1));
    try t.expect(nv_fwd.useFusedPostNorm(0, -1, mask, 49));
    try t.expect(nv_fwd.useFusedPostNorm(0x1000, -1, 0, 0));
    try t.expect(!nv_fwd.useFusedPostNorm(0, -1, mask, 64));
}

const e2m1_lut = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

fn e4m3fn(b: u8) f32 {
    const exp: u32 = (b >> 3) & 0xF;
    const man: u32 = b & 0x7;
    if (exp == 15 and man == 7) return std.math.nan(f32);
    const sign: f32 = if ((b & 0x80) != 0) -1.0 else 1.0;
    if (exp == 0) return sign * @as(f32, @floatFromInt(man)) * std.math.pow(f32, 2.0, -9.0);
    return sign * (1.0 + @as(f32, @floatFromInt(man)) / 8.0) * std.math.pow(f32, 2.0, @floatFromInt(@as(i32, @intCast(exp)) - 7));
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn f32ToBf16Rn(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits + (0x7fff + ((bits >> 16) & 1))) >> 16);
}

fn unpackedNibble(words: [*]const u32, row: usize, col: usize, kg: usize) u4 {
    const c32 = col % 32;
    const lane = (row % 8) * 4 + ((c32 % 8) / 2);
    const p: u5 = @intCast((c32 & 1) * 4 + (c32 / 8));
    const idx = ((((row / 64) * kg + (col / 64)) * 8 + ((row % 64) / 8)) * 32 + lane) * 2 + (col % 64) / 32;
    return @truncate(words[idx] >> (4 * p));
}

fn unpackedScale(scales: [*]const u8, row: usize, col: usize, kg: usize) u8 {
    return scales[(((row / 64) * kg + (col / 64)) * 64 + (row % 64)) * 4 + (col % 64) / 16];
}

const FakeNvfp4Drv = struct {
    const Kind = enum(usize) { qmmf_bf16 = 1, qmmf_f32 = 2, reduce_bf16 = 3, reduce_f32 = 4, prompt_bf16 = 5, prompt_f32 = 6 };
    drv: cuda.Driver = undefined,
    var copies: usize = 0;

    fn init(self: *FakeNvfp4Drv) void {
        copies = 0;
        self.drv = undefined;
        self.drv.func_name = null;
        self.drv.api.cuCtxGetCurrent = cuCtxGetCurrent;
        self.drv.api.cuLaunchKernel = cuLaunchKernel;
        self.drv.api.cuLaunchKernelEx = cuLaunchKernelEx;
        self.drv.api.cuMemcpy2DAsync_v2 = cuMemcpy2DAsync;
        self.drv.api.cuGetErrorName = cuGetErrorName;
        self.drv.api.cuGetErrorString = cuGetErrorString;
    }

    fn fnOf(self: *const FakeNvfp4Drv, k: Kind) cuda.Function {
        return .{ .d = &self.drv, .handle = @ptrFromInt(@backingInt(k)) };
    }

    fn ops(self: *const FakeNvfp4Drv, clusters: bool) nv.Ops {
        var o: nv.Ops = undefined;
        o.lane = .{
            .mod = undefined,
            .fns = undefined,
            .f32_fns = undefined,
            .reduce = .{ self.fnOf(.reduce_bf16), self.fnOf(.reduce_f32) },
            .half = undefined,
            .half_below = 0,
            .clusters = clusters,
        };
        o.lane.fns[0] = @splat(self.fnOf(.qmmf_bf16));
        o.lane.f32_fns[0] = @splat(self.fnOf(.qmmf_f32));
        o.prompt = .{
            .mod = undefined,
            .fp4 = self.fnOf(.prompt_bf16),
            .fp8 = self.fnOf(.prompt_bf16),
            .fp4_f32 = self.fnOf(.prompt_f32),
            .bf16 = self.fnOf(.prompt_bf16),
            .bf16_f32 = self.fnOf(.prompt_f32),
            .lean = self.fnOf(.prompt_bf16),
            .lean_f32 = self.fnOf(.prompt_f32),
            .lean_swiglu = self.fnOf(.prompt_bf16),
            .capability = 0,
            .sms = 16,
        };
        return o;
    }

    fn arg(comptime T: type, params: [*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(params[i].?))).*;
    }

    fn cuCtxGetCurrent(out: *cuda.abi.Context) callconv(.c) cuda.abi.Result {
        out.* = null;
        return 0;
    }

    fn cuGetErrorName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "FAKE_ERR";
        return 0;
    }

    fn cuGetErrorString(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "fake error";
        return 0;
    }

    fn cuMemcpy2DAsync(c: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        copies += 1;
        const src: [*]const u8 = @ptrFromInt(@as(usize, @intCast(c.src)));
        const dst: [*]u8 = @ptrFromInt(@as(usize, @intCast(c.dst)));
        for (0..c.height) |r| @memcpy(dst[r * c.dst_pitch ..][0..c.width], src[r * c.src_pitch ..][0..c.width]);
        return 0;
    }

    fn cuLaunchKernelEx(_: *const cuda.abi.LaunchConfig, func: cuda.abi.Function, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return exec(func, params orelse return 1);
    }

    fn cuLaunchKernel(func: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return exec(func, params orelse return 1);
    }

    fn exec(func: cuda.abi.Function, p: [*]?*anyopaque) cuda.abi.Result {
        const kind: Kind = @fromBackingInt(@intCast(@intFromPtr(func)));
        switch (kind) {
            .reduce_bf16, .reduce_f32 => {
                const part: [*]const f32 = @ptrFromInt(@as(usize, @intCast(arg(u64, p, 0))));
                const out_addr: usize = @intCast(arg(u64, p, 1));
                const total: usize = @intCast(arg(i64, p, 2));
                const sk: usize = @intCast(arg(i32, p, 3));
                const scale = arg(f32, p, 4);
                for (0..total) |i| {
                    var acc = part[i];
                    for (1..sk) |s| acc = acc + part[s * total + i];
                    acc = acc * scale;
                    if (kind == .reduce_f32) @as([*]f32, @ptrFromInt(out_addr))[i] = acc else @as([*]u16, @ptrFromInt(out_addr))[i] = f32ToBf16Rn(acc);
                }
            },
            .qmmf_bf16, .qmmf_f32, .prompt_bf16, .prompt_f32 => {
                const is_qmmf = kind == .qmmf_bf16 or kind == .qmmf_f32;
                const is_f32 = kind == .qmmf_f32 or kind == .prompt_f32;
                const x: [*]const u16 = @ptrFromInt(@as(usize, @intCast(arg(u64, p, 0))));
                const codes: [*]const u32 = @ptrFromInt(@as(usize, @intCast(arg(u64, p, 1))));
                const scales: [*]const u8 = @ptrFromInt(@as(usize, @intCast(arg(u64, p, 2))));
                const scale = arg(f32, p, 3);
                const out_addr: usize = @intCast(arg(u64, p, 4));
                const part_addr: usize = if (is_qmmf) @intCast(arg(u64, p, 5)) else 0;
                const m: usize = @intCast(arg(i32, p, if (is_qmmf) 6 else 5));
                const n: usize = @intCast(arg(i32, p, if (is_qmmf) 7 else 6));
                const k: usize = @intCast(arg(i32, p, if (is_qmmf) 8 else 7));
                const sk: usize = if (is_qmmf) @intCast(arg(i32, p, 9)) else 1;
                const ldx: usize = @intCast(arg(i32, p, if (is_qmmf) 11 else 9));
                const kg = k / 64;
                const per = kg / sk;
                for (0..m) |row| for (0..n) |col| {
                    var sum: f32 = 0.0;
                    for (0..sk) |sl| {
                        var acc: f32 = 0.0;
                        for (sl * per..(sl + 1) * per) |g| for (0..4) |blk| {
                            const gs = e4m3fn(unpackedScale(scales, col, g * 64 + blk * 16, kg));
                            if (is_qmmf) {
                                var d: f32 = 0.0;
                                for (0..16) |q| {
                                    const c = g * 64 + blk * 16 + q;
                                    d += bf16ToF32(x[row * ldx + c]) * e2m1_lut[unpackedNibble(codes, col, c, kg)];
                                }
                                acc = @mulAdd(f32, d, gs, acc);
                            } else {
                                for (0..16) |q| {
                                    const c = g * 64 + blk * 16 + q;
                                    const w_bf16 = bf16ToF32(f32ToBf16Rn(e2m1_lut[unpackedNibble(codes, col, c, kg)] * gs));
                                    acc += bf16ToF32(x[row * ldx + c]) * w_bf16;
                                }
                            }
                        };
                        if (sk > 1 and part_addr != 0) {
                            @as([*]f32, @ptrFromInt(part_addr))[(sl * m + row) * n + col] = acc;
                        } else {
                            sum = if (sl == 0) acc else sum + acc;
                        }
                    }
                    if (!(sk > 1 and part_addr != 0)) {
                        const v = sum * scale;
                        if (is_f32) @as([*]f32, @ptrFromInt(out_addr))[row * n + col] = v else @as([*]u16, @ptrFromInt(out_addr))[row * n + col] = f32ToBf16Rn(v);
                    }
                };
            },
        }
        return 0;
    }
};

/// A two-rank all-gather for one rank's Link: it checks what this rank sends and fills in the other's bytes.
const FakeWire = struct {
    rank: usize,
    peers: [2][]const u8,
    calls: usize = 0,

    fn multi(w: *FakeWire) cuda.tp_group.Multi {
        return .{ .ctx = w, .fits = fits, .gather = gather, .check = check, .abort = leave, .deinit = leave };
    }
    fn fits(_: *anyopaque, _: usize) bool {
        return true;
    }
    fn gather(ctx: *anyopaque, _: cuda.abi.Stream, mine: cuda.abi.DevicePtr, all: cuda.abi.DevicePtr, bytes: usize) anyerror!void {
        const w: *FakeWire = @ptrCast(@alignCast(ctx));
        w.calls += 1;
        const own: [*]const u8 = @ptrFromInt(@as(usize, @intCast(mine)));
        try t.expectEqualSlices(u8, w.peers[w.rank], own[0..bytes]); // what this rank sends is its own rows
        const out: [*]u8 = @ptrFromInt(@as(usize, @intCast(all)));
        for (w.peers, 0..) |p, r| if (r != w.rank or mine != all + r * bytes) @memcpy(out[r * bytes ..][0..bytes], p);
    }
    fn check(_: *anyopaque) anyerror!void {}
    fn leave(_: *anyopaque) void {}
};

/// Rank `r`'s Link over `wire`: only what join() reads is set.
fn fakeLink(drv: *const FakeNvfp4Drv, group: *cuda.tp_group.Group, wire: *FakeWire, r: usize) tp.Link {
    wire.rank = r;
    group.* = .{ .lib = undefined, .comm = null, .rank = r, .world = 2, .multi = wire.multi() };
    return .{ .gpa = t.allocator, .io = undefined, .d = &drv.drv, .group = group, .s = .{ .d = &drv.drv, .handle = null }, .dev = undefined, .host = &.{} };
}

const Packed = struct { words: []u32, scales: []u8, w: cuda.qmmf.Weight };

/// Output rows [row0, row0 + rows) and inputs [col0, col0 + cols) of an [n, k] projection, packed for the kernels.
fn pack(a: std.mem.Allocator, codes: []const u8, scales: []const u8, k: usize, row0: usize, rows: usize, col0: usize, cols: usize) !Packed {
    const c = try a.alloc(u8, rows * cols / 2);
    const g = try a.alloc(u8, rows * cols / 16);
    for (0..rows) |r| {
        @memcpy(c[r * cols / 2 ..][0 .. cols / 2], codes[((row0 + r) * k + col0) / 2 ..][0 .. cols / 2]);
        @memcpy(g[r * cols / 16 ..][0 .. cols / 16], scales[((row0 + r) * k + col0) / 16 ..][0 .. cols / 16]);
    }
    const npad = cuda.nvfp4.padded(rows);
    const words = try a.alloc(u32, npad / 64 * (cols / 64) * 512);
    const tiles = try a.alloc(u8, npad * (cols / 16));
    cuda.nvfp4.packWords(words, c, rows, cols);
    cuda.nvfp4.packScales(tiles, g, rows, cols);
    return .{ .words = words, .scales = tiles, .w = cuda.nvfp4.weight(@intFromPtr(words.ptr), @intFromPtr(tiles.ptr), 3.0, rows, cols) };
}

/// FP32 rows [rows, w.n] of `x` times `w` by main's own calls for prompt or decode rows.
fn sums(ops: *const nv.Ops, s: cuda.Stream, prompt: bool, w: cuda.qmmf.Weight, x: []const u16, part: []f32, out: []f32, rows: usize) !void {
    const in: cuda.qlinear.Rows = .{ .x = @intFromPtr(x.ptr), .part = @intFromPtr(part.ptr) };
    if (prompt) return ops.linear().promptF32(s, .{ .nvfp4 = w }, in, @intFromPtr(out.ptr), rows);
    return ops.linear().decodeF32(s, .{ .nvfp4 = w }, in, @intFromPtr(out.ptr), rows);
}

fn differ(a: []const f32, b: []const f32) usize {
    var n: usize = 0;
    for (a, b) |x, y| n += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
    return n;
}

test "muse_glimmer tp: joined o and down rows are one GPU's FP32 bits on prompt and decode rows; an input split's are not" {
    var drv: FakeNvfp4Drv = .{};
    drv.init();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s: cuda.Stream = .{ .d = &drv.drv, .handle = null };
    const n: usize = 256;
    var prng = std.Random.DefaultPrng.init(0x5eed_1226);
    const rnd = prng.random();
    for ([_]usize{ 1024, 4096 }) |k| { // splitK 2, as o and down have, and 8, which is not the ranks' count
        const codes = try a.alloc(u8, n * k / 2);
        rnd.bytes(codes);
        const scales = try a.alloc(u8, n * k / 16);
        for (scales) |*v| v.* = 0x28 + rnd.uintLessThan(u8, 0x20);
        const one = try pack(a, codes, scales, k, 0, n, 0, k);
        var half: [2]Packed = undefined;
        var inputs: [2]Packed = undefined;
        for (0..2) |r| {
            half[r] = try pack(a, codes, scales, k, r * n / 2, n / 2, 0, k);
            half[r].w = try nv.sliced(half[r].w, n);
            inputs[r] = try pack(a, codes, scales, k, 0, n, r * k / 2, k / 2);
            inputs[r].w = try cuda.qmmf.pinned(inputs[r].w, @max(1, cuda.qmmf.splitK(n, k) / 2));
        }
        for ([_]usize{ 1, 3, 64 }) |rows| {
            const x = try a.alloc(u16, rows * k);
            for (x) |*v| { // exponents 2^-20..1: sums whose bits move with the order they are added in
                const e: u32 = 127 - @as(u32, rnd.uintLessThan(u8, 21));
                v.* = @intCast((if (rnd.boolean()) @as(u32, 0x8000) else 0) | (e << 7) | (rnd.int(u32) & 0x7f));
            }
            var cols: [2][]u16 = undefined;
            for (0..2) |r| {
                cols[r] = try a.alloc(u16, rows * k / 2);
                for (0..rows) |i| @memcpy(cols[r][i * k / 2 ..][0 .. k / 2], x[i * k + r * k / 2 ..][0 .. k / 2]);
            }
            const part = try a.alloc(f32, 8 * rows * n);
            const want = try a.alloc(f32, rows * n);
            const block = try a.alloc(f32, 2 * rows * @max(n, k));
            const wide = try a.alloc(u16, rows * k);
            const got = try a.alloc(f32, rows * n);
            for ([_]bool{ false, true }) |clusters| for ([_]bool{ false, true }) |prompt| {
                const ops = drv.ops(clusters);
                try sums(&ops, s, prompt, one.w, x, part, want, rows);
                var out: [2][]f32 = undefined;
                for (0..2) |r| { // the inputs each rank joins, then its own output columns over them
                    var wire: FakeWire = .{ .rank = r, .peers = .{ std.mem.sliceAsBytes(cols[0]), std.mem.sliceAsBytes(cols[1]) } };
                    var group: cuda.tp_group.Group = undefined;
                    var link = fakeLink(&drv, &group, &wire, r);
                    try link.join(@intFromPtr(cols[r].ptr), @intFromPtr(block.ptr), @intFromPtr(wide.ptr), k, rows);
                    try t.expectEqualSlices(u16, x, wide);
                    out[r] = try a.alloc(f32, rows * n / 2);
                    try sums(&ops, s, prompt, half[r].w, wide, part, out[r], rows);
                }
                for (0..2) |r| { // from where outAt puts them: the joined row (one row) or the block
                    var wire: FakeWire = .{ .rank = r, .peers = .{ std.mem.sliceAsBytes(out[0]), std.mem.sliceAsBytes(out[1]) } };
                    var group: cuda.tp_group.Group = undefined;
                    var link = fakeLink(&drv, &group, &wire, r);
                    @memset(got, 0);
                    const mine = (if (rows == 1) got else block)[r * rows * n / 2 ..][0 .. rows * n / 2];
                    @memcpy(mine, out[r]);
                    const before = FakeNvfp4Drv.copies;
                    try link.join(@intFromPtr(mine.ptr), @intFromPtr(block.ptr), @intFromPtr(got.ptr), n / 2 * @sizeOf(f32), rows);
                    try t.expectEqual(@as(usize, if (rows == 1) 0 else 2), FakeNvfp4Drv.copies - before);
                    try t.expectEqual(@as(usize, 1), wire.calls);
                    try t.expectEqual(@as(usize, 0), differ(want, got));
                }
                // Control: ranks that split the inputs and add their sums move a single-chain prompt row's bits.
                if (prompt and rows == 64) {
                    for (0..2) |r| try sums(&ops, s, true, inputs[r].w, cols[r], part, block[r * rows * n ..][0 .. rows * n], rows);
                    for (got, 0..) |*v, i| v.* = block[i] + block[rows * n + i];
                    try t.expect(differ(want, got) > 0);
                }
            };
        }
    }
}

test "muse_glimmer tp: a lone stream drafts its chain at --tp, and a tree pass the other ranks cannot follow is refused" {
    var w: wts.Weights = undefined;
    w.nvfp4 = .{ .gpa = t.allocator };
    var kv: kv_mod.KvCache = undefined;
    kv.plan.context = 4096;
    kv.streams = 1;
    var e: fwd.Engine = undefined;
    e.w = &w;
    e.kv = &kv;
    e.tree_ops = @as(@typeInfo(@TypeOf(e.tree_ops)).optional.child, undefined);
    e.nv = .{ .rows = 64 };
    try t.expectEqual(@as(usize, 15), e.treeNodes(100, 4, 15));
    var link: tp.Link = undefined;
    e.nv.tp = &link;
    try t.expectEqual(@as(usize, 0), e.treeNodes(100, 4, 15));
    try t.expectError(error.BadWindow, e.forwardTree(0, 100, &.{ 1, 2 }, &.{ -1, 0 }));
}

/// Broadcasts between two Links of one process: rank 0's bytes wait here until rank 1 takes them.
const Mailbox = struct {
    var bytes: [1 << 17]u8 = undefined;
    var sent: usize = 0;
    var taken: usize = 0;

    fn broadcast(at: cuda.abi.DevicePtr, _: cuda.abi.DevicePtr, n: usize, _: cuda.nccl.DataType, _: c_int, comm: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        const host: [*]u8 = @ptrFromInt(@as(usize, @intCast(at)));
        if (comm == null) {
            @memcpy(bytes[sent..][0..n], host[0..n]);
            sent += n;
        } else {
            @memcpy(host[0..n], bytes[taken..][0..n]);
            taken += n;
        }
        return 0;
    }
};

test "muse_glimmer tp: rank 1 receives a step's options, chains, ids and dropped snapshots as rank 0 sent them" {
    const gpu = try fake_gpu.FakeGpu.init(t.allocator);
    defer gpu.deinit();
    Mailbox.sent = 0;
    Mailbox.taken = 0;
    var groups: [2]cuda.tp_group.Group = undefined;
    var links: [2]tp.Link = undefined;
    for (&groups, &links, 0..) |*g, *l, r| {
        g.* = .{ .lib = undefined, .comm = if (r == 0) null else @ptrFromInt(8), .rank = r, .world = 2 };
        g.lib.api.ncclBroadcast = Mailbox.broadcast;
        l.* = try tp.Link.init(t.allocator, t.io, &gpu.drv, g, .{ .d = &gpu.drv, .handle = null });
    }
    defer for (&links) |*l| l.deinit();
    var ids: [6000]u32 = undefined; // past the first frame, so the step takes a second broadcast
    for (&ids, 0..) |*v, i| v.* = @intCast(i * 7 + 1);
    for ([_]usize{ 5, 6000 }, [_]bool{ true, false }) |n, flag| {
        const chains = [_]fwd.Chain{ .{ .slot = 3, .p0 = 1 << 33, .tokens = ids[0..n -| 2] }, .{ .slot = 1, .p0 = 9, .tokens = ids[n - 2 .. n] } };
        links[0].drop(41);
        links[0].drop(42);
        try links[0].forward(&chains, 2, 3, flag, !flag, flag, 0x8001);
        const got = try links[1].receive();
        try t.expectEqual(tp.Header{ .op = @backingInt(tp.Op.forward), .prompt = @intFromBool(flag), .emit_from = 2, .emit_count = 3, .chains = 2, .rows = @intCast(n), .drops = 2, .payload = @intCast(2 * 16 + n * 4 + 2 * 8), .write_taps = @intFromBool(!flag), .kv_only = @intFromBool(flag), .tap_mask = 0x8001 }, got.h);
        const wire = std.mem.bytesAsSlice(tp.ChainWire, got.payload[0..32]);
        for (chains, wire) |c, w| try t.expectEqual(tp.ChainWire{ .slot = @intCast(c.slot), .len = @intCast(c.tokens.len), .p0 = c.p0 }, w);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ids[0..n]), got.payload[32..][0 .. n * 4]);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&[_]u64{ 41, 42 }), got.payload[32 + n * 4 ..]);
        try t.expectEqual(Mailbox.sent, Mailbox.taken);
    }
}

test "muse_glimmer tp: joining no rows gathers and copies nothing" {
    var drv: FakeNvfp4Drv = .{};
    drv.init();
    var wire: FakeWire = .{ .rank = 0, .peers = .{ &.{}, &.{} } };
    var group: cuda.tp_group.Group = undefined;
    var link = fakeLink(&drv, &group, &wire, 1);
    try link.join(0, 0, 0, 6656, 0);
    try t.expectEqual(@as(usize, 0), wire.calls);
    try t.expectEqual(@as(usize, 0), FakeNvfp4Drv.copies);
}
