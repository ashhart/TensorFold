//! Host tests for Muse-Glimmer at --tp: each rank's share, refusals, the cuts it packs and its device bytes.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const nv = @import("cuda_nvfp4.zig");
const nv_fwd = @import("cuda_nvfp4_forward.zig");
const native = @import("cuda_native.zig");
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
    var wide = full;
    wide.hidden = 8704; // past 8192: reduceRanks has no register-row cap, and splitK stays 2
    try t.expectEqual(@as(usize, 8704), (try wide.local(.{ .rank = 0, .world = 2 })).hidden);
    const one = try full.local(.{});
    try t.expectEqual(full.heads, one.heads);
}

test "muse_glimmer tp: worlds other than 1 and 2, non-NVFP4, misaligned widths and splitK != world are refused" {
    const full = glimmer(.modelopt_nvfp4);
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 1, .world = 1 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 0, .world = 3 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 0, .world = 4 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 2, .world = 2 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 0, .world = 8 }));
    try t.expectError(error.TpNeedsNvfp4, glimmer(.none).local(.{ .rank = 0, .world = 2 }));
    try t.expectError(error.TpNeedsNvfp4, glimmer(.fractional_q4).local(.{ .rank = 1, .world = 2 }));
    var sk1 = full;
    sk1.hidden = 12288; // splitK(12288, 4096) == 1 != 2
    try t.expectError(error.UnsupportedTp, sk1.local(.{ .rank = 0, .world = 2 }));
    var sk4 = full;
    sk4.hidden = 4096; // splitK(4096, 4096) == 4 != 2
    try t.expectError(error.UnsupportedTp, sk4.local(.{ .rank = 0, .world = 2 }));
    var odd = full;
    odd.intermediate = 19968 + 64; // a rank's MLP rows would not be whole lane groups
    try t.expectError(error.UnsupportedTp, odd.local(.{ .rank = 0, .world = 2 }));
}

test "muse_glimmer tp: each rank packs its heads, its KV head, its MLP rows and its o and down inputs" {
    const full = glimmer(.modelopt_nvfp4);
    const r1 = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 0);
    try t.expectEqual(@as(usize, 2048), r1.row0);
    try t.expectEqual(@as(?usize, 2048), r1.rows);
    const k0 = nv.cutOf(&full, .{ .rank = 0, .world = 2 }, 1);
    try t.expectEqual(@as(usize, 0), k0.row0);
    try t.expectEqual(@as(?usize, 128), k0.rows);
    const k1 = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 2);
    try t.expectEqual(@as(usize, 128), k1.row0);
    const o1 = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 4);
    try t.expectEqual(@as(usize, 2048), o1.col0);
    try t.expectEqual(@as(?usize, 2048), o1.cols);
    try t.expectEqual(@as(?usize, null), o1.rows);
    const up = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 6);
    try t.expectEqual(@as(usize, 9984), up.row0);
    const down = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 7);
    try t.expectEqual(@as(usize, 9984), down.col0);
    try t.expectEqual(@as(?usize, 9984), down.cols);
    const whole = nv.cutOf(&full, .{}, 7);
    try t.expectEqual(@as(?usize, null), whole.cols);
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

test "muse_glimmer tp: shardSplitK pins TP2 shards to single-rank slices and refuses splitK != world" {
    const full = glimmer(.modelopt_nvfp4);
    const q = full.heads * full.head_dim;
    const kv = full.kv_heads * full.head_dim;
    const h = full.hidden;
    const inter = full.intermediate;
    const shapes = [_][2]usize{ .{ q, h }, .{ kv, h }, .{ kv, h }, .{ q, h }, .{ h, q }, .{ inter, h }, .{ inter, h }, .{ h, inter } };
    const want_sk = [_]u32{ 4, 8, 8, 4, 1, 1, 1, 1 };
    for (shapes, 0..) |nk, which| {
        try t.expectEqual(@as(?u32, null), try nv.shardSplitK(nk[0], nk[1], nk[0], nk[1]));
        const cut = nv.cutOf(&full, .{ .rank = 0, .world = 2 }, which);
        const rows = cut.rows orelse nk[0];
        const cols = cut.cols orelse nk[1];
        const sk = (try nv.shardSplitK(nk[0], nk[1], rows, cols)).?;
        try t.expectEqual(want_sk[which], sk);
        const w = cuda.nvfp4.weight(0, 0, 1.0, rows, cols);
        const pinned = try cuda.qmmf.pinned(w, sk);
        try t.expectEqual(sk, cuda.qmmf.slices(pinned));
    }
    try t.expectError(error.UnsupportedTp, nv.shardSplitK(h, q, h, q / 4));
    try t.expectError(error.UnsupportedTp, nv.shardSplitK(h, inter, h, inter / 4));
    try t.expectError(error.UnsupportedTp, nv.shardSplitK(128, 4096, 128, 2048));
    try t.expectError(error.UnsupportedTp, nv.shardSplitK(128, 0, 128, 64));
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
    const Kind = enum(usize) { qmmf_bf16 = 1, qmmf_f32 = 2, reduce_bf16 = 3, reduce_f32 = 4, prompt_bf16 = 5, prompt_f32 = 6, qmmf_prompt_bf16 = 7, qmmf_prompt_f32 = 8 };
    drv: cuda.Driver = undefined,
    var reduce_f32_calls: usize = 0;
    var ex_calls: usize = 0;
    var prompt_quant_calls: usize = 0;

    fn init(self: *FakeNvfp4Drv) void {
        reduce_f32_calls = 0;
        ex_calls = 0;
        prompt_quant_calls = 0;
        self.drv = undefined;
        self.drv.func_name = null;
        self.drv.api.cuCtxGetCurrent = cuCtxGetCurrent;
        self.drv.api.cuLaunchKernel = cuLaunchKernel;
        self.drv.api.cuLaunchKernelEx = cuLaunchKernelEx;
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
            .prompt_quant = .{
                .{ .{ self.fnOf(.qmmf_prompt_bf16), self.fnOf(.qmmf_prompt_bf16) }, .{ self.fnOf(.qmmf_prompt_f32), self.fnOf(.qmmf_prompt_f32) } },
                .{ .{ self.fnOf(.qmmf_prompt_bf16), self.fnOf(.qmmf_prompt_bf16) }, .{ self.fnOf(.qmmf_prompt_f32), self.fnOf(.qmmf_prompt_f32) } },
            },
            .prompt_sms = 4,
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

    fn cuLaunchKernelEx(_: *const cuda.abi.LaunchConfig, func: cuda.abi.Function, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        ex_calls += 1;
        return exec(func, params orelse return 1);
    }

    fn cuLaunchKernel(func: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return exec(func, params orelse return 1);
    }

    fn exec(func: cuda.abi.Function, p: [*]?*anyopaque) cuda.abi.Result {
        const kind: Kind = @fromBackingInt(@intCast(@intFromPtr(func)));
        switch (kind) {
            .reduce_bf16, .reduce_f32 => {
                if (kind == .reduce_f32) reduce_f32_calls += 1;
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
            .qmmf_bf16, .qmmf_f32, .qmmf_prompt_bf16, .qmmf_prompt_f32, .prompt_bf16, .prompt_f32 => {
                if (kind == .qmmf_prompt_bf16 or kind == .qmmf_prompt_f32) prompt_quant_calls += 1;
                const is_qmmf = kind == .qmmf_bf16 or kind == .qmmf_f32 or kind == .qmmf_prompt_bf16 or kind == .qmmf_prompt_f32;
                const is_f32 = kind == .qmmf_f32 or kind == .qmmf_prompt_f32 or kind == .prompt_f32;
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

fn packWitnessWeight(gpa: std.mem.Allocator, full_n: usize, full_k: usize, n: usize, k: usize, scale: f32, force_sk: ?u32) !struct { words: []u32, scales: []u8, w: cuda.qlinear.Weight } {
    const raw_codes = try gpa.alloc(u8, n * k / 2);
    defer gpa.free(raw_codes);
    @memset(raw_codes, 0x22); // E2M1 code 2 (1.0) in both nibbles
    const raw_scales = try gpa.alloc(u8, n * (k / 16));
    defer gpa.free(raw_scales);
    @memset(raw_scales, 0x38); // E4M3FN 1.0
    const npad = cuda.nvfp4.padded(n);
    const words = try gpa.alloc(u32, npad / 64 * (k / 64) * 512);
    errdefer gpa.free(words);
    const scales = try gpa.alloc(u8, npad * (k / 16));
    errdefer gpa.free(scales);
    cuda.nvfp4.packWords(words, raw_codes, n, k);
    cuda.nvfp4.packScales(scales, raw_scales, n, k);
    var qw = cuda.nvfp4.weight(@intFromPtr(words.ptr), @intFromPtr(scales.ptr), scale, n, k);
    const sk = if (force_sk) |p| p else try nv.shardSplitK(full_n, full_k, n, k);
    if (sk) |p| qw = try cuda.qmmf.pinned(qw, p);
    return .{ .words = words, .scales = scales, .w = .{ .nvfp4 = qw } };
}

test "muse_glimmer tp: rank partials stay unscaled until post-gather reduction, matching single-rank on cancellation" {
    var drv: FakeNvfp4Drv = .{};
    drv.init();
    const s: cuda.Stream = .{ .d = &drv.drv, .handle = null };
    const n: usize = 128;
    const k: usize = 1024;
    const half_k = k / 2;
    const rows: usize = 2;
    const global_scale: f32 = 3.0;
    const full_w = try packWitnessWeight(t.allocator, n, k, n, k, global_scale, null);
    defer t.allocator.free(full_w.words);
    defer t.allocator.free(full_w.scales);
    const shard_w = try packWitnessWeight(t.allocator, n, k, n, half_k, global_scale, null);
    defer t.allocator.free(shard_w.words);
    defer t.allocator.free(shard_w.scales);
    const x_full = try t.allocator.alloc(u16, rows * k);
    defer t.allocator.free(x_full);
    @memset(x_full, 0);
    // Row 0: +1, +2^-23 on rank 0 and -1 on rank 1 (0x34c0 vs buggy 0x3500); row 1: negated (-0x34c0 = 0xb4c0).
    x_full[0] = 0x3f80;
    x_full[16] = 0x3400;
    x_full[half_k] = 0xbf80;
    x_full[k + 0] = 0xbf80;
    x_full[k + 16] = 0xb400;
    x_full[k + half_k] = 0x3f80;
    const x_r0 = try t.allocator.alloc(u16, rows * half_k);
    defer t.allocator.free(x_r0);
    const x_r1 = try t.allocator.alloc(u16, rows * half_k);
    defer t.allocator.free(x_r1);
    for (0..rows) |r| {
        @memcpy(x_r0[r * half_k ..][0..half_k], x_full[r * k ..][0..half_k]);
        @memcpy(x_r1[r * half_k ..][0..half_k], x_full[r * k + half_k ..][0..half_k]);
    }
    var part: [8 * rows * n]f32 = undefined;
    var single_out: [rows * n]u16 = undefined;
    var gather: [2 * rows * n]f32 = undefined;
    var tp_out: [rows * n]u16 = undefined;
    for ([_]bool{ false, true }) |clusters| {
        const ops = drv.ops(clusters);
        const in_full: cuda.qlinear.Rows = .{ .x = @intFromPtr(x_full.ptr), .part = @intFromPtr(&part) };
        try ops.linear().decode(s, full_w.w, in_full, @intFromPtr(&single_out), rows);
        const s0 = try nv_fwd.rankPartial(s, &ops, shard_w.w, @intFromPtr(x_r0.ptr), @intFromPtr(&part), @intFromPtr(&gather[0]), rows);
        const s1 = try nv_fwd.rankPartial(s, &ops, shard_w.w, @intFromPtr(x_r1.ptr), @intFromPtr(&part), @intFromPtr(&gather[rows * n]), rows);
        try t.expectEqual(global_scale, s0);
        try t.expectEqual(global_scale, s1);
        try t.expectEqual(@as(u32, 0x3f800001), @as(u32, @bitCast(gather[0])));
        try t.expectEqual(@as(u32, 0xbf800000), @as(u32, @bitCast(gather[rows * n])));
        try t.expectEqual(@as(u32, 0xbf800001), @as(u32, @bitCast(gather[n])));
        try t.expectEqual(@as(u32, 0x3f800000), @as(u32, @bitCast(gather[rows * n + n])));
        try nv_fwd.reduceRanks(s, &ops, @intFromPtr(&gather), @intFromPtr(&tp_out), rows * n, 2, s0);
        for (0..n) |i| {
            try t.expectEqual(@as(u16, 0x34c0), single_out[i]);
            try t.expectEqual(single_out[i], tp_out[i]);
            try t.expectEqual(@as(u16, 0xb4c0), single_out[n + i]);
            try t.expectEqual(single_out[n + i], tp_out[n + i]);
        }
        // Contrast: scaling each rank's partial before combining reproduces the 64-ULP drift (0x3500 / 0xb500).
        const in0: cuda.qlinear.Rows = .{ .x = @intFromPtr(x_r0.ptr), .part = @intFromPtr(&part) };
        const in1: cuda.qlinear.Rows = .{ .x = @intFromPtr(x_r1.ptr), .part = @intFromPtr(&part) };
        try ops.linear().decodeF32(s, shard_w.w, in0, @intFromPtr(&gather[0]), rows);
        try ops.linear().decodeF32(s, shard_w.w, in1, @intFromPtr(&gather[rows * n]), rows);
        try nv_fwd.reduceRanks(s, &ops, @intFromPtr(&gather), @intFromPtr(&tp_out), rows * n, 2, 1.0);
        try t.expectEqual(@as(u16, 0x3500), tp_out[0]);
        try t.expectEqual(@as(u16, 0xb500), tp_out[n]);
    }
    try t.expect(FakeNvfp4Drv.ex_calls > 0);
    const ops = drv.ops(false);
    const dummy = cuda.nvfp4.weight(0, 0, global_scale, n, 64);
    try t.expectError(error.UnsupportedDtype, nv_fwd.rankPartial(s, &ops, .{ .bf16 = dummy }, 0, 0, 0, 1));
    try t.expectEqual(global_scale, try nv_fwd.rankPartial(s, &ops, .{ .nvfp4 = dummy }, 0, 0, 0, 0));
    try t.expectError(error.UnsupportedTp, nv_fwd.reduceRanks(s, &ops, 0, 0, n, 0, global_scale));
    try nv_fwd.reduceRanks(s, &ops, 0, 0, 0, 2, global_scale);
}

fn randomAssocMismatches(gpa: std.mem.Allocator, drv: *const FakeNvfp4Drv, clusters: bool, n: usize, k: usize, rows: usize, use_prompt: bool, force_sk: ?u32) !struct { f32_diff: usize, bf16_diff: usize } {
    const half = k / 2;
    const full_w = try packWitnessWeight(gpa, n, k, n, k, 3.0, null);
    defer gpa.free(full_w.words);
    defer gpa.free(full_w.scales);
    const shard_w = try packWitnessWeight(gpa, n, k, n, half, 3.0, force_sk);
    defer gpa.free(shard_w.words);
    defer gpa.free(shard_w.scales);
    const x_full = try gpa.alloc(u16, rows * k);
    defer gpa.free(x_full);
    const x_r0 = try gpa.alloc(u16, rows * half);
    defer gpa.free(x_r0);
    const x_r1 = try gpa.alloc(u16, rows * half);
    defer gpa.free(x_r1);
    var prng = std.Random.DefaultPrng.init(0x5eed_1226);
    const rnd = prng.random();
    for (0..rows * k) |i| {
        const e: u32 = 127 - @as(u32, @intCast(rnd.uintLessThan(u8, 21)));
        x_full[i] = @intCast((if (rnd.boolean()) @as(u32, 0x8000) else 0) | (e << 7) | (rnd.int(u32) & 0x7f));
    }
    for (0..rows) |r| {
        @memcpy(x_r0[r * half ..][0..half], x_full[r * k ..][0..half]);
        @memcpy(x_r1[r * half ..][0..half], x_full[r * k + half ..][0..half]);
    }
    const part = try gpa.alloc(f32, 8 * rows * n);
    defer gpa.free(part);
    const single_f32 = try gpa.alloc(f32, rows * n);
    defer gpa.free(single_f32);
    const single_bf16 = try gpa.alloc(u16, rows * n);
    defer gpa.free(single_bf16);
    const gather = try gpa.alloc(f32, 2 * rows * n);
    defer gpa.free(gather);
    const tp_bf16 = try gpa.alloc(u16, rows * n);
    defer gpa.free(tp_bf16);
    const s: cuda.Stream = .{ .d = @constCast(&drv.drv), .handle = null };
    const ops = drv.ops(clusters);
    const in_full: cuda.qlinear.Rows = .{ .x = @intFromPtr(x_full.ptr), .part = @intFromPtr(part.ptr) };
    var scale: f32 = 3.0;
    if (use_prompt) {
        try ops.linear().promptF32(s, full_w.w, in_full, @intFromPtr(single_f32.ptr), rows);
        try ops.linear().prompt(s, full_w.w, in_full, @intFromPtr(single_bf16.ptr), rows);
        var unscaled = shard_w.w.nvfp4;
        unscaled.scale = 1.0;
        try ops.linear().promptF32(s, .{ .nvfp4 = unscaled }, .{ .x = @intFromPtr(x_r0.ptr), .part = @intFromPtr(part.ptr) }, @intFromPtr(gather.ptr), rows);
        try ops.linear().promptF32(s, .{ .nvfp4 = unscaled }, .{ .x = @intFromPtr(x_r1.ptr), .part = @intFromPtr(part.ptr) }, @intFromPtr(&gather[rows * n]), rows);
    } else {
        try ops.linear().decodeF32(s, full_w.w, in_full, @intFromPtr(single_f32.ptr), rows);
        try ops.linear().decode(s, full_w.w, in_full, @intFromPtr(single_bf16.ptr), rows);
        scale = try nv_fwd.rankPartial(s, &ops, shard_w.w, @intFromPtr(x_r0.ptr), @intFromPtr(part.ptr), @intFromPtr(gather.ptr), @intCast(rows));
        _ = try nv_fwd.rankPartial(s, &ops, shard_w.w, @intFromPtr(x_r1.ptr), @intFromPtr(part.ptr), @intFromPtr(&gather[rows * n]), @intCast(rows));
    }
    try nv_fwd.reduceRanks(s, &ops, @intFromPtr(gather.ptr), @intFromPtr(tp_bf16.ptr), rows * n, 2, scale);
    var f32_diff: usize = 0;
    var bf16_diff: usize = 0;
    for (0..rows * n) |i| {
        const sum: f32 = (gather[i] + gather[rows * n + i]) * scale;
        if (@as(u32, @bitCast(sum)) != @as(u32, @bitCast(single_f32[i]))) f32_diff += 1;
        if (tp_bf16[i] != single_bf16[i]) bf16_diff += 1;
    }
    return .{ .f32_diff = f32_diff, .bf16_diff = bf16_diff };
}

test "muse_glimmer tp: random-data witness matches FP32 sums on admitted lane path and catches reassociation" {
    var drv: FakeNvfp4Drv = .{};
    drv.init();
    for ([_]bool{ false, true }) |clusters| {
        for ([_]usize{ 64, 256, 512 }) |rows| {
            const ok = try randomAssocMismatches(t.allocator, &drv, clusters, 128, 1024, rows, false, null);
            try t.expectEqual(@as(usize, 0), ok.f32_diff);
            try t.expectEqual(@as(usize, 0), ok.bf16_diff);
        }
    }
    try t.expect(FakeNvfp4Drv.reduce_f32_calls > 0);
    try t.expect(FakeNvfp4Drv.prompt_quant_calls > 0);
    // Negative controls: single-chain prompt GEMM split across ranks and splitK=8 != world=2 both reassociate.
    const bad_prompt = try randomAssocMismatches(t.allocator, &drv, false, 128, 1024, 64, true, null);
    try t.expect(bad_prompt.f32_diff > 0);
    const bad_splitk = try randomAssocMismatches(t.allocator, &drv, false, 128, 4096, 64, false, 4);
    try t.expect(bad_splitk.f32_diff > 0);
}
