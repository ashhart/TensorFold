//! A layer's writeback with its read-out's normalize in one launch, and the native read-out (TF_FLASHNEXT_HC_FUSE).
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const tiles = @import("cuda_tiles.zig");

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const low = wt.low;
const eps = wt.eps;
const pss_n = (dims / 256) * streams;

/// V19 Hook #4: opt-in B=1 aux_stream Shared Expert prequant handoff unlock (`TF_THOR_V19_B1_SHARED_ASYNC=1`, default OFF).
pub const v19_b1_shared_async_env = "TF_THOR_V19_B1_SHARED_ASYNC";
pub fn v19B1SharedAsyncOnFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}
pub fn v19B1SharedAsyncOn() bool {
    return v19B1SharedAsyncOnFor(if (std.c.getenv(v19_b1_shared_async_env)) |v| std.mem.span(v) else null);
}

/// On by default (the same bits either way); TF_FLASHNEXT_HC_FUSE=0: the writeback and the normalize as two launches.
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_HC_FUSE", true) catch true;
}

/// Whether hc_w's read-out takes its normed rows from the writeback: native, nothing kept, unfused (n>=hc_fuse_min, bit-exact).
pub fn fuses(pass: anytype, hc_w: wt.HcW, n: usize, keep: parts.HcKeep) bool {
    if (@import("cuda_thor_pass.zig").hcActive(pass, n)) return false;
    const min_rows: usize = if (@hasField(@TypeOf(pass.k.*), "hc_fuse_min")) pass.k.hc_fuse_min else 64;
    return n >= min_rows and hc_w.down.native != null and std.meta.eql(keep, parts.HcKeep{}) and (dims == 2560 or dims == 2048) and
        streams == 4 and pass.tri.writebackOwned() and pass.k.forms.hc_fuse and !promptFused(pass, hc_w, n);
}

/// Whether a prompt pass's rows take tiles.readoutFused: the setting, tiles.fused_rows or more, its BF16 shapes.
pub fn promptFused(pass: anytype, hc_w: wt.HcW, n: usize) bool {
    return pass.k.forms.readout_fused and pass.hooks.prompt and n >= tiles.fused_rows and tiles.nativeFused(hc_w);
}

/// V16.5 Track 1: acquire PrequantPool scratch for `H_norm` (`s.norm`, K=8192) when `TF_THOR_V165_DECODE_PREQUANT=1`
/// and `readoutNative` will immediately execute `hc_w.down` on `thor_lane` (padded-N or unpadded).
fn tryAcquireDownPrequant(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) ?@import("cuda").thor_lane.WeightQuantSlice {
    if (r0 != 0 or dims != 2048 or streams != 4) return null;
    const tl = pass.k.native_lane.thor orelse return null;
    if (!tl.v165_decode_prequant_on) return null;
    const down = hc_w.down.native orelse return null;
    const s = pass.s;
    if (n * hc_w.n_down * 4 > s.hc_part_bytes) return null;
    if (shouldUseThorPaddedDown(tl, pass.stream, n, down, hc_w.n_down, s.hc_part_bytes, pass.tri.set == null and pass.tri.own != null)) {
        return tl.tryAcquireForPaddedWeight(pass.stream, n, down);
    }
    if (shouldUseThorDown(tl, pass.stream, n, down)) {
        return tl.tryAcquireForWeight(pass.stream, n, down);
    }
    return null;
}

const MixedPrequant = struct {
    wq: @import("cuda").thor_lane.WeightQuantSlice,
    uses: u8,
};

/// V16.5 Track 1: acquire PrequantPool scratch for `s.mixed` (K=2048) matching the exact downstream `thor_lane` consumer:
///   - `attn_hc` -> `lw.proj` (`uses = 1` on `pass.stream`)
///   - `mlp_hc`  -> `shared_gate` + `shared_up` (`uses = 2`, consumed on `side.stream` via aux-stream handoff or `pass.stream`)
fn tryAcquireMixedPrequant(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) ?MixedPrequant {
    if (r0 != 0 or dims % 512 != 0 or streams != 4 or hc_w.scale.ptr == 0) return null;
    const tl = pass.k.native_lane.thor orelse return null;
    if (!tl.v165_decode_prequant_on or pass.tri.own == null) return null;
    const PassT = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    if (comptime !@hasField(PassT, "m")) return null;
    const ModelT = switch (@typeInfo(@FieldType(PassT, "m"))) {
        .pointer => |p| p.child,
        else => @FieldType(PassT, "m"),
    };
    if (comptime @hasField(ModelT, "collective")) {
        if (pass.m.collective != null) return null;
    }
    if (comptime !@hasField(ModelT, "layers")) return null;
    const ScratchT = switch (@typeInfo(@FieldType(PassT, "s"))) {
        .pointer => |p| p.child,
        else => @FieldType(PassT, "s"),
    };
    for (pass.m.layers) |*lw| {
        if (lw.attn_hc.scale.ptr == hc_w.scale.ptr) {
            if (lw.proj.exl3 != null) return null;
            const pw = lw.proj.native orelse return null;
            if (pw.k != dims or !tl.takesOut(pass.stream, n, pw, dims, .bf16)) return null;
            const wq = tl.tryAcquireForWeight(pass.stream, n, pw) orelse return null;
            return .{ .wq = wq, .uses = 1 };
        }
        if (lw.mlp_hc.scale.ptr == hc_w.scale.ptr) {
            const is_prompt = if (comptime @hasField(PassT, "hooks")) pass.hooks.prompt else false;
            if (is_prompt) return null;
            const ne = lw.native_experts orelse return null;
            if (ne.split_shared or ne.world != 1) return null;
            if (ne.shared[0].exl3 != null or ne.shared[1].exl3 != null or ne.shared[2].exl3 != null) return null;
            const w0 = ne.shared[0].native orelse return null;
            const w1 = ne.shared[1].native orelse return null;
            if (w0.k != dims or w1.k != dims) return null;
            if (!tl.v161_c64_tcgen05_on) return null;
            // When decode forks shared expert onto `s.side.stream`, `cuda_batch_side.shouldAllowAuxStream` requires `n >= tl.min_rows`.
            const has_side = if (comptime @hasField(ScratchT, "side")) pass.s.side != null else false;
            if (has_side and n < tl.min_rows and !v19B1SharedAsyncOn()) return null;
            if (!tl.takesOut(pass.stream, n, w0, dims, .bf16) or !tl.takesOut(pass.stream, n, w1, dims, .bf16)) return null;
            const wq = tl.tryAcquireForWeightPair(pass.stream, n, w0, w1) orelse return null;
            return .{ .wq = wq, .uses = 2 };
        }
    }
    return null;
}

/// The pass's pending writeback with hc_w's normalize in the same launch: the normed rows readoutNative reads.
pub fn writebackNorm(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) !void {
    const cuda = @import("cuda");
    const s = pass.s;
    const dummy = s.dummy;
    const h = s.h + r0 * wide * 2;
    const pss = s.pss + r0 * pss_n * 4;
    const inj = s.inj + r0 * streams * 2;
    const norm = s.norm + r0 * wide * 2;
    const rs = pass.rows * dims;
    const scale = hc_w.scale.ptr;
    if (pass.pending == null) {
        if (dims == 2048 and pass.tri.own != null) {
            if (tryAcquireDownPrequant(pass, hc_w, r0, n)) |wq| {
                if (try pass.tri.own.?.hcWritebackNormMode0D8LeanQuant(pass.stream, h, pss, scale, norm, wq.slice.x_q, wq.slice.x_sf, cuda.thor_lane.nvfp4_act_gs, wq.kind, eps, n)) {
                    pass.k.native_lane.thor.?.publishPrequant(pass.stream, norm, wide, n, wide, wq.slice.x_q, wq.slice.x_sf, wq.kind, 1);
                    return;
                }
            }
        }
        return pass.tri.hcWritebackNorm(h, h, pss, dummy, dummy, dummy, dummy, scale, norm, eps, rs, n, dims, streams, 0, 1, 1, 1);
    }
    pass.pending = null;
    if (pass.pending_f32) {
        pass.pending_f32 = false;
        pass.pending_moe_bf16 = false;
        return pass.tri.hcWritebackNorm(h, h, pss, s.moe_f32 + r0 * dims * 4, inj, dummy, dummy, scale, norm, eps, rs, n, dims, streams, 4, 1, 1, 1);
    }
    const y = s.y + r0 * s.slots * dims * 4;
    const wts = s.wts + r0 * s.slots * 4;
    const y16 = pass.y16;
    const shared: u64 = if (pass.shared_direct) s.shared_out + r0 * dims * 4 else 0;
    pass.y16 = false;
    pass.shared_direct = false;
    if (dims == 2048 and pass.tri.own != null) {
        if (tryAcquireDownPrequant(pass, hc_w, r0, n)) |wq| {
            if (try pass.tri.own.?.hcWritebackNormMoeD8LeanQuant(pass.stream, h, pss, inj, y, wts, shared, scale, norm, wq.slice.x_q, wq.slice.x_sf, cuda.thor_lane.nvfp4_act_gs, wq.kind, eps, n, s.slots - 1, s.slots, y16)) {
                pass.k.native_lane.thor.?.publishPrequant(pass.stream, norm, wide, n, wide, wq.slice.x_q, wq.slice.x_sf, wq.kind, 1);
                return;
            }
        }
        return pass.tri.own.?.hcWritebackNormMoeD8Lean(pass.stream, h, pss, inj, y, wts, shared, scale, norm, eps, n, s.slots - 1, s.slots, y16);
    }
    if (y16) try @import("cuda_thor_pass.zig").settleY16(pass, r0, n);
    if (shared != 0) {
        pass.shared_direct = true;
        try @import("cuda_thor_pass.zig").settleShared(pass, r0, n);
    }
    try pass.tri.hcWritebackNorm(h, h, pss, dummy, inj, y, wts, scale, norm, eps, rs, n, dims, streams, 2, s.slots - 1, s.slots, 1);
}

/// Fused slices writeback+normalize (skips zero slice reads on 35B when lean is enabled).
pub fn writebackNormSlices(pass: anytype, hc_w: wt.HcW, stride: usize, n: usize, count: usize, zero: bool) !void {
    const cuda = @import("cuda");
    const s = pass.s;
    if (dims == 2048 and pass.tri.own != null) {
        if (tryAcquireDownPrequant(pass, hc_w, 0, n)) |wq| {
            if (try pass.tri.own.?.hcWritebackNormSlicesD8LeanQuant(pass.stream, s.h, s.pss, s.part, s.inj, stride, hc_w.scale.ptr, s.norm, wq.slice.x_q, wq.slice.x_sf, cuda.thor_lane.nvfp4_act_gs, wq.kind, eps, n, count, zero and pass.k.thor_hc_lean)) {
                pass.k.native_lane.thor.?.publishPrequant(pass.stream, s.norm, wide, n, wide, wq.slice.x_q, wq.slice.x_sf, wq.kind, 1);
                return;
            }
        }
        return pass.tri.own.?.hcWritebackNormSlicesD8Lean(pass.stream, s.h, s.pss, s.part, s.inj, stride, hc_w.scale.ptr, s.norm, eps, n, count, zero and pass.k.thor_hc_lean);
    }
    try pass.tri.hcWritebackNorm(s.h, s.h, s.pss, s.part, s.inj, s.dummy, s.dummy, hc_w.scale.ptr, s.norm, eps, stride, n, dims, streams, 4, 1, 1, count);
}

/// Whether V16.1-L4 zero-padded-N cuBLASLt tcgen05 owns `hc_down` at `n` rows (`TF_THOR_V161_C64_TCGEN05=1`,
/// `n >= min_rows`, native glue owns `_hc_reduce_act`, `s.hc_part` fits padded rows, and `down` is pre-cached).
pub fn shouldUseThorPaddedDown(
    thor: ?*@import("cuda").thor_lane.Thor,
    st: @import("cuda").Stream,
    n: usize,
    down: @import("cuda").qmmf.Weight,
    n_down: usize,
    hc_part_bytes: usize,
    native_reduce_owned: bool,
) bool {
    const tl = thor orelse return false;
    if (!tl.v161_c64_tcgen05_on or !native_reduce_owned or down.n != n_down) return false;
    const padded_ndn = @import("cuda").thor_lane.Thor.paddedN(down);
    if (n * padded_ndn * 4 > hc_part_bytes) return false;
    return tl.takesPaddedF32(st, n, down, wide);
}

/// Whether V16.1-L4 unpadded `thor_lane` owns `hc_down` directly (suppressing legacy `uncluster_rht4` / `uncluster_mx`).
pub fn shouldUseThorDown(
    thor: ?*@import("cuda").thor_lane.Thor,
    st: @import("cuda").Stream,
    n: usize,
    down: @import("cuda").qmmf.Weight,
) bool {
    const tl = thor orelse return false;
    if (!tl.v161_c64_tcgen05_on) return false;
    return tl.takesOut(st, n, down, wide, .f32);
}

/// A native read-out over rows [r0, r0 + n) whose normed rows are in: down, act and gates, up, the mix.
pub fn readoutNative(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) !void {
    const s = pass.s;
    const inj = s.inj + r0 * streams * 2;
    const norm = s.norm + r0 * wide * 2;
    const act = s.act + r0 * low * 2;
    const xs_act = s.xs_act + r0 * (low / 32) * 4;
    const down = hc_w.down.native orelse return error.UnexpectedTensor;
    const up = hc_w.up.native orelse return error.UnexpectedTensor;
    if (n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor; // one slice within hc_part (hcPartRows)
    const cuda = @import("cuda");
    const thor_padded_down = shouldUseThorPaddedDown(
        pass.k.native_lane.thor,
        pass.stream,
        n,
        down,
        hc_w.n_down,
        s.hc_part_bytes,
        pass.tri.set == null and pass.tri.own != null,
    );
    const thor_down = !thor_padded_down and shouldUseThorDown(pass.k.native_lane.thor, pass.stream, n, down);
    const sk_down = if (down.mode == .rht4) cuda.qmmf_rht4.slices(down) else cuda.qmmf.slices(down);
    const uncluster_rht4 = !thor_padded_down and !thor_down and n <= 512 and sk_down > 1 and down.mode == .rht4 and
        sk_down * n * hc_w.n_down * 4 <= s.hc_part_bytes;
    const uncluster_mx = !thor_padded_down and !thor_down and n <= 512 and sk_down > 1 and down.scale == 1.0 and (down.mode == .mxfp8 or down.mode == .bf16) and
        sk_down * n * hc_w.n_down * 4 <= s.hc_part_bytes and cuda.qmmf_bm48.hcUncluster(pass.k.native_lane.bm48);
    const part_ndn: usize = if (thor_padded_down) cuda.thor_lane.Thor.paddedN(down) else hc_w.n_down;
    const red_sk: usize = if (thor_padded_down) blk: {
        try pass.k.native_lane.thor.?.runPaddedF32(pass.stream, norm, wide, n, down, s.hc_part);
        break :blk 1;
    } else if (uncluster_rht4)
        try cuda.qmmf_rht4.matmulF32Slices(pass.k.native_lane, pass.stream, norm, wide, n, down, s.hc_part)
    else if (uncluster_mx)
        try cuda.qmmf_bm48.matmulF32Slices(pass.k.native_lane, pass.stream, norm, wide, n, down, s.hc_part)
    else blk: {
        try pass.k.nativeMatmul(pass.stream, norm, wide, n, down, s.hc_part, s.native_part, .f32);
        break :blk 1;
    };
    const inj_ptr = if (hc_w.has_inj == 1) inj else act;
    try pass.tri.hcReduceAct(s.hc_part, act, xs_act, inj_ptr, red_sk, n, streams, low, part_ndn, hc_w.has_inj);
    try pass.k.nativeMatmul(pass.stream, act, low, n, up, s.hc_up, s.native_part, .bf16);
    const mixed = s.mixed + r0 * dims * 2;
    const xsm = s.xsm + r0 * (dims / 32) * 4;
    if (tryAcquireMixedPrequant(pass, hc_w, r0, n)) |mp| {
        if (try pass.tri.own.?.hcDenseMixQuant(
            pass.stream,
            s.hc_up,
            norm,
            mixed,
            xsm,
            mp.wq.slice.x_q,
            mp.wq.slice.x_sf,
            cuda.thor_lane.nvfp4_act_gs,
            mp.wq.kind,
            n,
            dims,
            streams,
        )) {
            pass.k.native_lane.thor.?.publishPrequant(pass.stream, mixed, dims, n, dims, mp.wq.slice.x_q, mp.wq.slice.x_sf, mp.wq.kind, mp.uses);
            return;
        }
    }
    try pass.tri.hcDenseMix(s.hc_up, norm, mixed, xsm, n, dims, streams);
}

test "fused read-out: on takes the tiles from 768 rows and 0 keeps the five launches" {
    const cuda = @import("cuda");
    const zero: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
    const hc_w: wt.HcW = .{
        .scale = zero,
        .down = .{ .w = zero, .s = zero, .b = zero, .n = low, .k = wide, .native = cuda.modelopt.bf16Weight(0, low, wide) },
        .up = .{ .w = zero, .s = zero, .b = zero, .n = wide, .k = low, .native = cuda.modelopt.bf16Weight(0, wide, low) },
        .n_down = low,
        .has_inj = 0,
    };
    const Pass = struct {
        k: struct { forms: struct { readout_fused: bool } },
        hooks: struct { prompt: bool },
    };
    const enabled = Pass{ .k = .{ .forms = .{ .readout_fused = true } }, .hooks = .{ .prompt = true } };
    const disabled = Pass{ .k = .{ .forms = .{ .readout_fused = false } }, .hooks = .{ .prompt = true } };
    const decode = Pass{ .k = .{ .forms = .{ .readout_fused = true } }, .hooks = .{ .prompt = false } };
    try std.testing.expect(promptFused(enabled, hc_w, tiles.fused_rows));
    try std.testing.expect(promptFused(enabled, hc_w, 3072));
    try std.testing.expect(!promptFused(disabled, hc_w, 3072));
    try std.testing.expect(!promptFused(enabled, hc_w, tiles.fused_rows - 1));
    try std.testing.expect(!promptFused(decode, hc_w, 3072));
}

test "V16.1-L4 hc_down routes M=128..512 to padded-N tcgen05 while M=1..64 and OFF stay on qmmf_rht4" {
    const t = std.testing;
    const cuda = @import("cuda");
    var tl: cuda.thor_lane.Thor = undefined;
    tl.gpa = t.allocator;
    tl.mx8_gemm = true;
    tl.mx8_min_n = cuda.thor_lane.default_mx8_min_n;
    tl.mx8_min_k = cuda.thor_lane.v161_default_mx8_min_k;
    tl.nvfp4_min_n = cuda.thor_lane.default_nvfp4_min_n;
    tl.nvfp4_min_k = cuda.thor_lane.default_nvfp4_min_k;
    tl.fp4_nvfp4 = true;
    tl.rht4_nvfp4 = true;
    tl.mx8_nvfp4 = false;
    tl.c64_tcgen05_on = true;
    tl.v161_c64_tcgen05_on = true;
    tl.v165_decode_prequant_on = false;
    tl.v165_ple0_tcgen05_on = false;
    tl.min_rows = 128;
    tl.mx8_min_rows = 128;
    tl.max_cache_bytes = cuda.thor_lane.default_cache_mb << 20;
    tl.repack_rht4 = null;
    tl.stream = null;
    tl.aux_stream = null;
    tl.warned = false;
    tl.act_cache = .{};
    tl.prequant = .{};
    tl.marked = .empty;
    defer tl.marked.deinit(t.allocator);
    tl.cached_nvfp4 = .empty;
    defer tl.cached_nvfp4.deinit(t.allocator);
    tl.cached_mx8 = .empty;
    defer tl.cached_mx8.deinit(t.allocator);
    tl.cached_bf16 = .empty;
    defer tl.cached_bf16.deinit(t.allocator);

    const n_down: u32 = low + streams; // 260 (35B) or 324 (80B)
    const npad: u32 = (n_down + 127) & ~@as(u32, 127); // 384 on both 35B & 80B
    const down_rht4: cuda.qmmf.Weight = .{ .mode = .rht4, .codes = 0x4100, .scales = 2, .row_scales = 3, .scale = 1.0, .n = n_down, .k = wide, .npad = npad };
    const padded_ndn = cuda.thor_lane.Thor.paddedN(down_rht4);
    try tl.marked.put(t.allocator, down_rht4.codes, {});
    try tl.cached_nvfp4.put(t.allocator, down_rht4.codes, .{ .buf = .{ .d = undefined, .ptr = 0x9000, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = padded_ndn });

    const st: cuda.Stream = .{ .d = undefined, .handle = @ptrFromInt(0x1000) };
    const hc_part_bytes: usize = 8 * 512 * n_down * 4;

    // C1/C4/C8 (M=1..64) stay strictly on qmmf_rht4 (zero C1 regression).
    for ([_]usize{ 1, 4, 8, 16, 32, 64, 127 }) |m| {
        try t.expect(!shouldUseThorPaddedDown(&tl, st, m, down_rht4, n_down, hc_part_bytes, true));
    }
    // C32/C64 (M=128..512) route hc_down to padded-N tcgen05 (272 on 35B, 336 on 80B).
    for ([_]usize{ 128, 192, 256, 384, 512 }) |m| {
        try t.expect(shouldUseThorPaddedDown(&tl, st, m, down_rht4, n_down, hc_part_bytes, true));
    }
    // Declines if hc_part_bytes cannot fit padded stride or if native glue does not own _hc_reduce_act.
    try t.expect(!shouldUseThorPaddedDown(&tl, st, 256, down_rht4, n_down, 256 * n_down * 4, true));
    try t.expect(!shouldUseThorPaddedDown(&tl, st, 256, down_rht4, n_down, hc_part_bytes, false));
    // Strict OFF invariance when v161_c64_tcgen05_on == false.
    tl.v161_c64_tcgen05_on = false;
    try t.expect(!shouldUseThorPaddedDown(&tl, st, 256, down_rht4, n_down, hc_part_bytes, true));
    try t.expect(!shouldUseThorPaddedDown(null, st, 256, down_rht4, n_down, hc_part_bytes, true));
}
