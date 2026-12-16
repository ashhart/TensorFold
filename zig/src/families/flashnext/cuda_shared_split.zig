//! A shared expert keeps full dot products: gather BF16 intermediate rows, then write disjoint output columns.
//! Under `TF_THOR_V13_F1_EPIQ=1`, 1-rank prompt shared experts run an L2-hot strip-tiled fused pipeline
//! (`shared_gate -> shared_up [ActCache hit] -> tf_thor_shared_swiglu_* -> shared_down [PrequantSlot hit]`)
//! keeping all intermediate activations (~15.3 MiB NVFP4 / 21.4 MiB MXFP8 @ S=4096) strictly inside Thor's 32 MiB L2.
//! Under `TF_THOR_V15_SHARED_STITCH=1`, `shared_gate` + `shared_up` (`512x2048` each) are stitched at load time into
//! one `1024x2048` `gate_up` weight with pre-warmed `2048`/`4096` cuBLASLt strip buckets (zero runtime scratch clobber),
//! halving gate/up launches (`640 -> 320` across 40 layers) and reading `X` once per strip into interleaved `[m, 1024]`
//! consumed directly by `tf_thor_shared_swiglu_*_gu`.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const ops = @import("cuda_batch_ops.zig");
const mixed = @import("cuda_mixed_experts.zig");
const f32ToE4m3 = @import("cuda_bf16_mtp_experts.zig").f32ToE4m3;

pub const strip_env = "TF_THOR_V13_SHARED_STRIP";
pub const stitch_env = "TF_THOR_V15_SHARED_STITCH";
pub const v16_unchunk_env = "TF_THOR_V16_SHARED_UNCHUNK";
pub const v17_async_defer_env = "TF_THOR_V17_SHARED_ASYNC_DEFER";
pub const v17_shared_strip_env = "TF_THOR_V17_SHARED_STRIP";
pub const v18_shared_overlap_env = "TF_THOR_V18_SHARED_OVERLAP";
pub const v18_shared_strip_env = "TF_THOR_V18_SHARED_STRIP";
pub const default_strip_rows: usize = 4096;
pub const min_strip_rows: usize = 1024;
pub const max_fp4_scale_ratio: f32 = 4.0;

pub const swiglu_rht4_nvfp4_gu_symbol: [:0]const u8 = "tf_thor_shared_swiglu_rht4_nvfp4_gu";
pub const swiglu_fp4_nvfp4_gu_symbol: [:0]const u8 = "tf_thor_shared_swiglu_fp4_nvfp4_gu";
pub const swiglu_mxfp8_gu_symbol: [:0]const u8 = "tf_thor_shared_swiglu_mxfp8_gu";

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

fn up256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

/// V15-P5 opt-in switch (`TF_THOR_V15_SHARED_STITCH=1`): default OFF for exact V14 W15D fallback.
pub fn stitchEnabledFrom(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn stitchEnabled() bool {
    return stitchEnabledFrom(envSlice(stitch_env));
}

/// V17 opt-in async `aux_stream` Shared Expert + Deferred Shared Gate Fold + L2 discard (`TF_THOR_V17_SHARED_ASYNC_DEFER=1`, default OFF).
pub fn v17AsyncDeferEnabledFrom(v: ?[]const u8) bool {
    return stitchEnabledFrom(v);
}

pub fn v17AsyncDeferEnabled() bool {
    return v17AsyncDeferEnabledFrom(envSlice(v17_async_defer_env));
}

/// Optional sub-toggle (`TF_THOR_V17_DEFER_FOLD=1` folds shared_out inside S2; default false because HC ping-pong already hides SH -> -16 ms).
pub fn v17DeferFoldEnabled() bool {
    return stitchEnabledFrom(envSlice("TF_THOR_V17_DEFER_FOLD"));
}

/// V18 Track 3 opt-in L2-hot `aux_stream` Shared Expert overlap (`TF_THOR_V18_SHARED_OVERLAP=1`, default OFF):
/// pairs `aux_stream` fork with L2-hot strip override (`TF_THOR_V18_SHARED_STRIP`, e.g. 12288/16384 w/ stitch)
/// and skips wasted cold-DRAM `discard.global.L2` when `m * width * 4 > 24 MiB`.
pub fn v18SharedOverlapEnabledFrom(v: ?[]const u8) bool {
    return stitchEnabledFrom(v);
}

pub fn v18SharedOverlapEnabled() bool {
    return v18SharedOverlapEnabledFrom(envSlice(v18_shared_overlap_env));
}

pub const PromptSide = struct {
    side: @import("cuda_batch_side.zig").Side,
    sh_bf16: bool,
};

/// L2-hot shared-expert strip height (`TF_THOR_V13_SHARED_STRIP`): default 4096 rows when `f1_epiq=true`, 0 when off.
/// Clamped to multiples of 128 >= 1024 so every strip aligns cleanly to Blackwell 128x4 scale tiles.
pub fn sharedStripRowsFrom(v: ?[]const u8, f1_epiq: bool) usize {
    if (!f1_epiq) return 0;
    const s = v orelse return default_strip_rows;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "false")) return 0;
    const raw = std.fmt.parseInt(usize, s, 10) catch return default_strip_rows;
    if (raw == 0) return 0;
    return @max(min_strip_rows, raw & ~@as(usize, 127));
}

/// V16 opt-in shared-expert un-chunking (`TF_THOR_V16_SHARED_UNCHUNK=1` or explicit chunk size like `16384`).
/// Explicit enabled `TF_THOR_V16_SHARED_UNCHUNK` takes precedence over legacy `TF_THOR_V13_SHARED_STRIP` so operators
/// inheriting V15.1 env configs never hit a silent override trap. Default OFF (`null`/`0`/`off`/`false`) falls back
/// cleanly to `sharedStripRowsFrom(strip_v, f1_epiq)` (exact V15.1 4096-row stripping).
/// When `=1`/`true`/`on`/`full`, runs Path A in one full-`n` shot (cutting 32K from 1,280 -> 160 launches) while
/// reusing upstream `PrequantPool` `s.mixed` and `runFusedSharedSwiGLU`.
pub fn v16SharedStripRowsFrom(unchunk_v: ?[]const u8, strip_v: ?[]const u8, f1_epiq: bool, n: usize) usize {
    if (!f1_epiq) return 0;
    if (unchunk_v) |u| {
        if (std.mem.eql(u8, u, "1") or std.ascii.eqlIgnoreCase(u, "true") or std.ascii.eqlIgnoreCase(u, "on") or std.ascii.eqlIgnoreCase(u, "full")) {
            return @max(min_strip_rows, n);
        }
        if (!(std.mem.eql(u8, u, "0") or std.ascii.eqlIgnoreCase(u, "off") or std.ascii.eqlIgnoreCase(u, "false"))) {
            if (std.fmt.parseInt(usize, u, 10)) |raw| {
                if (raw > 0) return @max(min_strip_rows, raw & ~@as(usize, 127));
            } else |_| {}
        }
    }
    return sharedStripRowsFrom(strip_v, f1_epiq);
}

/// Height of the next strip from `rem` remaining rows; absorbs a small trailing tail (< min_rows) into the current strip
/// so every strip stays >= `thor_lane.min_rows` with zero fallback.
pub fn stripHeightFor(rem: usize, strip: usize, min_rows: usize) usize {
    if (strip == 0 or rem < strip + min_rows) return rem;
    return strip;
}

/// Exact maximum strip height produced by walking `n` rows with `stripHeightFor(rem, strip, min_rows)`.
pub fn maxStripHeight(n: usize, strip: usize, min_rows: usize) usize {
    if (n == 0) return 0;
    if (strip == 0 or n < strip + min_rows) return n;
    const rem = n % strip;
    if (rem > 0 and rem < min_rows) return strip + rem;
    return strip;
}

pub fn codesBytes(w: cuda.qmmf.Weight) usize {
    return switch (w.mode) {
        .fp4, .rht4 => @as(usize, w.npad) * (@as(usize, w.k) / 2),
        .mxfp8 => @as(usize, w.npad) * @as(usize, w.k),
        .bf16 => @as(usize, w.npad) * @as(usize, w.k) * 2,
        else => 0,
    };
}

pub fn scalesBytes(w: cuda.qmmf.Weight) usize {
    return switch (w.mode) {
        .fp4, .rht4 => @as(usize, w.npad) * (@as(usize, w.k) / 16),
        .mxfp8 => @as(usize, w.npad) * (@as(usize, w.k) / 32),
        else => 0,
    };
}

pub fn rowScalesBytes(w: cuda.qmmf.Weight) usize {
    return if (w.mode == .rht4 and w.row_scales != 0) @as(usize, w.npad) * 4 else 0;
}

/// True iff `(w0, w1)` can be stitched along output rows (`N -> 2*N`) into a single `gate_up` weight.
/// `.rht4`, `.mxfp8`, `.bf16`, and equal-scale `.fp4` are 100% bit-lossless; differing-scale `.fp4` follows
/// `cuda_projection_load.zig::stitchNvfp4Parts` (`max/min <= 4.0`).
pub fn canStitchPair(w0: cuda.qmmf.Weight, w1: cuda.qmmf.Weight) bool {
    if (w0.mode != w1.mode) return false;
    switch (w0.mode) {
        .fp4, .rht4, .mxfp8, .bf16 => {},
        else => return false,
    }
    if (w0.n < 128 or w0.n != w1.n or (w0.n % 128) != 0) return false;
    if (w0.npad != w0.n or w1.npad != w1.n) return false;
    if (w0.k == 0 or w0.k != w1.k or (w0.k % cuda.qmmf.group) != 0) return false;
    if (w0.codes == 0 or w1.codes == 0 or w0.codes == w1.codes) return false;
    if (w0.mode != .bf16 and (w0.scales == 0 or w1.scales == 0)) return false;
    if (w0.mode == .rht4 and (w0.row_scales == 0 or w1.row_scales == 0)) return false;
    if (!std.math.isFinite(w0.scale) or !std.math.isFinite(w1.scale) or w0.scale <= 0.0 or w1.scale <= 0.0) return false;
    if (w0.scale != w1.scale) {
        if (w0.mode != .fp4) return false;
        const hi = @max(w0.scale, w1.scale);
        const lo = @min(w0.scale, w1.scale);
        if (hi / lo > max_fp4_scale_ratio) return false;
    }
    return true;
}

fn rescaleFp4ScaleBytes(bytes: []u8, ratio: f32) void {
    for (bytes) |*b| {
        const sb = b.*;
        if (sb == 0 or sb == 0x80) {
            b.* = 0;
            continue;
        }
        const old_f: f32 = @floatCast(core.quant.fp8.e4m3(sb));
        if (!std.math.isFinite(old_f) or old_f <= 0.0) {
            b.* = 0;
        } else {
            b.* = f32ToE4m3(@min(old_f * ratio, 448.0));
        }
    }
}

const PairKey = struct {
    w0_codes: u64,
    w1_codes: u64,
};

const StitchedEntry = struct {
    buf: cuda.DeviceBuffer,
    weight: cuda.qmmf.Weight,
};

const GuKernel = struct {
    f: cuda.Function,
    kind: cuda.thor_lane.ActKind,
};

const StitchState = struct {
    thor_ptr: usize = 0,
    probed: bool = false,
    swiglu_rht4_nvfp4_gu: ?cuda.Function = null,
    swiglu_fp4_nvfp4_gu: ?cuda.Function = null,
    swiglu_mxfp8_gu: ?cuda.Function = null,
    entries: std.AutoHashMapUnmanaged(PairKey, StitchedEntry) = .empty,

    fn reset(st: *StitchState, gpa: std.mem.Allocator, thor_ptr: usize) void {
        var it = st.entries.valueIterator();
        while (it.next()) |e| e.buf.free();
        st.entries.deinit(gpa);
        st.entries = .empty;
        st.thor_ptr = thor_ptr;
        st.probed = false;
        st.swiglu_rht4_nvfp4_gu = null;
        st.swiglu_fp4_nvfp4_gu = null;
        st.swiglu_mxfp8_gu = null;
    }

    fn ensureFor(st: *StitchState, tl: *cuda.thor_lane.Thor) void {
        const ptr = @intFromPtr(tl);
        if (st.thor_ptr != ptr) st.reset(tl.gpa, ptr);
        if (!st.probed) {
            st.swiglu_rht4_nvfp4_gu = tl.mod.function(swiglu_rht4_nvfp4_gu_symbol) catch null;
            st.swiglu_fp4_nvfp4_gu = tl.mod.function(swiglu_fp4_nvfp4_gu_symbol) catch null;
            st.swiglu_mxfp8_gu = tl.mod.function(swiglu_mxfp8_gu_symbol) catch null;
            st.probed = true;
        }
    }

    fn hasAnyGuKernel(st: *const StitchState) bool {
        return st.swiglu_rht4_nvfp4_gu != null or st.swiglu_fp4_nvfp4_gu != null or st.swiglu_mxfp8_gu != null;
    }

    fn swigluGuFor(st: *const StitchState, tl: *const cuda.thor_lane.Thor, m: usize, w_down: cuda.qmmf.Weight) ?GuKernel {
        const kind = tl.weightActKind(m, w_down) orelse return null;
        return switch (kind) {
            .nvfp4_rht4 => if (st.swiglu_rht4_nvfp4_gu) |f| .{ .f = f, .kind = kind } else null,
            .nvfp4_plain => if (st.swiglu_fp4_nvfp4_gu) |f| .{ .f = f, .kind = kind } else null,
            .mx8 => if (st.swiglu_mxfp8_gu) |f| .{ .f = f, .kind = kind } else null,
            .bf16 => null,
        };
    }

    fn getWeight(st: *const StitchState, w0: cuda.qmmf.Weight, w1: cuda.qmmf.Weight) ?cuda.qmmf.Weight {
        const entry = st.entries.get(.{ .w0_codes = w0.codes, .w1_codes = w1.codes }) orelse return null;
        return entry.weight;
    }
};

var stitch_state: StitchState = .{};

/// Load-time preparation of stitched shared-expert `gate_up` (`2*N x K`, e.g. `1024x2048`) weights and
/// pre-warmed `cuBLASLt` strip buckets (`2048`, `4096`) when `TF_THOR_V15_SHARED_STITCH=1`.
/// Call once at model load from `cuda_thor_lane.zig::attach` while `tl.prequant` is empty so runtime strips
/// never autotune or clobber scratch. Returns the count of prepared stitched pairs (`0` when disabled).
pub fn prepareStitchedLayers(stream: cuda.Stream, tl: *cuda.thor_lane.Thor, layers: anytype) !usize {
    if (!stitchEnabled() or !tl.f1_epiq_on) return 0;
    stitch_state.reset(tl.gpa, @intFromPtr(tl));
    stitch_state.ensureFor(tl);
    if (!stitch_state.hasAnyGuKernel()) {
        std.log.warn("thor shared stitch: {s}=1 requested, but `_gu` SwiGLU kernels are absent in thor_lane fatbin; keeping V14 2-GEMM path", .{stitch_env});
        return 0;
    }
    var kmax: usize = 0;
    var nmax: usize = 0;
    for (layers) |*l| {
        const e = if (l.native_experts) |*ex| ex else continue;
        if (e.split_shared) continue;
        const w0 = e.shared[0].native orelse continue;
        const w1 = e.shared[1].native orelse continue;
        if (!canStitchPair(w0, w1)) continue;
        kmax = @max(kmax, @as(usize, w0.k));
        nmax = @max(nmax, @as(usize, w0.n) * 2);
    }
    if (nmax == 0 or kmax == 0) return 0;

    const d = tl.d;
    const rows = tl.min_rows;
    var tmp_x = try cuda.DeviceBuffer.alloc(d, @max(rows * kmax * 2, 2));
    defer tmp_x.free();
    var tmp_y = try cuda.DeviceBuffer.alloc(d, @max(rows * nmax * 4, 4));
    defer tmp_y.free();
    errdefer stream.synchronize() catch {};
    try d.check(d.api.cuMemsetD8Async(tmp_x.ptr, 0, tmp_x.len, stream.handle), "cuMemsetD8Async(shared_stitch tmp_x)");

    var host_scales: std.ArrayList(u8) = .empty;
    defer host_scales.deinit(tl.gpa);
    var prepared: usize = 0;
    var rescaled_fp4: usize = 0;

    for (layers) |*l| {
        const e = if (l.native_experts) |*ex| ex else continue;
        if (e.split_shared) continue;
        const w0 = e.shared[0].native orelse continue;
        const w1 = e.shared[1].native orelse continue;
        if (!canStitchPair(w0, w1)) continue;

        const c_each = codesBytes(w0);
        const s_each = scalesBytes(w0);
        const r_each = rowScalesBytes(w0);
        const c_tot = c_each * 2;
        const s_off = up256(c_tot);
        const s_tot = s_each * 2;
        const r_off = up256(s_off + s_tot);
        const r_tot = r_each * 2;
        const total_bytes = up256(r_off + r_tot);

        var buf = try cuda.DeviceBuffer.alloc(d, total_bytes);
        errdefer {
            stream.synchronize() catch {};
            buf.free();
        }

        // Packed layout outer dimension is 64-row tile `t = row / 64` (w0.npad == w0.n % 128 == 0).
        try d.check(d.api.cuMemcpyDtoDAsync_v2(buf.ptr, w0.codes, c_each, stream.handle), "cuMemcpyDtoDAsync(stitch codes0)");
        try d.check(d.api.cuMemcpyDtoDAsync_v2(buf.ptr + c_each, w1.codes, c_each, stream.handle), "cuMemcpyDtoDAsync(stitch codes1)");

        var stitched_scale: f32 = w0.scale;
        var scales_for_prepare: ?[]const u8 = null;

        if (s_each > 0) {
            const s_dst = buf.ptr + s_off;
            if (w0.mode == .fp4 and w0.scale != w1.scale) {
                stitched_scale = @max(w0.scale, w1.scale);
                try host_scales.resize(tl.gpa, s_tot);
                try d.check(d.api.cuMemcpyDtoH_v2(host_scales.items.ptr, w0.scales, s_each), "cuMemcpyDtoH(stitch fp4 s0)");
                try d.check(d.api.cuMemcpyDtoH_v2(host_scales.items.ptr + s_each, w1.scales, s_each), "cuMemcpyDtoH(stitch fp4 s1)");
                if (w0.scale != stitched_scale) rescaleFp4ScaleBytes(host_scales.items[0..s_each], w0.scale / stitched_scale);
                if (w1.scale != stitched_scale) rescaleFp4ScaleBytes(host_scales.items[s_each..s_tot], w1.scale / stitched_scale);
                try d.check(d.api.cuMemcpyHtoDAsync_v2(s_dst, host_scales.items.ptr, s_tot, stream.handle), "cuMemcpyHtoDAsync(stitch fp4 scales)");
                try stream.synchronize();
                rescaled_fp4 += 1;
            } else {
                try d.check(d.api.cuMemcpyDtoDAsync_v2(s_dst, w0.scales, s_each, stream.handle), "cuMemcpyDtoDAsync(stitch scales0)");
                try d.check(d.api.cuMemcpyDtoDAsync_v2(s_dst + s_each, w1.scales, s_each, stream.handle), "cuMemcpyDtoDAsync(stitch scales1)");
                if (w0.mode == .mxfp8) {
                    try host_scales.resize(tl.gpa, s_tot);
                    try d.check(d.api.cuMemcpyDtoH_v2(host_scales.items.ptr, w0.scales, s_each), "cuMemcpyDtoH(stitch mx8 s0)");
                    try d.check(d.api.cuMemcpyDtoH_v2(host_scales.items.ptr + s_each, w1.scales, s_each), "cuMemcpyDtoH(stitch mx8 s1)");
                    scales_for_prepare = host_scales.items;
                }
            }
        }

        if (r_each > 0) {
            const r_dst = buf.ptr + r_off;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(r_dst, w0.row_scales, r_each, stream.handle), "cuMemcpyDtoDAsync(stitch rs0)");
            try d.check(d.api.cuMemcpyDtoDAsync_v2(r_dst + r_each, w1.row_scales, r_each, stream.handle), "cuMemcpyDtoDAsync(stitch rs1)");
        }

        const w01: cuda.qmmf.Weight = .{
            .mode = w0.mode,
            .codes = buf.ptr,
            .scales = if (s_each > 0) buf.ptr + s_off else 0,
            .row_scales = if (r_each > 0) buf.ptr + r_off else 0,
            .scale = stitched_scale,
            .n = w0.n * 2,
            .k = w0.k,
            .npad = w0.npad * 2,
            .act = w0.act,
            .sk = 0,
        };

        // Drain async row_scales DtoD copy before tl.prepare -> getOrCacheNvfp4 reads row_scales via cuMemcpyDtoH_v2.
        if (w0.mode == .rht4) try stream.synchronize();

        if (try tl.prepare(stream, w01, scales_for_prepare, tmp_x.ptr, tmp_y.ptr)) {
            if (tl.strip_autotune_on and (w01.n % 8) == 0) {
                _ = tl.prepareStrip(stream, w01, 2048, .bf16) catch false;
                _ = tl.prepareStrip(stream, w01, 4096, .bf16) catch false;
                tl.act_cache.valid = false;
                tl.prequant.clearAll();
            }
            try stitch_state.entries.put(tl.gpa, .{ .w0_codes = w0.codes, .w1_codes = w1.codes }, .{ .buf = buf, .weight = w01 });
            prepared += 1;
        } else {
            try stream.synchronize();
            buf.free();
        }
    }

    try stream.synchronize();
    if (prepared > 0) {
        std.log.info("thor shared stitch ({s}=1): prepared {d} stitched gate_up ({d}x{d}) weights + 2048/4096 cuBLASLt strip buckets (rescaled_fp4={d})", .{
            stitch_env,
            prepared,
            nmax,
            kmax,
            rescaled_fp4,
        });
    }
    return prepared;
}

/// Fused interleaved `[m, 2*width]` SwiGLU + inline RHT4/FP4/MXFP8 quant straight into a disjoint bank of thor_lane scratch.
fn runFusedSharedSwiGLUGu(
    st: *const StitchState,
    tl: *cuda.thor_lane.Thor,
    stream: cuda.Stream,
    gu: u64,
    act_key: u64,
    m: usize,
    width: usize,
    w_down: cuda.qmmf.Weight,
    out: cuda.qmmf.Out,
) !bool {
    if (!tl.f1_epiq_on or (width % 64) != 0 or w_down.k != width) return false;
    if (!tl.takesOut(stream, m, w_down, width, out)) return false;
    const gk = st.swigluGuFor(tl, m, w_down) orelse return false;
    const rp_m = (m + 127) & ~@as(usize, 127);
    switch (gk.kind) {
        .nvfp4_rht4 => {
            const lay = cuda.thor_lane.Nvfp4Layout.actOnly(m, width);
            const off = tl.prequant.findDisjointOffset(lay.total, cuda.thor_lane.scratch_bytes) orelse return false;
            const x_q = tl.scratch.ptr + off + lay.x_q;
            const x_sf = tl.scratch.ptr + off + lay.x_sf;
            const total_warps: usize = (rp_m * (width / 64)) / 4;
            var a: cuda.Args = .{};
            a.add(gu);
            a.add(x_q);
            a.add(x_sf);
            a.add(cuda.thor_lane.nvfp4_act_gs);
            a.add(@as(i32, @intCast(m)));
            a.add(@as(i32, @intCast(width)));
            const blocks = @min((total_warps + 7) / 8, tl.sms * 16);
            try cuda.launch.launch(gk.f, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, stream, &a);
            tl.publishPrequant(stream, act_key, width, m, width, x_q, x_sf, .nvfp4_rht4, 1);
            return true;
        },
        .nvfp4_plain => {
            const lay = cuda.thor_lane.Nvfp4Layout.actOnly(m, width);
            const off = tl.prequant.findDisjointOffset(lay.total, cuda.thor_lane.scratch_bytes) orelse return false;
            const x_q = tl.scratch.ptr + off + lay.x_q;
            const x_sf = tl.scratch.ptr + off + lay.x_sf;
            const total_threads: usize = rp_m * (width / 64) * 8;
            var a: cuda.Args = .{};
            a.add(gu);
            a.add(x_q);
            a.add(x_sf);
            a.add(cuda.thor_lane.nvfp4_act_gs);
            a.add(@as(i32, @intCast(m)));
            a.add(@as(i32, @intCast(width)));
            const blocks = @min((total_threads + 255) / 256, tl.sms * 16);
            try cuda.launch.launch(gk.f, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, stream, &a);
            tl.publishPrequant(stream, act_key, width, m, width, x_q, x_sf, .nvfp4_plain, 1);
            return true;
        },
        .mx8 => {
            const lay = cuda.thor_lane.Mx8Layout.actOnly(m, width);
            const off = tl.prequant.findDisjointOffset(lay.total, cuda.thor_lane.scratch_bytes) orelse return false;
            const x_q = tl.scratch.ptr + off + lay.x_q;
            const x_sf = tl.scratch.ptr + off + lay.x_sf;
            const total_threads: usize = rp_m * (width / 32) * 4;
            var a: cuda.Args = .{};
            a.add(gu);
            a.add(x_q);
            a.add(x_sf);
            a.add(@as(i32, @intCast(m)));
            a.add(@as(i32, @intCast(width)));
            const blocks = @min((total_threads + 255) / 256, tl.sms * 16);
            try cuda.launch.launch(gk.f, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, stream, &a);
            tl.publishPrequant(stream, act_key, width, m, width, x_q, x_sf, .mx8, 1);
            return true;
        },
        .bf16 => return false,
    }
}

/// V17 opt-in prompt async fork onto `s.side.?.stream`: overlaps Shared Expert (`shared_gate` -> `shared_up` ->
/// `runFusedSharedSwiGLU` + L2 discard on dead gate/up -> `shared_down` BF16) concurrently with Routed MoE!
/// Returns null when `TF_THOR_V17_SHARED_ASYNC_DEFER` is OFF or any safety precondition is unmet (exact V16.6 fallback).
pub fn forkPrompt(self: anytype, native: *const mixed.Owned, n: usize) !?PromptSide {
    if (!v17AsyncDeferEnabled() and !v18SharedOverlapEnabled()) return null;
    if (!@hasField(@TypeOf(self.*), "hooks") or !self.hooks.prompt) return null;
    if (native.split_shared or native.world != 1 or native.rank != 0) return null;
    if (native.shared[0].exl3 != null or native.shared[1].exl3 != null or native.shared[2].exl3 != null) return null;
    const x = self.s.side orelse return null;
    const tl = self.k.native_lane.thor orelse return null;
    if (!tl.f1_epiq_on or n < tl.min_rows) return null;
    const thor_pass = @import("cuda_thor_pass.zig");
    const direct = thor_pass.wantsSharedDirect(self, x.stream, native.world, n);
    if (!direct) return null;
    const sh_bf16 = thor_pass.wantsSharedBf16(self, x.stream, native.world, n);
    const width = native.shared_width;
    const w0 = native.shared[0].native orelse return null;
    const w1 = native.shared[1].native orelse return null;
    const w2 = native.shared[2].native orelse return null;
    const out_kind: cuda.qmmf.Out = if (sh_bf16) .bf16 else .f32;
    const v18_strip = if (v18SharedOverlapEnabled()) envSlice(v18_shared_strip_env) else null;
    const v17_strip = envSlice(v17_shared_strip_env);
    const strip = if (v18_strip != null)
        v16SharedStripRowsFrom(v18_strip, envSlice(strip_env), tl.f1_epiq_on, n)
    else if (v17_strip != null)
        v16SharedStripRowsFrom(v17_strip, envSlice(strip_env), tl.f1_epiq_on, n)
    else
        v16SharedStripRowsFrom(envSlice(v16_unchunk_env), envSlice(strip_env), tl.f1_epiq_on, n);
    const min_m = if (strip > 0) @min(n, strip) else 0;
    if (strip == 0 or min_m < tl.min_rows) return null;

    try x.fork.record(self.stream);
    try x.stream.wait(x.fork);

    // Transfer upstream F3 `mlp_hc` pre-quantized `s.mixed` slot from main stream -> side stream (guaranteed visible after wait(x.fork)!).
    const main_h: u64 = if (self.stream.handle) |h| @intFromPtr(h) else 0;
    const side_h: u64 = if (x.stream.handle) |h| @intFromPtr(h) else 0;
    var transferred: [2]bool = .{ false, false };
    for (&tl.prequant.slots, 0..) |*slot, si| {
        if (slot.valid and slot.x == self.s.mixed and slot.stream == main_h) {
            slot.stream = side_h;
            transferred[si] = true;
        }
    }

    tl.setAuxStream(x.stream);
    defer tl.setAuxStream(null);
    const ok_lane = tl.takes(x.stream, min_m, w0, wt.dims) and
        tl.takes(x.stream, min_m, w1, wt.dims) and
        tl.takesOut(x.stream, min_m, w2, width, out_kind) and
        tl.canFuseSharedSwiGLU(min_m, width, w2);
    if (!ok_lane) {
        for (&tl.prequant.slots, 0..) |*slot, si| {
            if (transferred[si] and slot.valid and slot.stream == side_h) slot.stream = main_h;
        }
        return null;
    }

    try runOnStream(self, x.stream, native, n, true);
    try x.join.record(x.stream);
    return .{ .side = x, .sh_bf16 = sh_bf16 };
}

pub fn run(self: anytype, native: *const mixed.Owned, n: usize) !void {
    return runOnStream(self, self.stream, native, n, false);
}

fn runOnStream(self: anytype, st: cuda.Stream, native: *const mixed.Owned, n: usize, v17_discard: bool) !void {
    if (!native.split_shared and native.rank != 0) return;
    if (!native.split_shared and (native.shared[0].exl3 != null or native.shared[1].exl3 != null or native.shared[2].exl3 != null)) {
        return @import("cuda_batch_side.zig").run(self, st, native, n);
    }
    const s = self.s;
    const dims = wt.dims;
    const glue = self.tri.own orelse return error.NativeGlueRequired;
    const width = if (native.split_shared) native.shared_width / 2 else native.shared_width;
    const w0 = native.shared[0].native.?;
    const w1 = native.shared[1].native.?;
    if (!native.split_shared) {
        if (self.k.native_lane.thor) |tl| {
            if (tl.f1_epiq_on) {
                const thor_pass = @import("cuda_thor_pass.zig");
                const w2 = native.shared[2].native.?;
                const direct = thor_pass.wantsSharedDirect(self, st, native.world, n);
                const sh_bf16 = direct and thor_pass.wantsSharedBf16(self, st, native.world, n);
                const out_kind: cuda.qmmf.Out = if (sh_bf16) .bf16 else .f32;
                const out_stride: usize = dims * (if (sh_bf16) @as(usize, 2) else 4);
                const v18_strip = if (v17_discard and v18SharedOverlapEnabled()) envSlice(v18_shared_strip_env) else null;
                const v17_strip = if (v17_discard) envSlice(v17_shared_strip_env) else null;
                const strip = if (v18_strip != null)
                    v16SharedStripRowsFrom(v18_strip, envSlice(strip_env), tl.f1_epiq_on, n)
                else if (v17_strip != null)
                    v16SharedStripRowsFrom(v17_strip, envSlice(strip_env), tl.f1_epiq_on, n)
                else
                    v16SharedStripRowsFrom(envSlice(v16_unchunk_env), envSlice(strip_env), tl.f1_epiq_on, n);
                const min_m = if (strip > 0) @min(n, strip) else 0;
                if (direct and strip > 0 and n >= tl.min_rows and
                    tl.takes(st, min_m, w0, dims) and
                    tl.takes(st, min_m, w1, dims) and
                    tl.takesOut(st, min_m, w2, width, out_kind) and
                    tl.canFuseSharedSwiGLU(min_m, width, w2))
                {
                    if (stitchEnabled()) {
                        stitch_state.ensureFor(tl);
                        if (stitch_state.getWeight(w0, w1)) |w01| {
                            const s_cap: usize = if (comptime @hasField(@TypeOf(s.*), "cap")) s.cap else 0;
                            const half_cap = (s_cap / 2) & ~@as(usize, 127);
                            const eff_strip = @min(strip, half_cap);
                            const st_min_m = if (eff_strip > 0) @min(n, eff_strip) else 0;
                            const st_max_m = maxStripHeight(n, eff_strip, tl.min_rows);
                            if (eff_strip >= tl.min_rows and st_max_m * 2 <= s_cap and
                                tl.takes(st, st_min_m, w01, dims) and
                                stitch_state.swigluGuFor(tl, st_min_m, w2) != null)
                            {
                                thor_pass.setSharedBf16(self, false);
                                var r0: usize = 0;
                                while (r0 < n) {
                                    const m = stripHeightFor(n - r0, eff_strip, tl.min_rows);
                                    const x_s = s.mixed + r0 * dims * 2;
                                    const y_s = s.shared_out + r0 * out_stride;
                                    try tl.runStrip(st, x_s, dims, m, w01, s.shared_gate, .bf16);
                                    const fused_ok = try runFusedSharedSwiGLUGu(&stitch_state, tl, st, s.shared_gate, s.shared_act, m, width, w2, out_kind);
                                    if (!fused_ok) {
                                        try tl.runStrip(st, x_s, dims, m, w0, s.shared_gate, .bf16);
                                        try tl.runStrip(st, x_s, dims, m, w1, s.shared_up, .bf16);
                                        try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, m, width);
                                    } else if (v17_discard and (!v18SharedOverlapEnabled() or m * width * 4 <= 24 << 20)) {
                                        if (self.k.thor) |*th| th.discardL2(st, s.shared_gate, m * width * 4) catch {};
                                    }
                                    try tl.runStrip(st, s.shared_act, width, m, w2, y_s, out_kind);
                                    r0 += m;
                                }
                                for (&tl.prequant.slots) |*slot| {
                                    if (slot.valid and slot.x == s.mixed) slot.clear();
                                }
                                if (comptime @hasField(@TypeOf(self.*), "shared_direct")) self.shared_direct = true;
                                thor_pass.setSharedBf16(self, sh_bf16);
                                return;
                            }
                        }
                    }

                    thor_pass.setSharedBf16(self, false);
                    var r0: usize = 0;
                    while (r0 < n) {
                        const m = stripHeightFor(n - r0, strip, tl.min_rows);
                        const x_s = s.mixed + r0 * dims * 2;
                        const y_s = s.shared_out + r0 * out_stride;
                        try tl.runStrip(st, x_s, dims, m, w0, s.shared_gate, .bf16);
                        try tl.runStrip(st, x_s, dims, m, w1, s.shared_up, .bf16);
                        const fused_ok = try tl.runFusedSharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, m, width, w2, out_kind);
                        if (!fused_ok) try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, m, width);
                        if (v17_discard and (!v18SharedOverlapEnabled() or m * width * 4 <= 24 << 20)) {
                            if (self.k.thor) |*th| {
                                th.discardL2(st, s.shared_gate, m * width * 2) catch {};
                                th.discardL2(st, s.shared_up, m * width * 2) catch {};
                            }
                        }
                        try tl.runStrip(st, s.shared_act, width, m, w2, y_s, out_kind);
                        r0 += m;
                    }
                    if (comptime @hasField(@TypeOf(self.*), "shared_direct")) self.shared_direct = true;
                    thor_pass.setSharedBf16(self, sh_bf16);
                    return;
                }
            }
        }
    }
    if (!native.split_shared and cuda.qmmf_rht4.pairEligible(self.k.native_lane, n, w0, w1)) {
        try cuda.qmmf_rht4.matmulPair(self.k.native_lane, st, s.mixed, dims, n, w0, s.shared_gate, w1, s.shared_up);
    } else {
        try self.k.native_lane.matmul(st, s.mixed, dims, n, w0, s.shared_gate, s.native_part);
        try self.k.native_lane.matmul(st, s.mixed, dims, n, w1, s.shared_up, s.native_part);
    }
    if (!native.split_shared) {
        if (self.k.native_lane.thor) |tl| {
            if (tl.f1_epiq_on) {
                const thor_pass = @import("cuda_thor_pass.zig");
                const w2 = native.shared[2].native.?;
                const direct = thor_pass.wantsSharedDirect(self, st, native.world, n);
                const sh_bf16 = direct and thor_pass.wantsSharedBf16(self, st, native.world, n);
                const out_kind: cuda.qmmf.Out = if (sh_bf16) .bf16 else .f32;
                if (direct and try tl.runFusedSharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, width, w2, out_kind)) {
                    return @import("cuda_batch_side.zig").down(self, st, s.shared_act, native, n);
                }
            }
        }
    }
    try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, width);
    var input = s.shared_act;
    if (native.split_shared) {
        const c = self.m.collective orelse return error.TensorParallelUnavailable;
        try c.gather(st, input, s.rank_gather, n * width);
        if (n > 1) for (0..2) |rank| try ops.copyCols(self.k, st, s.rank_gather + rank * n * width * 2, width, s.rank_input + rank * width * 2, native.shared_width, width, n);
        input = if (n == 1) s.rank_gather else s.rank_input;
    }
    if (!native.split_shared) return @import("cuda_batch_side.zig").down(self, st, input, native, n);
    try self.k.native_lane.matmulF32(st, input, native.shared_width, n, native.shared[2].native.?, s.shared_out, s.native_part);
    try ops.copyCols(self.k, st, s.shared_out, dims, s.y + (s.slots - 1) * dims * 4 + native.rank * dims * 2, s.slots * dims * 2, dims, n);
}

test "V13-F1 shared-expert L2-hot strip policy and tail absorption" {
    try std.testing.expectEqual(@as(usize, 0), sharedStripRowsFrom(null, false));
    try std.testing.expectEqual(@as(usize, 0), sharedStripRowsFrom("4096", false));
    try std.testing.expectEqual(@as(usize, 4096), sharedStripRowsFrom(null, true));
    try std.testing.expectEqual(@as(usize, 0), sharedStripRowsFrom("0", true));
    try std.testing.expectEqual(@as(usize, 0), sharedStripRowsFrom("off", true));
    try std.testing.expectEqual(@as(usize, 1024), sharedStripRowsFrom("512", true));
    try std.testing.expectEqual(@as(usize, 2048), sharedStripRowsFrom("2100", true));

    // Exact 32K -> 8x4096 strips.
    try std.testing.expectEqual(@as(usize, 4096), stripHeightFor(32768, 4096, 512));
    try std.testing.expectEqual(@as(usize, 4096), stripHeightFor(8192, 4096, 512));
    // 28500 -> 6x4096 + 3924 (each strip >= 512).
    var rem: usize = 28500;
    var strips: usize = 0;
    while (rem > 0) {
        const m = stripHeightFor(rem, 4096, 512);
        try std.testing.expect(m >= 512 and m <= 4096 + 511);
        rem -= m;
        strips += 1;
    }
    try std.testing.expectEqual(@as(usize, 7), strips);
    // 8500 -> 4096 + 4404 (absorbs 308 < 512 tail so thor_lane never falls back).
    try std.testing.expectEqual(@as(usize, 4096), stripHeightFor(8500, 4096, 512));
    try std.testing.expectEqual(@as(usize, 4404), stripHeightFor(8500 - 4096, 4096, 512));
    // 2048 & 4096 single-strip prompts hit Path A runStrip buckets directly (2048, 4096); 6000 splits cleanly into 4096 + 1904.
    try std.testing.expectEqual(@as(usize, 2048), stripHeightFor(2048, 4096, 513));
    try std.testing.expectEqual(@as(usize, 4096), stripHeightFor(4096, 4096, 513));
    try std.testing.expectEqual(@as(usize, 4096), stripHeightFor(6000, 4096, 513));
    try std.testing.expectEqual(@as(usize, 1904), stripHeightFor(6000 - 4096, 4096, 513));
}

test "V15-P5 stitched shared gate_up policy, byte sizes, and max strip height" {
    try std.testing.expect(!stitchEnabledFrom(null));
    try std.testing.expect(!stitchEnabledFrom("0"));
    try std.testing.expect(!stitchEnabledFrom("off"));
    try std.testing.expect(!stitchEnabledFrom("false"));
    try std.testing.expect(stitchEnabledFrom("1"));
    try std.testing.expect(stitchEnabledFrom("true"));
    try std.testing.expect(stitchEnabledFrom("ON"));

    const rht_g: cuda.qmmf.Weight = .{ .mode = .rht4, .codes = 0x1000, .scales = 0x2000, .row_scales = 0x3000, .scale = 1.0, .n = 512, .k = 2048, .npad = 512 };
    const rht_u: cuda.qmmf.Weight = .{ .mode = .rht4, .codes = 0x4000, .scales = 0x5000, .row_scales = 0x6000, .scale = 1.0, .n = 512, .k = 2048, .npad = 512 };
    try std.testing.expect(canStitchPair(rht_g, rht_u));
    try std.testing.expectEqual(@as(usize, 512 * 1024), codesBytes(rht_g));
    try std.testing.expectEqual(@as(usize, 512 * 128), scalesBytes(rht_g));
    try std.testing.expectEqual(@as(usize, 512 * 4), rowScalesBytes(rht_g));

    // Reject duplicate codes, mismatched mode, unaligned N, padded npad != n, or missing row_scales.
    try std.testing.expect(!canStitchPair(rht_g, rht_g));
    var bad = rht_u;
    bad.mode = .mxfp8;
    try std.testing.expect(!canStitchPair(rht_g, bad));
    bad = rht_u;
    bad.npad = 576;
    try std.testing.expect(!canStitchPair(rht_g, bad));
    bad = rht_u;
    bad.row_scales = 0;
    try std.testing.expect(!canStitchPair(rht_g, bad));
    bad = rht_u;
    bad.scale = 1.5;
    try std.testing.expect(!canStitchPair(rht_g, bad));

    // Plain .fp4 permits scale ratio <= 4.0 (rescaled at load) and rejects > 4.0.
    const fp4_g: cuda.qmmf.Weight = .{ .mode = .fp4, .codes = 0x1000, .scales = 0x2000, .scale = 0.25, .n = 512, .k = 2048, .npad = 512 };
    var fp4_u: cuda.qmmf.Weight = .{ .mode = .fp4, .codes = 0x4000, .scales = 0x5000, .scale = 0.5, .n = 512, .k = 2048, .npad = 512 };
    try std.testing.expect(canStitchPair(fp4_g, fp4_u));
    fp4_u.scale = 1.25; // ratio = 5.0 > 4.0
    try std.testing.expect(!canStitchPair(fp4_g, fp4_u));

    // Verify O(1) maxStripHeight matches iterative stripHeightFor across edge cases.
    const cases = [_]struct { n: usize, strip: usize, min_r: usize }{
        .{ .n = 32768, .strip = 4096, .min_r = 513 },
        .{ .n = 28500, .strip = 4096, .min_r = 512 },
        .{ .n = 8500, .strip = 4096, .min_r = 512 },
        .{ .n = 6000, .strip = 4096, .min_r = 513 },
        .{ .n = 4096, .strip = 4096, .min_r = 513 },
        .{ .n = 2500, .strip = 2048, .min_r = 513 },
        .{ .n = 2048, .strip = 4096, .min_r = 513 },
    };
    for (cases) |c| {
        var r = c.n;
        var iter_max: usize = 0;
        while (r > 0) {
            const m = stripHeightFor(r, c.strip, c.min_r);
            iter_max = @max(iter_max, m);
            r -= m;
        }
        try std.testing.expectEqual(iter_max, maxStripHeight(c.n, c.strip, c.min_r));
    }
}

test "V16 shared-expert un-chunking policy preserves default V15.1 and un-chunks 32K to 1 pass" {
    const t = std.testing;
    // Default OFF / falsy -> byte-identical V15.1 4096-row strips (or legacy TF_THOR_V13_SHARED_STRIP when set).
    try t.expectEqual(@as(usize, 4096), v16SharedStripRowsFrom(null, null, true, 32576));
    try t.expectEqual(@as(usize, 4096), v16SharedStripRowsFrom("0", null, true, 32576));
    try t.expectEqual(@as(usize, 4096), v16SharedStripRowsFrom("off", null, true, 32576));
    try t.expectEqual(@as(usize, 4096), v16SharedStripRowsFrom("false", null, true, 32576));
    try t.expectEqual(@as(usize, 2048), v16SharedStripRowsFrom(null, "2048", true, 32576));
    try t.expectEqual(@as(usize, 2048), v16SharedStripRowsFrom("0", "2048", true, 32576));
    try t.expectEqual(@as(usize, 0), v16SharedStripRowsFrom("0", "0", true, 32576));
    try t.expectEqual(@as(usize, 0), v16SharedStripRowsFrom("1", null, false, 32576));
    // Enabled TF_THOR_V16_SHARED_UNCHUNK cleanly takes precedence over legacy TF_THOR_V13_SHARED_STRIP!
    try t.expectEqual(@as(usize, 32576), v16SharedStripRowsFrom("1", "4096", true, 32576));
    try t.expectEqual(@as(usize, 32576), v16SharedStripRowsFrom("1", "2048", true, 32576));
    try t.expectEqual(@as(usize, 32576), v16SharedStripRowsFrom("1", "0", true, 32576));
    try t.expectEqual(@as(usize, 16384), v16SharedStripRowsFrom("16384", "4096", true, 32576));
    // V16 opt-in =1/true/full -> single-pass full n (32576 -> 1 strip, 40L -> 160 launches vs 1,280).
    const s32k = v16SharedStripRowsFrom("1", null, true, 32576);
    try t.expectEqual(@as(usize, 32576), s32k);
    try t.expectEqual(@as(usize, 32576), stripHeightFor(32576, s32k, 512));
    try t.expectEqual(@as(usize, 32576), v16SharedStripRowsFrom("full", null, true, 32576));
    // Numeric chunk override (e.g. 16384 -> 2 chunks on 32K).
    const s16k = v16SharedStripRowsFrom("16384", null, true, 32576);
    try t.expectEqual(@as(usize, 16384), s16k);
    try t.expectEqual(@as(usize, 16384), stripHeightFor(32576, s16k, 512));
    try t.expectEqual(@as(usize, 16192), stripHeightFor(32576 - 16384, s16k, 512));
}

test "V17 TF_THOR_V17_SHARED_ASYNC_DEFER strict default-OFF invariance" {
    try std.testing.expect(!v17AsyncDeferEnabledFrom(null));
    try std.testing.expect(!v17AsyncDeferEnabledFrom("0"));
    try std.testing.expect(!v17AsyncDeferEnabledFrom("false"));
    try std.testing.expect(v17AsyncDeferEnabledFrom("1"));
    try std.testing.expect(v17AsyncDeferEnabledFrom("true"));
}

test "V18 shared L2-hot overlap opt-in default-OFF invariance" {
    const t = std.testing;
    try t.expect(!v18SharedOverlapEnabledFrom(null));
    try t.expect(!v18SharedOverlapEnabledFrom("0"));
    try t.expect(v18SharedOverlapEnabledFrom("1"));
}
