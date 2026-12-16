//! The two-stage language head for verify windows (flashnext_head2.cuh): Stage-1 ranks the vocabulary (native sm_110a
//! OCP MXFP8 via cublasLtMatmul on Thor, or affine4 Q4 fallback), then the BF16 head scores (with its own bits) only the
//! columns its error bound cannot rule out.
//!
//! A row that needs its argmax (greedy; or top_k <= 64 for fn_row_topk draws) gets either a direct [rows, 4] fp32
//! reduction via fn_head2_best (when greedy & best_out != 0) or a scores row whose kept columns hold the BF16 head's
//! exact values and every other column -inf: fn_row_best and fn_row_topk read the same answer from it as full BF16.
//!
//! TF_FLASHNEXT_HEAD_TWOSTAGE=0 turns it off (the full BF16 head for every pass). TF_THOR_HEAD2_MXFP8=0 forces affine4
//! Stage-1 on Thor. TF_FLASHNEXT_HEAD2_STATS=1 prints kept-column counts; TF_FLASHNEXT_HEAD2_CHECK=1 checks exact match.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const affine = @import("cuda_draft_affine.zig");
const bf16_mx = @import("cuda_bf16_mxfp8.zig");
const head2_topk = @import("cuda_head2_topk.zig");
const mtp_draw = @import("cuda_mtp_draw.zig");
const lt_ = cuda.cublaslt;

const vocab = wt.vocab;
const dims = wt.dims;
const Q4 = wt.Q4;

/// Rows a fast pass takes at most (a shared verify pass: mtp.round_rows).
pub const max_rows: usize = 512;
/// Stage-2 exact kernel (fn_head2_exact_ex / fn_head2_seed_k1 / fn_head2_best) handles up to 256 rows per launch.
const stage2_chunk: usize = 256;
/// The widest top_k it serves (cuda_mtp_draw.topk_max).
pub const max_k: usize = 64;
/// Kept columns a row holds; more: the row is scored in full.
pub const cap: usize = 16384;

fn envOn(name: [*:0]const u8, default: bool) bool {
    const v = std.c.getenv(name) orelse return default;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// On by default; TF_FLASHNEXT_HEAD_TWOSTAGE=0: off.
pub fn enabled() bool {
    return envOn("TF_FLASHNEXT_HEAD_TWOSTAGE", true);
}

/// Opt-in Tiered 3-bit Hot / 1.008-bit Cold Had-32 lm_head + Exact BF16 Top-128 refinement (TF_THOR_HEAD1B=1).
pub fn head1bEnabled() bool {
    return envOn("TF_THOR_HEAD1B", false);
}

/// Fast Head2 eligibility: head_k == 0 (flashnext-score-35b / logprobs / masks) and head_k > max_k ALWAYS stay on exact BF16 projectHead.
pub fn fastHeadEligible(head_k: u8, has_collective: bool, head_n: usize, n: usize) bool {
    return head_k >= 1 and head_k <= max_k and !has_collective and head_n == vocab and n >= 1 and n <= max_rows;
}

/// Sampled top_k <= 64 draws on the two-stage head too: auto-on when Head1b, MXFP8 Stage-1 or high-precision Stage-1 loaded on cc 11.0,
/// else off unless TF_FLASHNEXT_HEAD2_TOPK=1; TF_FLASHNEXT_HEAD2_TOPK=0 always disables.
pub fn topkOn() bool {
    if (std.c.getenv("TF_FLASHNEXT_HEAD2_TOPK")) |v| return !std.mem.eql(u8, std.mem.span(v), "0");
    return if (current) |h2| (h2.head1b != null or h2.mx8 != null or h2.topk_stage1 != null) else false;
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// Device counters: [0] rows, [1] kept columns, [2] flagged rows, [3] passes, [4] checked rows that differ.
const n_stats = 8;

inline fn sfSwizzleOff(row: usize, col: usize, cp: usize) usize {
    return ((((row >> 7) * (cp >> 2) + (col >> 2)) << 9) +
        ((row & 31) << 4) + (((row >> 5) & 3) << 2) + (col & 3));
}

pub const Mx8Stage1 = struct {
    const grp = cuda.mxfp8.group; // 32
    const rp_v = (vocab + 127) & ~@as(usize, 127);
    const rp_m = (max_rows + 127) & ~@as(usize, 127);
    const k32 = dims / grp;
    const cp = (k32 + 3) & ~@as(usize, 3);
    const ws_bytes: usize = 4 << 20;

    const Plan = struct {
        b: lt_.Layout = null,
        c: lt_.Layout = null,
        algo: lt_.Algo = undefined,
        ws: usize = 0,
    };

    lt: lt_.Library,
    handle: lt_.Handle = null,
    desc: lt_.MatmulDesc = null,
    a: lt_.Layout = null,
    pref: lt_.Preference = null,
    w_q: cuda.DeviceBuffer, // [vocab, dims] e4m3
    w_sf: cuda.DeviceBuffer, // [rp_v * cp] ue8m0 swizzled 128x4
    x_q: cuda.DeviceBuffer, // [rp_m, dims] e4m3
    x_sf: cuda.DeviceBuffer, // [rp_m * cp] ue8m0 swizzled 128x4
    en: cuda.DeviceBuffer, // [max_rows] fp32
    c_e: cuda.DeviceBuffer, // [vocab] fp32
    c_w: cuda.DeviceBuffer, // [vocab] fp32
    ws: cuda.DeviceBuffer, // 4 MiB workspace
    quant_fn: cuda.Function,
    mutex: std.atomic.Mutex = .unlocked,
    plans: [max_rows + 1]?Plan = @splat(null),

    pub fn load(gpa: std.mem.Allocator, driver: *const cuda.Driver, mtp_mod: cuda.Module, bytes: []const u8) !?*Mx8Stage1 {
        if (!envOn("TF_THOR_HEAD2_MXFP8", true)) return null;
        if ((driver.currentCapability() catch 0) != 110 or dims % 128 != 0) return null;
        var lt = lt_.Library.open() catch return null;
        errdefer lt.close();
        const quant_fn = mtp_mod.function("fn_head2_quant_mx8") catch {
            lt.close();
            return null;
        };

        const codes = try gpa.alloc(u8, vocab * dims);
        defer gpa.free(codes);
        const sf = try gpa.alloc(u8, rp_v * cp);
        defer gpa.free(sf);
        @memset(sf, 127);
        const c_e_host = try gpa.alloc(f32, vocab);
        defer gpa.free(c_e_host);
        const c_w_host = try gpa.alloc(f32, vocab);
        defer gpa.free(c_w_host);

        const Work = struct {
            bytes: []const u8,
            codes: []u8,
            sf: []u8,
            c_e: []f32,
            c_w: []f32,
            r0: usize,
            r1: usize,
            failed: bool = false,
            fn run(wk: *@This()) void {
                for (wk.r0..wk.r1) |i| {
                    if (!mx8RowBound(wk.bytes, wk.codes, wk.sf, wk.c_e, wk.c_w, i)) {
                        wk.failed = true;
                        return;
                    }
                }
            }
        };
        const threads = 16;
        var works: [threads]Work = undefined;
        var handles: [threads]?std.Thread = @splat(null);
        for (&works, &handles, 0..) |*w, *h, t| {
            w.* = .{ .bytes = bytes, .codes = codes, .sf = sf, .c_e = c_e_host, .c_w = c_w_host, .r0 = vocab * t / threads, .r1 = vocab * (t + 1) / threads };
            h.* = std.Thread.spawn(.{}, Work.run, .{w}) catch blk: {
                w.run();
                break :blk null;
            };
        }
        for (handles) |h| if (h) |th| th.join();
        for (works) |w| if (w.failed) return error.UnexpectedTensor;

        var w_q = try cuda.DeviceBuffer.fromHost(driver, codes);
        errdefer w_q.free();
        var w_sf = try cuda.DeviceBuffer.fromHost(driver, sf);
        errdefer w_sf.free();
        var x_q = try cuda.DeviceBuffer.alloc(driver, rp_m * dims);
        errdefer x_q.free();
        var x_sf = try cuda.DeviceBuffer.alloc(driver, rp_m * cp);
        errdefer x_sf.free();
        var en = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        errdefer en.free();
        var c_e = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(c_e_host));
        errdefer c_e.free();
        var c_w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(c_w_host));
        errdefer c_w.free();
        var ws = try cuda.DeviceBuffer.alloc(driver, ws_bytes);
        errdefer ws.free();

        const api = lt.api;
        var handle: lt_.Handle = null;
        try lt.check(api.cublasLtCreate(&handle), "cublasLtCreate");
        errdefer _ = api.cublasLtDestroy(handle);
        var desc: lt_.MatmulDesc = null;
        try lt.check(api.cublasLtMatmulDescCreate(&desc, lt_.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(desc);
        const ta: c_int = @backingInt(lt_.Op.t);
        const tb: c_int = @backingInt(lt_.Op.n);
        const sm: c_int = lt_.scale_vec32_ue8m0;
        try lt.check(api.cublasLtMatmulDescSetAttribute(desc, lt_.desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try lt.check(api.cublasLtMatmulDescSetAttribute(desc, lt_.desc_transb, &tb, @sizeOf(c_int)), "set transb");
        try lt.check(api.cublasLtMatmulDescSetAttribute(desc, lt_.desc_a_scale_mode, &sm, @sizeOf(c_int)), "set a scale mode");
        try lt.check(api.cublasLtMatmulDescSetAttribute(desc, lt_.desc_b_scale_mode, &sm, @sizeOf(c_int)), "set b scale mode");
        try lt.check(api.cublasLtMatmulDescSetAttribute(desc, lt_.desc_a_scale_pointer, &w_sf.ptr, @sizeOf(u64)), "set a scale ptr");
        try lt.check(api.cublasLtMatmulDescSetAttribute(desc, lt_.desc_b_scale_pointer, &x_sf.ptr, @sizeOf(u64)), "set b scale ptr");
        var a_lay: lt_.Layout = null;
        try lt.check(api.cublasLtMatrixLayoutCreate(&a_lay, .e4m3, dims, vocab, @intCast(dims)), "layout W(e4m3)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(a_lay);
        var pref: lt_.Preference = null;
        try lt.check(api.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
        errdefer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = ws_bytes;
        try lt.check(api.cublasLtMatmulPreferenceSetAttribute(pref, lt_.pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");

        const st1 = try gpa.create(Mx8Stage1);
        st1.* = .{
            .lt = lt,
            .handle = handle,
            .desc = desc,
            .a = a_lay,
            .pref = pref,
            .w_q = w_q,
            .w_sf = w_sf,
            .x_q = x_q,
            .x_sf = x_sf,
            .en = en,
            .c_e = c_e,
            .c_w = c_w,
            .ws = ws,
            .quant_fn = quant_fn,
        };
        std.log.info("flashnext(thor): Head2 Stage-1 native MXFP8 tcgen05 active ({d} MB E4M3+UE8M0; TF_THOR_HEAD2_MXFP8=0: off)", .{(w_q.len + w_sf.len + c_e.len + c_w.len) >> 20});
        return st1;
    }

    pub fn free(st1: *Mx8Stage1, gpa: std.mem.Allocator) void {
        const api = st1.lt.api;
        for (&st1.plans) |*mp| {
            if (mp.*) |p| {
                if (p.c != null) _ = api.cublasLtMatrixLayoutDestroy(p.c);
                if (p.b != null) _ = api.cublasLtMatrixLayoutDestroy(p.b);
            }
        }
        if (st1.pref != null) _ = api.cublasLtMatmulPreferenceDestroy(st1.pref);
        if (st1.a != null) _ = api.cublasLtMatrixLayoutDestroy(st1.a);
        if (st1.desc != null) _ = api.cublasLtMatmulDescDestroy(st1.desc);
        if (st1.handle != null) _ = api.cublasLtDestroy(st1.handle);
        st1.lt.close();
        st1.ws.free();
        st1.c_w.free();
        st1.c_e.free();
        st1.en.free();
        st1.x_sf.free();
        st1.x_q.free();
        st1.w_sf.free();
        st1.w_q.free();
        gpa.destroy(st1);
    }

    fn planFor(st1: *Mx8Stage1, m: usize) !Plan {
        if (st1.plans[m]) |p| return p;
        while (!st1.mutex.tryLock()) std.atomic.spinLoopHint();
        defer st1.mutex.unlock();
        if (st1.plans[m]) |p| return p;
        const api = st1.lt.api;
        var b_lay: lt_.Layout = null;
        try st1.lt.check(api.cublasLtMatrixLayoutCreate(&b_lay, .e4m3, dims, m, @intCast(dims)), "layout X(e4m3)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(b_lay);
        var c_lay: lt_.Layout = null;
        try st1.lt.check(api.cublasLtMatrixLayoutCreate(&c_lay, .bf16, vocab, m, @intCast(vocab)), "layout D(bf16)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(c_lay);
        var found: [2]lt_.Heuristic = undefined;
        var count: c_int = 0;
        try st1.lt.check(api.cublasLtMatmulAlgoGetHeuristic(st1.handle, st1.desc, st1.a, b_lay, c_lay, c_lay, st1.pref, 2, &found, &count), "cublasLtMatmulAlgoGetHeuristic(head2)");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        const pick = if (count > 1 and found[1].state == 0 and found[1].workspace_size <= ws_bytes and m >= 64) found[1] else found[0];
        const p: Plan = .{ .b = b_lay, .c = c_lay, .algo = pick.algo, .ws = pick.workspace_size };
        st1.plans[m] = p;
        return p;
    }

    pub fn project(st1: *Mx8Stage1, st: cuda.Stream, x: u64, out: u64, hn: u64, count_buf: u64, flag_buf: u64, n: usize) !void {
        const rp = (n + 127) & ~@as(usize, 127);
        {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(st1.x_q.ptr);
            a.add(st1.x_sf.ptr);
            a.add(hn);
            a.add(st1.en.ptr);
            a.add(count_buf);
            a.add(flag_buf);
            a.add(cint(n));
            a.add(cint(dims));
            a.add(cint(dims));
            try cuda.launch.launch(st1.quant_fn, .{ .grid = .{ .x = @intCast(rp) }, .block = .{ .x = 256 } }, st, &a);
        }
        const p = try st1.planFor(n);
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        try st1.lt.check(
            st1.lt.api.cublasLtMatmul(st1.handle, st1.desc, &one, st1.w_q.ptr, st1.a, st1.x_q.ptr, p.b, &zero, out, p.c, out, p.c, &p.algo, st1.ws.ptr, p.ws, st.handle),
            "cublasLtMatmul(head2_mx8)",
        );
    }
};

pub const pinned_tool_tokens = [_]i32{
    1, 11, 14, 25, 27, 28, 29, 58, 60, 90, 92,
    198, 271, 510, 1628, 15229, 15449, 15704, 79114,
    248058, 248059, 248068, 248069,
};

pub const VocabPartition = struct {
    hot_ids: []i32,
    cold_ids: []i32,
    row_slot: []i32,
    hot_total: usize,
    cold_total: usize,

    pub fn deinit(p: *VocabPartition, gpa: std.mem.Allocator) void {
        gpa.free(p.hot_ids);
        gpa.free(p.cold_ids);
        gpa.free(p.row_slot);
    }
};

/// Partition `total_vocab` (multiple of 128) into 3-bit Hot Tier (custom hot IDs or 0..32767 + pinned tool/XML IDs + last 384 special tokens,
/// padded to multiple of 128 and interleaved across tiles) and 1.008-bit Cold Tier. Every token ID appears exactly once.
pub fn buildVocabPartition(gpa: std.mem.Allocator, total_vocab: usize, custom_hot: ?[]const i32) !VocabPartition {
    if (total_vocab < 128 or total_vocab % 128 != 0) return error.UnexpectedTensor;
    const is_hot = try gpa.alloc(u8, total_vocab);
    defer gpa.free(is_hot);
    @memset(is_hot, 0);

    var hot_ordered: std.ArrayList(i32) = .empty;
    defer hot_ordered.deinit(gpa);
    try hot_ordered.ensureTotalCapacity(gpa, @min(total_vocab, 34000));

    if (custom_hot) |ids| {
        if (ids.len > 0) {
            for (ids) |gid| {
                if (gid >= 0 and @as(usize, @intCast(gid)) < total_vocab) {
                    const u: usize = @intCast(gid);
                    if (is_hot[u] == 0) {
                        is_hot[u] = 1;
                        try hot_ordered.append(gpa, gid);
                    }
                }
            }
        }
    }
    if (hot_ordered.items.len == 0) {
        const base_hot = @min(@as(usize, 32768), total_vocab);
        for (0..base_hot) |u| {
            is_hot[u] = 1;
            try hot_ordered.append(gpa, @intCast(u));
        }
    }
    for (pinned_tool_tokens) |gid| {
        if (gid >= 0 and @as(usize, @intCast(gid)) < total_vocab) {
            const u: usize = @intCast(gid);
            if (is_hot[u] == 0) {
                is_hot[u] = 1;
                try hot_ordered.append(gpa, gid);
            }
        }
    }
    const tail_n = @min(@as(usize, 384), total_vocab);
    for (total_vocab - tail_n..total_vocab) |u| {
        if (is_hot[u] == 0) {
            is_hot[u] = 1;
            try hot_ordered.append(gpa, @intCast(u));
        }
    }
    const pad_target = @min(total_vocab, @max(@as(usize, 128), std.mem.alignForward(usize, hot_ordered.items.len, 128)));
    for (0..total_vocab) |u| {
        if (hot_ordered.items.len >= pad_target) break;
        if (is_hot[u] == 0) {
            is_hot[u] = 1;
            try hot_ordered.append(gpa, @intCast(u));
        }
    }

    const hot_total = hot_ordered.items.len;
    const cold_total = total_vocab - hot_total;
    const hot_ids = try gpa.alloc(i32, hot_total);
    errdefer gpa.free(hot_ids);
    const cold_ids = try gpa.alloc(i32, cold_total);
    errdefer gpa.free(cold_ids);
    const row_slot = try gpa.alloc(i32, total_vocab);
    errdefer gpa.free(row_slot);

    const hot_tiles = hot_total / 128;
    for (hot_ordered.items, 0..) |gid, idx| {
        const dst = (idx % hot_tiles) * 128 + (idx / hot_tiles);
        hot_ids[dst] = gid;
        row_slot[@intCast(gid)] = -@as(i32, @intCast(dst)) - 1;
    }
    var ci: usize = 0;
    for (0..total_vocab) |u| {
        if (is_hot[u] == 0) {
            cold_ids[ci] = @intCast(u);
            row_slot[u] = @intCast(ci);
            ci += 1;
        }
    }
    std.debug.assert(ci == cold_total);
    return .{
        .hot_ids = hot_ids,
        .cold_ids = cold_ids,
        .row_slot = row_slot,
        .hot_total = hot_total,
        .cold_total = cold_total,
    };
}

const c_stdio = struct {
    const FILE = opaque {};
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fclose(stream: *FILE) c_int;
    extern "c" fn fseek(stream: *FILE, offset: c_long, whence: c_int) c_int;
    extern "c" fn ftell(stream: *FILE) c_long;
    extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *FILE) usize;
    const seek_set: c_int = 0;
    const seek_end: c_int = 2;
};

fn loadHotVocabFile(gpa: std.mem.Allocator) ?[]i32 {
    const raw_env = std.c.getenv("TF_THOR_HEAD1B_HOT_VOCAB") orelse return null;
    const path = std.mem.span(raw_env);
    if (path.len == 0) return null;
    const fp = c_stdio.fopen(raw_env, "rb") orelse {
        std.log.warn("flashnext(thor): TF_THOR_HEAD1B_HOT_VOCAB not readable: {s} (using default 0..32767 + special tokens)", .{path});
        return null;
    };
    defer _ = c_stdio.fclose(fp);
    if (c_stdio.fseek(fp, 0, c_stdio.seek_end) != 0) return null;
    const sz_long = c_stdio.ftell(fp);
    if (sz_long < 4 or @rem(sz_long, 4) != 0 or sz_long > @as(c_long, @intCast(vocab * 4))) return null;
    if (c_stdio.fseek(fp, 0, c_stdio.seek_set) != 0) return null;
    const size: usize = @intCast(sz_long);
    const raw = gpa.alloc(u8, size) catch return null;
    defer gpa.free(raw);
    if (c_stdio.fread(raw.ptr, 1, size, fp) != size) return null;
    const count = size / 4;
    const out = gpa.alloc(i32, count) catch return null;
    for (0..count) |i| {
        out[i] = std.mem.readInt(i32, raw[i * 4 ..][0..4], .little);
    }
    std.log.info("flashnext(thor): Head1b hot vocab loaded from {s} ({d} ids)", .{ path, count });
    return out;
}

/// Thor (sm_110a) Tiered 3-Bit Hot / 1.008-Bit Cold Had-32 Stage-1 (~80 MiB) + Exact BF16 Top-128 Stage-2 Refinement.
/// Loaded via Track A0 `Module.loadExternal(d, "thor_head1b", null)` and quantized on GPU at load time in <15 ms.
pub const Head1b = struct {
    pub const cta_grid: usize = 240;
    pub const head_k_dim: usize = 2048;
    pub const chunk_m: usize = 64;
    pub const default_max_m: usize = 64;
    pub const max_m_env = "TF_THOR_HEAD1B_MAX_M";
    pub const v164_max_m_env = "TF_THOR_V164_HEAD1B_MAX_M";

    mod: cuda.Module,
    prerot_fn: cuda.Function,
    stage1_m8_fn: cuda.Function,
    stage1_m16_fn: cuda.Function,
    fill_ninf_fn: cuda.Function,
    merge_refine_fn: cuda.Function,
    w_q3_hot: cuda.DeviceBuffer,
    w_s3_hot: cuda.DeviceBuffer,
    w_hot_ids: cuda.DeviceBuffer,
    w_q1: cuda.DeviceBuffer,
    w_rs1: cuda.DeviceBuffer,
    w_cold_ids: cuda.DeviceBuffer,
    x_had_h2: cuda.DeviceBuffer,
    x_had_sc: cuda.DeviceBuffer,
    cta_top32: cuda.DeviceBuffer,
    hot_total: usize,
    cold_total: usize,
    ws2_3b: f32,
    max_m: usize,
    max_m_explicit: bool = false,

    /// Resolve Head1b max row threshold: TF_THOR_V164_HEAD1B_MAX_M takes precedence over TF_THOR_HEAD1B_MAX_M;
    /// unset defaults to 64 (exact V16.3 invariant). Setting 16 keeps M<=16 on 1-pass Head1b and routes M>=17 to Mx8Stage1.
    pub fn resolveMaxM(v164_raw: ?[]const u8, legacy_raw: ?[]const u8) usize {
        if (v164_raw) |s| if (std.fmt.parseInt(usize, s, 10)) |v| return @max(@as(usize, 1), @min(max_rows, v)) else |_| {};
        if (legacy_raw) |s| if (std.fmt.parseInt(usize, s, 10)) |v| return @max(@as(usize, 1), @min(max_rows, v)) else |_| {};
        return default_max_m;
    }

    /// True iff `n` rows stay on Head1b instead of falling through to exact BF16-refined Mx8Stage1 / Q4 Stage-2.
    pub fn usesHead1b(n: usize, max_m: usize, has_fallback: bool) bool {
        return n <= max_m or !has_fallback;
    }

    fn maxMFromEnv() usize {
        return resolveMaxM(
            if (std.c.getenv(v164_max_m_env)) |p| std.mem.span(p) else null,
            if (std.c.getenv(max_m_env)) |p| std.mem.span(p) else null,
        );
    }

    pub fn load(gpa: std.mem.Allocator, driver: *const cuda.Driver, bytes: []const u8) !?*Head1b {
        if (!head1bEnabled()) return null;
        if (dims != head_k_dim or vocab % 128 != 0 or bytes.len != vocab * dims * 2) return null;
        if ((driver.currentCapability() catch 0) != 110) return null;

        var mod = cuda.Module.loadExternal(driver, "thor_head1b", null) catch |err| {
            std.log.warn("flashnext(thor): TF_THOR_HEAD1B=1 requested but thor_head1b.fatbin unavailable ({s}); falling back to Head2 MXFP8/affine4", .{@errorName(err)});
            return null;
        };
        errdefer mod.unload();

        const quant_pass1_fn = try mod.function("tf_thor_head1b_quant_pass1_k");
        const quant_hot3b_fn = try mod.function("tf_thor_head1b_quant_hot3b_k");
        const prerot_fn = try mod.function("tf_thor_head1b_prerot_k");
        const stage1_m8_fn = try mod.function("tf_thor_head1b_stage1_m8_k");
        const stage1_m16_fn = try mod.function("tf_thor_head1b_stage1_m16_k");
        const fill_ninf_fn = try mod.function("tf_thor_head1b_fill_ninf_k");
        const merge_refine_fn = try mod.function("tf_thor_head1b_merge_refine_k");

        const custom_hot = loadHotVocabFile(gpa);
        defer if (custom_hot) |ch| gpa.free(ch);
        var part = try buildVocabPartition(gpa, vocab, custom_hot);
        defer part.deinit(gpa);

        const n_sg128 = head_k_dim >> 7; // 16
        const q3_bytes = (part.hot_total / 32) * n_sg128 * 3 * 32 * 16;
        const s3_bytes = (part.hot_total / 32) * n_sg128 * 32 * 4;
        const q1_bytes = (part.cold_total / 32) * n_sg128 * 32 * 16;
        const rs1_bytes = part.cold_total * 2;

        var w_q3_hot = try cuda.DeviceBuffer.alloc(driver, @max(q3_bytes, 256));
        errdefer w_q3_hot.free();
        var w_s3_hot = try cuda.DeviceBuffer.alloc(driver, @max(s3_bytes, 256));
        errdefer w_s3_hot.free();
        var w_hot_ids = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(part.hot_ids));
        errdefer w_hot_ids.free();
        var w_q1 = try cuda.DeviceBuffer.alloc(driver, @max(q1_bytes, 256));
        errdefer w_q1.free();
        var w_rs1 = try cuda.DeviceBuffer.alloc(driver, @max(rs1_bytes, 256));
        errdefer w_rs1.free();
        var w_cold_ids = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(part.cold_ids));
        errdefer w_cold_ids.free();
        var x_had_h2 = try cuda.DeviceBuffer.alloc(driver, chunk_m * (head_k_dim / 2) * 4);
        errdefer x_had_h2.free();
        var x_had_sc = try cuda.DeviceBuffer.alloc(driver, chunk_m * 4);
        errdefer x_had_sc.free();
        var cta_top32 = try cuda.DeviceBuffer.alloc(driver, chunk_m * cta_grid * 32 * 8);
        errdefer cta_top32.free();

        // GPU load-time quantization (<15 ms): stream BF16 lm_head in 16,384-row chunks (64 MiB staging).
        var st = try cuda.Stream.init(driver, true);
        defer st.deinit();
        var row_slot_dev = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(part.row_slot));
        defer row_slot_dev.free();
        var hot_had = try cuda.DeviceBuffer.alloc(driver, part.hot_total * head_k_dim * 4);
        defer hot_had.free();
        var amax_ws2 = try cuda.DeviceBuffer.alloc(driver, 16);
        defer amax_ws2.free();
        try driver.check(driver.api.cuMemsetD8_v2(amax_ws2.ptr, 0, 16), "cuMemsetD8");

        const quant_chunk: usize = 16384;
        var stage = try cuda.DeviceBuffer.alloc(driver, quant_chunk * head_k_dim * 2);
        defer stage.free();

        var row0: usize = 0;
        while (row0 < vocab) {
            const cn = @min(quant_chunk, vocab - row0);
            const byte_off = row0 * head_k_dim * 2;
            try stage.upload(0, bytes[byte_off..][0 .. cn * head_k_dim * 2]);
            var a: cuda.Args = .{};
            a.add(stage.ptr);
            a.add(row_slot_dev.ptr);
            a.add(cint(row0));
            a.add(cint(cn));
            a.add(w_q1.ptr);
            a.add(w_rs1.ptr);
            a.add(hot_had.ptr);
            a.add(amax_ws2.ptr);
            try cuda.launch.launch(quant_pass1_fn, .{ .grid = .{ .x = @intCast((cn + 3) / 4) }, .block = .{ .x = 128 } }, st, &a);
            try st.synchronize();
            row0 += cn;
        }
        {
            var a: cuda.Args = .{};
            a.add(hot_had.ptr);
            a.add(cint(part.hot_total));
            a.add(amax_ws2.ptr);
            a.add(w_q3_hot.ptr);
            a.add(w_s3_hot.ptr);
            a.add(amax_ws2.ptr + 4);
            try cuda.launch.launch(quant_hot3b_fn, .{ .grid = .{ .x = @intCast((part.hot_total + 3) / 4) }, .block = .{ .x = 128 } }, st, &a);
            try st.synchronize();
        }

        var ws2_3b: f32 = 1.0;
        try cuda.memory.download(driver, amax_ws2.ptr + 4, std.mem.asBytes(&ws2_3b));

        const h1b = try gpa.create(Head1b);
        h1b.* = .{
            .mod = mod,
            .prerot_fn = prerot_fn,
            .stage1_m8_fn = stage1_m8_fn,
            .stage1_m16_fn = stage1_m16_fn,
            .fill_ninf_fn = fill_ninf_fn,
            .merge_refine_fn = merge_refine_fn,
            .w_q3_hot = w_q3_hot,
            .w_s3_hot = w_s3_hot,
            .w_hot_ids = w_hot_ids,
            .w_q1 = w_q1,
            .w_rs1 = w_rs1,
            .w_cold_ids = w_cold_ids,
            .x_had_h2 = x_had_h2,
            .x_had_sc = x_had_sc,
            .cta_top32 = cta_top32,
            .hot_total = part.hot_total,
            .cold_total = part.cold_total,
            .ws2_3b = ws2_3b,
            .max_m = maxMFromEnv(),
            .max_m_explicit = (std.c.getenv(v164_max_m_env) != null) or (std.c.getenv(max_m_env) != null),
        };
        const total_mb = (w_q3_hot.len + w_s3_hot.len + w_hot_ids.len + w_q1.len + w_rs1.len + w_cold_ids.len) >> 20;
        std.log.info("flashnext(thor): Head1b Stage-1 Tiered 3b-hot({d})/1b-cold({d}) Had-32 active ({d} MB; max_m={d}; exact BF16 Top-128 refine)", .{ part.hot_total, part.cold_total, total_mb, h1b.max_m });
        return h1b;
    }

    pub fn free(h1b: *Head1b, gpa: std.mem.Allocator) void {
        h1b.cta_top32.free();
        h1b.x_had_sc.free();
        h1b.x_had_h2.free();
        h1b.w_cold_ids.free();
        h1b.w_rs1.free();
        h1b.w_q1.free();
        h1b.w_hot_ids.free();
        h1b.w_s3_hot.free();
        h1b.w_q3_hot.free();
        h1b.mod.unload();
        gpa.destroy(h1b);
    }

    /// CUDA-graph capturable tiered 3b/1b Had-32 Stage-1 + exact BF16 Top-128 refinement.
    /// When `direct_best_out != 0`, skips `out` completely and writes [n, 4] fp32 ([top, lse, idx_bits, 0]).
    /// Otherwise fills `out` with -inf and scatters exact BF16 Top-128 logits so fn_row_best / fn_row_topk read exact answers.
    pub fn projectBest(h1b: *const Head1b, st: cuda.Stream, x: u64, head: cuda.qmmf.Weight, out: u64, n: usize, direct_best_out: u64) !void {
        var r0: usize = 0;
        while (r0 < n) : (r0 += chunk_m) {
            const m = @min(chunk_m, n - r0);
            const x_at = x + r0 * head_k_dim * 2;
            const out_at = out + r0 * vocab * 2;
            const best_at = if (direct_best_out != 0) direct_best_out + r0 * 16 else 0;
            {
                var a: cuda.Args = .{};
                a.add(x_at);
                a.add(h1b.x_had_h2.ptr);
                a.add(h1b.x_had_sc.ptr);
                a.add(cint(m));
                try cuda.launch.launch(h1b.prerot_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
            }
            var m0: usize = 0;
            while (m0 < m) : (m0 += 16) {
                const mc = @min(@as(usize, 16), m - m0);
                const s1_fn = if (mc <= 8) h1b.stage1_m8_fn else h1b.stage1_m16_fn;
                var a: cuda.Args = .{};
                a.add(h1b.x_had_h2.ptr + m0 * (head_k_dim / 2) * 4);
                a.add(h1b.x_had_sc.ptr + m0 * 4);
                a.add(h1b.w_q3_hot.ptr);
                a.add(h1b.w_s3_hot.ptr);
                a.add(h1b.w_hot_ids.ptr);
                a.add(cint(h1b.hot_total));
                a.add(h1b.ws2_3b);
                a.add(h1b.w_q1.ptr);
                a.add(h1b.w_rs1.ptr);
                a.add(h1b.w_cold_ids.ptr);
                a.add(h1b.cta_top32.ptr + m0 * cta_grid * 32 * 8);
                a.add(cint(mc));
                a.add(cint(vocab));
                try cuda.launch.launch(s1_fn, .{ .grid = .{ .x = @intCast(cta_grid) }, .block = .{ .x = 128 } }, st, &a);
            }
            if (direct_best_out == 0) {
                const total_elems = m * vocab;
                const gx = @min(cta_grid, ((total_elems / 8) + 255) / 256);
                var a: cuda.Args = .{};
                a.add(out_at);
                a.add(cint(total_elems));
                try cuda.launch.launch(h1b.fill_ninf_fn, .{ .grid = .{ .x = @intCast(gx) }, .block = .{ .x = 256 } }, st, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(h1b.cta_top32.ptr);
                a.add(x_at);
                a.add(cint(head_k_dim));
                a.add(head.codes);
                a.add(cint(head_k_dim));
                a.add(head.scale);
                a.add(cint(vocab));
                a.add(if (direct_best_out != 0) @as(u64, 0) else out_at);
                a.add(best_at);
                try cuda.launch.launch(h1b.merge_refine_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
            }
        }
    }
};

/// V19 Lever C: Certified Cauchy-Schwarz + Rank-32 Orthogonal Residual PCA LM-Head Stage-1.
/// Attributed to ALDRISE (`@robertjala`, Apache-2.0: `q4_lm_cert_pca32_format.h` & `q4_weight_loader.cpp`).
///
/// Replaces `Mx8Stage1` (`524 MB`) at `M = 17..64` with a single-pass NVFP4 + BF16 Rank-32 residual
/// Stage-1 (`302 MB` total read -> `1.73x` lower DRAM traffic, `-0.90 ms/rd` on C32/C64 & SAM bypasses)
/// while handing off directly to `Head2`'s certified Stage-2 (`pick_ex` / `exact_ex` / `full_ex`) for
/// 100% mathematically certified 0-miss exact argmax and top-k.
///
/// Strictly opt-in via `TF_THOR_V19_LM_CERT_PCA32`:
///   - unset / `0` (default): OFF (Step-0 invariance, 0 B allocated, 0 file I/O)
///   - `1` / `on` / `m17_64`: keep fast `Head1b` for `M <= 16`; use `PCA-32` for `M = 17..64`
///   - `all` / `exact`: use `PCA-32` for all `M = 1..64` (0-miss certified exact argmax/top-k)
pub const Pca32Stage1 = struct {
    pub const env_mode = "TF_THOR_V19_LM_CERT_PCA32";
    pub const env_file = "TF_THOR_V19_LM_CERT_PCA32_FILE";
    pub const default_file = "q4_lm_cert_pca32.bin";
    pub const magic_bytes = "Q4LMPCA1";
    pub const expected_rank: usize = 32;
    pub const max_m: usize = 64;

    pub const Mode = enum { off, m17_64, all };

    pub const Header = extern struct {
        magic: [8]u8,
        version: u32,
        flags: u32,
        vocab_size: u32,
        hidden_size: u32,
        rank: u32,
        safety_mult: f32,
        nvfp4_ws2: f32,
        max_rel_arith_margin: f32,
        lm_fp64: u64,
        v_offset: u64,
        v_bytes: u64,
        c_offset: u64,
        c_bytes: u64,
        r_offset: u64,
        r_bytes: u64,
        reserved: [4]u64,
    };

    comptime {
        if (@sizeOf(Header) != 128) @compileError("Pca32Stage1.Header must be 128 bytes");
    }

    mod: cuda.Module,
    prep_fn: cuda.Function,
    stage1_m16_fn: cuda.Function,
    stage1_m32_fn: cuda.Function,
    stage1_m64_fn: cuda.Function,
    w_q: cuda.DeviceBuffer, // [vocab/32, 64, 32] uint4 (254.3 MB)
    w_s: cuda.DeviceBuffer, // [vocab/32, 64, 32] u16   (31.8 MB)
    v_bf16: cuda.DeviceBuffer, // [2048, 32] bf16 (131 KB)
    c_bf16: cuda.DeviceBuffer, // [vocab, 32] bf16 (15.89 MB)
    r_f32: cuda.DeviceBuffer, // [vocab] f32 outward-rounded radius (0.99 MB)
    x_h2: cuda.DeviceBuffer, // [max_m, 1024] half2
    x_sc: cuda.DeviceBuffer, // [max_m] f32
    u_h2: cuda.DeviceBuffer, // [max_m, 16] half2
    u_sc: cuda.DeviceBuffer, // [max_m] f32
    ws2: f32,
    mode: Mode,

    pub fn resolveMode(raw: ?[]const u8) Mode {
        const s = raw orelse return .off;
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "off") or std.ascii.eqlIgnoreCase(t, "false")) return .off;
        if (std.ascii.eqlIgnoreCase(t, "all") or std.ascii.eqlIgnoreCase(t, "exact")) return .all;
        if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "on") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "m17_64")) return .m17_64;
        return .off;
    }

    pub fn modeFromEnv() Mode {
        const raw = if (std.c.getenv(env_mode)) |v| std.mem.span(v) else null;
        return resolveMode(raw);
    }

    /// Exact FNV-1a 64-bit fingerprint matching ALDRISE `q4_weight_loader.cpp` (`fnv1a_bytes(lm_head_bf16, 8192)`).
    pub fn fnv1a64(bytes: []const u8) u64 {
        var h: u64 = 14695981039346656037;
        for (bytes) |b| {
            h ^= @as(u64, b);
            h *%= 1099511628211;
        }
        return h;
    }

    pub fn parseHeader(raw: []const u8, expected_lm_fp64: u64) !Header {
        if (raw.len < @sizeOf(Header)) return error.BadPca32Header;
        var hdr: Header = undefined;
        @memcpy(std.mem.asBytes(&hdr), raw[0..@sizeOf(Header)]);
        if (!std.mem.eql(u8, &hdr.magic, magic_bytes)) return error.BadPca32Magic;
        if (hdr.version != 1) return error.BadPca32Version;
        if (hdr.vocab_size != vocab or hdr.hidden_size != dims or hdr.rank != expected_rank) return error.BadPca32Shape;
        if (!(hdr.nvfp4_ws2 > 0.0) or !std.math.isFinite(hdr.nvfp4_ws2)) return error.BadPca32Ws2;
        if (expected_lm_fp64 != 0 and hdr.lm_fp64 != expected_lm_fp64) return error.BadPca32Fingerprint;
        if (hdr.v_bytes != dims * expected_rank * 2) return error.BadPca32VSize;
        if (hdr.c_bytes != vocab * expected_rank * 2) return error.BadPca32CSize;
        if (hdr.r_bytes != vocab * 4) return error.BadPca32RSize;
        if (hdr.v_offset + hdr.v_bytes > raw.len) return error.BadPca32Truncated;
        if (hdr.c_offset + hdr.c_bytes > raw.len) return error.BadPca32Truncated;
        if (hdr.r_offset + hdr.r_bytes > raw.len) return error.BadPca32Truncated;
        return hdr;
    }

    pub fn handles(p: *const Pca32Stage1, n: usize) bool {
        return switch (p.mode) {
            .off => false,
            .m17_64 => n >= 1 and n <= max_m,
            .all => n >= 1 and n <= max_m,
        };
    }

    /// True if `n` rows should stay on `Head1b` when `pca32` is active.
    pub fn head1bEligibleWithPca32(n: usize, h1b_max_m: usize, h1b_explicit: bool, pca_mode: Mode, has_fallback: bool) bool {
        if (pca_mode == .all and n <= max_m) return false;
        const eff_max: usize = if (pca_mode == .m17_64 and !h1b_explicit) @min(h1b_max_m, @as(usize, 16)) else h1b_max_m;
        return Head1b.usesHead1b(n, eff_max, has_fallback);
    }

    fn readAllFile(gpa: std.mem.Allocator, path: []const u8) ![]u8 {
        const zpath = try gpa.allocSentinel(u8, path.len, 0);
        defer gpa.free(zpath);
        @memcpy(zpath, path);
        const fp = c_stdio.fopen(zpath.ptr, "rb") orelse return error.FileNotFound;
        defer _ = c_stdio.fclose(fp);
        if (c_stdio.fseek(fp, 0, c_stdio.seek_end) != 0) return error.SeekFailed;
        const sz_l = c_stdio.ftell(fp);
        if (sz_l < @sizeOf(Header) or sz_l > 64 * 1024 * 1024) return error.BadPca32Size;
        if (c_stdio.fseek(fp, 0, c_stdio.seek_set) != 0) return error.SeekFailed;
        const buf = try gpa.alloc(u8, @intCast(sz_l));
        errdefer gpa.free(buf);
        if (c_stdio.fread(buf.ptr, 1, buf.len, fp) != buf.len) return error.ShortRead;
        return buf;
    }

    pub fn load(gpa: std.mem.Allocator, driver: *const cuda.Driver, bytes: []const u8) !?*Pca32Stage1 {
        const mode = modeFromEnv();
        if (mode == .off) return null;
        if (dims != 2048 or vocab % 128 != 0 or bytes.len != vocab * dims * 2) return null;
        if ((driver.currentCapability() catch 0) != 110) return null;

        const path: []const u8 = if (std.c.getenv(env_file)) |v| blk: {
            const s = std.mem.span(v);
            break :blk if (s.len > 0) s else default_file;
        } else default_file;

        const raw = readAllFile(gpa, path) catch |err| {
            std.log.warn("flashnext(thor): TF_THOR_V19_LM_CERT_PCA32 requested but {s} unavailable ({s}); falling back to Mx8Stage1", .{ path, @errorName(err) });
            return null;
        };
        defer gpa.free(raw);

        const expected_fp = fnv1a64(bytes[0..8192]);
        const hdr = parseHeader(raw, expected_fp) catch |err| {
            std.log.warn("flashnext(thor): PCA-32 header/fingerprint check failed on {s} ({s}, expected_fp=0x{x}); falling back to Mx8Stage1", .{ path, @errorName(err), expected_fp });
            return null;
        };

        var mod = cuda.Module.loadExternal(driver, "thor_head1b", null) catch |err| {
            std.log.warn("flashnext(thor): thor_head1b.fatbin unavailable for PCA-32 ({s}); falling back to Mx8Stage1", .{@errorName(err)});
            return null;
        };
        errdefer mod.unload();

        const quant_fn = try mod.function("tf_thor_pca32_quant_nvfp4_k");
        const prep_fn = try mod.function("tf_thor_pca32_proj_prep_k");
        const stage1_m16_fn = try mod.function("tf_thor_pca32_stage1_m16_k");
        const stage1_m32_fn = try mod.function("tf_thor_pca32_stage1_m32_k");
        const stage1_m64_fn = try mod.function("tf_thor_pca32_stage1_m64_k");

        const n_blks = vocab / 32;
        var w_q = try cuda.DeviceBuffer.alloc(driver, n_blks * 64 * 32 * 16);
        errdefer w_q.free();
        var w_s = try cuda.DeviceBuffer.alloc(driver, n_blks * 64 * 32 * 2);
        errdefer w_s.free();
        var v_bf16 = try cuda.DeviceBuffer.fromHost(driver, raw[@intCast(hdr.v_offset)..][0..@intCast(hdr.v_bytes)]);
        errdefer v_bf16.free();
        var c_bf16 = try cuda.DeviceBuffer.fromHost(driver, raw[@intCast(hdr.c_offset)..][0..@intCast(hdr.c_bytes)]);
        errdefer c_bf16.free();
        var r_f32 = try cuda.DeviceBuffer.fromHost(driver, raw[@intCast(hdr.r_offset)..][0..@intCast(hdr.r_bytes)]);
        errdefer r_f32.free();

        var x_h2 = try cuda.DeviceBuffer.alloc(driver, max_m * 1024 * 4);
        errdefer x_h2.free();
        var x_sc = try cuda.DeviceBuffer.alloc(driver, max_m * 4);
        errdefer x_sc.free();
        var u_h2 = try cuda.DeviceBuffer.alloc(driver, max_m * 16 * 4);
        errdefer u_h2.free();
        var u_sc = try cuda.DeviceBuffer.alloc(driver, max_m * 4);
        errdefer u_sc.free();

        // One-time load-time GPU exact warp-32 NVFP4 quantization using hdr.nvfp4_ws2.
        {
            var w_bf16 = try cuda.DeviceBuffer.fromHost(driver, bytes);
            defer w_bf16.free();
            var st = try cuda.Stream.init(driver, true);
            defer st.deinit();
            var a: cuda.Args = .{};
            a.add(w_bf16.ptr);
            a.add(w_q.ptr);
            a.add(w_s.ptr);
            a.add(cint(vocab));
            a.add(hdr.nvfp4_ws2);
            try cuda.launch.launch(quant_fn, .{ .grid = .{ .x = @intCast((vocab + 127) / 128) }, .block = .{ .x = 128 } }, st, &a);
            try st.synchronize();
        }

        const p32 = try gpa.create(Pca32Stage1);
        p32.* = .{
            .mod = mod,
            .prep_fn = prep_fn,
            .stage1_m16_fn = stage1_m16_fn,
            .stage1_m32_fn = stage1_m32_fn,
            .stage1_m64_fn = stage1_m64_fn,
            .w_q = w_q,
            .w_s = w_s,
            .v_bf16 = v_bf16,
            .c_bf16 = c_bf16,
            .r_f32 = r_f32,
            .x_h2 = x_h2,
            .x_sc = x_sc,
            .u_h2 = u_h2,
            .u_sc = u_sc,
            .ws2 = hdr.nvfp4_ws2,
            .mode = mode,
        };
        const total_mb = (w_q.len + w_s.len + v_bf16.len + c_bf16.len + r_f32.len) >> 20;
        std.log.info(
            "flashnext(thor): V19 PCA-32 Certified Stage-1 active (mode={s}, {d} MB NVFP4+PCA32, ws2={d:.8}, fp64=0x{x} MATCH, file={s})",
            .{ @tagName(mode), total_mb, hdr.nvfp4_ws2, hdr.lm_fp64, path },
        );
        return p32;
    }

    pub fn free(p: *Pca32Stage1, gpa: std.mem.Allocator) void {
        p.u_sc.free();
        p.u_h2.free();
        p.x_sc.free();
        p.x_h2.free();
        p.r_f32.free();
        p.c_bf16.free();
        p.v_bf16.free();
        p.w_s.free();
        p.w_q.free();
        p.mod.unload();
        gpa.destroy(p);
    }

    pub fn project(p: *const Pca32Stage1, st: cuda.Stream, x: u64, out: u64, hn: u64, count_buf: u64, flag_buf: u64, n: usize) !void {
        if (n == 0 or n > max_m) return error.UnexpectedTensor;
        {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(p.v_bf16.ptr);
            a.add(p.x_h2.ptr);
            a.add(p.x_sc.ptr);
            a.add(p.u_h2.ptr);
            a.add(p.u_sc.ptr);
            a.add(hn);
            a.add(count_buf);
            a.add(flag_buf);
            a.add(cint(n));
            try cuda.launch.launch(p.prep_fn, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, st, &a);
        }
        var b: cuda.Args = .{};
        b.add(p.x_h2.ptr);
        b.add(p.x_sc.ptr);
        b.add(p.u_h2.ptr);
        b.add(p.u_sc.ptr);
        b.add(p.w_q.ptr);
        b.add(p.w_s.ptr);
        b.add(p.c_bf16.ptr);
        b.add(out);
        b.add(p.ws2);
        b.add(cint(n));
        b.add(cint(vocab));
        if (n <= 16) {
            try cuda.launch.launch(p.stage1_m16_fn, .{ .grid = .{ .x = @intCast((vocab + 127) / 128) }, .block = .{ .x = 128 } }, st, &b);
        } else if (n <= 32) {
            try cuda.launch.launch(p.stage1_m32_fn, .{ .grid = .{ .x = @intCast((vocab + 127) / 128) }, .block = .{ .x = 128 } }, st, &b);
        } else {
            try cuda.launch.launch(p.stage1_m64_fn, .{ .grid = .{ .x = @intCast((vocab + 63) / 64) }, .block = .{ .x = 128 } }, st, &b);
        }
    }
};

pub const Head2 = struct {
    q4: ?Q4 = null,
    mx8: ?*Mx8Stage1 = null,
    pca32: ?*Pca32Stage1 = null,
    head1b: ?*Head1b = null,
    c: ?cuda.DeviceBuffer = null, // [vocab] fp32 (affine4 Q4 bound, present iff q4 != null)
    argmax_keys: cuda.DeviceBuffer, // [stage2_chunk] u64 (reset in-place by fn_head2_seed_k1)
    seeds_v: cuda.DeviceBuffer, // [stage2_chunk, max_k] bf16
    seeds_c: cuda.DeviceBuffer, // [stage2_chunk, max_k] i32
    hn: cuda.DeviceBuffer, // [max_rows] fp32
    thr: cuda.DeviceBuffer, // [max_rows] fp32
    count: cuda.DeviceBuffer, // [max_rows] i32
    flag: cuda.DeviceBuffer, // [max_rows] i32
    cand: cuda.DeviceBuffer, // [stage2_chunk, cap] i32
    stats: cuda.DeviceBuffer, // [n_stats] u64
    check: ?cuda.DeviceBuffer = null, // [stage2_chunk, vocab] bf16 + 2 x [stage2_chunk, 4] fp32 (TF_FLASHNEXT_HEAD2_CHECK)
    module: cuda.Module,
    topk_fn: cuda.Function,
    best_fn: cuda.Function,
    seed_fn: cuda.Function,
    seed_k1_fn: cuda.Function,
    pick_fn: cuda.Function,
    pick_ex_fn: cuda.Function,
    exact_ex_fn: cuda.Function,
    full_ex_fn: cuda.Function,
    h2_best_fn: cuda.Function,
    stat_fn: cuda.Function,
    argmax_fn: cuda.Function,
    topk_split: ?mtp_draw.TopkSplit = null,
    topk_stage1: ?*head2_topk.Stage1 = null,
    blocks: u32,
    show: bool,

    /// The Stage-1 copy (MXFP8 on Thor + affine4 Q4 for low-n) and their bounds from the checkpoint's BF16 head `bytes` ([vocab, dims] little-endian bf16).
    pub fn load(gpa: std.mem.Allocator, driver: *cuda.Driver, bytes: []const u8) !*Head2 {
        if (bytes.len != vocab * dims * 2) return error.UnexpectedTensor;
        var mod = try cuda.Module.load(driver, cuda.kernels.flashnext_mtp);
        errdefer mod.unload();

        const head1b = try Head1b.load(gpa, driver, bytes);
        errdefer if (head1b) |h| h.free(gpa);

        const pca32 = try Pca32Stage1.load(gpa, driver, bytes);
        errdefer if (pca32) |p32| p32.free(gpa);

        const mx8 = try Mx8Stage1.load(gpa, driver, mod, bytes);
        errdefer if (mx8) |m| m.free(gpa);

        var q4_val: ?Q4 = null;
        errdefer if (q4_val) |*q| q.free();
        var c_q4_dev: ?cuda.DeviceBuffer = null;
        errdefer if (c_q4_dev) |*b| b.free();
        const need_q4 = if (head1b != null)
            envOn("TF_THOR_HEAD2_KEEP_Q4", false)
        else
            (mx8 == null or envOn("TF_THOR_HEAD2_KEEP_Q4", true));
        if (need_q4) {
            const c_q4_host = try gpa.alloc(f32, vocab);
            defer gpa.free(c_q4_host);
            const words = try gpa.alloc(u8, vocab * dims / 2);
            defer gpa.free(words);
            const scales = try gpa.alloc(u8, vocab * dims / 16);
            defer gpa.free(scales);
            const biases = try gpa.alloc(u8, scales.len);
            defer gpa.free(biases);
            const Work = struct {
                bytes: []const u8,
                words: []u8,
                scales: []u8,
                biases: []u8,
                c: []f32,
                r0: usize,
                r1: usize,
                failed: bool = false,
                fn run(w: *@This()) void {
                    for (w.r0..w.r1) |i| {
                        w.failed = w.failed or !rowBound(w.bytes, w.words, w.scales, w.biases, w.c, i);
                    }
                }
            };
            const threads = 16;
            var works: [threads]Work = undefined;
            var handles: [threads]?std.Thread = @splat(null);
            for (&works, &handles, 0..) |*w, *h, t| {
                w.* = .{ .bytes = bytes, .words = words, .scales = scales, .biases = biases, .c = c_q4_host, .r0 = vocab * t / threads, .r1 = vocab * (t + 1) / threads };
                h.* = std.Thread.spawn(.{}, Work.run, .{w}) catch blk: {
                    w.run();
                    break :blk null;
                };
            }
            for (handles) |h| if (h) |th| th.join();
            for (works) |w| if (w.failed) return error.UnexpectedTensor;
            q4_val = try wt.uploadQ4(gpa, driver, words, scales, biases, vocab, dims / 8);
            c_q4_dev = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(c_q4_host));
        }

        const h2 = try gpa.create(Head2);
        errdefer gpa.destroy(h2);
        h2.q4 = q4_val;
        h2.mx8 = mx8;
        h2.pca32 = pca32;
        h2.head1b = head1b;
        h2.c = c_q4_dev;
        h2.argmax_keys = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * 8);
        try driver.check(driver.api.cuMemsetD8_v2(h2.argmax_keys.ptr, 0, stage2_chunk * 8), "cuMemsetD8");
        h2.seeds_v = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * max_k * 2);
        h2.seeds_c = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * max_k * 4);
        h2.hn = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        h2.thr = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        h2.count = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        try driver.check(driver.api.cuMemsetD8_v2(h2.count.ptr, 0, max_rows * 4), "cuMemsetD8");
        h2.flag = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        try driver.check(driver.api.cuMemsetD8_v2(h2.flag.ptr, 0, max_rows * 4), "cuMemsetD8");
        h2.cand = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * cap * 4);
        h2.stats = try cuda.DeviceBuffer.alloc(driver, n_stats * 8);
        try driver.check(driver.api.cuMemsetD8_v2(h2.stats.ptr, 0, n_stats * 8), "cuMemsetD8");
        h2.check = if (envOn("TF_FLASHNEXT_HEAD2_CHECK", false)) try cuda.DeviceBuffer.alloc(driver, stage2_chunk * vocab * 2 + 2 * stage2_chunk * 16) else null;
        h2.show = envOn("TF_FLASHNEXT_HEAD2_STATS", false) or h2.check != null;
        h2.module = mod;
        h2.topk_fn = try mod.function("fn_row_topk");
        h2.best_fn = try mod.function("fn_row_best");
        h2.seed_fn = try mod.function("fn_head2_seed");
        h2.seed_k1_fn = try mod.function("fn_head2_seed_k1");
        h2.pick_fn = try mod.function("fn_head2_pick");
        h2.pick_ex_fn = try mod.function("fn_head2_pick_ex");
        h2.exact_ex_fn = try mod.function("fn_head2_exact_ex");
        h2.full_ex_fn = try mod.function("fn_head2_full_ex");
        h2.h2_best_fn = try mod.function("fn_head2_best");
        h2.stat_fn = try mod.function("fn_head2_stats");
        h2.argmax_fn = try mod.function("fn_head2_argmax");
        var dev: cuda.abi.Device = 0;
        try driver.check(driver.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try driver.check(driver.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        h2.blocks = @intCast(@max(sms, 1) * 8);
        h2.topk_split = try mtp_draw.TopkSplit.load(driver, mod);
        errdefer if (h2.topk_split) |*ts| ts.deinit();
        h2.topk_stage1 = if (mx8 == null and head1b == null) try head2_topk.Stage1.maybeLoad(gpa, driver, mod, bytes, @intCast(@max(sms, 1))) else null;
        if (q4_val) |q4| {
            const c_len = if (h2.c) |cb| cb.len else 0;
            std.log.info("flashnext: two-stage head on: affine4 lm_head copy {d} MB beside the BF16 head (TF_FLASHNEXT_HEAD_TWOSTAGE=0: off)", .{(q4.w.len + q4.s.len + q4.b.len + c_len) >> 20});
        }
        return h2;
    }

    pub fn maybeLoad(gpa: std.mem.Allocator, driver: *cuda.Driver, head_tensor: anytype, world: usize) !?*Head2 {
        if (head_tensor.dtype != .bf16 or world != 1 or (try @import("cuda_head.zig").enabled()) or !enabled()) return null;
        const h2 = try Head2.load(gpa, driver, head_tensor.bytes);
        current = h2;
        return h2;
    }

    /// Construct a Head1b-only Head2 directly from raw row-major BF16 [vocab, dims] bytes (e.g. EXL3 lm_head dequantized at load time).
    /// Returns null if world != 1, sharded head, two-stage disabled, TF_THOR_HEAD1B=0, or Head1b.load returns null.
    pub fn maybeLoadFromBf16(gpa: std.mem.Allocator, driver: *const cuda.Driver, bf16_bytes: []const u8, world: usize) !?*Head2 {
        if (world != 1 or (try @import("cuda_head.zig").enabled()) or !enabled() or !head1bEnabled()) return null;
        if (bf16_bytes.len != vocab * dims * 2) return error.UnexpectedTensor;
        const head1b = (try Head1b.load(gpa, driver, bf16_bytes)) orelse return null;
        errdefer head1b.free(gpa);

        var mod = try cuda.Module.load(driver, cuda.kernels.flashnext_mtp);
        errdefer mod.unload();

        var seeds_v = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * max_k * 2);
        errdefer seeds_v.free();
        var seeds_c = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * max_k * 4);
        errdefer seeds_c.free();
        var count = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        errdefer count.free();
        try driver.check(driver.api.cuMemsetD8_v2(count.ptr, 0, max_rows * 4), "cuMemsetD8");
        var flag = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        errdefer flag.free();
        try driver.check(driver.api.cuMemsetD8_v2(flag.ptr, 0, max_rows * 4), "cuMemsetD8");
        // Plain decode rounds (cuda_plain_round.zig) write [n, 4] fp32 argmax rows into h2.cand.
        var cand = try cuda.DeviceBuffer.alloc(driver, max_rows * 16);
        errdefer cand.free();
        var stats = try cuda.DeviceBuffer.alloc(driver, n_stats * 8);
        errdefer stats.free();
        try driver.check(driver.api.cuMemsetD8_v2(stats.ptr, 0, n_stats * 8), "cuMemsetD8");
        var check: ?cuda.DeviceBuffer = if (envOn("TF_FLASHNEXT_HEAD2_CHECK", false))
            try cuda.DeviceBuffer.alloc(driver, stage2_chunk * vocab * 2 + 2 * stage2_chunk * 16)
        else
            null;
        errdefer if (check) |*b| b.free();

        var dev: cuda.abi.Device = 0;
        try driver.check(driver.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try driver.check(driver.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        var topk_split = try mtp_draw.TopkSplit.load(driver, mod);
        errdefer if (topk_split) |*ts| ts.deinit();

        const topk_fn = try mod.function("fn_row_topk");
        const best_fn = try mod.function("fn_row_best");
        const seed_fn = try mod.function("fn_head2_seed");
        const seed_k1_fn = try mod.function("fn_head2_seed_k1");
        const pick_fn = try mod.function("fn_head2_pick");
        const pick_ex_fn = try mod.function("fn_head2_pick_ex");
        const exact_ex_fn = try mod.function("fn_head2_exact_ex");
        const full_ex_fn = try mod.function("fn_head2_full_ex");
        const h2_best_fn = try mod.function("fn_head2_best");
        const stat_fn = try mod.function("fn_head2_stats");
        const argmax_fn = try mod.function("fn_head2_argmax");

        const empty_buf: cuda.DeviceBuffer = .{ .d = driver, .ptr = 0, .len = 0 };
        const h2 = try gpa.create(Head2);
        h2.* = .{
            .q4 = null,
            .mx8 = null,
            .head1b = head1b,
            .c = null,
            .argmax_keys = empty_buf,
            .seeds_v = seeds_v,
            .seeds_c = seeds_c,
            .hn = empty_buf,
            .thr = empty_buf,
            .count = count,
            .flag = flag,
            .cand = cand,
            .stats = stats,
            .check = check,
            .module = mod,
            .topk_fn = topk_fn,
            .best_fn = best_fn,
            .seed_fn = seed_fn,
            .seed_k1_fn = seed_k1_fn,
            .pick_fn = pick_fn,
            .pick_ex_fn = pick_ex_fn,
            .exact_ex_fn = exact_ex_fn,
            .full_ex_fn = full_ex_fn,
            .h2_best_fn = h2_best_fn,
            .stat_fn = stat_fn,
            .argmax_fn = argmax_fn,
            .topk_split = topk_split,
            .topk_stage1 = null,
            .blocks = @intCast(@max(sms, 1) * 8),
            .show = envOn("TF_FLASHNEXT_HEAD2_STATS", false) or check != null,
        };
        current = h2;
        return h2;
    }

    pub fn free(h2: *Head2, gpa: std.mem.Allocator) void {
        if (current == h2) current = null;
        if (h2.topk_stage1) |st1| st1.free(gpa);
        if (h2.topk_split) |*ts| ts.deinit();
        if (h2.mx8) |m| m.free(gpa);
        if (h2.pca32) |p32| p32.free(gpa);
        if (h2.head1b) |h| h.free(gpa);
        h2.module.unload();
        if (h2.check) |*b| b.free();
        if (h2.c) |*b| b.free();
        for ([_]*cuda.DeviceBuffer{ &h2.argmax_keys, &h2.seeds_v, &h2.seeds_c, &h2.hn, &h2.thr, &h2.count, &h2.flag, &h2.cand, &h2.stats }) |b| b.free();
        if (h2.q4) |*q| q.free();
        gpa.destroy(h2);
    }

    pub fn project(h2: *const Head2, pass: anytype, head: cuda.qmmf.Weight, out: u64, n: usize, k: usize) !void {
        return h2.projectBest(pass, head, out, n, k, 0);
    }

    /// `n` rows of the pass's head input (s.mixed, s.xsm) into `out` [n, vocab] as the BF16 head's scores for a draw of
    /// up to `k` best: exact where they can matter, -inf elsewhere (or if `k == 1` and `best_out != 0` & no check, writes
    /// [n, 4] fp32 reduction into `best_out` without filling pruned columns with -inf). `head` is the BF16 head.
    pub fn projectBest(h2: *const Head2, pass: anytype, head: cuda.qmmf.Weight, out: u64, n: usize, k: usize, best_out: u64) !void {
        if (n == 0 or n > max_rows or k == 0 or k > max_k) return error.UnexpectedTensor;
        const s = pass.s;
        const st = pass.stream;
        const direct_best = best_out != 0 and k == 1 and h2.check == null;
        if (h2.head1b) |h1b| {
            const pca_mode: Pca32Stage1.Mode = if (h2.pca32) |p32| p32.mode else .off;
            if (Pca32Stage1.head1bEligibleWithPca32(n, h1b.max_m, h1b.max_m_explicit, pca_mode, h2.pca32 != null or h2.mx8 != null or h2.q4 != null)) {
                try h1b.projectBest(st, s.mixed, head, out, n, if (direct_best) best_out else 0);
                if (h2.check) |chk| {
                    var r0: usize = 0;
                    while (r0 < n) : (r0 += stage2_chunk) {
                        const m = @min(stage2_chunk, n - r0);
                        const x_at = s.mixed + r0 * dims * 2;
                        const out_at = out + r0 * vocab * 2;
                        try pass.k.nativeMatmul(st, x_at, dims, m, head, chk.ptr, s.native_part, .bf16);
                        const ba = chk.ptr + stage2_chunk * vocab * 2;
                        const bb = ba + stage2_chunk * 16;
                        inline for (.{ .{ out_at, ba }, .{ chk.ptr, bb } }) |pair| {
                            var a: cuda.Args = .{};
                            a.add(pair[0]);
                            a.add(cint(vocab));
                            a.add(@as(c_longlong, vocab));
                            a.add(pair[1]);
                            try cuda.launch.launch(h2.best_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, st, &a);
                        }
                        try h2.statLaunch(st, m, ba, bb, h2.count.ptr + r0 * 4, h2.flag.ptr + r0 * 4);
                    }
                }
                return;
            }
        }
        const use_pca32 = if (h2.pca32) |p32| p32.handles(n) else false;
        const use_mx8 = !use_pca32 and h2.mx8 != null and (h2.q4 == null or n >= 16 or k > 1);
        const use_s1 = !use_pca32 and !use_mx8 and k > 1 and h2.topk_stage1 != null;
        if (use_pca32) {
            try h2.pca32.?.project(st, s.mixed, out, h2.hn.ptr, h2.count.ptr, h2.flag.ptr, n);
        } else if (use_mx8) {
            try h2.mx8.?.project(st, s.mixed, out, h2.hn.ptr, h2.count.ptr, h2.flag.ptr, n);
        } else if (use_s1) {
            try h2.topk_stage1.?.project(st, s.mixed, out, n);
        } else {
            _ = try pass.lane(s.mixed, s.xsm, h2.q4.?, out, s.dummy, n, 1);
        }
        const clear_y: c_int = if (direct_best) 0 else 1;
        const c_err = if (use_pca32) h2.pca32.?.r_f32.ptr else if (use_mx8) h2.mx8.?.c_e.ptr else if (use_s1) h2.topk_stage1.?.c.ptr else h2.c.?.ptr;
        const c_w: u64 = if (use_mx8) h2.mx8.?.c_w.ptr else 0;
        var r0: usize = 0;
        while (r0 < n) : (r0 += stage2_chunk) {
            const m = @min(stage2_chunk, n - r0);
            const x_at = s.mixed + r0 * dims * 2;
            const out_at = out + r0 * vocab * 2;
            const hn_at = h2.hn.ptr + r0 * 4;
            const en_at: u64 = if (use_mx8) h2.mx8.?.en.ptr + r0 * 4 else 0;
            const thr_at = h2.thr.ptr + r0 * 4;
            const cnt_at = h2.count.ptr + r0 * 4;
            const flag_at = h2.flag.ptr + r0 * 4;
            const gx: usize = @min(@as(usize, if (m >= 16) 16 else 64), (vocab + 2047) / 2048);
            if (k == 1) {
                var a: cuda.Args = .{};
                a.add(out_at);
                a.add(cint(vocab));
                a.add(h2.argmax_keys.ptr);
                try cuda.launch.launch(h2.argmax_fn, .{ .grid = .{ .x = @intCast(gx), .y = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
                var b: cuda.Args = .{};
                b.add(x_at);
                b.add(cint(dims));
                b.add(head.codes);
                b.add(cint(dims));
                b.add(head.scale);
                b.add(h2.argmax_keys.ptr);
                b.add(h2.seeds_c.ptr);
                b.add(if (use_mx8 or use_pca32) @as(u64, 0) else hn_at);
                b.add(thr_at);
                b.add(cnt_at);
                b.add(flag_at);
                try cuda.launch.launch(h2.seed_k1_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, st, &b);
            } else {
                if (h2.topk_split) |ts| {
                    try ts.run(st, out_at, vocab, vocab, m, k, h2.seeds_v.ptr, h2.seeds_c.ptr);
                } else {
                    var a: cuda.Args = .{};
                    a.add(out_at);
                    a.add(cint(vocab));
                    a.add(@as(c_longlong, vocab));
                    a.add(cint(k));
                    a.add(h2.seeds_v.ptr);
                    a.add(h2.seeds_c.ptr);
                    try cuda.launch.launch(h2.topk_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, st, &a);
                }
                var a: cuda.Args = .{};
                a.add(x_at);
                a.add(cint(dims));
                a.add(head.codes);
                a.add(cint(dims));
                a.add(head.scale);
                a.add(h2.seeds_c.ptr);
                a.add(cint(k));
                a.add(hn_at);
                a.add(thr_at);
                a.add(cnt_at);
                a.add(flag_at);
                try cuda.launch.launch(h2.seed_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(out_at);
                a.add(cint(vocab));
                a.add(c_err);
                a.add(c_w);
                a.add(hn_at);
                a.add(en_at);
                a.add(thr_at);
                a.add(h2.cand.ptr);
                a.add(cint(cap));
                a.add(cnt_at);
                a.add(flag_at);
                a.add(clear_y);
                try cuda.launch.launch(h2.pick_ex_fn, .{ .grid = .{ .x = @intCast(gx), .y = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
            }
            inline for (.{ true, false }) |listed| {
                var a: cuda.Args = .{};
                a.add(x_at);
                a.add(cint(dims));
                a.add(head.codes);
                a.add(cint(dims));
                a.add(head.scale);
                if (listed) {
                    a.add(h2.cand.ptr);
                    a.add(cint(cap));
                    a.add(cnt_at);
                }
                a.add(flag_at);
                a.add(cint(m));
                a.add(out_at);
                a.add(cint(vocab));
                try cuda.launch.launch(if (listed) h2.exact_ex_fn else h2.full_ex_fn, .{ .grid = .{ .x = h2.blocks }, .block = .{ .x = 256 } }, st, &a);
            }
            if (direct_best) {
                var a: cuda.Args = .{};
                a.add(out_at);
                a.add(cint(vocab));
                a.add(h2.cand.ptr);
                a.add(cint(cap));
                a.add(cnt_at);
                a.add(flag_at);
                a.add(best_out + r0 * 16);
                try cuda.launch.launch(h2.h2_best_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
            }
            if (h2.check) |chk| {
                try pass.k.nativeMatmul(st, x_at, dims, m, head, chk.ptr, s.native_part, .bf16);
                const ba = chk.ptr + stage2_chunk * vocab * 2;
                const bb = ba + stage2_chunk * 16;
                inline for (.{ .{ out_at, ba }, .{ chk.ptr, bb } }) |pair| {
                    var a: cuda.Args = .{};
                    a.add(pair[0]);
                    a.add(cint(vocab));
                    a.add(@as(c_longlong, vocab));
                    a.add(pair[1]);
                    try cuda.launch.launch(h2.best_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, st, &a);
                }
                try h2.statLaunch(st, m, ba, bb, cnt_at, flag_at);
            } else if (h2.show) try h2.statLaunch(st, m, 0, 0, cnt_at, flag_at);
        }
    }

    fn statLaunch(h2: *const Head2, st: cuda.Stream, n: usize, ba: u64, bb: u64, cnt_at: u64, flag_at: u64) !void {
        var a: cuda.Args = .{};
        a.add(cnt_at);
        a.add(flag_at);
        a.add(cint(n));
        a.add(ba);
        a.add(bb);
        a.add(h2.stats.ptr);
        try cuda.launch.launch(h2.stat_fn, .{ .grid = .{ .x = 1 }, .block = .{ .x = 64 } }, st, &a);
    }

    /// TF_FLASHNEXT_HEAD2_STATS: every 64th call (after a synchronize), the counters on stderr.
    pub fn report(h2: *const Head2, st: cuda.Stream) void {
        if (!h2.show) return;
        const S = struct {
            var calls: u64 = 0;
        };
        S.calls += 1;
        if (S.calls % 64 != 0) return;
        var v: [n_stats]u64 = undefined;
        cuda.memory.download(st.d, h2.stats.ptr, std.mem.sliceAsBytes(&v)) catch return;
        const rows = @max(v[0], 1);
        std.debug.print("head2: passes {d} rows {d} kept/row {d:.1} max {d} flagged {d} ({d:.3}%) check-differs {d}\n", .{ v[3], v[0], @as(f64, @floatFromInt(v[1])) / @as(f64, @floatFromInt(rows)), v[5], v[2], 100.0 * @as(f64, @floatFromInt(v[2])) / @as(f64, @floatFromInt(rows)), v[4] });
    }
};

/// The process's two-stage head, for report() from the draws (null: off).
pub var current: ?*const Head2 = null;

fn bf(bytes: []const u8, i: usize) f64 {
    return @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16));
}

fn roundUpF32(bound: f64) !f32 {
    if (!std.math.isFinite(bound)) return error.UnexpectedTensor;
    var f: f32 = @floatCast(bound);
    if (@as(f64, f) < bound) f = std.math.nextAfter(f32, f, std.math.inf(f32));
    return f;
}

/// Row i's OCP MXFP8 E4M3 codes + swizzled UE8M0 scales and two-term bounds c_e[i], c_w[i].
fn mx8RowBound(bytes: []const u8, codes: []u8, sf: []u8, c_e: []f32, c_w: []f32, i: usize) bool {
    const grp = Mx8Stage1.grp;
    const cp = Mx8Stage1.cp;
    const row = bytes[i * dims * 2 ..][0 .. dims * 2];
    const cr = codes[i * dims ..][0..dims];
    var e2: f64 = 0;
    var w2: f64 = 0;
    var r2: f64 = 0;
    for (0..dims / grp) |g| {
        const sc = bf16_mx.quantizeGroup32(row[g * grp * 2 ..][0 .. grp * 2], cr[g * grp ..][0..grp]);
        sf[sfSwizzleOff(i, g, cp)] = sc;
        const s_f64 = std.math.ldexp(@as(f64, 1.0), @as(i32, sc) - 127);
        for (0..grp) |j| {
            const orig = bf(row, g * grp + j);
            const w_h = core.quant.fp8.e4m3(cr[g * grp + j]) * s_f64;
            const er = orig - w_h;
            e2 += er * er;
            w2 += w_h * w_h;
            r2 += orig * orig;
        }
    }
    const be = roundUpF32((@sqrt(e2) + @sqrt(w2) / 4096.0 + @sqrt(r2) / 4096.0) * (1.0 + 1e-6)) catch return false;
    const bw = roundUpF32(@sqrt(w2) * (1.0 + 1e-6)) catch return false;
    c_e[i] = be;
    c_w[i] = bw;
    return true;
}

/// Row i's affine4 codes (cuda_draft_affine.row, the draft head's recipe) and its bound c[i]; false: not finite.
fn rowBound(bytes: []const u8, words: []u8, scales: []u8, biases: []u8, c: []f32, i: usize) bool {
    const row = bytes[i * dims * 2 ..][0 .. dims * 2];
    const wr = words[i * dims / 2 ..][0 .. dims / 2];
    const sr = scales[i * dims / 16 ..][0 .. dims / 16];
    const br = biases[i * dims / 16 ..][0 .. dims / 16];
    affine.row(row, wr, sr, br) catch return false;
    var e2: f64 = 0;
    var a2: f64 = 0;
    var w2: f64 = 0;
    for (0..dims) |j| {
        const g = j / 32;
        const sv = bf(sr, g);
        const bv = bf(br, g);
        const q: f64 = @floatFromInt((wr[j / 2] >> @as(u3, @intCast((j % 2) * 4))) & 15);
        const w = bf(row, j);
        const e = w - (q * sv + bv);
        const a = q * @abs(sv) + @abs(bv);
        e2 += e * e;
        a2 += a * a;
        w2 += w * w;
    }
    const bound = (@sqrt(e2) + @sqrt(a2) / 256.0 + @sqrt(w2) / 4096.0) * (1.0 + 1e-6);
    c[i] = roundUpF32(bound) catch return false;
    return true;
}

test "a row's bound covers its quantization error" {
    var bytes: [dims * 2]u8 = undefined;
    for (0..dims) |j| std.mem.writeInt(u16, bytes[j * 2 ..][0..2], affine.bf16(@sin(@as(f32, @floatFromInt(j)) * 0.37) * 0.05), .little);
    var words: [dims / 2]u8 = undefined;
    var scales: [dims / 16]u8 = undefined;
    var biases: [dims / 16]u8 = undefined;
    var c: [1]f32 = undefined;
    try std.testing.expect(rowBound(&bytes, &words, &scales, &biases, &c, 0));
    try std.testing.expect(c[0] > 0 and c[0] < 1);
}

test "mx8 row bound covers OCP E4M3 quantization error" {
    var bytes: [dims * 2]u8 = undefined;
    for (0..dims) |j| std.mem.writeInt(u16, bytes[j * 2 ..][0..2], affine.bf16(@sin(@as(f32, @floatFromInt(j)) * 0.37) * 0.05), .little);
    var codes: [dims]u8 = undefined;
    var sf: [Mx8Stage1.cp * 128]u8 = undefined;
    var ce: [1]f32 = undefined;
    var cw: [1]f32 = undefined;
    try std.testing.expect(mx8RowBound(&bytes, &codes, &sf, &ce, &cw, 0));
    try std.testing.expect(ce[0] > 0 and ce[0] < cw[0]);
}

test "Head1b hot-tier partition forms exact bijection with 33280 hot / 215040 cold rows" {
    const gpa = std.testing.allocator;
    var p = try buildVocabPartition(gpa, vocab, null);
    defer p.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 33280), p.hot_total);
    try std.testing.expectEqual(@as(usize, 215040), p.cold_total);
    try std.testing.expectEqual(@as(usize, 0), p.hot_total % 128);
    try std.testing.expectEqual(@as(usize, 0), p.cold_total % 128);
    try std.testing.expectEqual(vocab, p.hot_total + p.cold_total);

    const seen = try gpa.alloc(u8, vocab);
    defer gpa.free(seen);
    @memset(seen, 0);
    for (p.hot_ids, 0..) |gid, idx| {
        const u: usize = @intCast(gid);
        try std.testing.expectEqual(@as(u8, 0), seen[u]);
        seen[u] = 1;
        try std.testing.expectEqual(-@as(i32, @intCast(idx)) - 1, p.row_slot[u]);
    }
    for (p.cold_ids, 0..) |gid, idx| {
        const u: usize = @intCast(gid);
        try std.testing.expectEqual(@as(u8, 0), seen[u]);
        seen[u] = 2;
        try std.testing.expectEqual(@as(i32, @intCast(idx)), p.row_slot[u]);
    }
    for (seen) |s| try std.testing.expect(s == 1 or s == 2);
    // All pinned tool tokens and last 384 special tokens must be in the 3-bit hot tier.
    for (pinned_tool_tokens) |gid| try std.testing.expectEqual(@as(u8, 1), seen[@intCast(gid)]);
    for (vocab - 384..vocab) |u| try std.testing.expectEqual(@as(u8, 1), seen[u]);
    // Hot tokens are interleaved across hot_tiles = 260 tiles (first two hot_ids come from different tiles).
    try std.testing.expectEqual(@as(i32, 0), p.hot_ids[0]);
    try std.testing.expectEqual(@as(i32, 260), p.hot_ids[1]);
}

test "Head1b custom hot-vocab partition deduplicates, clamps out-of-range, and preserves bijection" {
    const gpa = std.testing.allocator;
    const custom = [_]i32{ 50000, -5, 50000, 999999, 42, 123456, 7 };
    var p = try buildVocabPartition(gpa, 2048, &custom);
    defer p.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), p.hot_total % 128);
    try std.testing.expectEqual(@as(usize, 2048), p.hot_total + p.cold_total);
    try std.testing.expect(p.row_slot[42] < 0);
    try std.testing.expect(p.row_slot[7] < 0);
    for (2048 - 384..2048) |u| try std.testing.expect(p.row_slot[u] < 0);
    var seen: [2048]u8 = @splat(0);
    for (p.hot_ids) |gid| seen[@intCast(gid)] += 1;
    for (p.cold_ids) |gid| seen[@intCast(gid)] += 1;
    for (seen) |c| try std.testing.expectEqual(@as(u8, 1), c);
}

test "Head2/Head1b top-k boundary invariant keeps head_k==0 and head_k>64 on exact full BF16" {
    try std.testing.expect(!fastHeadEligible(0, false, vocab, 1));
    try std.testing.expect(!fastHeadEligible(0, false, vocab, 16));
    try std.testing.expect(fastHeadEligible(1, false, vocab, 1));
    try std.testing.expect(fastHeadEligible(1, false, vocab, 16));
    try std.testing.expect(fastHeadEligible(64, false, vocab, 64));
    try std.testing.expect(!fastHeadEligible(65, false, vocab, 1));
    try std.testing.expect(!fastHeadEligible(1, true, vocab, 1));
    try std.testing.expect(!fastHeadEligible(1, false, vocab / 2, 1));
    try std.testing.expect(!fastHeadEligible(1, false, vocab, 0));
    try std.testing.expect(!fastHeadEligible(1, false, vocab, max_rows + 1));
}

test "V16.4 Head1b max_m resolver preserves V16.3 default 64 and cleanly routes M in 17..64 to Mx8Stage1 at max_m=16" {
    const t = std.testing;
    // Default OFF: exact V16.3 invariant (max_m = 64).
    try t.expectEqual(@as(usize, 64), Head1b.resolveMaxM(null, null));
    try t.expectEqual(@as(usize, 64), Head1b.resolveMaxM("bad", "also_bad"));
    // Both TF_THOR_HEAD1B_MAX_M=16 and TF_THOR_V164_HEAD1B_MAX_M=16 work, with V16.4 flag taking precedence.
    try t.expectEqual(@as(usize, 16), Head1b.resolveMaxM(null, "16"));
    try t.expectEqual(@as(usize, 16), Head1b.resolveMaxM("16", null));
    try t.expectEqual(@as(usize, 16), Head1b.resolveMaxM("16", "64"));
    // Clamping bounds [1, max_rows].
    try t.expectEqual(@as(usize, 1), Head1b.resolveMaxM("0", null));
    try t.expectEqual(max_rows, Head1b.resolveMaxM("9999", null));

    // At max_m=16 with Mx8Stage1 fallback loaded: M in 1..16 stays on fast 1-pass Head1b; every M in 17..64 routes to Mx8Stage1.
    for (1..17) |n| {
        try t.expect(Head1b.usesHead1b(n, 16, true));
        try t.expect(Head1b.usesHead1b(n, 64, true));
    }
    for (17..65) |n| {
        try t.expect(Head1b.usesHead1b(n, 64, true)); // default OFF: V16.3 invariant
        try t.expect(!Head1b.usesHead1b(n, 16, true)); // V16.4 max_m=16: routes to exact BF16-refined Mx8Stage1
        // Verify Mx8Stage1 buffer padding and Stage-2 single-chunk invariants for every M in 17..64.
        const rp = (n + 127) & ~@as(usize, 127);
        try t.expectEqual(@as(usize, 128), rp);
        try t.expect(rp <= Mx8Stage1.rp_m);
        try t.expect(n <= stage2_chunk);
        try t.expect(n <= max_rows);
    }
    // Without fallback (EXL3 maybeLoadFromBf16 where mx8==null and q4==null), Head1b stays active for all M.
    try t.expect(Head1b.usesHead1b(35, 16, false));
    try t.expect(Head1b.usesHead1b(128, 16, false));
}

test {
    _ = @import("cuda_head2_topk.zig");
}

test "V19 Lever C: PCA-32 mode resolver, header validation, FNV-1a fingerprint, and M=1..16 Head1b vs M=17..64 PCA-32 routing" {
    const t = std.testing;
    // Default OFF preserves exact Step-0 invariance.
    try t.expectEqual(Pca32Stage1.Mode.off, Pca32Stage1.resolveMode(null));
    try t.expectEqual(Pca32Stage1.Mode.off, Pca32Stage1.resolveMode("0"));
    try t.expectEqual(Pca32Stage1.Mode.off, Pca32Stage1.resolveMode("false"));
    try t.expectEqual(Pca32Stage1.Mode.m17_64, Pca32Stage1.resolveMode("1"));
    try t.expectEqual(Pca32Stage1.Mode.m17_64, Pca32Stage1.resolveMode("m17_64"));
    try t.expectEqual(Pca32Stage1.Mode.all, Pca32Stage1.resolveMode("all"));
    try t.expectEqual(Pca32Stage1.Mode.all, Pca32Stage1.resolveMode("exact"));

    // Mode .m17_64 keeps M=1..16 on fast Head1b and automatically routes M=17..64 to PCA-32 even with default max_m=64.
    for (1..17) |n| {
        try t.expect(Pca32Stage1.head1bEligibleWithPca32(n, 64, false, .m17_64, true));
        try t.expect(!Pca32Stage1.head1bEligibleWithPca32(n, 64, false, .all, true));
    }
    for (17..65) |n| {
        try t.expect(Pca32Stage1.head1bEligibleWithPca32(n, 64, false, .off, true)); // Step-0 default OFF
        try t.expect(!Pca32Stage1.head1bEligibleWithPca32(n, 64, false, .m17_64, true)); // V19 routes M=17..64 -> PCA-32
        try t.expect(!Pca32Stage1.head1bEligibleWithPca32(n, 64, false, .all, true));
    }

    // Header validation accepts exact Q4LMPCA1 layout and rejects fingerprint mismatches fail-closed.
    const fp = Pca32Stage1.fnv1a64("hello-pca32");
    var hdr: Pca32Stage1.Header = .{
        .magic = Pca32Stage1.magic_bytes.*,
        .version = 1,
        .flags = 3,
        .vocab_size = vocab,
        .hidden_size = dims,
        .rank = 32,
        .safety_mult = 1.005,
        .nvfp4_ws2 = 0.00014241536,
        .max_rel_arith_margin = 0.005,
        .lm_fp64 = fp,
        .v_offset = 128,
        .v_bytes = dims * 32 * 2,
        .c_offset = 128 + dims * 32 * 2,
        .c_bytes = vocab * 32 * 2,
        .r_offset = 128 + dims * 32 * 2 + vocab * 32 * 2,
        .r_bytes = vocab * 4,
        .reserved = .{ 0, 0, 0, 0 },
    };
    try t.expectError(error.BadPca32Truncated, Pca32Stage1.parseHeader(std.mem.asBytes(&hdr), fp));
    hdr.lm_fp64 = fp ^ 1;
    try t.expectError(error.BadPca32Fingerprint, Pca32Stage1.parseHeader(std.mem.asBytes(&hdr), fp));
}
