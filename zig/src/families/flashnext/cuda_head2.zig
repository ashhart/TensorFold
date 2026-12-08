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

/// Sampled top_k <= 64 draws on the two-stage head too: auto-on when MXFP8 Stage-1 or high-precision Stage-1 loaded on cc 11.0,
/// else off unless TF_FLASHNEXT_HEAD2_TOPK=1; TF_FLASHNEXT_HEAD2_TOPK=0 always disables.
pub fn topkOn() bool {
    if (std.c.getenv("TF_FLASHNEXT_HEAD2_TOPK")) |v| return !std.mem.eql(u8, std.mem.span(v), "0");
    return if (current) |h2| (h2.mx8 != null or h2.topk_stage1 != null) else false;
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

pub const Head2 = struct {
    q4: ?Q4 = null,
    mx8: ?*Mx8Stage1 = null,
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

        const mx8 = try Mx8Stage1.load(gpa, driver, mod, bytes);
        errdefer if (mx8) |m| m.free(gpa);

        var q4_val: ?Q4 = null;
        errdefer if (q4_val) |*q| q.free();
        var c_q4_dev: ?cuda.DeviceBuffer = null;
        errdefer if (c_q4_dev) |*b| b.free();
        if (mx8 == null or envOn("TF_THOR_HEAD2_KEEP_Q4", true)) {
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
        h2.c = c_q4_dev;
        h2.argmax_keys = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * 8);
        try driver.check(driver.api.cuMemsetD8_v2(h2.argmax_keys.ptr, 0, stage2_chunk * 8), "cuMemsetD8");
        h2.seeds_v = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * max_k * 2);
        h2.seeds_c = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * max_k * 4);
        h2.hn = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        h2.thr = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        h2.count = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
        h2.flag = try cuda.DeviceBuffer.alloc(driver, max_rows * 4);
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
        h2.topk_stage1 = if (mx8 == null) try head2_topk.Stage1.maybeLoad(gpa, driver, mod, bytes, @intCast(@max(sms, 1))) else null;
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

    pub fn free(h2: *Head2, gpa: std.mem.Allocator) void {
        if (current == h2) current = null;
        if (h2.topk_stage1) |st1| st1.free(gpa);
        if (h2.topk_split) |*ts| ts.deinit();
        if (h2.mx8) |m| m.free(gpa);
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
        const use_mx8 = h2.mx8 != null and (h2.q4 == null or n >= 16 or k > 1);
        const use_s1 = !use_mx8 and k > 1 and h2.topk_stage1 != null;
        if (use_mx8) {
            try h2.mx8.?.project(st, s.mixed, out, h2.hn.ptr, h2.count.ptr, h2.flag.ptr, n);
        } else if (use_s1) {
            try h2.topk_stage1.?.project(st, s.mixed, out, n);
        } else {
            _ = try pass.lane(s.mixed, s.xsm, h2.q4.?, out, s.dummy, n, 1);
        }
        const direct_best = best_out != 0 and k == 1 and h2.check == null;
        const clear_y: c_int = if (direct_best) 0 else 1;
        const c_err = if (use_mx8) h2.mx8.?.c_e.ptr else if (use_s1) h2.topk_stage1.?.c.ptr else h2.c.?.ptr;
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
                b.add(if (use_mx8) @as(u64, 0) else hn_at);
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

test {
    _ = @import("cuda_head2_topk.zig");
}
