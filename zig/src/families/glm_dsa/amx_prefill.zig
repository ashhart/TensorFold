//! Concurrent Apple Silicon CPU AMX co-processor (`o_tail`, `qb_tail`, `shared_moe`) for GLM-5.3 prompt prefill.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const platform = @import("sys");
const gpu = @import("gpu.zig");

pub const O_TAIL: u32 = 1024; // o_proj tail cols [5120..6144) (5120 = 80x64 exact M3 Ultra GPU wave)
pub const QB_TAIL: u32 = 640; // q_b_proj tail cols [3456..4096) (3456 = 54x64)
pub const OUT_MAX: usize = @max(O_TAIL, QB_TAIL);
pub const MIN_ROWS: u32 = 256;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;
const QOS_USER_INTERACTIVE: isize = 0x21;
const MAX_JOBS: usize = 1024;

const SgemmFn = *const fn (
    order: c_int,
    transA: c_int,
    transB: c_int,
    M: c_int,
    N: c_int,
    K: c_int,
    alpha: f32,
    A: [*]const f32,
    lda: c_int,
    B: [*]const f32,
    ldb: c_int,
    beta: f32,
    C: [*]f32,
    ldc: c_int,
) callconv(.c) void;

const VvexpfFn = *const fn (z: [*]f32, x: [*]const f32, n: *const c_int) callconv(.c) void;

const gcd = if (builtin.os.tag == .macos) struct {
    extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;
    extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;
    extern "c" fn dispatch_apply_f(
        iterations: usize,
        queue: ?*anyopaque,
        context: ?*anyopaque,
        work: *const fn (?*anyopaque, usize) callconv(.c) void,
    ) void;
} else struct {};

const SiluCtx = struct {
    gu: [*]const f32,
    act: [*]f32,
    tmp: [*]f32,
    vvexpf: ?VvexpfFn,
    rows: usize,
    loc: usize,
    chunks: usize,
};

fn siluWorker(raw: ?*anyopaque, idx: usize) callconv(.c) void {
    const c: *const SiluCtx = @ptrCast(@alignCast(raw.?));
    const r0 = (idx * c.rows) / c.chunks;
    const r1 = ((idx + 1) * c.rows) / c.chunks;
    if (r0 >= r1) return;
    const loc = c.loc;
    if (c.vvexpf) |vexp| {
        for (r0..r1) |r| {
            const g_row = c.gu[r * 2 * loc ..][0..loc];
            const t_row = c.tmp[r * loc ..][0..loc];
            for (0..loc) |k| t_row[k] = -g_row[k];
        }
        const n_el: c_int = @intCast((r1 - r0) * loc);
        const t_ptr = c.tmp + r0 * loc;
        vexp(t_ptr, t_ptr, &n_el);
        for (r0..r1) |r| {
            const g_row = c.gu[r * 2 * loc ..][0..loc];
            const u_row = c.gu[r * 2 * loc + loc ..][0..loc];
            const e_row = c.tmp[r * loc ..][0..loc];
            const a_row = c.act[r * loc ..][0..loc];
            for (0..loc) |k| {
                const sv = (g_row[k] / (1.0 + e_row[k])) * u_row[k];
                a_row[k] = @floatCast(@as(f16, @floatCast(std.math.clamp(sv, -65504.0, 65504.0))));
            }
        }
    } else {
        for (r0..r1) |r| {
            const g_row = c.gu[r * 2 * loc ..][0..loc];
            const u_row = c.gu[r * 2 * loc + loc ..][0..loc];
            const a_row = c.act[r * loc ..][0..loc];
            for (0..loc) |k| {
                const gv = g_row[k];
                const sv = (gv / (1.0 + @exp(-gv))) * u_row[k];
                a_row[k] = @floatCast(@as(f16, @floatCast(std.math.clamp(sv, -65504.0, 65504.0))));
            }
        }
    }
}

/// Per-layer FP32 weights pre-dequantized from FP8 E4M3 (rounded via f16 to match GPU half MMA).
pub const LayerWeights = struct {
    o_tail: ?[]f32 = null, // [O_TAIL, nh*v_dim]
    qb_tail: ?[]f32 = null, // [QB_TAIL, q_lora]
    sh_gu: ?[]f32 = null, // [2*loc, hidden] (gate rows [0..loc), up rows [loc..2*loc))
    sh_down: ?[]f32 = null, // [loc, hidden] transposed for fast NoTrans/NoTrans AMX GEMM
    o_head_n: u32 = 0,
    o_in: u32 = 0,
    qb_head_n: u32 = 0,
    qb_in: u32 = 0,
    loc: u32 = 0,
    hidden: u32 = 0,

    pub fn bytes(w: *const LayerWeights) u64 {
        var b: u64 = 0;
        if (w.o_tail) |s| b += s.len * 4;
        if (w.qb_tail) |s| b += s.len * 4;
        if (w.sh_gu) |s| b += s.len * 4;
        if (w.sh_down) |s| b += s.len * 4;
        return b;
    }

    pub fn deinit(w: *LayerWeights, gpa: std.mem.Allocator) void {
        if (w.o_tail) |s| gpa.free(s);
        if (w.qb_tail) |s| gpa.free(s);
        if (w.sh_gu) |s| gpa.free(s);
        if (w.sh_down) |s| gpa.free(s);
        w.* = .{};
    }
};

pub const JobKind = enum(u8) { o_tail, qb_tail, shared_moe };

pub const Job = struct {
    kind: JobKind,
    w: *const LayerWeights,
    rows: u32,
    x_ptr: [*]const f32,
    x_stride: u32,
};

const fp8_lut: [256]f32 = blk: {
    @setEvalBranchQuota(4000);
    var t: [256]f32 = undefined;
    for (0..256) |i| {
        const b: u16 = @intCast(i);
        const h_bits: u16 = ((b & 0x7F) << 7) | ((b & 0x80) << 8);
        const h: f16 = @bitCast(h_bits);
        t[i] = @as(f32, @floatCast(h)) * 256.0;
    }
    break :blk t;
};

/// Dequantize FP8 block-128 rows `[r0, r0+nr)` of `[*, cols]` into FP32 (rounded via f16 to match GPU MMA).
pub fn dequantFp8Block(w_bytes: []const u8, s_bytes: []const u8, r0: usize, nr: usize, cols: usize, dst: []f32) void {
    const sb_cols = cols / 128;
    const scales: [*]const f32 = @ptrCast(@alignCast(s_bytes.ptr));
    for (0..nr) |ri| {
        const gr = r0 + ri;
        const sb_r = gr / 128;
        const src_row = w_bytes[gr * cols ..][0..cols];
        const dst_row = dst[ri * cols ..][0..cols];
        for (0..sb_cols) |kb| {
            const sc = scales[sb_r * sb_cols + kb];
            const base = kb * 128;
            for (0..128) |k| dst_row[base + k] = @floatCast(@as(f16, @floatCast(fp8_lut[src_row[base + k]] * sc)));
        }
    }
}

/// Dequantize FP8 block-128 `[rows, cols]` into transposed `[cols, rows]` FP32 (for fast `NoTrans/NoTrans` AMX GEMM).
pub fn dequantFp8BlockT(w_bytes: []const u8, s_bytes: []const u8, rows: usize, cols: usize, dst_t: []f32) void {
    const sb_cols = cols / 128;
    const scales: [*]const f32 = @ptrCast(@alignCast(s_bytes.ptr));
    for (0..rows) |r| {
        const sb_r = r / 128;
        const src_row = w_bytes[r * cols ..][0..cols];
        for (0..sb_cols) |kb| {
            const sc = scales[sb_r * sb_cols + kb];
            const base = kb * 128;
            for (0..128) |k| dst_t[(base + k) * rows + r] = @floatCast(@as(f16, @floatCast(fp8_lut[src_row[base + k]] * sc)));
        }
    }
}

/// Dequantize Shared Expert (expert `exp_idx`) gate+up `[2*loc, hidden]` and transposed down `[loc, hidden]`.
pub fn loadSharedExpert(
    gpa: std.mem.Allocator,
    lw: *LayerWeights,
    gate_w: []const u8,
    gate_s: []const u8,
    up_w: []const u8,
    up_s: []const u8,
    down_w: []const u8,
    down_s: []const u8,
    exp_idx: usize,
    loc: usize,
    hidden: usize,
) !void {
    const loc_b = loc / 128;
    const hid_b = hidden / 128;
    const gu_w_sz = loc * hidden;
    const gu_s_sz = loc_b * hid_b * 4;
    const dn_w_sz = hidden * loc;
    const dn_s_sz = hid_b * loc_b * 4;
    const sh_gu = try gpa.alloc(f32, 2 * loc * hidden);
    errdefer gpa.free(sh_gu);
    const sh_down = try gpa.alloc(f32, hidden * loc);
    errdefer gpa.free(sh_down);
    dequantFp8Block(gate_w[exp_idx * gu_w_sz ..][0..gu_w_sz], gate_s[exp_idx * gu_s_sz ..][0..gu_s_sz], 0, loc, hidden, sh_gu[0 .. loc * hidden]);
    dequantFp8Block(up_w[exp_idx * gu_w_sz ..][0..gu_w_sz], up_s[exp_idx * gu_s_sz ..][0..gu_s_sz], 0, loc, hidden, sh_gu[loc * hidden ..][0 .. loc * hidden]);
    dequantFp8BlockT(down_w[exp_idx * dn_w_sz ..][0..dn_w_sz], down_s[exp_idx * dn_s_sz ..][0..dn_s_sz], hidden, loc, sh_down);
    lw.sh_gu = sh_gu;
    lw.sh_down = sh_down;
    lw.loc = @intCast(loc);
    lw.hidden = @intCast(hidden);
}

/// Opt-in CPU AMX co-processor gate (TF_GLM_AMX_PREFILL=1); default off keeps GPU-only prefill.
pub fn enabledFrom(opt_in: ?bool) bool {
    return opt_in orelse false;
}

pub fn isEnabled() bool {
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return false;
    return enabledFrom(platform.environment.read(bool, "TF_GLM_AMX_PREFILL", false) catch false);
}

fn reached(a: u32, b: u32) bool {
    return @as(i32, @bitCast(a -% b)) >= 0;
}

/// Persistent CPU AMX co-processor context with monotonic `u32` sequence numbers (0 stale-counter races!).
pub const Context = struct {
    gpa: std.mem.Allocator,
    lib: std.DynLib,
    sgemm: SgemmFn,
    vvexpf: ?VvexpfFn,
    sync: mtl.Buffer, // [0]=gpu_kick, [1]=cpu_done, [2]=gpu_gave_up (monotonic, never reset!)
    out: mtl.Buffer, // [prompt_rows * OUT_MAX] f32 shared
    sh_out: mtl.Buffer, // [prompt_rows * hidden] f32 shared
    sh_gu: []f32,
    sh_act: []f32,
    sh_tmp: []f32,
    jobs: [MAX_JOBS]Job = undefined,
    queued: std.atomic.Value(u32) = .init(0),
    active: std.atomic.Value(u32) = .init(0), // 0=idle, 1=running batch, 2=stop
    thread: ?std.Thread = null,
    seq: u32 = 0,
    hidden: u32,
    max_loc: u32,
    t_kind: [3]u64 = @splat(0),
    n_kind: [3]u32 = @splat(0),

    pub fn tryInit(gpa: std.mem.Allocator, device: mtl.Device, hidden: u32, loc: u32) !?*Context {
        if (!isEnabled()) return null;
        var lib = std.DynLib.open("/System/Library/Frameworks/Accelerate.framework/Accelerate") catch return null;
        const sgemm = lib.lookup(SgemmFn, "cblas_sgemm") orelse {
            lib.close();
            return null;
        };
        const vvexpf = lib.lookup(VvexpfFn, "vvexpf");
        const P: usize = gpu.prompt_rows;
        const sh = mtl.ResourceOptions.shared;
        const ctx = try gpa.create(Context);
        errdefer gpa.destroy(ctx);
        const sync_buf = try device.buffer(64, sh);
        errdefer sync_buf.deinit();
        @memset(sync_buf.slice(u32, 16), 0);
        const out_buf = try device.buffer(P * OUT_MAX * 4, sh);
        errdefer out_buf.deinit();
        @memset(out_buf.slice(f32, P * OUT_MAX), 0);
        const sh_out_buf = try device.buffer(P * @as(usize, hidden) * 4, sh);
        errdefer sh_out_buf.deinit();
        @memset(sh_out_buf.slice(f32, P * @as(usize, hidden)), 0);
        const sh_gu = try gpa.alloc(f32, P * 2 * @as(usize, loc));
        errdefer gpa.free(sh_gu);
        @memset(sh_gu, 0);
        const sh_act = try gpa.alloc(f32, P * @as(usize, loc));
        errdefer gpa.free(sh_act);
        @memset(sh_act, 0);
        const sh_tmp = try gpa.alloc(f32, P * @as(usize, loc));
        errdefer gpa.free(sh_tmp);
        @memset(sh_tmp, 0);

        ctx.* = .{
            .gpa = gpa,
            .lib = lib,
            .sgemm = sgemm,
            .vvexpf = vvexpf,
            .sync = sync_buf,
            .out = out_buf,
            .sh_out = sh_out_buf,
            .sh_gu = sh_gu,
            .sh_act = sh_act,
            .sh_tmp = sh_tmp,
            .hidden = hidden,
            .max_loc = loc,
        };
        ctx.thread = try std.Thread.spawn(.{}, workerMain, .{ctx});
        return ctx;
    }

    pub fn deinit(ctx: *Context) void {
        ctx.active.store(2, .release);
        if (ctx.thread) |t| t.join();
        ctx.gpa.free(ctx.sh_tmp);
        ctx.gpa.free(ctx.sh_act);
        ctx.gpa.free(ctx.sh_gu);
        ctx.sh_out.deinit();
        ctx.out.deinit();
        ctx.sync.deinit();
        ctx.lib.close();
        ctx.gpa.destroy(ctx);
    }

    pub fn beginBatch(ctx: *Context) void {
        ctx.t_kind = @splat(0);
        ctx.n_kind = @splat(0);
        ctx.active.store(1, .release);
    }

    pub fn endBatch(ctx: *Context) void {
        ctx.active.store(0, .release);
        const prof = platform.environment.read(bool, "TF_GLM_PROMPT_PROFILE", false) catch false;
        if (prof and ctx.n_kind[0] + ctx.n_kind[1] + ctx.n_kind[2] > 0) {
            const g = @atomicLoad(u32, &ctx.sync.slice(u32, 4)[2], .acquire);
            const avg = struct {
                fn f(t: u64, n: u32) f64 {
                    return if (n > 0) @as(f64, @floatFromInt(t)) / (24_000.0 * @as(f64, @floatFromInt(n))) else 0.0;
                }
            }.f;
            std.log.info("amx batch: o=({d} avg={d:.2}ms) qb=({d} avg={d:.2}ms) sh=({d} avg={d:.2}ms) gave_up={d}", .{
                ctx.n_kind[0], avg(ctx.t_kind[0], ctx.n_kind[0]),
                ctx.n_kind[1], avg(ctx.t_kind[1], ctx.n_kind[1]),
                ctx.n_kind[2], avg(ctx.t_kind[2], ctx.n_kind[2]),
                g,
            });
        }
    }

    /// Enqueue one AMX job (returns monotonic `u32` `seq`, or null if batch not active or ring full).
    pub fn enqueue(ctx: *Context, job: Job) ?u32 {
        if (ctx.active.load(.acquire) != 1) return null;
        const done = @atomicLoad(u32, &ctx.sync.slice(u32, 4)[1], .acquire);
        if ((ctx.seq -% done) >= MAX_JOBS - 2) return null;
        const idx = ctx.seq;
        ctx.jobs[idx % MAX_JOBS] = job;
        const seq = idx +% 1;
        ctx.seq = seq;
        ctx.queued.store(seq, .release);
        return seq;
    }

    fn runJob(ctx: *Context, j: *const Job) void {
        const m: c_int = @intCast(j.rows);
        const out_f = ctx.out.slice(f32, gpu.prompt_rows * OUT_MAX);
        switch (j.kind) {
            .o_tail => {
                const w = j.w.o_tail orelse return;
                ctx.sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, m, @intCast(O_TAIL), @intCast(j.w.o_in), 1.0, j.x_ptr, @intCast(j.x_stride), w.ptr, @intCast(j.w.o_in), 0.0, out_f.ptr, @intCast(O_TAIL));
            },
            .qb_tail => {
                const w = j.w.qb_tail orelse return;
                ctx.sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, m, @intCast(QB_TAIL), @intCast(j.w.qb_in), 1.0, j.x_ptr, @intCast(j.x_stride), w.ptr, @intCast(j.w.qb_in), 0.0, out_f.ptr, @intCast(QB_TAIL));
            },
            .shared_moe => {
                const w_gu = j.w.sh_gu orelse return;
                const w_dn = j.w.sh_down orelse return;
                const loc: usize = j.w.loc;
                const hid: usize = j.w.hidden;
                const rows: usize = j.rows;
                ctx.sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, m, @intCast(2 * loc), @intCast(hid), 1.0, j.x_ptr, @intCast(j.x_stride), w_gu.ptr, @intCast(hid), 0.0, ctx.sh_gu.ptr, @intCast(2 * loc));
                const chunks: usize = @min(@as(usize, 16), rows);
                var sctx: SiluCtx = .{ .gu = ctx.sh_gu.ptr, .act = ctx.sh_act.ptr, .tmp = ctx.sh_tmp.ptr, .vvexpf = ctx.vvexpf, .rows = rows, .loc = loc, .chunks = chunks };
                if (comptime builtin.os.tag == .macos) {
                    gcd.dispatch_apply_f(chunks, gcd.dispatch_get_global_queue(QOS_USER_INTERACTIVE, 0), @ptrCast(&sctx), siluWorker);
                } else {
                    for (0..chunks) |ci| siluWorker(@ptrCast(&sctx), ci);
                }
                const sh_o = ctx.sh_out.slice(f32, gpu.prompt_rows * @as(usize, ctx.hidden));
                ctx.sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS, m, @intCast(hid), @intCast(loc), 1.0, ctx.sh_act.ptr, @intCast(loc), w_dn.ptr, @intCast(hid), 0.0, sh_o.ptr, @intCast(hid));
            },
        }
    }

    fn workerMain(ctx: *Context) void {
        if (comptime builtin.os.tag == .macos) {
            _ = gcd.pthread_set_qos_class_self_np(0x21, 0);
        }
        const s = ctx.sync.slice(u32, 4);
        var done: u32 = 0;
        while (true) {
            const st = ctx.active.load(.acquire);
            if (st == 2) return;
            const kicked = @atomicLoad(u32, &s[0], .acquire);
            const q = ctx.queued.load(.acquire);
            if (kicked != done and reached(kicked, done +% 1) and reached(q, done +% 1)) {
                const j = &ctx.jobs[done % MAX_JOBS];
                const t0 = platform.c.mach_absolute_time();
                ctx.runJob(j);
                const dt = platform.c.mach_absolute_time() - t0;
                const ki: usize = @backingInt(j.kind);
                ctx.t_kind[ki] += dt;
                ctx.n_kind[ki] += 1;
                done +%= 1;
                @atomicStore(u32, &s[1], done, .release);
            } else if (st == 0) {
                const ts: platform.c.timespec = .{ .sec = 0, .nsec = 200_000 };
                _ = platform.c.nanosleep(&ts, null);
            } else {
                std.atomic.spinLoopHint();
            }
        }
    }
};
