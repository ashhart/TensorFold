//! AGX Thor's (sm_110) prompt-row dense lane. The lane matmul (qmmf.cu) runs on mma.sync, which datacenter Blackwell
//! keeps far below its tcgen05 rate (K2 spike: qmmf took 31% of an 8k prompt on Thor). A family marks, at load, the
//! weights production's prompt path (thor_dense.py) runs on cuBLAS (`prepare`); calls of at least
//! `TF_THOR_LANE_MIN_ROWS` rows (prompt passes; decode, drafts and verify stay far below it) on those weights unpack the
//! MXFP8 or BF16 weight to row-major bf16 (exact, thor_lane.cu) and multiply on cuBLASLt's sm_110 kernels with fp32
//! sums, the weight's scale and one rounding: production's precision for the same operation. One cuBLASLt algorithm a
//! (n, k, row stride, output) is chosen at `canonical_rows` and kept for every row count, so a row's bits never depend
//! on the rows beside it; `prepare` builds it and loads its kernel, so no request pays for either. Unmarked weights,
//! fewer rows, or `TF_THOR_LANE=0` keep qmmf.cu bit for bit; any GPU other than compute capability 11.0 never loads it.
//! qmmf.Lane holds the one a family attaches and asks it first (Lane.matmulOut).
const std = @import("std");
const qmmf = @import("qmmf.zig");
const lt_ = @import("cublaslt.zig");
const driver_ = @import("driver.zig");
const memory = @import("memory.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");

const Driver = driver_.Driver;
const DeviceBuffer = memory.DeviceBuffer;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const capability = 110;
pub const env = "TF_THOR_LANE";
pub const rows_env = "TF_THOR_LANE_MIN_ROWS";
pub const mx8_gemm_env = "TF_THOR_LANE_MXFP8_GEMM";
pub const mx8_min_n_env = "TF_THOR_LANE_MXFP8_MIN_N";
pub const default_min_rows: usize = 128;
pub const default_mx8_min_n: usize = 4096;
/// Unpacked weight bytes one call may take (Flash Next's widest prompt projection is 16480 x 2560 bf16, 84 MB).
pub const scratch_bytes: usize = 96 << 20;
pub const workspace_bytes: usize = 32 << 20;
/// The rows each shape's algorithm is chosen at; every other row count keeps it.
pub const canonical_rows: u64 = 8192;
/// UE8M0 group scales whose MXFP8 values production unpacks to bf16 (thor_dense.prepare: 3..134); a weight with any
/// other scale stays on qmmf.cu, as there.
pub const scale_lo: u8 = 3;
pub const scale_hi: u8 = 134;

/// Unset: `default_on`. On since 2026-10-30 (session 3, runs p3q-r1/r2): the architect's served quality rule passed
/// (teacher-forced agreement with production 99.37% vs 98.94% lane off, KL no worse; every free-running split from
/// production at a near-tie); "0" keeps qmmf.cu.
pub const default_on = true;
pub fn enabled(v: ?[]const u8) bool {
    const s = v orelse return default_on;
    return !std.mem.eql(u8, s, "0");
}

/// TF_THOR_LANE_MIN_ROWS: unset, the default; otherwise 64 or more (decode and verify rounds stay on qmmf.cu).
pub fn minRowsFrom(v: ?[]const u8) !usize {
    const s = v orelse return default_min_rows;
    const n = std.fmt.parseInt(usize, s, 10) catch return error.BadThorLaneRows;
    if (n < 64) return error.BadThorLaneRows;
    return n;
}

fn mx8MinNFrom(v: ?[]const u8) usize {
    const s = v orelse return default_mx8_min_n;
    return std.fmt.parseInt(usize, s, 10) catch default_mx8_min_n;
}

fn up256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

const Mx8Layout = struct {
    w_q: usize,
    w_sf: usize,
    x_q: usize,
    x_sf: usize,
    total: usize,

    fn of(m: usize, n: usize, k: usize) Mx8Layout {
        const cp = ((k / 32) + 3) & ~@as(usize, 3);
        const rp_n = (n + 127) & ~@as(usize, 127);
        const rp_m = (m + 127) & ~@as(usize, 127);
        var o: usize = 0;
        const w_q = o;
        o += up256(n * k);
        const w_sf = o;
        o += up256(rp_n * cp);
        const x_q = o;
        o += up256(m * k);
        const x_sf = o;
        o += up256(rp_m * cp);
        return .{ .w_q = w_q, .w_sf = w_sf, .x_q = x_q, .x_sf = x_sf, .total = o };
    }
};

const Key = struct { m: u64, n: u64, k: u64, ld: u64, out: u8, mx8: bool = false };

const Plan = struct {
    desc: lt_.MatmulDesc,
    a: lt_.Layout,
    b: lt_.Layout,
    c: lt_.Layout,
    algo: lt_.Algo = undefined,
    ws: usize = 0,

    fn deinit(p: *Plan, api: lt_.Api) void {
        _ = api.cublasLtMatrixLayoutDestroy(p.c);
        _ = api.cublasLtMatrixLayoutDestroy(p.b);
        _ = api.cublasLtMatrixLayoutDestroy(p.a);
        _ = api.cublasLtMatmulDescDestroy(p.desc);
    }
};

pub const Thor = struct {
    gpa: std.mem.Allocator,
    lt: lt_.Library,
    handle: lt_.Handle,
    mod: Module,
    unpack_mx: Function,
    unpack_bf: Function,
    unpack_rht4: ?Function = null,
    repack_mx: ?Function = null,
    repack_rht4: ?Function = null,
    quant_mx: ?Function = null,
    mx8_gemm: bool = false,
    mx8_min_n: usize = default_mx8_min_n,
    scratch: DeviceBuffer,
    workspace: DeviceBuffer,
    min_rows: usize,
    sms: usize,
    /// The one stream calls may come from: the unpacked weight lives in one scratch buffer.
    stream: ?u64 = null,
    algos: std.AutoHashMapUnmanaged(Key, lt_.Algo) = .empty,
    plans: std.AutoHashMapUnmanaged(Key, Plan) = .empty,
    /// The weights `prepare` took, by their packed codes' device address.
    marked: std.AutoHashMapUnmanaged(u64, void) = .empty,
    warned: bool = false,

    /// The switch on (TF_THOR_LANE), then `open`; null otherwise.
    pub fn load(d: *const Driver) !?*Thor {
        if (!enabled(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        return open(d);
    }

    /// Compute capability 11.0 with cuBLASLt present, whatever the switch says (tests); null otherwise.
    pub fn open(d: *const Driver) !?*Thor {
        if (!kernels.available) return null;
        if ((try d.capability(0)) != capability) return null;
        const min_rows = try minRowsFrom(if (std.c.getenv(rows_env)) |v| std.mem.span(v) else null);
        const mx8_wanted = enabled(if (std.c.getenv(mx8_gemm_env)) |v| std.mem.span(v) else null);
        const mx8_min_n = mx8MinNFrom(if (std.c.getenv(mx8_min_n_env)) |v| std.mem.span(v) else null);
        var lt = lt_.Library.open() catch |e| {
            std.log.warn("thor lane: cuBLASLt unavailable ({s}); prompt rows stay on qmmf.cu", .{@errorName(e)});
            return null;
        };
        errdefer lt.close();
        const gpa = std.heap.c_allocator;
        const t = try gpa.create(Thor);
        errdefer gpa.destroy(t);
        var handle: lt_.Handle = null;
        try lt.check(lt.api.cublasLtCreate(&handle), "cublasLtCreate");
        errdefer _ = lt.api.cublasLtDestroy(handle);
        var mod = try Module.load(d, kernels.thor_lane);
        errdefer mod.unload();
        var device: c_int = 0;
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGet(&device, 0), "cuDeviceGet");
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, device), "cuDeviceGetAttribute");
        var scratch = try DeviceBuffer.alloc(d, scratch_bytes);
        errdefer scratch.free();
        const workspace = try DeviceBuffer.alloc(d, workspace_bytes);
        const unpack_rht4 = mod.function("tf_thor_lane_unpack_rht4_bf16") catch null;
        const repack_mx = if (mx8_wanted) mod.function("tf_thor_lane_repack_mxfp8") catch null else null;
        const repack_rht4 = if (mx8_wanted) mod.function("tf_thor_lane_repack_rht4_mx8") catch null else null;
        const quant_mx = if (mx8_wanted) mod.function("tf_thor_lane_quant_mxfp8") catch null else null;
        const mx8_on = mx8_wanted and repack_mx != null and quant_mx != null;
        t.* = .{
            .gpa = gpa,
            .lt = lt,
            .handle = handle,
            .mod = mod,
            .unpack_mx = try mod.function("tf_thor_lane_unpack_mxfp8"),
            .unpack_bf = try mod.function("tf_thor_lane_unpack_bf16"),
            .unpack_rht4 = unpack_rht4,
            .repack_mx = repack_mx,
            .repack_rht4 = repack_rht4,
            .quant_mx = quant_mx,
            .mx8_gemm = mx8_on,
            .mx8_min_n = mx8_min_n,
            .scratch = scratch,
            .workspace = workspace,
            .min_rows = min_rows,
            .sms = @intCast(sms),
        };
        if (mx8_on) {
            std.log.info("thor lane: prompt rows (>= {d}) on cuBLASLt (native MXFP8xMXFP8 VEC32_UE8M0 for MXFP8 weights N >= {d}; {s}=0 uses BF16 unpack)", .{ min_rows, mx8_min_n, mx8_gemm_env });
        } else {
            std.log.info("thor lane: prompt rows (>= {d}) of MXFP8/BF16 lane weights on cuBLASLt ({s}=0 keeps qmmf.cu)", .{ min_rows, env });
        }
        return t;
    }

    pub fn unload(t: *Thor) void {
        var it = t.plans.valueIterator();
        while (it.next()) |p| p.deinit(t.lt.api);
        t.plans.deinit(t.gpa);
        t.algos.deinit(t.gpa);
        t.marked.deinit(t.gpa);
        t.workspace.free();
        t.scratch.free();
        t.mod.unload();
        _ = t.lt.api.cublasLtDestroy(t.handle);
        t.lt.close();
        t.gpa.destroy(t);
    }

    /// At load, one weight a family puts on this lane: MXFP8 or BF16 that fits the scratch, every MXFP8 scale inside
    /// [scale_lo, scale_hi] (`scales`: the packed scale bytes on the host). Marks it, then runs one call a output type
    /// on `x` and `y` (device scratch of min_rows rows of the widest k, and of the widest n in fp32) so its algorithm,
    /// plans and cuBLASLt kernel exist before any request. False: the weight stays on qmmf.cu.
    pub fn prepare(t: *Thor, s: Stream, w: qmmf.Weight, scales: ?[]const u8, x: u64, y: u64) !bool {
        if (w.mode != .mxfp8 and w.mode != .bf16 and w.mode != .rht4) return false;
        if (w.mode == .rht4 and (t.unpack_rht4 == null or w.row_scales == 0)) return false;
        const k: usize = w.k;
        if (k % qmmf.group != 0 or w.n % 4 != 0 or @as(usize, w.npad) * k * 2 > scratch_bytes) return false;
        if (w.mode == .mxfp8 and !exactScales(scales orelse return false, w.n, w.k)) return false;
        if (w.n % 8 == 0) try t.run(s, x, k, t.min_rows, w, y, .bf16);
        try t.run(s, x, k, t.min_rows, w, y, .f32);
        try t.marked.put(t.gpa, w.codes, {});
        return true;
    }

    /// Output-aware eligibility: `.f32` outputs require n % 4 == 0 (16B aligned), `.bf16` requires n % 8 == 0.
    pub fn takesOut(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize, out: qmmf.Out) bool {
        if (out == .bf16 and w.n % 8 != 0) return false;
        return t.takes(s, m, w, ldx);
    }

    /// The calls this lane takes: enough rows on a prepared weight, aligned rows, and the one stream the scratch
    /// belongs to (another stream's calls stay on qmmf.cu, said once).
    pub fn takes(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize) bool {
        if (m < t.min_rows or !t.marked.contains(w.codes)) return false;
        if (ldx < w.k or ldx % 8 != 0) return false;
        const h: u64 = if (s.handle) |p| @intFromPtr(p) else 0;
        if (t.stream == null) t.stream = h;
        if (t.stream.? == h) return true;
        if (!t.warned) std.log.warn("thor lane: a second stream; its prompt rows stay on qmmf.cu", .{});
        t.warned = true;
        return false;
    }

    /// Whether this call uses native Blackwell block-scaled MXFP8 x MXFP8 cuBLASLt instead of BF16 unpack.
    /// Exact BF16 weights (`w.mode == .bf16`) are 100% untouched; narrow N stays on BF16 where standalone X quant loses.
    fn useMx8(t: *const Thor, m: usize, w: qmmf.Weight) bool {
        const ok_mode = w.mode == .mxfp8 or (w.mode == .rht4 and t.repack_rht4 != null and w.row_scales != 0);
        if (!t.mx8_gemm or !ok_mode) return false;
        if (w.n < t.mx8_min_n or w.k < 1024 or w.n % 16 != 0 or w.k % 128 != 0) return false;
        return Mx8Layout.of(m, w.n, w.k).total <= scratch_bytes;
    }

    /// y [m, n] (bf16 or fp32) = x [m, k] (rows `ldx` apart) times w, fp32 sums times w.scale, one rounding.
    pub fn run(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out) !void {
        if (t.useMx8(m, w)) {
            if (t.planMx8(m, w.n, w.k, out)) |p| {
                const lay = Mx8Layout.of(m, w.n, w.k);
                const w_q = t.scratch.ptr + lay.w_q;
                const w_sf = t.scratch.ptr + lay.w_sf;
                const x_q = t.scratch.ptr + lay.x_q;
                const x_sf = t.scratch.ptr + lay.x_sf;
                try t.repackMx8(s, w, w_q, w_sf);
                try t.quantMx8(s, x, ldx, m, w.k, x_q, x_sf);
                const zero: f32 = 0;
                try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w.scale, w_q, p.a, x_q, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(mx8)");
                return;
            } else |_| {}
        }
        try t.unpack(s, w);
        const p = try t.plan(m, w.n, w.k, ldx, out);
        const zero: f32 = 0;
        try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w.scale, t.scratch.ptr, p.a, x, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul");
    }

    fn repackMx8(t: *Thor, s: Stream, w: qmmf.Weight, out_q: u64, out_sf: u64) !void {
        if (w.mode == .rht4) {
            const runs: usize = @as(usize, w.npad) * (w.k / 64) * 4;
            var a: launch_.Args = .{};
            a.add(w.codes);
            a.add(w.scales);
            a.add(w.row_scales);
            a.add(out_q);
            a.add(out_sf);
            a.add(@as(i32, @intCast(w.n)));
            a.add(@as(i32, @intCast(w.k)));
            a.add(@as(i64, @intCast(runs)));
            const blocks = @min((runs + 255) / 256, t.sms * 16);
            return launch_.launch(t.repack_rht4.?, .{
                .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &a);
        }
        const rp_n = (@as(usize, w.n) + 127) & ~@as(usize, 127);
        const runs: usize = rp_n * w.k / 8;
        var a: launch_.Args = .{};
        a.add(w.codes);
        a.add(w.scales);
        a.add(out_q);
        a.add(out_sf);
        a.add(@as(i32, @intCast(w.n)));
        a.add(@as(i32, @intCast(w.npad)));
        a.add(@as(i32, @intCast(w.k)));
        a.add(@as(i64, @intCast(runs)));
        const blocks = @min((runs + 255) / 256, t.sms * 16);
        try launch_.launch(t.repack_mx.?, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn quantMx8(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, k: usize, out_q: u64, out_sf: u64) !void {
        const rp_m = (m + 127) & ~@as(usize, 127);
        const total_threads: usize = rp_m * (k / 32) * 4;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(out_q);
        a.add(out_sf);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intCast(ldx)));
        const blocks = @min((total_threads + 255) / 256, t.sms * 16);
        try launch_.launch(t.quant_mx.?, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn planMx8(t: *Thor, m: usize, n: usize, k: usize, out: qmmf.Out) !*const Plan {
        const key: Key = .{ .m = m, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .mx8 = true };
        if (t.plans.getPtr(key)) |p| return p;
        const algo = try t.algoForMx8(n, k, out);
        const lay = Mx8Layout.of(m, n, k);
        var p = try t.makeMx8(m, n, k, out, t.scratch.ptr + lay.w_sf, t.scratch.ptr + lay.x_sf);
        errdefer p.deinit(t.lt.api);
        var checked: lt_.Heuristic = undefined;
        const st = t.lt.api.cublasLtMatmulAlgoCheck(t.handle, p.desc, p.a, p.b, p.c, p.c, &algo, &checked);
        if (st != 0 or checked.state != 0 or checked.workspace_size > workspace_bytes) {
            return error.NoAlgorithm;
        }
        p.algo = algo;
        p.ws = checked.workspace_size;
        try t.plans.put(t.gpa, key, p);
        return t.plans.getPtr(key).?;
    }

    fn algoForMx8(t: *Thor, n: usize, k: usize, out: qmmf.Out) !lt_.Algo {
        const key: Key = .{ .m = 0, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .mx8 = true };
        if (t.algos.get(key)) |a| return a;
        const api = t.lt.api;
        const lay = Mx8Layout.of(canonical_rows, n, k);
        var p = try t.makeMx8(canonical_rows, n, k, out, t.scratch.ptr + lay.w_sf, t.scratch.ptr + lay.x_sf);
        defer p.deinit(api);
        var pref: lt_.Preference = null;
        try t.lt.check(api.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = workspace_bytes;
        try t.lt.check(api.cublasLtMatmulPreferenceSetAttribute(pref, lt_.pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
        var found: [1]lt_.Heuristic = undefined;
        var count: c_int = 0;
        try t.lt.check(api.cublasLtMatmulAlgoGetHeuristic(t.handle, p.desc, p.a, p.b, p.c, p.c, pref, 1, &found, &count), "cublasLtMatmulAlgoGetHeuristic(mx8)");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        try t.algos.put(t.gpa, key, found[0].algo);
        return found[0].algo;
    }

    fn makeMx8(t: *Thor, m: u64, n: u64, k: u64, out: qmmf.Out, w_sf: u64, x_sf: u64) !Plan {
        const api = t.lt.api;
        var p: Plan = .{ .desc = null, .a = null, .b = null, .c = null };
        try t.lt.check(api.cublasLtMatmulDescCreate(&p.desc, lt_.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(p.desc);
        const ta: c_int = @backingInt(lt_.Op.t);
        const tb: c_int = @backingInt(lt_.Op.n);
        const sm: c_int = lt_.scale_vec32_ue8m0;
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transb, &tb, @sizeOf(c_int)), "set transb");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_mode, &sm, @sizeOf(c_int)), "set a scale mode");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_mode, &sm, @sizeOf(c_int)), "set b scale mode");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr");
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.a, .e4m3, k, n, @intCast(k)), "layout W(e4m3)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.a);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.b, .e4m3, k, m, @intCast(k)), "layout X(e4m3)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.b);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.c, if (out == .f32) .f32 else .bf16, n, m, @intCast(n)), "layout D");
        return p;
    }

    /// w's packed bytes to row-major bf16 [n, k] in the scratch buffer, on `s`.
    pub fn unpack(t: *Thor, s: Stream, w: qmmf.Weight) !void {
        if (w.mode == .rht4) {
            const runs: usize = @as(usize, w.npad) * (w.k / 64) * 4;
            var a: launch_.Args = .{};
            a.add(w.codes);
            a.add(w.scales);
            a.add(w.row_scales);
            a.add(t.scratch.ptr);
            a.add(@as(i32, @intCast(w.n)));
            a.add(@as(i32, @intCast(w.k)));
            a.add(@as(i64, @intCast(runs)));
            const blocks = @min((runs + 255) / 256, t.sms * 16);
            return launch_.launch(t.unpack_rht4.?, .{
                .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &a);
        }
        const per: usize = if (w.mode == .mxfp8) 8 else 4;
        const runs: usize = @as(usize, w.npad) * w.k / per;
        var a: launch_.Args = .{};
        a.add(w.codes);
        if (w.mode == .mxfp8) a.add(w.scales);
        a.add(t.scratch.ptr);
        a.add(@as(i32, @intCast(w.n)));
        a.add(@as(i32, @intCast(w.k)));
        a.add(@as(i64, @intCast(runs)));
        const blocks = @min((runs + 255) / 256, t.sms * 16);
        try launch_.launch(if (w.mode == .mxfp8) t.unpack_mx else t.unpack_bf, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn plan(t: *Thor, m: usize, n: usize, k: usize, ldx: usize, out: qmmf.Out) !*const Plan {
        const key: Key = .{ .m = m, .n = n, .k = k, .ld = ldx, .out = @intFromEnum(out) };
        if (t.plans.getPtr(key)) |p| return p;
        const algo = try t.algoFor(n, k, ldx, out);
        var p = try t.make(m, n, k, ldx, out);
        errdefer p.deinit(t.lt.api);
        var checked: lt_.Heuristic = undefined;
        const st = t.lt.api.cublasLtMatmulAlgoCheck(t.handle, p.desc, p.a, p.b, p.c, p.c, &algo, &checked);
        if (st != 0 or checked.state != 0 or checked.workspace_size > workspace_bytes) {
            std.log.err("thor lane: the ({d}, {d}, {d}) algorithm does not run {d} rows ({d}/{d})", .{ n, k, ldx, m, st, checked.state });
            return error.NoAlgorithm;
        }
        p.algo = algo;
        p.ws = checked.workspace_size;
        try t.plans.put(t.gpa, key, p);
        return t.plans.getPtr(key).?;
    }

    /// The heuristic's first algorithm for (canonical_rows, n, k, ldx, out), kept for every row count.
    fn algoFor(t: *Thor, n: usize, k: usize, ldx: usize, out: qmmf.Out) !lt_.Algo {
        const key: Key = .{ .m = 0, .n = n, .k = k, .ld = ldx, .out = @intFromEnum(out) };
        if (t.algos.get(key)) |a| return a;
        const api = t.lt.api;
        var p = try t.make(canonical_rows, n, k, ldx, out);
        defer p.deinit(api);
        var pref: lt_.Preference = null;
        try t.lt.check(api.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = workspace_bytes;
        try t.lt.check(api.cublasLtMatmulPreferenceSetAttribute(pref, lt_.pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
        var found: [1]lt_.Heuristic = undefined;
        var count: c_int = 0;
        try t.lt.check(api.cublasLtMatmulAlgoGetHeuristic(t.handle, p.desc, p.a, p.b, p.c, p.c, pref, 1, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        try t.algos.put(t.gpa, key, found[0].algo);
        return found[0].algo;
    }

    /// Column-major view of the row-major product: D^T [n, m] = W [n, k] (stored k x n, transposed) . X^T [k, m].
    fn make(t: *Thor, m: u64, n: u64, k: u64, ldx: u64, out: qmmf.Out) !Plan {
        const api = t.lt.api;
        var p: Plan = .{ .desc = null, .a = null, .b = null, .c = null };
        try t.lt.check(api.cublasLtMatmulDescCreate(&p.desc, lt_.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(p.desc);
        const ta: c_int = @backingInt(lt_.Op.t);
        const tb: c_int = @backingInt(lt_.Op.n);
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transb, &tb, @sizeOf(c_int)), "set transb");
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.a, .bf16, k, n, @intCast(k)), "layout W");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.a);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.b, .bf16, k, m, @intCast(ldx)), "layout X");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.b);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.c, if (out == .f32) .f32 else .bf16, n, m, @intCast(n)), "layout D");
        return p;
    }
};

/// Every real row's UE8M0 scale (packed [npad/64][k/64][64][2], mxfp8.packScales) inside [scale_lo, scale_hi].
pub fn exactScales(packed_: []const u8, n: usize, k: usize) bool {
    const kg = k / qmmf.group;
    for (packed_, 0..) |e, i| {
        const row = (i / (128 * kg)) * 64 + (i / 2) % 64;
        if (row < n and (e < scale_lo or e > scale_hi)) return false;
    }
    return true;
}

test "a weight takes the lane only with every real row's scale in production's exact range" {
    const n = 70; // two 64-row tiles, 58 rows of padding (scale 0) in the second
    const k = 128;
    var packed_: [128 * (k / 64) * 2]u8 = @splat(0);
    for (&packed_, 0..) |*e, i| {
        if ((i / (128 * (k / 64))) * 64 + (i / 2) % 64 < n) e.* = 127;
    }
    try std.testing.expect(exactScales(&packed_, n, k));
    for ([_]u8{ scale_lo - 1, scale_hi + 1 }) |bad| {
        var p = packed_;
        p[(128 * (k / 64)) + 2 * 5 + 1] = bad; // tile 1 (rows 64..127), row 69, second half
        try std.testing.expect(!exactScales(&p, n, k));
        p[(128 * (k / 64)) + 2 * 5 + 1] = 127;
        p[(128 * (k / 64)) + 2 * 6] = bad; // row 70: padding
        try std.testing.expect(exactScales(&p, n, k));
    }
}

test "TF_THOR_LANE: 1 on, 0 off, unset the default; and the row floor keeps decode rounds off it" {
    try std.testing.expect(enabled(null) == default_on and enabled("1") and !enabled("0"));
    try std.testing.expectEqual(default_min_rows, try minRowsFrom(null));
    try std.testing.expectEqual(@as(usize, 512), try minRowsFrom("512"));
    for ([_][]const u8{ "0", "63", "-1", "x", "" }) |bad| try std.testing.expectError(error.BadThorLaneRows, minRowsFrom(bad));
}
