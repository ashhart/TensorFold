//! M5 Ozaki-II int8 CRT EXL3 dense prefill: S=8 CRT plus zero-sync per-row GPU int96/non-finite fixup.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");
const x3_tensorops = @import("exl3_tensorops.zig");
pub const small = @import("exl3_ozaki_small.zig");

pub const max_k: usize = 8192;
pub const max_kn: usize = 64 * 1024 * 1024;
const max_strip_rows: usize = 8192;
const max_strips: usize = 128;
const b_cap: usize = 8 * max_kn;
const c_cap: usize = 256 * 1024 * 1024;
const a_cap: usize = 384 * 1024 * 1024;
const exi_cap: usize = max_strip_rows * 4;
const strip_lossy_cap: usize = max_strips * 4;

/// Cumulative Ozaki dense/small dispatch counters for TF_DSV41_PROMPT_PROF.
pub const Stats = struct { hits: u64 = 0, fallbacks: u64 = 0, tail_calls: u64 = 0, tail_row_ops: u64 = 0, small_hits: u64 = 0 };
var stats_state: Stats = .{};
pub fn stats() Stats {
    return stats_state;
}
pub fn noteFallback() void {
    stats_state.fallbacks +%= 1;
}
pub fn noteTail(rows: usize) void {
    stats_state.tail_calls +%= 1;
    stats_state.tail_row_ops +%= rows;
}
pub fn noteSmallHit() void {
    stats_state.small_hits +%= 1;
}

const GemmArgs = extern struct { m: u32, n: u32, k: u32, s: u32 };
const EncArgs = extern struct { rows: u32, k: u32, n: u32, count: u32, bx: i32, bw: i32 };
const CrtArgs = extern struct { rows: u32, n: u32, count: u32, bx: i32, bw: i32 };
const OutArgs = extern struct { n: u32, sv_signs: u32, has_bias: u32, output_f32: u32, y_stride: u64 };
const FixupArgs = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    halves: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    row_stride: u32,
    aligned4: u32,
    x_stride: u64,
    y_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

comptime {
    if (@sizeOf(GemmArgs) != 16 or @sizeOf(EncArgs) != 24 or @sizeOf(CrtArgs) != 20 or @sizeOf(OutArgs) != 24)
        @compileError("ozaki host ABI");
    if (@sizeOf(FixupArgs) != 72)
        @compileError("ozaki fixup host ABI");
}

fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

fn halvesIndex(h: u16) ?usize {
    if (h == 10) return 0;
    if (h == 12) return 1;
    return null;
}

pub fn aligned4(m: x3.Matrix) bool {
    const base = m.trellis.buffer.gpuAddress() + m.trellis.offset;
    return base % 4 == 0 and m.nStride() % 4 == 0 and (m.kStride() catch return false) % 4 == 0;
}

pub fn aligned2(m: x3.Matrix) bool {
    const base = m.trellis.buffer.gpuAddress() + m.trellis.offset;
    return base % 2 == 0 and m.nStride() % 2 == 0 and (m.kStride() catch return false) % 2 == 0;
}

/// Canonical Ozaki eligibility predicate independent of row count, shared across rows = 1..N.
pub fn supportsShape(m: x3.Matrix, r: x3.Rows) bool {
    // 8192 * 2^30 * 452,608 = 3.98e18 < M/2; k*n is separately capped at 64 Mi.
    if (m.k == 0 or m.n == 0 or m.k > max_k or m.k % 128 != 0 or m.n % 128 != 0) return false;
    if (m.k * m.n > max_kn or m.n > 65536) return false;
    if (m.svh_format != .f16 and m.svh_format != .packed_signs) return false;
    if (halvesIndex(m.width.halves) == null or m.codebook != .mul1) return false;
    if (r.grouped or r.routes != null or r.input_ids != null or r.output_ids != null) return false;
    if (r.x_stride < m.k or r.y_stride < m.n) return false;
    if (!aligned2(m)) return false;
    return true;
}

/// True when the aligned S=8 INT8 CRT path can take `rows` rows of `m`.
pub fn supports(m: x3.Matrix, rows: usize, r: x3.Rows) bool {
    if (rows == 0 or rows % 64 != 0 or rows > max_strip_rows) return false;
    return supportsShape(m, r);
}

/// True when the exact int64/int96 small-row path can take `rows` rows of `m` (any rows >= 1).
pub fn supportsSmall(m: x3.Matrix, rows: usize, r: x3.Rows) bool {
    if (rows == 0) return false;
    return supportsShape(m, r);
}

const State = struct { scratch: ?mtl.Buffer = null, cum_lossy: ?mtl.Buffer = null };

pub const Pipelines = struct {
    lib: mtl.Library,
    device: mtl.Device,
    fused_rot: mtl.Pipeline,
    fused_rot_big: mtl.Pipeline,
    unpack_encode: [2]mtl.Pipeline,
    mm: mtl.Pipeline,
    mm64: mtl.Pipeline,
    crt_out: mtl.Pipeline,
    fixup: mtl.Pipeline,
    fixup_big: mtl.Pipeline,
    small_pipes: small.Pipelines,
    mul1_lut_s: mtl.Buffer,
    mul1_lut_packed: mtl.Buffer,
    mul1_w_int: mtl.Buffer,
    b_off: usize,
    c_off: usize,
    a_off: usize,
    exi_off: usize,
    strip_lossy_off: usize,
    scratch_len: usize,
    state: *State,

    pub fn load(device: mtl.Device) !Pipelines {
        const dense_src = sources.core_exl3_rows ++ sources.core_exl3_tensorops_dense ++
            sources.ozaki_int8 ++ sources.ozaki_int8_s8 ++ sources.ozaki_dense;
        return loadSources(device, dense_src, sources.ozaki_int8 ++ sources.ozaki_small);
    }

    /// Load the dense Ozaki launch set from an explicit dense source, for a contract planted control.
    pub fn loadSource(device: mtl.Device, dense_src: []const u8) !Pipelines {
        return loadSources(device, dense_src, sources.ozaki_int8 ++ sources.ozaki_small);
    }

    pub fn loadSources(device: mtl.Device, dense_src: []const u8, small_src: []const u8) !Pipelines {
        if (!device.tensorUnits()) return error.TensorUnitsRequired;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, dense_src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        var p: Pipelines = undefined;
        p.device = device;
        p.fused_rot = try mtl.Pipeline.init(device, lib, "tf_ozaki_rot_enc_x_s8", false);
        errdefer p.fused_rot.deinit();
        p.fused_rot_big = try mtl.Pipeline.init(device, lib, "tf_ozaki_rot_enc_x_s8_k8192", false);
        errdefer p.fused_rot_big.deinit();
        p.unpack_encode[0] = try mtl.Pipeline.init(device, lib, "tf_on_unpack_encode_h10_n_s8", false);
        errdefer p.unpack_encode[0].deinit();
        p.unpack_encode[1] = try mtl.Pipeline.init(device, lib, "tf_on_unpack_encode_h12_n_s8", false);
        errdefer p.unpack_encode[1].deinit();
        p.mm = try mtl.Pipeline.init(device, lib, "tf_on_mm_128x64x128_4_n", false);
        errdefer p.mm.deinit();
        p.mm64 = try mtl.Pipeline.init(device, lib, "tf_on_mm_64x128x128_4_n", false);
        errdefer p.mm64.deinit();
        p.crt_out = try mtl.Pipeline.init(device, lib, "tf_ozaki_crt_ulong_rotate_out_s8", false);
        errdefer p.crt_out.deinit();
        p.fixup = try mtl.Pipeline.init(device, lib, "tf_ozaki_fixup_s8", false);
        errdefer p.fixup.deinit();
        p.fixup_big = try mtl.Pipeline.init(device, lib, "tf_ozaki_fixup_s8_k8192", false);
        errdefer p.fixup_big.deinit();
        for ([_]mtl.Pipeline{
            p.fused_rot, p.fused_rot_big, p.unpack_encode[0], p.unpack_encode[1],
            p.mm,        p.mm64,          p.crt_out,          p.fixup,
            p.fixup_big,
        }) |q| if (q.simdWidth() != 32 or q.maxThreads() < 32) return error.UnsupportedExl3Simd;
        var sp = try small.Pipelines.loadSource(device, small_src);
        errdefer sp.deinit();
        p.small_pipes = sp;
        p.b_off = 0;
        p.c_off = align16(p.b_off + b_cap);
        p.a_off = align16(p.c_off + c_cap);
        p.exi_off = align16(p.a_off + a_cap);
        p.strip_lossy_off = align16(p.exi_off + exi_cap);
        p.scratch_len = align16(p.strip_lossy_off + strip_lossy_cap);
        var lut_s: [8 * 1024]i8 = undefined;
        var lut_packed: [1024]u64 = undefined;
        var w_int: [1024]i32 = undefined;
        x3.format.buildMul1Luts(&lut_s, &lut_packed);
        x3.format.buildMul1WeightInt(&w_int);
        p.mul1_lut_s = try device.buffer(8 * 1024, mtl.ResourceOptions.shared);
        errdefer p.mul1_lut_s.deinit();
        @memcpy(p.mul1_lut_s.contents()[0 .. 8 * 1024], std.mem.sliceAsBytes(lut_s[0..]));
        p.mul1_lut_packed = try device.buffer(1024 * 8, mtl.ResourceOptions.shared);
        errdefer p.mul1_lut_packed.deinit();
        @memcpy(p.mul1_lut_packed.contents()[0 .. 1024 * 8], std.mem.sliceAsBytes(lut_packed[0..]));
        p.mul1_w_int = try device.buffer(1024 * 4, mtl.ResourceOptions.shared);
        errdefer p.mul1_w_int.deinit();
        @memcpy(p.mul1_w_int.contents()[0 .. 1024 * 4], std.mem.sliceAsBytes(w_int[0..]));
        p.state = try std.heap.page_allocator.create(State);
        p.state.* = .{};
        errdefer std.heap.page_allocator.destroy(p.state);
        p.state.cum_lossy = try device.buffer(4, mtl.ResourceOptions.shared);
        @memset(p.state.cum_lossy.?.contents()[0..4], 0);
        p.lib = lib;
        return p;
    }

    /// Read cumulative lossy/non-finite row count fixed on GPU (diagnostic only; zero sync needed).
    pub fn lossyRows(p: *const Pipelines) u32 {
        const b = p.state.cum_lossy orelse return 0;
        return std.mem.readInt(u32, b.contents()[0..4], .little);
    }

    pub fn deinit(p: *Pipelines) void {
        p.mul1_w_int.deinit();
        p.mul1_lut_packed.deinit();
        p.mul1_lut_s.deinit();
        if (p.state.cum_lossy) |b| b.deinit();
        if (p.state.scratch) |b| b.deinit();
        std.heap.page_allocator.destroy(p.state);
        p.small_pipes.deinit();
        p.fixup_big.deinit();
        p.fixup.deinit();
        p.crt_out.deinit();
        p.mm64.deinit();
        p.mm.deinit();
        for (&p.unpack_encode) |*q| q.deinit();
        p.fused_rot.deinit();
        p.fused_rot_big.deinit();
        p.lib.deinit();
        p.* = undefined;
    }
};

/// Test hook: number of lazy scratch buffers to grant before simulating a Metal refusal.
pub var scratch_allocs_before_failure: usize = std.math.maxInt(usize);

fn ensureScratch(p: *const Pipelines) !bool {
    if (p.state.scratch != null) return true;
    if (scratch_allocs_before_failure == 0) return false;
    scratch_allocs_before_failure -|= 1;
    p.state.scratch = p.device.buffer(p.scratch_len, mtl.ResourceOptions.shared) catch |err| switch (err) {
        error.NoBuffer => return false,
        else => return err,
    };
    return true;
}

/// Exact dense projection of `rows` (mult of 64) with zero-sync GPU fixup; false requests small-row exact.
pub fn encodeDense(p: *const Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, x: x3.View, y: x3.View, rows: usize, r: x3.Rows) !bool {
    if (!supports(m, rows, r)) {
        noteFallback();
        return false;
    }
    const hi = halvesIndex(m.width.halves) orelse return false;
    const k = m.k;
    const n = m.n;
    const ob: usize = if (r.output == .f32) 4 else 2;
    const xbytes = ((rows - 1) * r.x_stride + k) * 2;
    const ybytes = ((rows - 1) * r.y_stride + n) * ob;
    try x3.check(x, xbytes, 2);
    try x3.check(y, ybytes, ob);
    try x3.disjoint(x, xbytes, y, ybytes);
    if (!try ensureScratch(p)) {
        noteFallback();
        return false;
    }
    const scratch = p.state.scratch.?;
    const storage = try m.storageBytes();
    try x3.check(m.trellis, storage, 2);
    const su_b = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
    const sv_b = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
    try x3.check(m.suh, su_b, 2);
    try x3.check(m.svh, sv_b, 2);
    if (m.bias) |b| try x3.check(b, m.n * 2, 2);
    const tile_k = try m.kStride();
    const tile_n = m.nStride();
    const sv_signs: u32 = @intFromBool(m.svh_format == .packed_signs);
    const su_signs: u32 = @intFromBool(m.suh_format == .packed_signs);
    const has_bias: u32 = @intFromBool(m.bias != null);
    const bias_v = m.bias orelse m.svh;
    const output_f32: u32 = @intFromBool(r.output == .f32);
    const is_al4: u32 = @intFromBool(aligned4(m));
    const da = x3_tensorops.DenseArgs{
        .rows = @intCast(rows),
        .rows_padded = @intCast(rows),
        .k = @intCast(k),
        .n = @intCast(n),
        .halves = m.width.halves,
        .codebook = 2,
        .sv_signs = sv_signs,
        .has_bias = has_bias,
        .output_f32 = output_f32,
        .aligned4 = is_al4,
        .y_stride = @intCast(r.y_stride),
        .tile_k_stride = @intCast(tile_k),
        .tile_n_stride = @intCast(tile_n),
    };
    const bm: usize = if (rows % 128 == 0) 128 else 64;
    const strip_c = @max(bm, (c_cap / (8 * n)) / bm * bm);
    const strip_a = @max(bm, (a_cap / (8 * k)) / bm * bm);
    const strip0 = @min(rows, @min(strip_c, strip_a));
    if (strip0 < bm) {
        noteFallback();
        return false;
    }
    const ea0 = EncArgs{ .rows = @intCast(rows), .k = @intCast(k), .n = @intCast(n), .count = 8, .bx = 30, .bw = 19 };
    e.setPipeline(p.unpack_encode[hi]);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 0);
    e.setBuffer(p.mul1_lut_packed, 0, 1);
    e.setBuffer(scratch, p.b_off, 2);
    e.setValue(da, 3);
    e.setValue(ea0, 4);
    e.setBuffer(scratch, p.strip_lossy_off, 5);
    e.dispatchGroups(mtl.Size.of(n / 128, (k + 1279) / 1280, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    var row: usize = 0;
    var strip_idx: usize = 0;
    while (row < rows) : (strip_idx += 1) {
        const nrows = @min(strip0, rows - row);
        const flag_off = p.strip_lossy_off + strip_idx * 4;
        const enc = EncArgs{ .rows = @intCast(nrows), .k = @intCast(k), .n = @intCast(n), .count = 8, .bx = 30, .bw = 19 };
        e.setPipeline(if (k <= 5120) p.fused_rot else p.fused_rot_big);
        e.setBuffer(x.buffer, x.offset + row * r.x_stride * 2, 0);
        e.setBuffer(m.suh.buffer, m.suh.offset, 1);
        e.setBuffer(scratch, p.a_off, 2);
        e.setBuffer(scratch, p.exi_off, 3);
        e.setValue(x3_tensorops.RotArgs{
            .k = @intCast(k),
            .rows = @intCast(nrows),
            .rows_padded = @intCast(nrows),
            .su_signs = su_signs,
            .x_stride = @intCast(r.x_stride),
            .rot_stride = @intCast(k),
        }, 4);
        e.setValue(enc, 5);
        e.setBuffer(scratch, flag_off, 6);
        e.setBuffer(p.state.cum_lossy.?, 0, 7);
        e.dispatchGroups(mtl.Size.of(nrows, 1, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        for (0..8) |s| {
            e.setPipeline(if (bm == 128) p.mm else p.mm64);
            e.setBuffer(scratch, p.a_off + s * nrows * k, 0);
            e.setBuffer(scratch, p.b_off + s * k * n, 1);
            e.setBuffer(scratch, p.c_off + s * nrows * n, 2);
            e.setValue(GemmArgs{ .m = @intCast(nrows), .n = @intCast(n), .k = @intCast(k), .s = @intCast(s) }, 3);
            if (bm == 128) e.dispatchGroups(mtl.Size.of(n / 64, nrows / 128, 1), mtl.Size.of(128, 1, 1)) else e.dispatchGroups(mtl.Size.of(n / 128, nrows / 64, 1), mtl.Size.of(128, 1, 1));
        }
        e.barrier();

        e.setPipeline(p.crt_out);
        e.setBuffer(scratch, p.c_off, 0);
        e.setBuffer(scratch, p.exi_off, 1);
        e.setBuffer(m.svh.buffer, m.svh.offset, 2);
        e.setBuffer(bias_v.buffer, bias_v.offset, 3);
        e.setBuffer(y.buffer, y.offset + row * r.y_stride * ob, 4);
        e.setValue(CrtArgs{ .rows = @intCast(nrows), .n = @intCast(n), .count = 8, .bx = 30, .bw = 19 }, 5);
        e.setValue(OutArgs{ .n = @intCast(n), .sv_signs = sv_signs, .has_bias = has_bias, .output_f32 = output_f32, .y_stride = @intCast(r.y_stride) }, 6);
        e.dispatchGroups(mtl.Size.of(n / 128, nrows, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        const gy: usize = @min(nrows, 64);
        e.setPipeline(if (k <= 5120) p.fixup else p.fixup_big);
        e.setBuffer(x.buffer, x.offset + row * r.x_stride * 2, 0);
        e.setBuffer(m.suh.buffer, m.suh.offset, 1);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 2);
        e.setBuffer(m.svh.buffer, m.svh.offset, 3);
        e.setBuffer(bias_v.buffer, bias_v.offset, 4);
        e.setBuffer(y.buffer, y.offset + row * r.y_stride * ob, 5);
        e.setBuffer(scratch, p.exi_off, 6);
        e.setBuffer(scratch, flag_off, 7);
        e.setBuffer(p.mul1_w_int, 0, 8);
        e.setValue(FixupArgs{
            .rows = @intCast(nrows),
            .k = @intCast(k),
            .n = @intCast(n),
            .halves = m.width.halves,
            .su_signs = su_signs,
            .sv_signs = sv_signs,
            .has_bias = has_bias,
            .output_f32 = output_f32,
            .row_stride = @intCast(gy),
            .aligned4 = is_al4,
            .x_stride = @intCast(r.x_stride),
            .y_stride = @intCast(r.y_stride),
            .tile_k_stride = @intCast(tile_k),
            .tile_n_stride = @intCast(tile_n),
        }, 9);
        e.dispatchGroups(mtl.Size.of(n / 128, gy, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        row += nrows;
    }
    stats_state.hits +%= 1;
    return true;
}
