//! M5 Ozaki-II V2 dynamic S=6/7/8 int8 CRT EXL3 dense prefill with zero-sync GPU int96/non-finite fixup.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");
const x3_tensorops = @import("exl3_tensorops.zig");
pub const small = @import("exl3_ozaki_small.zig");
pub const batch = @import("exl3_ozaki_batch.zig");

pub const max_k: usize = 8192;
pub const max_kn: usize = 64 * 1024 * 1024;
pub const max_strip_rows: usize = 8192;
const max_norm_slots: usize = 1024;
const b_cap: usize = 8 * max_kn;
const c_cap: usize = 512 * 1024 * 1024;
const a_cap: usize = 384 * 1024 * 1024;
const exi_cap: usize = max_strip_rows * 4;

/// K-tiles (16 rows each) per unpack_encode threadgroup: split K toward ~360 TGs; wide-N fills skip the split.
pub fn unpackTiles(k: usize, n: usize) u32 {
    const k_tiles: u32 = @intCast(k / 16);
    const gx: u32 = @intCast(n / 128);
    var grid_y: u32 = if (gx >= 128) 1 else (360 + gx - 1) / gx;
    grid_y = @min(@max(grid_y, 1), @max(k_tiles / 2, 1));
    var tpg: u32 = (k_tiles + grid_y - 1) / grid_y;
    tpg = @max(tpg + (tpg & 1), 2);
    return @min(tpg, k_tiles);
}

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
pub fn noteHits(n: u64) void {
    stats_state.hits +%= n;
}

const GemmArgs = extern struct { m: u32, n: u32, k: u32, s: u32 };
pub const EncArgs = extern struct { rows: u32, k: u32, n: u32, tiles: u32, bx: i32, bw: i32, limit6: f32, limit7: f32, epoch: u32, pad: u32 = 0 };
pub const TileNeedArgs = extern struct { rows: u32, bm: u32, gx: u32, gy: u32 };
pub const CrtArgs = extern struct { rows: u32, stride_rows: u32, n: u32, count: u32, bx: i32, bw: i32 };
pub const OutArgs = extern struct { n: u32, sv_signs: u32, has_bias: u32, output_f32: u32, y_stride: u64 };
pub const DenseDisp = extern struct { max_need: u32, pad: [3]u32, ind_mm: [8][4]u32 };
pub const FixupArgs = extern struct {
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
    epoch: u32,
    stride_rows: u32,
    x_stride: u64,
    y_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};
const NormKey = struct { addr: u64, k: u32, n: u32, halves: u16 };

comptime {
    if (@sizeOf(GemmArgs) != 16 or @sizeOf(EncArgs) != 40 or @sizeOf(CrtArgs) != 24 or @sizeOf(OutArgs) != 24 or
        @sizeOf(TileNeedArgs) != 16 or @sizeOf(DenseDisp) != 144 or @sizeOf(FixupArgs) != 80)
        @compileError("ozaki host ABI");
}

pub fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

pub fn align64(v: usize) usize {
    return (v + 63) & ~@as(usize, 63);
}

pub fn certLimits(k: usize) struct { l6: f32, l7: f32 } {
    const wb = @sqrt(@as(f64, @floatFromInt(k))) * 452608.0;
    const t6 = (246767740327680.0 / 2.0 - 1.0) / wb;
    const t7 = (58977489938315520.0 / 2.0 - 1.0) / wb;
    return .{ .l6 = @floatCast(t6 * t6 / 1.01), .l7 = @floatCast(t7 * t7 / 1.01) };
}

pub fn halvesIndex(h: u16) ?usize {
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
    // 8192 * 2^30 * 452,608 = 3.98e18 < M_8/2; k*n is separately capped at 64 Mi.
    if (m.k == 0 or m.n == 0 or m.k > max_k or m.k % 128 != 0 or m.n % 128 != 0) return false;
    if (m.k * m.n > max_kn or m.n > 65536) return false;
    if (m.svh_format != .f16 and m.svh_format != .packed_signs) return false;
    if (halvesIndex(m.width.halves) == null or m.codebook != .mul1) return false;
    if (r.grouped or r.routes != null or r.input_ids != null or r.output_ids != null) return false;
    if (r.x_stride < m.k or r.y_stride < m.n) return false;
    if (!aligned2(m)) return false;
    return true;
}

/// True when the dynamic S=6/7/8 INT8 CRT path can take `rows` rows of `m` (pads to 64 internally).
pub fn supports(m: x3.Matrix, rows: usize, r: x3.Rows) bool {
    if (rows < 64 or rows > max_strip_rows) return false;
    return supportsShape(m, r);
}

/// True when the exact int64/int96 small-row path can take `rows` rows of `m` (any rows >= 1).
pub fn supportsSmall(m: x3.Matrix, rows: usize, r: x3.Rows) bool {
    if (rows == 0 or r.grouped or r.routes != null or r.input_ids != null or r.output_ids != null) return false;
    if (r.x_stride < m.k or r.y_stride < m.n) return false;
    return small.eligible(m, @intCast(@min(rows, std.math.maxInt(u32))));
}

pub const State = struct {
    scratch: ?mtl.Buffer = null,
    batch: ?mtl.Buffer = null,
    batch_cap: usize = 0,
    norm_buf: ?mtl.Buffer = null,
    norm_keys: [max_norm_slots]NormKey = undefined,
    norm_count: u32 = 0,
    lossy: ?mtl.Buffer = null,
    epoch: u32 = 0,
};

pub const Pipelines = struct {
    lib: mtl.Library,
    device: mtl.Device,
    fused_rot_v2: mtl.Pipeline,
    fused_rot_big_v2: mtl.Pipeline,
    fused_rot_v2_b: mtl.Pipeline,
    fused_rot_big_v2_b: mtl.Pipeline,
    unpack_encode: [2]mtl.Pipeline,
    unpack_encode_b: [2]mtl.Pipeline,
    col_norm: [2]mtl.Pipeline,
    mm: mtl.Pipeline,
    mm64: mtl.Pipeline,
    mm_b: mtl.Pipeline,
    mm_b64: mtl.Pipeline,
    crt_out: mtl.Pipeline,
    crt_vec: mtl.Pipeline,
    crt_b: mtl.Pipeline,
    crt_vec_b: mtl.Pipeline,
    tile_need: mtl.Pipeline,
    tile_need_b: mtl.Pipeline,
    fixup: mtl.Pipeline,
    fixup_big: mtl.Pipeline,
    fixup_b: mtl.Pipeline,
    fixup_big_b: mtl.Pipeline,
    small_pipes: small.Pipelines,
    mul1_lut_s: mtl.Buffer,
    mul1_lut_packed: mtl.Buffer,
    mul1_w_int: mtl.Buffer,
    mul1_w_sq: mtl.Buffer,
    crt_lut: mtl.Buffer,
    b_off: usize,
    c_off: usize,
    a_off: usize,
    exi_off: usize,
    need_off: usize,
    tn_off: usize,
    disp_off: usize,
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
        const Spec = struct { dst: *mtl.Pipeline, name: []const u8 };
        const specs = [_]Spec{
            .{ .dst = &p.fused_rot_v2, .name = "tf_ozaki_rot_enc_x_s8_v2" },
            .{ .dst = &p.fused_rot_big_v2, .name = "tf_ozaki_rot_enc_x_s8_v2_k8192" },
            .{ .dst = &p.fused_rot_v2_b, .name = "tf_ozaki_rot_enc_x_s8_v2_b" },
            .{ .dst = &p.fused_rot_big_v2_b, .name = "tf_ozaki_rot_enc_x_s8_v2_k8192_b" },
            .{ .dst = &p.unpack_encode[0], .name = "tf_on_unpack_encode_h10_n_s8" },
            .{ .dst = &p.unpack_encode[1], .name = "tf_on_unpack_encode_h12_n_s8" },
            .{ .dst = &p.unpack_encode_b[0], .name = "tf_on_unpack_encode_h10_n_s8_b" },
            .{ .dst = &p.unpack_encode_b[1], .name = "tf_on_unpack_encode_h12_n_s8_b" },
            .{ .dst = &p.col_norm[0], .name = "tf_on_col_norm_h10" },
            .{ .dst = &p.col_norm[1], .name = "tf_on_col_norm_h12" },
            .{ .dst = &p.mm, .name = "tf_on_mm_128x64x128_4_n" },
            .{ .dst = &p.mm64, .name = "tf_on_mm_64x128x128_4_n" },
            .{ .dst = &p.mm_b, .name = "tf_on_mm_128x64x128_4_n_b" },
            .{ .dst = &p.mm_b64, .name = "tf_on_mm_64x128x128_4_n_b" },
            .{ .dst = &p.crt_out, .name = "tf_ozaki_crt_ulong_rotate_out_s8" },
            .{ .dst = &p.crt_vec, .name = "tf_ozaki_crt_ulong_vec_s8" },
            .{ .dst = &p.crt_b, .name = "tf_ozaki_crt_ulong_rotate_out_s8_b" },
            .{ .dst = &p.crt_vec_b, .name = "tf_ozaki_crt_ulong_vec_s8_b" },
            .{ .dst = &p.tile_need, .name = "tf_ozaki_tile_need" },
            .{ .dst = &p.tile_need_b, .name = "tf_ozaki_tile_need_b" },
            .{ .dst = &p.fixup, .name = "tf_ozaki_fixup_s8" },
            .{ .dst = &p.fixup_big, .name = "tf_ozaki_fixup_s8_k8192" },
            .{ .dst = &p.fixup_b, .name = "tf_ozaki_fixup_s8_b" },
            .{ .dst = &p.fixup_big_b, .name = "tf_ozaki_fixup_s8_k8192_b" },
        };
        var loaded: usize = 0;
        errdefer for (specs[0..loaded]) |sp_it| sp_it.dst.deinit();
        for (specs) |sp_it| {
            sp_it.dst.* = try mtl.Pipeline.init(device, lib, sp_it.name, false);
            loaded += 1;
            if (sp_it.dst.simdWidth() != 32 or sp_it.dst.maxThreads() < 32) return error.UnsupportedExl3Simd;
        }
        var sp = try small.Pipelines.loadSource(device, small_src);
        errdefer sp.deinit();
        p.small_pipes = sp;
        p.b_off = 0;
        p.c_off = align16(p.b_off + b_cap);
        p.a_off = align16(p.c_off + c_cap);
        p.exi_off = align16(p.a_off + a_cap);
        p.need_off = align16(p.exi_off + exi_cap);
        p.tn_off = align16(p.need_off + max_strip_rows);
        p.disp_off = align16(p.tn_off + max_strip_rows / 64);
        p.scratch_len = align16(p.disp_off + @sizeOf(DenseDisp));
        var lut_s: [8 * 1024]i8 = undefined;
        var lut_packed: [1024]u64 = undefined;
        var w_int: [1024]i32 = undefined;
        var w_sq: [1024]u64 = @splat(0);
        x3.format.buildMul1Luts(&lut_s, &lut_packed);
        x3.format.buildMul1WeightInt(&w_int);
        for (0..1021) |sum| {
            const wi: i64 = w_int[sum];
            w_sq[sum] = @intCast(wi * wi);
        }
        p.mul1_lut_s = try device.buffer(8 * 1024, mtl.ResourceOptions.shared);
        errdefer p.mul1_lut_s.deinit();
        @memcpy(p.mul1_lut_s.contents()[0 .. 8 * 1024], std.mem.sliceAsBytes(lut_s[0..]));
        p.mul1_lut_packed = try device.buffer(1024 * 8, mtl.ResourceOptions.shared);
        errdefer p.mul1_lut_packed.deinit();
        @memcpy(p.mul1_lut_packed.contents()[0 .. 1024 * 8], std.mem.sliceAsBytes(lut_packed[0..]));
        p.mul1_w_int = try device.buffer(1024 * 4, mtl.ResourceOptions.shared);
        errdefer p.mul1_w_int.deinit();
        @memcpy(p.mul1_w_int.contents()[0 .. 1024 * 4], std.mem.sliceAsBytes(w_int[0..]));
        p.mul1_w_sq = try device.buffer(1024 * 8, mtl.ResourceOptions.shared);
        errdefer p.mul1_w_sq.deinit();
        @memcpy(p.mul1_w_sq.contents()[0 .. 1024 * 8], std.mem.sliceAsBytes(w_sq[0..]));
        var crt6: [6 * 256]u64 = undefined;
        const mods6 = [6]u32{ 256, 255, 253, 251, 247, 241 };
        const invs6 = [6]u32{ 167, 146, 53, 243, 206, 184 };
        const mi6 = [6]u64{ 963936485655, 967716628736, 975366562560, 983138407680, 999059677440, 1023932532480 };
        const m6: u64 = 246767740327680;
        for (0..6) |s| for (0..256) |r| {
            const u = ((@as(u32, @intCast(r)) * invs6[s]) % mods6[s]);
            crt6[s * 256 + r] = (@as(u64, u) * mi6[s]) % m6;
        };
        p.crt_lut = try device.buffer(6 * 256 * 8, mtl.ResourceOptions.shared);
        errdefer p.crt_lut.deinit();
        @memcpy(p.crt_lut.contents()[0 .. 6 * 256 * 8], std.mem.sliceAsBytes(crt6[0..]));
        p.state = try std.heap.page_allocator.create(State);
        p.state.* = .{};
        errdefer std.heap.page_allocator.destroy(p.state);
        p.state.lossy = try device.buffer(8, mtl.ResourceOptions.shared);
        @memset(p.state.lossy.?.contents()[0..8], 0);
        p.lib = lib;
        return p;
    }

    pub fn nextEpoch(p: *const Pipelines) u32 {
        const next = if (p.state.epoch >= std.math.maxInt(u32) - 1) 1 else p.state.epoch + 1;
        p.state.epoch = next;
        return next;
    }

    /// Read cumulative lossy/non-finite row count fixed on GPU (diagnostic only; zero sync needed).
    pub fn lossyRows(p: *const Pipelines) u32 {
        const b = p.state.lossy orelse return 0;
        return std.mem.readInt(u32, b.contents()[4..8], .little);
    }

    pub fn deinit(p: *Pipelines) void {
        p.crt_lut.deinit();
        p.mul1_w_sq.deinit();
        p.mul1_w_int.deinit();
        p.mul1_lut_packed.deinit();
        p.mul1_lut_s.deinit();
        if (p.state.norm_buf) |b| b.deinit();
        if (p.state.batch) |b| b.deinit();
        if (p.state.lossy) |b| b.deinit();
        if (p.state.scratch) |b| b.deinit();
        std.heap.page_allocator.destroy(p.state);
        p.small_pipes.deinit();
        for ([_]*mtl.Pipeline{
            &p.fixup_big_b,      &p.fixup_b,          &p.fixup_big,          &p.fixup,          &p.tile_need_b,        &p.tile_need,
            &p.crt_vec_b,        &p.crt_b,            &p.crt_vec,            &p.crt_out,        &p.mm_b64,             &p.mm_b,
            &p.mm64,             &p.mm,               &p.col_norm[1],        &p.col_norm[0],    &p.unpack_encode_b[1], &p.unpack_encode_b[0],
            &p.unpack_encode[1], &p.unpack_encode[0], &p.fused_rot_big_v2_b, &p.fused_rot_v2_b, &p.fused_rot_big_v2,   &p.fused_rot_v2,
        }) |q| q.deinit();
        p.lib.deinit();
        p.* = undefined;
    }
};

/// Test hook: number of lazy scratch buffers to grant before simulating a Metal refusal.
pub var scratch_allocs_before_failure: usize = std.math.maxInt(usize);

pub fn takeScratchBudget() bool {
    if (scratch_allocs_before_failure == 0) return false;
    scratch_allocs_before_failure -|= 1;
    return true;
}

/// Lazily allocate the dense scratch set and norm cache, rolling back any partial success.
pub fn ensureScratch(p: *const Pipelines) !bool {
    if (p.state.scratch != null and p.state.norm_buf != null) return true;
    var scratch = p.state.scratch;
    var norm = p.state.norm_buf;
    var made_scratch = false;
    if (scratch == null) {
        if (!takeScratchBudget()) return false;
        scratch = p.device.buffer(p.scratch_len, mtl.ResourceOptions.shared) catch |err| switch (err) {
            error.NoBuffer => return false,
            else => return err,
        };
        made_scratch = true;
    }
    if (norm == null) {
        if (!takeScratchBudget()) {
            if (made_scratch) scratch.?.deinit();
            return false;
        }
        norm = p.device.buffer(max_norm_slots * 4, mtl.ResourceOptions.shared) catch |err| switch (err) {
            error.NoBuffer => {
                if (made_scratch) scratch.?.deinit();
                return false;
            },
            else => {
                if (made_scratch) scratch.?.deinit();
                return err;
            },
        };
        @memset(norm.?.contents()[0 .. max_norm_slots * 4], 0);
    }
    p.state.scratch = scratch;
    p.state.norm_buf = norm;
    return true;
}

pub fn findOrComputeNorm(p: *const Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, hi: usize, da: x3_tensorops.DenseArgs) u32 {
    const key = NormKey{
        .addr = m.trellis.buffer.gpuAddress() + m.trellis.offset,
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .halves = m.width.halves,
    };
    const n_cur = p.state.norm_count;
    for (0..n_cur) |i| {
        const k0 = p.state.norm_keys[i];
        if (k0.addr == key.addr and k0.k == key.k and k0.n == key.n and k0.halves == key.halves) return @intCast(i);
    }
    if (n_cur >= max_norm_slots) return 0xffffffff;
    const slot: u32 = n_cur;
    p.state.norm_keys[slot] = key;
    p.state.norm_count = n_cur + 1;
    e.setPipeline(p.col_norm[hi]);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 0);
    e.setBuffer(p.mul1_w_sq, 0, 1);
    e.setBuffer(p.state.norm_buf.?, 0, 2);
    e.setValue(da, 3);
    e.setValue(slot, 4);
    e.dispatchGroups(mtl.Size.of(m.n / 128, 1, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    return slot;
}

/// Exact dense projection of `rows >= 64` rows with dynamic S=6/7/8 CRT and zero-sync GPU int96 fixup.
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
    const norm_buf = p.state.norm_buf.?;
    try x3.check(m.trellis, try m.storageBytes(), 2);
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
    const rows_pad_all = align64(rows);
    const da = x3_tensorops.DenseArgs{
        .rows = @intCast(rows),
        .rows_padded = @intCast(rows_pad_all),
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
    const strip_c = @max(@as(usize, 64), (c_cap / (8 * n)) / 64 * 64);
    const strip_a = @max(@as(usize, 64), (a_cap / (8 * k)) / 64 * 64);
    const strip0 = @min(max_strip_rows, @min(rows_pad_all, @min(strip_c, strip_a)));
    if (strip0 < 64) {
        noteFallback();
        return false;
    }
    const norm_slot = findOrComputeNorm(p, e, m, hi, da);
    const lim = certLimits(k);
    const ut = unpackTiles(k, n);
    const single_strip = rows <= strip0;
    if (!single_strip) {
        const use_max: u32 = 0;
        const ea0 = EncArgs{ .rows = @intCast(strip0), .k = @intCast(k), .n = @intCast(n), .tiles = ut, .bx = 30, .bw = 19, .limit6 = lim.l6, .limit7 = lim.l7, .epoch = 0 };
        e.setPipeline(p.unpack_encode[hi]);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 0);
        e.setBuffer(p.mul1_lut_packed, 0, 1);
        e.setBuffer(scratch, p.b_off, 2);
        e.setValue(da, 3);
        e.setValue(ea0, 4);
        e.setBuffer(scratch, p.disp_off, 5);
        e.setValue(use_max, 6);
        e.dispatchGroups(mtl.Size.of(n / 128, (k / 16 + ut - 1) / ut, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
    }
    var row: usize = 0;
    while (row < rows) {
        const nrows_real = @min(strip0, rows - row);
        const nrows_pad = align64(nrows_real);
        const bm: usize = if (nrows_pad % 128 == 0) 128 else 64;
        const ep = p.nextEpoch();
        const enc = EncArgs{ .rows = @intCast(nrows_pad), .k = @intCast(k), .n = @intCast(n), .tiles = ut, .bx = 30, .bw = 19, .limit6 = lim.l6, .limit7 = lim.l7, .epoch = ep };
        e.setPipeline(if (k <= 5120) p.fused_rot_v2 else p.fused_rot_big_v2);
        e.setBuffer(x.buffer, x.offset + row * r.x_stride * 2, 0);
        e.setBuffer(m.suh.buffer, m.suh.offset, 1);
        e.setBuffer(scratch, p.a_off, 2);
        e.setBuffer(scratch, p.exi_off, 3);
        e.setBuffer(scratch, p.need_off, 6);
        e.setBuffer(norm_buf, 0, 7);
        e.setValue(norm_slot, 8);
        e.setBuffer(p.state.lossy.?, 0, 9);
        e.setValue(x3_tensorops.RotArgs{
            .k = @intCast(k),
            .rows = @intCast(nrows_real),
            .rows_padded = @intCast(nrows_pad),
            .su_signs = su_signs,
            .x_stride = @intCast(r.x_stride),
            .rot_stride = @intCast(k),
        }, 4);
        e.setValue(enc, 5);
        e.dispatchGroups(mtl.Size.of(nrows_pad, 1, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        const gx: u32 = @intCast(if (bm == 128) n / 64 else n / 128);
        const gy: u32 = @intCast(nrows_pad / bm);
        e.setPipeline(p.tile_need);
        e.setBuffer(scratch, p.need_off, 0);
        e.setBuffer(scratch, p.tn_off, 1);
        e.setBuffer(scratch, p.disp_off, 2);
        e.setValue(TileNeedArgs{ .rows = @intCast(nrows_pad), .bm = @intCast(bm), .gx = gx, .gy = gy }, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        if (single_strip) {
            const use_max: u32 = 1;
            e.setPipeline(p.unpack_encode[hi]);
            e.setBuffer(m.trellis.buffer, m.trellis.offset, 0);
            e.setBuffer(p.mul1_lut_packed, 0, 1);
            e.setBuffer(scratch, p.b_off, 2);
            e.setValue(da, 3);
            e.setValue(enc, 4);
            e.setBuffer(scratch, p.disp_off, 5);
            e.setValue(use_max, 6);
            e.dispatchGroups(mtl.Size.of(n / 128, (k / 16 + ut - 1) / ut, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
        }
        for (0..8) |s| {
            e.setPipeline(if (bm == 128) p.mm else p.mm64);
            e.setBuffer(scratch, p.a_off + s * nrows_pad * k, 0);
            e.setBuffer(scratch, p.b_off + s * k * n, 1);
            e.setBuffer(scratch, p.c_off + s * nrows_pad * n, 2);
            e.setValue(GemmArgs{ .m = @intCast(nrows_pad), .n = @intCast(n), .k = @intCast(k), .s = @intCast(s) }, 3);
            e.setBuffer(scratch, p.tn_off, 4);
            if (s < 6) {
                e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.dispatchIndirect(scratch, p.disp_off + @offsetOf(DenseDisp, "ind_mm") + s * 16, mtl.Size.of(128, 1, 1));
            }
        }
        e.barrier();
        const ybase = y.buffer.gpuAddress() + y.offset + row * r.y_stride * ob;
        const yal: usize = if (ob == 4) 16 else 8;
        const yok = (ybase % yal == 0) and ((r.y_stride * ob) % yal == 0);
        e.setPipeline(if (yok) p.crt_vec else p.crt_out);
        e.setBuffer(scratch, p.c_off, 0);
        e.setBuffer(scratch, p.exi_off, 1);
        e.setBuffer(m.svh.buffer, m.svh.offset, 2);
        e.setBuffer(bias_v.buffer, bias_v.offset, 3);
        e.setBuffer(y.buffer, y.offset + row * r.y_stride * ob, 4);
        e.setValue(CrtArgs{ .rows = @intCast(nrows_real), .stride_rows = @intCast(nrows_pad), .n = @intCast(n), .count = 8, .bx = 30, .bw = 19 }, 5);
        e.setValue(OutArgs{ .n = @intCast(n), .sv_signs = sv_signs, .has_bias = has_bias, .output_f32 = output_f32, .y_stride = @intCast(r.y_stride) }, 6);
        e.setBuffer(scratch, p.need_off, 7);
        e.setBuffer(p.crt_lut, 0, 8);
        e.dispatchGroups(mtl.Size.of(n / 128, nrows_real, 1), mtl.Size.of(32, 1, 1));
        e.barrier();
        const fgy: usize = @min(nrows_real, 64);
        e.setPipeline(if (k <= 5120) p.fixup else p.fixup_big);
        e.setBuffer(x.buffer, x.offset + row * r.x_stride * 2, 0);
        e.setBuffer(m.suh.buffer, m.suh.offset, 1);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 2);
        e.setBuffer(m.svh.buffer, m.svh.offset, 3);
        e.setBuffer(bias_v.buffer, bias_v.offset, 4);
        e.setBuffer(y.buffer, y.offset + row * r.y_stride * ob, 5);
        e.setBuffer(scratch, p.exi_off, 6);
        e.setBuffer(p.state.lossy.?, 0, 7);
        e.setBuffer(p.mul1_w_int, 0, 8);
        e.setValue(FixupArgs{
            .rows = @intCast(nrows_real),
            .k = @intCast(k),
            .n = @intCast(n),
            .halves = m.width.halves,
            .su_signs = su_signs,
            .sv_signs = sv_signs,
            .has_bias = has_bias,
            .output_f32 = output_f32,
            .row_stride = @intCast(fgy),
            .aligned4 = is_al4,
            .epoch = ep,
            .stride_rows = @intCast(nrows_pad),
            .x_stride = @intCast(r.x_stride),
            .y_stride = @intCast(r.y_stride),
            .tile_k_stride = @intCast(tile_k),
            .tile_n_stride = @intCast(tile_n),
        }, 9);
        e.dispatchGroups(mtl.Size.of(n / 128, fgy, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        row += nrows_real;
    }
    stats_state.hits +%= 1;
    return true;
}

pub const encodeDenseBatch = batch.encodeDenseBatch;
