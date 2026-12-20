//! Borrowed resident EXL3 projections; fixed tiles keep each row independent of its surrounding window.
const std = @import("std");
pub const checkpoint = @import("core").exl3_load;
pub const load = @import("exl3_metal_load.zig");
const mtl = @import("metal");
const sources = @import("kernel_sources");
pub const format = @import("core").exl3_format;
/// An expert's gate and up projections over the same rows, then DeepSeek V4.1's clamped SwiGLU.
pub const gate_up = @import("exl3_gate_up.zig");
/// The serial one-row dot the Metal kernels are qualified against.
pub const row_ref = @import("exl3_projection_row_ref.zig");
pub const decoder = @import("exl3_projection_decode.zig");
pub const small_m = @import("exl3_small_m.zig");
/// The split-K walk's launches of 2 to 16 rows.
pub const walk_rows = @import("exl3_walk_rows.zig");

pub const View = struct {
    buffer: mtl.Buffer,
    offset: usize = 0,
};
pub const ScaleFormat = enum { f16, packed_signs };
pub const Output = enum { bf16, f32 };

/// W[K,N] is stored as trellis[K/16,N/16,8*width.halves] int16, not a conventional [N,K] matrix.
pub const Matrix = struct {
    trellis: View,
    suh: View,
    svh: View,
    bias: ?View = null,
    k: usize,
    n: usize,
    width: format.Width,
    codebook: format.Codebook = .mul1,
    suh_format: ScaleFormat = .f16,
    svh_format: ScaleFormat = .f16,
    /// Byte strides between tiles; zero derives the checkpoint's stored K-major layout.
    tile_k_stride: usize = 0,
    tile_n_stride: usize = 0,

    pub fn validate(m: Matrix) !void {
        try shape(m.k, m.n);
        if (m.width.halves < 2 or m.width.halves > 16 or
            (m.width.isHalf() and ((m.codebook != .mul1 and m.codebook != .mcg) or m.width.halves > 7))) return error.UnsupportedExl3Width;
        const row_bytes = try std.math.mul(usize, m.n / 16, m.nStride());
        const k_stride = if (m.tile_k_stride == 0) row_bytes else m.tile_k_stride;
        if (m.nStride() < m.tileBytes() or m.nStride() % 2 != 0 or
            k_stride < row_bytes or k_stride % 2 != 0)
            return error.InvalidExl3Stride;
    }

    pub fn tileBytes(m: Matrix) usize {
        return m.width.tileWords() * 2;
    }
    pub fn nStride(m: Matrix) usize {
        return if (m.tile_n_stride == 0) m.tileBytes() else m.tile_n_stride;
    }
    pub fn kStride(m: Matrix) !usize {
        return if (m.tile_k_stride == 0) std.math.mul(usize, m.n / 16, m.nStride()) else m.tile_k_stride;
    }
    pub fn storageBytes(m: Matrix) !usize {
        try m.validate();
        const last_k = try std.math.mul(usize, m.k / 16 - 1, try m.kStride());
        const last_n = try std.math.mul(usize, m.n / 16 - 1, m.nStride());
        return std.math.add(usize, try std.math.add(usize, last_k, last_n), m.tileBytes());
    }
    fn checkStorage(m: Matrix) !usize {
        const bytes = try m.storageBytes();
        try check(m.trellis, bytes, 2);
        try check(m.suh, m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1), 2);
        try check(m.svh, m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1), 2);
        if (m.bias) |b| try check(b, m.n * 2, 2);
        return bytes;
    }
};

/// Individual expert filtering reads u32 IDs on GPU; repeat top-k slots share one input row.
pub const Routes = struct { ids: View, expert_id: u32 = 0, repeat: usize = 1 };

/// Strides are elements, X is BF16, IDs are u32[count]. Gather/scatter IDs must be in bounds and outputs unique.
pub const Rows = struct {
    count: usize,
    x_stride: usize,
    y_stride: usize,
    output: Output = .bf16,
    input_ids: ?View = null,
    output_ids: ?View = null,
    /// Required with a corresponding ID map; callers guarantee IDs below these capacities and unique output IDs.
    input_rows: usize = 0,
    output_rows: usize = 0,
    routes: ?Routes = null,
    /// Caller-prepared eight-row tiles, same expert per tile; maxInt(u32) padding must follow valid rows.
    grouped: bool = false,
};

/// Metal 3 / tier-2 argument-buffer ABI; borrowed pointers remain resident until the encoded work completes.
pub const ExpertDescriptor = extern struct {
    trellis: u64,
    suh: u64,
    svh: u64,
    bias: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    suh_signs: u32,
    svh_signs: u32,
    has_bias: u32,
    reserved: u32 = 0,
};

/// Populate a caller-owned shared descriptor table once; no weight copying, packing or dequantization.
pub fn descriptor(m: Matrix) !ExpertDescriptor {
    _ = try m.checkStorage();
    return .{
        .trellis = try address(m.trellis),
        .suh = try address(m.suh),
        .svh = try address(m.svh),
        .bias = if (m.bias) |v| try address(v) else 0,
        .tile_k_stride = try m.kStride(),
        .tile_n_stride = m.nStride(),
        .halves = m.width.halves,
        .codebook = @intCast(@backingInt(m.codebook)),
        .suh_signs = @intFromBool(m.suh_format == .packed_signs),
        .svh_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
    };
}

fn address(v: View) !u64 {
    return std.math.add(u64, v.buffer.gpuAddress(), v.offset);
}

/// Call once per encoder for indirectly addressed matrices, unless the caller declares them via residency sets.
pub fn useMatrix(e: mtl.ComputeEncoder, m: Matrix) void {
    e.useResource(m.trellis.buffer, mtl.ResourceUsage.read);
    e.useResource(m.suh.buffer, mtl.ResourceUsage.read);
    e.useResource(m.svh.buffer, mtl.ResourceUsage.read);
    if (m.bias) |b| e.useResource(b.buffer, mtl.ResourceUsage.read);
}

/// Common K,N; descriptor weights must remain resident and disjoint from writable views through completion.
pub const Experts = struct { descriptors: View, count: usize, k: usize, n: usize };

/// What a load creates beside the always-present kernels: the opt-in split-K arms, walks included.
pub const LoadOptions = struct { split_k: u32 = 0, small_m: ?bool = null };

fn optionalPipe(device: mtl.Device, lib: mtl.Library, name: []const u8, min_threads: u32) ?mtl.Pipeline {
    var p = mtl.Pipeline.init(device, lib, name, false) catch return null;
    if (p.simdWidth() != 32 or p.maxThreads() < min_threads) {
        p.deinit();
        return null;
    }
    return p;
}

pub const Pipelines = struct {
    rotate_in: mtl.Pipeline,
    matmul: mtl.Pipeline,
    rotate_out: mtl.Pipeline,
    prefill: ?mtl.Pipeline = null,
    /// One unrouted row; null sends it through `matmul`, whose bits it equals.
    row: ?mtl.Pipeline = null,
    /// 2 to 16 unrouted rows, one pipeline a group of `row_groups`, bit-equal to `matmul`; null keeps them on it.
    rows: ?[row_groups.len]mtl.Pipeline = null,
    /// The GPU's core count (machine.zig's gpu-core-count), which `takesRows` sizes 3 to 16 rows by; 0 sends 2 only.
    gpu_cores: u32 = 0,
    /// Present only when the strict small-M option loaded its additional 32-row tile.
    small_rows: ?mtl.Pipeline = null,
    /// Decode-path matmul for singly routed rows (indexed == 1); absent when the device refuses it.
    route32: ?mtl.Pipeline = null,
    /// Opt-in Split-K Compensated TwoSum slice kernel and its fixed-order merge; null keeps the default.
    row_split: ?mtl.Pipeline = null,
    row_split_mul1: ?mtl.Pipeline = null,
    row_reduce: ?mtl.Pipeline = null,
    row_walk: ?mtl.Pipeline = null,
    row_walk_mul1: ?mtl.Pipeline = null,
    row_walk_rot: ?mtl.Pipeline = null,
    row_walk_rot_mul1: ?mtl.Pipeline = null,
    /// The walk over 2 to 16 unrouted rows, each row the one-row walk's bytes; null keeps `rows` and `matmul`.
    rows_walk: ?walk_rows.Pipes = null,
    /// K slices for the opt-in path; 0 keeps tf_exl3_matmul_row.
    split_k: u32 = 0,
    /// (high, low) pairs per slice and column, sized for the widest served shape.
    split_partials: ?mtl.Buffer = null,
    split_n: u32 = 0,
    /// fp16 codebook values for every 16-bit state, three books back to back; matches tf_exl3_value bit-exact.
    lut: mtl.Buffer,

    /// Two rows always; 3 to 16 while `matmul` launches under 12 simdgroups a core (M4 Pro and M5 Ultra crossover).
    pub fn takesRows(p: *const Pipelines, n: usize, count: usize) bool {
        if (p.rows == null or count < 2 or count > 32) return false;
        if (p.small_rows != null) return true;
        if (count > 16) return false;
        return count == 2 or n / 16 * ((count + 7) / 8) < 12 * @as(usize, p.gpu_cores);
    }

    pub fn rowsPipeline(p: *const Pipelines, count: usize) mtl.Pipeline {
        return if (count > 16) p.small_rows.? else p.rows.?[rowsGroup(count)];
    }

    pub fn load(device: mtl.Device) !Pipelines {
        return loadWith(device, .{});
    }

    pub fn loadWith(device: mtl.Device, opts: LoadOptions) !Pipelines {
        const small_on = opts.small_m orelse try small_m.fromEnvironment();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.core_exl3_rows, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const ri = try mtl.Pipeline.init(device, lib, "tf_exl3_rotate_in", false);
        errdefer ri.deinit();
        const mm = try mtl.Pipeline.init(device, lib, "tf_exl3_matmul_hoisted", false);
        errdefer mm.deinit();
        const ro = try mtl.Pipeline.init(device, lib, "tf_exl3_rotate_out", false);
        errdefer ro.deinit();
        const one = try mtl.Pipeline.init(device, lib, "tf_exl3_matmul_row", false);
        errdefer one.deinit();
        var many: [row_groups.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (many[0..made]) |m| m.deinit();
        for (&many, row_groups) |*m, g| {
            var buf: [32]u8 = undefined;
            m.* = try mtl.Pipeline.init(device, lib, g.name(&buf), false);
            made += 1;
        }
        for ([_]mtl.Pipeline{ ri, mm, ro, one } ++ many) |p|
            if (p.simdWidth() != 32 or p.maxThreads() < 32) return error.UnsupportedExl3Simd;
        const prefill = optionalPipe(device, lib, "tf_exl3_matmul_prefill", 128);
        errdefer if (prefill) |pf| pf.deinit();
        const route32 = optionalPipe(device, lib, "tf_exl3_matmul_route32", 32);
        errdefer if (route32) |r| r.deinit();
        const row_split = optionalPipe(device, lib, "tf_exl3_matmul_row_split", 32);
        errdefer if (row_split) |x| x.deinit();
        const row_split_mul1 = optionalPipe(device, lib, "tf_exl3_matmul_row_split_mul1", 32);
        errdefer if (row_split_mul1) |x| x.deinit();
        const row_reduce = optionalPipe(device, lib, "tf_exl3_matmul_row_reduce", 32);
        errdefer if (row_reduce) |x| x.deinit();
        const split_on = opts.split_k > 1 and row_split != null and row_reduce != null;
        var row_walk: ?mtl.Pipeline = null;
        var row_walk_mul1: ?mtl.Pipeline = null;
        var row_walk_rot: ?mtl.Pipeline = null;
        var row_walk_rot_mul1: ?mtl.Pipeline = null;
        var rows_walk: ?walk_rows.Pipes = null;
        if (split_on) {
            if (mtl.Library.fromSourceNoLog(device, sources.core_exl3_walk, mtl.CompileOptions.mlx())) |walk_lib| {
                defer walk_lib.deinit();
                row_walk = optionalPipe(device, walk_lib, "tf_exl3_matmul_row_walk", 64);
                row_walk_mul1 = optionalPipe(device, walk_lib, "tf_exl3_matmul_row_walk_mul1", 64);
                row_walk_rot = optionalPipe(device, walk_lib, "tf_exl3_matmul_row_walk_rot", 64);
                row_walk_rot_mul1 = optionalPipe(device, walk_lib, "tf_exl3_matmul_row_walk_rot_mul1", 64);
                rows_walk = walk_rows.load(device, walk_lib);
            } else |_| {}
        }
        errdefer if (row_walk) |x| x.deinit();
        errdefer if (row_walk_mul1) |x| x.deinit();
        errdefer if (row_walk_rot) |x| x.deinit();
        errdefer if (row_walk_rot_mul1) |x| x.deinit();
        errdefer if (rows_walk) |x| walk_rows.deinit(&x);
        const small_rows = if (small_on) try small_m.load(device) else null;
        errdefer if (small_rows) |p| p.deinit();
        const lut = try device.buffer(3 * 65536 * @sizeOf(f16), mtl.ResourceOptions.shared);
        errdefer lut.deinit();
        {
            const bits = lut.slice(u16, 3 * 65536);
            const books = [_]format.Codebook{ .inst3, .mcg, .mul1 };
            for (bits, 0..) |*slot, i| {
                slot.* = @bitCast(format.codebookValue(books[i / 65536], @intCast(i % 65536)));
            }
        }
        return .{ .rotate_in = ri, .matmul = mm, .rotate_out = ro, .prefill = prefill, .row = one, .rows = many, .small_rows = small_rows, .route32 = route32, .row_split = row_split, .row_split_mul1 = row_split_mul1, .row_reduce = row_reduce, .row_walk = row_walk, .row_walk_mul1 = row_walk_mul1, .row_walk_rot = row_walk_rot, .row_walk_rot_mul1 = row_walk_rot_mul1, .rows_walk = rows_walk, .split_k = if (split_on) opts.split_k else 0, .split_partials = null, .split_n = 0, .lut = lut };
    }
    pub fn deinit(p: *Pipelines) void {
        p.rotate_in.deinit();
        p.matmul.deinit();
        p.rotate_out.deinit();
        if (p.prefill) |pf| pf.deinit();
        if (p.row) |r| r.deinit();
        if (p.rows) |rs| for (rs) |r| r.deinit();
        if (p.small_rows) |r| r.deinit();
        if (p.route32) |r| r.deinit();
        if (p.row_split) |r| r.deinit();
        if (p.row_split_mul1) |r| r.deinit();
        if (p.row_reduce) |r| r.deinit();
        if (p.row_walk) |r| r.deinit();
        if (p.row_walk_mul1) |r| r.deinit();
        if (p.row_walk_rot) |r| r.deinit();
        if (p.row_walk_rot_mul1) |r| r.deinit();
        if (p.rows_walk) |r| walk_rows.deinit(&r);
        if (p.split_partials) |b| b.deinit();
        p.lut.deinit();
    }
};

pub const max_split_k: u32 = 32;

pub const groups = @import("exl3_row_groups.zig");
pub const RowGroup = groups.RowGroup;
pub const row_groups = groups.row_groups;
pub const rowsGroup = groups.rowsGroup;

/// The projection kernels' constant args; public so device tests can launch route32 directly.
pub const Args = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    input_ids: u32,
    output_ids: u32,
    routed: u32,
    expert_id: u32,
    repeat: u32,
    indexed: u32 = 0,
    experts: u32 = 0,
    x_stride: u64,
    y_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub fn shape(k: usize, n: usize) !void {
    if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or
        k > std.math.maxInt(u32) or n > std.math.maxInt(u32)) return error.UnsupportedExl3Shape;
}
pub fn rotatedBytes(k: usize, rows: usize) !usize {
    const bytes = try std.math.mul(usize, try std.math.mul(usize, k, rows), 2);
    return (try std.math.add(usize, bytes, 15)) & ~@as(usize, 15);
}

/// Caller allocates this once for its largest window; scratch never holds a dequantized full weight matrix.
pub fn scratchBytes(k: usize, n: usize, rows: usize) !usize {
    try shape(k, n);
    if (rows == 0 or rows > std.math.maxInt(u32) - 7) return error.InvalidExl3Rows;
    return std.math.add(usize, try rotatedBytes(k, rows), try std.math.mul(usize, try std.math.mul(usize, n, rows), 4));
}
pub fn check(v: View, bytes: usize, alignment: usize) !void {
    const len = v.buffer.length();
    if (v.offset % alignment != 0 or v.offset > len or bytes > len - v.offset) return error.InvalidExl3View;
}

pub fn disjoint(a: View, a_bytes: usize, b: View, b_bytes: usize) !void {
    if (a.buffer.id == b.buffer.id and a.offset < b.offset + b_bytes and b.offset < a.offset + a_bytes)
        return error.AliasedExl3View;
}

pub fn readonly(v: View, bytes: usize, y: View, y_bytes: usize, scratch: View, scratch_bytes: usize) !void {
    try disjoint(v, bytes, y, y_bytes);
    try disjoint(v, bytes, scratch, scratch_bytes);
}
pub fn rowsArgs(k: usize, n: usize, r: Rows, x: View, y: View, scratch: View) !Args {
    const scratch_size = try scratchBytes(k, n, r.count);
    if (r.x_stride < k or r.y_stride < n) return error.InvalidExl3Stride;
    const repeat = if (r.routes) |v| v.repeat else 1;
    if (repeat == 0 or repeat > std.math.maxInt(u32) or r.count % repeat != 0) return error.InvalidExl3Repeat;
    if ((r.input_ids != null and r.input_rows == 0) or
        (r.output_ids != null and r.output_rows == 0)) return error.InvalidExl3Capacity;
    const xrows = if (r.input_ids != null) r.input_rows else r.count / repeat;
    const yrows = if (r.output_ids != null) r.output_rows else r.count;
    const xend = try std.math.add(usize, try std.math.mul(usize, xrows - 1, r.x_stride), k);
    const yend = try std.math.add(usize, try std.math.mul(usize, yrows - 1, r.y_stride), n);
    const xbytes = try std.math.mul(usize, xend, 2);
    const ybytes = try std.math.mul(usize, yend, if (r.output == .f32) @as(usize, 4) else 2);
    try check(x, xbytes, 2);
    try check(y, ybytes, if (r.output == .f32) @as(usize, 4) else 2);
    try check(scratch, scratch_size, 16);
    try readonly(x, xbytes, y, ybytes, scratch, scratch_size);
    try disjoint(y, ybytes, scratch, scratch_size);
    const id_bytes = try std.math.mul(usize, r.count, 4);
    for ([_]?View{ r.input_ids, r.output_ids, if (r.routes) |v| v.ids else null }) |optional| {
        if (optional) |v| {
            try check(v, id_bytes, 4);
            try readonly(v, id_bytes, y, ybytes, scratch, scratch_size);
        }
    }
    return .{
        .k = @intCast(k),
        .n = @intCast(n),
        .rows = @intCast(r.count),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = @intFromBool(r.output == .f32),
        .input_ids = @intFromBool(r.input_ids != null),
        .output_ids = @intFromBool(r.output_ids != null),
        .routed = @intFromBool(r.routes != null),
        .expert_id = if (r.routes) |v| v.expert_id else 0,
        .repeat = @intCast(repeat),
        .x_stride = r.x_stride,
        .y_stride = r.y_stride,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
}
pub fn bind(e: anytype, v: View, index: usize) void {
    e.setBuffer(v.buffer, v.offset, index);
}

/// No allocation or commit; retain all views until completion, disjoint from writes, with valid GPU IDs.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, m: Matrix, x: View, y: View, scratch: View, r: Rows) !void {
    const a = try matrixArgs(m, x, y, scratch, r);
    stages(p, e, a, m.trellis, m.suh, m.svh, m.bias orelse m.svh, scratch, x, y, scratch, r, .{ .indexed = false });
}

/// Same as `encode`, skipping `rotate_in` when `encodeRotateShared` already populated `scratch` for a shared-suh group.
pub fn encodePreRotated(p: *const Pipelines, e: mtl.ComputeEncoder, m: Matrix, x: View, y: View, scratch: View, r: Rows) !void {
    const a = try matrixArgs(m, x, y, scratch, r);
    units_enc.stagesPreRotated(p, e, a, m.trellis, m.suh, m.svh, m.bias orelse m.svh, scratch, x, y, scratch, r);
}

/// `encode`'s checks of one matrix's views and rows, and the arguments its kernels read.
pub fn matrixArgs(m: Matrix, x: View, y: View, scratch: View, r: Rows) !Args {
    const storage_bytes = try m.checkStorage();
    var a = try rowsArgs(m.k, m.n, r, x, y, scratch);
    if (r.grouped) return error.InvalidExl3GroupedRows;
    try matrixWrites(m, storage_bytes, y, scratch, r);
    a.halves = m.width.halves;
    a.codebook = @intCast(@backingInt(m.codebook));
    a.su_signs = @intFromBool(m.suh_format == .packed_signs);
    a.sv_signs = @intFromBool(m.svh_format == .packed_signs);
    a.has_bias = @intFromBool(m.bias != null);
    a.tile_k_stride = try m.kStride();
    a.tile_n_stride = m.nStride();
    return a;
}

/// Indexed matmul kernel selection for `encodeIndexed` (`.matmul`) and `encodeIndexedRoute32` (`.route32`).
pub const IndexedRoute = enum { matmul, route32 };

/// Pure middle-stage selector used by `encodeIndexed` and `encodeIndexedRoute32`.
pub fn indexedMiddle(route: IndexedRoute, aligned4: bool) Middle {
    return .{ .indexed = route == .route32 and aligned4 };
}

/// GPU routes choose resident descriptors (maxInt padding); stays on `matmul` and never diverts to `route32`.
pub fn encodeIndexed(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, y: View, scratch: View, r: Rows) !void {
    return encodeIndexedWith(p, e, experts, x, y, scratch, r, .matmul);
}

/// Explicit Mini EXL3 indexed entry that selects `tf_exl3_matmul_route32` when descriptors are 4-byte aligned.
pub fn encodeIndexedRoute32(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, y: View, scratch: View, r: Rows) !void {
    return encodeIndexedWith(p, e, experts, x, y, scratch, r, .route32);
}

fn encodeIndexedWith(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, y: View, scratch: View, r: Rows, route: IndexedRoute) !void {
    if (r.routes == null or experts.count == 0 or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    if (r.grouped and (r.input_ids == null or r.output_ids == null or r.count % 8 != 0))
        return error.InvalidExl3GroupedRows;
    try shape(experts.k, experts.n);
    try check(experts.descriptors, try std.math.mul(usize, experts.count, @sizeOf(ExpertDescriptor)), 8);
    var a = try rowsArgs(experts.k, experts.n, r, x, y, scratch);
    const yrows = if (r.output_ids != null) r.output_rows else r.count;
    const ybytes = ((yrows - 1) * r.y_stride + experts.n) * (if (r.output == .f32) @as(usize, 4) else 2);
    try readonly(experts.descriptors, experts.count * @sizeOf(ExpertDescriptor), y, ybytes, scratch, try scratchBytes(experts.k, experts.n, r.count));
    a.indexed = if (r.grouped) 2 else 1;
    a.experts = @intCast(experts.count);
    const aligned4 = route == .route32 and descriptorsAligned4(experts);
    stages(p, e, a, scratch, scratch, scratch, scratch, experts.descriptors, x, y, scratch, r, indexedMiddle(route, aligned4));
}

/// route32 and the tensor-unit kernels decode trellis tiles through aligned 32-bit word loads.
pub fn descriptorsAligned4(experts: Experts) bool {
    const descs: [*]const ExpertDescriptor = @ptrCast(@alignCast(experts.descriptors.buffer.contents() + experts.descriptors.offset));
    for (descs[0..experts.count]) |d| {
        if ((d.trellis & 3) != 0 or d.tile_k_stride % 4 != 0 or d.tile_n_stride % 4 != 0) return false;
    }
    return true;
}

/// experts_exl3_units.metal's units_meta u32 layout.
pub const units_gu_arg_word = 0;
pub const units_down_arg_word = 136;
pub const units_gu2_arg_word = 140;
pub const units_active_word = 4;
pub const units_meta_words = 144;
pub const units_w3_gu_arg_word = 0;
pub const units_w3_down_arg_word = 4;
pub const units_w3_work_word = 8;
pub const units_w3_meta_words = 512;

pub const UnitsArgs = extern struct { k: u32, n: u32, cap: u32, experts: u32 };

/// One tensor-unit grouped projection.
pub const UnitsLaunch = struct {
    pipeline: mtl.Pipeline,
    counts: View,
    members: View,
    meta: mtl.Buffer,
    arg_word: u32,
    cap: u32,
    experts: u32,
    /// Byte offset added to the sums plane's base.
    sums_shift: usize = 0,
    /// false skips the rotate-out stage: the caller's fused epilogue consumes the fp32 sums.
    rotate_out: bool = true,
    /// false skips the rotate-in stage: the caller already wrote the rotated rows (encodeRotateShared).
    rotate_in: bool = true,
    /// false leaves the launch without trailing barriers.
    barriers: bool = true,
    /// Byte offset of the rotated-input plane past the scratch base (a second plane for a projection whose rotation
    x_shift: usize = 0,
    /// Active/work word offset inside `meta` (defaults to units_active_word; W3 uses units_w3_work_word).
    active_word: u32 = units_active_word,
    /// Pair-to-X-row divisor (1 = pair-indexed; topk = row-indexed hoisted X).
    x_row_div: u32 = 1,
    /// Threads per threadgroup for indirect dispatch (256 default; 128 for V3 4KB, 32 for V3 0-TG).
    threads: usize = 256,
};

const units_enc = @import("exl3_projection_units.zig");
pub const encodeRotateShared = units_enc.encodeRotateShared;
pub const encodeRotateIndexed = units_enc.encodeRotateIndexed;
pub const encodeUnitsIndexed = units_enc.encodeUnitsIndexed;
const matrixWrites = units_enc.matrixWrites;
pub const sumsView = units_enc.sumsView;
pub const rotateIn = units_enc.rotateIn;
pub const sums = units_enc.sums;
pub const Middle = units_enc.Middle;
const stages = units_enc.stages;
pub const stagesOn = units_enc.stagesOn;

test "EXL3 scratch is row compact and bounded independently of full matrices" {
    try std.testing.expectEqual(@as(usize, 214016), try scratchBytes(5120, 2304, 11));
    try std.testing.expectError(error.InvalidExl3Rows, scratchBytes(128, 128, 0));
    try std.testing.expectError(error.UnsupportedExl3Shape, scratchBytes(129, 128, 1));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(ExpertDescriptor));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(Args));
}

test "stored per-matrix width and rectangular strides include public target shapes" {
    var m = Matrix{ .trellis = undefined, .suh = undefined, .svh = undefined, .k = 5120, .n = 2304, .width = .{ .halves = 6 } };
    try m.validate();
    try std.testing.expectEqual(@as(usize, 4423680), try m.storageBytes());
    m.width.halves = 5;
    try m.validate();
    m.codebook = .mcg;
    try m.validate();
    m.width.halves = 7;
    try m.validate();
    m.width.halves = 5;
    m.codebook = .inst3;
    try std.testing.expectError(error.UnsupportedExl3Width, m.validate());
    m.codebook = .mcg;
    m.width.halves = 16;
    m.k = 1280;
    m.n = 4096;
    try m.validate();
    m.tile_n_stride = 258;
    try m.validate();
    m.tile_k_stride = 256;
    try std.testing.expectError(error.InvalidExl3Stride, m.validate());
}

test "invalid and overflowing extents fail before storage arithmetic can wrap" {
    var m = Matrix{ .trellis = undefined, .suh = undefined, .svh = undefined, .k = 0, .n = 128, .width = .{ .halves = 6 } };
    try std.testing.expectError(error.UnsupportedExl3Shape, m.storageBytes());
    m.k = 128;
    m.n = 256;
    m.tile_n_stride = std.math.maxInt(usize) - 1;
    try std.testing.expectError(error.Overflow, m.validate());
    m.tile_n_stride = m.tileBytes();
    m.tile_k_stride = std.math.maxInt(usize) - 1;
    try std.testing.expectError(error.Overflow, m.storageBytes());
    try std.testing.expectError(error.InvalidExl3Rows, scratchBytes(128, 128, std.math.maxInt(u32)));
    try std.testing.expectError(error.Overflow, scratchBytes(0xffffff80, 0xffffff80, 0xffffff80));
}
test {
    _ = decoder;
    _ = @import("exl3_stages_test.zig");
    _ = row_ref;
    _ = walk_rows;
}

test "2 to 16 rows take the least group of 2, 4, 8 or 16 rows that holds them" {
    const want = [_]usize{ 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3 };
    for (want, 2..) |w, count| try std.testing.expectEqual(w, rowsGroup(count));
}

test "3 to 16 rows take the rows kernels only while matmul would launch under 12 simdgroups a core" {
    var p: Pipelines = undefined;
    p.rows = @as([row_groups.len]mtl.Pipeline, undefined);
    p.small_rows = null;
    p.gpu_cores = 20;
    try std.testing.expect(p.takesRows(5120, 2) and !p.takesRows(5120, 1) and !p.takesRows(512, 17));
    try std.testing.expect(p.takesRows(2304, 8) and !p.takesRows(2304, 9) and p.takesRows(1280, 16));
    try std.testing.expect(!p.takesRows(5120, 3));
    p.gpu_cores = 64;
    try std.testing.expect(p.takesRows(5120, 16) and !p.takesRows(32768, 3));
    p.gpu_cores = 0;
    try std.testing.expect(p.takesRows(32768, 2) and !p.takesRows(512, 3));
}
