//! Affine lane projections in independent 16-row blocks on Metal. No family or model dependency.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
/// nax.h inlined for this GPU, for family prompt kernels on the same fragments.
pub const frags = @import("frags.zig");
/// The tensor units' affine products by expert, beside the lane layouts (one module for their shared fragments).
pub const affine_mm = @import("affine_mm.zig");
/// qk: 4-bit g64 products on weight_layout as load leaves it, in tf_lane_reg's words.
pub const qk = @import("qk_projection.zig");

pub const weight_layout = "u32[ceil(N/32)][K/group][32][group*bits/32], low-bit-first codes, columns past N zero";
pub const reg_layout = "u32[N/32][K/64][(bits==4?256:bits==5?320:bits==6?384:512)] reg_layout order";
pub const metadata_layout = "bf16[K/group][N][scale,bias]";
pub const Output = enum { bf16, f32 };

pub const Format = struct {
    bits: u8,
    group: usize,

    pub fn validate(f: Format) !void {
        if (f.bits < 2 or f.bits > 8 or f.bits == 7) return error.UnsupportedBits;
        if (f.group != 32 and f.group != 64 and f.group != 128) return error.UnsupportedGroup;
    }
};

/// SK, PF and group cuts are fixed per pipeline, never chosen by row count; empty ranges mean all N/32 tiles.
pub const Layout = struct {
    n: usize,
    k: usize,
    format: Format,
    sk: usize = 1,
    pf: usize = 1,
    ranges: []const [2]usize = &.{},
    groups: ?[2]usize = null,
    output: Output = .bf16,
    /// Prepared sums reuse owned scratch; callers serialize all encodes using this projection until GPU completion.
    precompute_sums: bool = false,
    cooperative: bool = false,
    /// 4-, 5-, 6-, or 8-bit g64 codes in reg_layout, unpacked into tensor-op registers.
    reg: bool = false,
    /// Row capacity for reg layouts and opted-in row blocks; cooperative and scalar layouts take 16.
    rows: usize = reg_rows,
    /// Non-reg prompt callers opt into independent 16-row blocks on the grid's y.
    row_blocks: bool = false,
    /// Elements between output rows (default N): a member of a fused stack writes its columns of the fused rows.
    y_stride: ?usize = null,
    /// Reg layouts: the kernel adds its rows' group sums with the sums pass's loop (no sums dispatch, same words).
    inline_sums: bool = false,

    pub fn validate(l: Layout) !void {
        try l.format.validate();
        if (l.cooperative and l.format.bits != 4) return error.UnsupportedCooperativeFormat;
        const b = l.format.bits;
        const reg_bits = b == 4 or b == 5 or b == 6 or b == 8;
        if (l.reg and (l.cooperative or !reg_bits or l.format.group != 64 or !l.precompute_sums)) return error.UnsupportedRegFormat;
        if ((l.cooperative or l.reg) and l.n % 32 != 0) return error.InvalidShape;
        if (l.y_stride) |s| if (s < l.n or s > std.math.maxInt(i32) / 16) return error.InvalidOutputStride;
        if (l.n == 0 or l.n % 16 != 0 or l.k == 0 or l.k % l.format.group != 0 or
            l.n > std.math.maxInt(i32) / 16 or l.k > std.math.maxInt(i32) / 16) return error.InvalidShape;
        if (l.sk == 0 or l.sk > 32 or (l.pf != 1 and l.pf != 2)) return error.InvalidSchedule;
        if (l.cooperative) {
            if (l.rows != reg_rows) return error.InvalidSchedule;
        } else if (l.rows < @as(usize, if (l.reg) reg_rows else 16) or l.rows % 16 != 0 or l.rows > max_reg_rows) return error.InvalidSchedule;
        const g = l.groupCut();
        if (g[1] == 0 or g[0] >= l.k / l.format.group or g[1] > l.k / l.format.group - g[0]) return error.InvalidGroupCut;
        if (l.groups != null and l.output != .f32) return error.PartialOutputNeedsFloat;
        // Conservative declared storage, including the single-SK unused reduction array.
        if (l.threadgroupBytes() > 32768) return error.ThreadgroupMemoryLimit;
        var end: usize = 0;
        for (l.ranges) |r| {
            if (r[1] == 0 or r[0] < end or r[0] >= l.tileCount() or r[1] > l.tileCount() - r[0]) return error.InvalidTileRange;
            end = r[0] + r[1];
        }
        _ = try std.math.mul(usize, l.n, l.k);
    }

    pub fn groupCut(l: Layout) [2]usize {
        return l.groups orelse .{ 0, l.k / l.format.group };
    }

    /// 32-column tiles over N; a last tile of 16 columns is padded with zero codes and never stored.
    pub fn tileCount(l: Layout) usize {
        return (l.n + 31) / 32;
    }

    pub fn tiles(l: Layout) usize {
        if (l.ranges.len == 0) return l.tileCount();
        var count: usize = 0;
        for (l.ranges) |r| count += r[1];
        return count;
    }

    pub fn threadgroupBytes(l: Layout) usize {
        return l.sk * 32 * l.format.group + @max(l.sk -| 1, 1) * 16 * 32 * @sizeOf(f32);
    }

    pub fn weightWords(l: Layout) usize {
        return l.tileCount() * 32 * (l.k / 32) * l.format.bits;
    }

    /// MLX's packed W for this layout: N rows of K*bits/32 words.
    pub fn sourceWords(l: Layout) usize {
        return l.n * (l.k / 32) * l.format.bits;
    }

    pub fn metadataElements(l: Layout) usize {
        return l.n * (l.k / l.format.group) * 2;
    }

    pub fn packedBytes(l: Layout) usize {
        return l.weightWords() * 4 + l.metadataElements() * 2;
    }
};

pub fn source(a: std.mem.Allocator, l: Layout) ![]u8 {
    try l.validate();
    const g = l.groupCut();
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(a);
    try text.print(a, "#define TF_N {d}\n#define TF_K {d}\n#define TF_BITS {d}\n#define TF_GROUP {d}\n#define TF_SK {d}\n#define TF_G0 {d}\n#define TF_GN {d}\n#define TF_PF {d}\n#define TF_OUT {s}\n", .{
        l.n, l.k, l.format.bits, l.format.group, l.sk, g[0], g[1], l.pf, if (l.output == .f32) "float" else "bfloat",
    });
    try text.appendSlice(a, "inline int tf_tile(int j) {\n");
    var at: usize = 0;
    for (l.ranges) |r| {
        try text.print(a, "  if (j < {d}) return {d} + j - {d};\n", .{ at + r[1], r[0], at });
        at += r[1];
    }
    try text.appendSlice(a, if (l.ranges.len == 0) "  return j;\n}\n" else "  return 0;\n}\n");
    try text.print(a, "#define TF_PRECOMPUTE_SUMS {d}\n", .{@intFromBool(l.precompute_sums)});
    try text.print(a, "#define TF_ROW_BLOCKS {d}\n", .{@intFromBool(l.row_blocks and !l.reg and !l.cooperative and l.rows > 16)});
    if (l.reg) try text.appendSlice(a, "#define TF_REG 1\n");
    if (l.inline_sums) try text.appendSlice(a, "#define TF_INLINE_SUMS 1\n");
    if (l.y_stride) |s| try text.print(a, "#define TF_YS {d}\n", .{s});
    try text.appendSlice(a, ks.core_lane_projection);
    return text.toOwnedSlice(a);
}

/// Exact byte copies of MLX affine W, S and B into the kernel's layouts (no dequantization); storage disjoint.
pub fn pack(l: Layout, w: []const u32, scales: []const u16, biases: []const u16, out_w: []u32, out_sb: []u16) !void {
    try l.validate();
    const ng = l.k / l.format.group;
    const wp = l.format.group * l.format.bits / 32;
    const row_words = l.k / 32 * l.format.bits;
    if (w.len != l.sourceWords() or scales.len != l.n * ng or biases.len != l.n * ng or
        out_w.len != l.weightWords() or out_sb.len != l.metadataElements()) return error.InvalidStorage;
    if (overlap(std.mem.sliceAsBytes(w), std.mem.sliceAsBytes(out_w)) or
        overlap(std.mem.sliceAsBytes(w), std.mem.sliceAsBytes(out_sb)) or
        overlap(std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(out_w)) or
        overlap(std.mem.sliceAsBytes(biases), std.mem.sliceAsBytes(out_w)) or
        overlap(std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(out_sb)) or
        overlap(std.mem.sliceAsBytes(biases), std.mem.sliceAsBytes(out_sb)) or
        overlap(std.mem.sliceAsBytes(out_w), std.mem.sliceAsBytes(out_sb))) return error.OverlappingStorage;
    for (0..l.tileCount()) |tile| for (0..ng) |g| for (0..32) |col| {
        const n = tile * 32 + col;
        const dst = ((tile * ng + g) * 32 + col) * wp;
        if (n >= l.n) {
            @memset(out_w[dst..][0..wp], 0);
            continue;
        }
        @memcpy(out_w[dst..][0..wp], w[n * row_words + g * wp ..][0..wp]);
        const sb = (g * l.n + n) * 2;
        out_sb[sb] = scales[n * ng + g];
        out_sb[sb + 1] = biases[n * ng + g];
    };
}

/// reg_layout for one 32-column x 64-code block, in the tensor op's right-input register order (lane_order.metal).
pub fn regBlock(tiled: *const [256]u32, out: *[256]u32) void {
    for (out, 0..) |*o, t| {
        const lane = (t >> 2) & 31;
        const w = 4 * (t >> 7) + (t & 3);
        const at = (((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * (w >> 1)) * 8 + ((lane >> 3) & 1) + 4 * (w & 1);
        const shift: u5 = @intCast(16 * (lane & 1));
        const a = (tiled[at] >> shift) & 0xffff;
        const c = (tiled[at + 2] >> shift) & 0xffff;
        o.* = (a & 0xf) | ((a >> 4) & 0xf0) | ((c & 0xf) << 8) | ((c << 4) & 0xf000) | (((a >> 4) & 0xf) << 16) | (((a >> 8) & 0xf0) << 16) | (((c >> 4) & 0xf) << 24) | (((c >> 8) & 0xf0) << 24);
    }
}

/// Split-plane (4+1) reg_layout for one 32x64 5-bit block: words 0..255 low nibbles, 256..319 high bits.
pub fn regBlock5(tiled: *const [320]u32, out: *[320]u32) void {
    regSplitBlock(5, tiled, out);
}

/// Split-plane (4+2) reg_layout for one 32x64 6-bit block: words 0..255 low nibbles, 256..383 high pairs.
pub fn regBlock6(tiled: *const [384]u32, out: *[384]u32) void {
    regSplitBlock(6, tiled, out);
}

fn regSplitBlock(comptime bits: u8, tiled: []const u32, out: []u32) void {
    const hi_bits = bits - 4;
    const row_words = 2 * bits;
    for (0..256) |t| {
        const lane = (t >> 2) & 31;
        const col = regCoordCol(lane, 4 * (t >> 7) + (t & 3));
        var lo4: u32 = 0;
        for (0..8) |j| lo4 |= (extractTileCode(tiled, row_words, col, regCoordK(lane, 4 * (t >> 7) + (t & 3), j), bits) & 15) << @intCast(4 * j);
        out[t] = lo4;
    }
    const slots = 4 / hi_bits;
    const mask = (@as(u32, 1) << hi_bits) - 1;
    for (0..64 * hi_bits) |t| {
        const hl = t >> hi_bits;
        const p = t & ((1 << hi_bits) - 1);
        var hi_w: u32 = 0;
        for (0..slots) |s| {
            const hw = slots * p + s;
            const hcol = regCoordCol(hl, hw);
            for (0..4) |j| {
                const c0 = (extractTileCode(tiled, row_words, hcol, regCoordK(hl, hw, j), bits) >> 4) & mask;
                const c1 = (extractTileCode(tiled, row_words, hcol, regCoordK(hl, hw, j + 4), bits) >> 4) & mask;
                const sh: u5 = @intCast(s * 4 * hi_bits + j * hi_bits);
                hi_w |= (c0 << sh) | (c1 << (@as(u5, 16) + sh));
            }
        }
        out[256 + t] = hi_w;
    }
}

fn regCoordCol(lane: usize, w: usize) usize {
    return ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * (w >> 1);
}

fn regCoordK(lane: usize, w: usize, j: usize) usize {
    const k0 = 4 * (lane & 1) + 8 * ((lane >> 3) & 1) + 32 * (w & 1);
    return k0 + (j & 1) * 2 + ((j >> 1) & 1) * 16 + (j >> 2);
}

fn extractTileCode(tiled: []const u32, row_words: usize, col: usize, k: usize, comptime bits: u8) u32 {
    const bit = k * bits;
    const idx = col * row_words + (bit >> 5);
    const sh: u5 = @intCast(bit & 31);
    var v = tiled[idx] >> sh;
    if (@as(usize, sh) + bits > 32) v |= tiled[idx + 1] << @intCast(32 - @as(usize, sh));
    return v & ((@as(u32, 1) << @intCast(bits)) - 1);
}

pub const Order = struct { w: Ref, n: usize, k: usize, bits: u8 = 4 };

/// Rewrites host-visible tile-order 8-bit g64 words in place into the 8-bit reg layout (the 4-bit reg order, bytes).
pub fn regOrder8(words: []u32, n: usize, k: usize) !void {
    if (n == 0 or n % 32 != 0 or k == 0 or k % 64 != 0 or words.len != n * k / 4) return error.InvalidShape;
    var block: [512]u32 = undefined;
    var at: usize = 0;
    while (at < words.len) : (at += 512) {
        const tiled = words[at..][0..512]; // [32 columns][16 words], word i: codes 4i..4i+3
        for (0..32) |lane| for (0..8) |w| {
            const col = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * (w >> 1);
            const first = 2 * (((lane >> 3) & 1) + 4 * (w & 1)) + (lane & 1);
            const q = w >> 1;
            const j = 2 * (w & 1);
            block[(q * 32 + lane) * 4 + j] = tiled[col * 16 + first];
            block[(q * 32 + lane) * 4 + j + 1] = tiled[col * 16 + first + 4];
        };
        @memcpy(tiled, &block);
    }
}

/// The reg_layout rewrite on the GPU: one library and queue for any number of runs.
pub const RegOrder = struct {
    pipe: mtl.Pipeline,
    pipe5: mtl.Pipeline,
    pipe6: mtl.Pipeline,
    queue: mtl.Queue,

    pub fn init(device: mtl.Device) !RegOrder {
        const lib = try mtl.Library.fromSource(device, ks.core_lane_order, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_lane_order", false);
        errdefer pipe.deinit();
        const pipe5 = try mtl.Pipeline.init(device, lib, "tf_lane_order_q5", false);
        errdefer pipe5.deinit();
        const pipe6 = try mtl.Pipeline.init(device, lib, "tf_lane_order_q6", false);
        errdefer pipe6.deinit();
        return .{ .pipe = pipe, .pipe5 = pipe5, .pipe6 = pipe6, .queue = try device.queue() };
    }

    pub fn deinit(o: RegOrder) void {
        o.pipe.deinit();
        o.pipe5.deinit();
        o.pipe6.deinit();
        o.queue.deinit();
    }

    /// Rewrites tile-order 4-, 5-, or 6-bit g64 words in place into reg_layout and waits; once per weight.
    pub fn run(o: RegOrder, jobs: []const Order) !void {
        for (jobs) |j| {
            if (j.bits != 4 and j.bits != 5 and j.bits != 6) return error.UnsupportedRegFormat;
            if (j.n == 0 or j.n % 32 != 0 or j.k == 0 or j.k % 64 != 0) return error.InvalidShape;
            try checkRef(j.w, j.n * j.k * j.bits / 8, 4);
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = o.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        var active: u8 = 0;
        for (jobs) |j| {
            if (j.bits != active) {
                e.setPipeline(switch (j.bits) {
                    5 => o.pipe5,
                    6 => o.pipe6,
                    else => o.pipe,
                });
                active = j.bits;
            }
            e.setBuffer(j.w.buf, j.w.off, 0);
            e.dispatchGroups(mtl.Size.of(j.n / 32 * (j.k / 64), 1, 1), mtl.Size.of(256, 1, 1));
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;
    }
};

pub fn regOrder(device: mtl.Device, jobs: []const Order) !void {
    const o = try RegOrder.init(device);
    defer o.deinit();
    try o.run(jobs);
}

fn overlap(a: []const u8, b: []const u8) bool {
    const aa = @intFromPtr(a.ptr);
    const bb = @intFromPtr(b.ptr);
    return if (aa <= bb) bb - aa < a.len else aa - bb < b.len;
}

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const Projection = struct {
    pipe: mtl.Pipeline,
    external_sums: bool = false,
    n: usize,
    k: usize,
    group_count: usize,
    weight_bytes: usize,
    metadata_bytes: usize,
    output_bytes: usize,
    y_stride: usize,
    tile_count: usize,
    sk: usize,
    sums_pipe: ?mtl.Pipeline = null,
    sums_buffer: ?mtl.Buffer = null,
    threads_per_slice: usize = 32,
    reg: bool = false,
    cooperative: bool = false,
    /// The kernel adds its own group sums: encode runs no sums pass, and the sums buffer is only bound.
    inline_sums: bool = false,
    /// Capacity is the reg or opted-in row count on tensor units, otherwise 16.
    max_rows: u32 = reg_rows,
    /// Multi-row-block weight reuse factor (1 = 16 rows/TG, 4 = 64 rows/TG).
    row_mult: u8 = 1,
    /// Multi-tile column reuse factor (1 = 32 cols/TG, 2 = 64 cols/TG).
    tile_mult: u8 = 1,
    /// Cooperative simdgroups per threadgroup along M (1, 2, or 4).
    sg_m: u8 = 1,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, l: Layout) !Projection {
        try l.validate();
        const units = device.tensorUnits();
        if (!units and (l.format.bits != 6 or l.format.group != 32 or l.cooperative or l.reg or l.precompute_sums)) return error.TensorUnitsRequired;
        const capacity: usize = if (l.cooperative or !units or (!l.reg and !l.row_blocks)) 16 else l.rows;
        var kernel_layout = l;
        if (!units and !l.cooperative and !l.reg) kernel_layout.rows = capacity;
        const text = try source(a, kernel_layout);
        defer a.free(text);
        var dummy: [1]u8 = undefined;
        var dummy_len: usize = 0;
        return initCompiled(a, device, l, text, capacity, 1, 1, 1, &dummy, &dummy_len, false);
    }

    /// Compiles a Myelin-synthesized reg kernel with the same buffer ABI and custom tiling factors.
    pub fn initMyelin(a: std.mem.Allocator, device: mtl.Device, l: Layout, text: []const u8, row_mult: u8, tile_mult: u8, sg_m: u8) !Projection {
        var dummy: [1]u8 = undefined;
        var dummy_len: usize = 0;
        return initMyelinLogged(a, device, l, text, row_mult, tile_mult, sg_m, &dummy, &dummy_len, false);
    }

    /// Compiles a custom Myelin reg kernel, capturing exact Apple Metal compiler diagnostics on failure.
    pub fn initMyelinLogged(a: std.mem.Allocator, device: mtl.Device, l: Layout, text: []const u8, row_mult: u8, tile_mult: u8, sg_m: u8, err_buf: []u8, err_len: *usize, capture: bool) !Projection {
        err_len.* = 0;
        try l.validate();
        if (!device.tensorUnits() or !l.reg) return error.TensorUnitsRequired;
        if (row_mult == 0 or tile_mult == 0 or sg_m == 0) return error.InvalidSchedule;
        return initCompiled(a, device, l, text, l.rows, row_mult, tile_mult, sg_m, err_buf, err_len, capture);
    }

    fn initCompiled(a: std.mem.Allocator, device: mtl.Device, l: Layout, text: []const u8, capacity: usize, row_mult: u8, tile_mult: u8, sg_m: u8, err_buf: []u8, err_len: *usize, capture: bool) !Projection {
        const adapted = try frags.source(device, a, text);
        defer a.free(adapted);
        const lib = if (capture)
            try mtl.Library.fromSourceWithLog(device, adapted, mtl.CompileOptions.mlx(), err_buf, err_len)
        else
            try mtl.Library.fromSource(device, adapted, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const kname = if (l.reg) "tf_lane_reg" else if (l.cooperative) "tf_lane_pair" else "tf_lane";
        const p = if (capture)
            try mtl.Pipeline.initWithLog(device, lib, kname, false, err_buf, err_len)
        else
            try mtl.Pipeline.init(device, lib, kname, false);
        errdefer p.deinit();
        const need_threads = l.sk * @as(usize, sg_m) * (if (l.cooperative) @as(usize, 64) else 32);
        if (p.simdWidth() != 32 or p.maxThreads() < need_threads) {
            if (capture) {
                const msg = std.fmt.bufPrint(err_buf, "pipeline maxThreads ({d}) below required threadgroup ({d})", .{ p.maxThreads(), need_threads }) catch err_buf[0..0];
                err_len.* = msg.len;
            }
            return error.UnsupportedPipelineShape;
        }
        var sums_pipe: ?mtl.Pipeline = null;
        var sums_buffer: ?mtl.Buffer = null;
        if (l.precompute_sums) {
            sums_pipe = if (capture)
                try mtl.Pipeline.initWithLog(device, lib, "tf_lane_sums", false, err_buf, err_len)
            else
                try mtl.Pipeline.init(device, lib, "tf_lane_sums", false);
            errdefer sums_pipe.?.deinit();
            sums_buffer = try device.buffer(capacity * (l.k / l.format.group) * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        }
        return .{ .pipe = p, .external_sums = l.precompute_sums and l.format.bits == 8 and l.format.group == 64 and !l.cooperative, .n = l.n, .k = l.k, .group_count = l.k / l.format.group, .weight_bytes = l.weightWords() * 4, .metadata_bytes = l.metadataElements() * 2, .output_bytes = if (l.output == .f32) 4 else 2, .y_stride = l.y_stride orelse l.n, .tile_count = l.tiles(), .sk = l.sk, .sums_pipe = sums_pipe, .sums_buffer = sums_buffer, .threads_per_slice = if (l.cooperative) 64 else 32, .reg = l.reg, .cooperative = l.cooperative, .inline_sums = l.reg and l.inline_sums, .max_rows = @intCast(capacity), .row_mult = row_mult, .tile_mult = tile_mult, .sg_m = sg_m };
    }

    pub fn deinit(p: Projection) void {
        p.pipe.deinit();
        if (p.sums_pipe) |pipe| pipe.deinit();
        if (p.sums_buffer) |buffer| buffer.deinit();
    }

    /// Encodes one window; the caller owns buffers through GPU completion and orders later accesses.
    pub fn encode(p: Projection, e: mtl.ComputeEncoder, x: Ref, w: Ref, sb: Ref, y: Ref, rows: u32) !void {
        return p.encodeImpl(e, x, w, sb, null, y, rows);
    }

    /// Prepared group sums from the input producer: reg or 8-bit g64 lanes, with no sums dispatch or barrier.
    pub fn encodeSums(p: Projection, e: mtl.ComputeEncoder, x: Ref, w: Ref, sb: Ref, sums: Sums, y: Ref, rows: u32) !void {
        if (!p.reg and !p.external_sums) return error.PreparedSumsRequired;
        if (rows == 0 or rows > p.max_rows or sums.stride < rows) return error.InvalidRows;
        try checkRef(sums.ref, ((p.group_count - 1) * @as(usize, sums.stride) + rows) * 4, 4);
        return p.encodeImpl(e, x, w, sb, sums, y, rows);
    }

    /// tf_lane_sums of `rows` rows of x into this projection's scratch, and a barrier; callers order its reuse.
    pub fn encodeOwnSums(p: Projection, e: mtl.ComputeEncoder, x: Ref, rows: u32) !Sums {
        const stride = try @import("lane_sums.zig").encode(p, e, x, rows);
        return .{ .ref = .{ .buf = p.sums_buffer.? }, .stride = stride };
    }

    fn encodeImpl(p: Projection, e: mtl.ComputeEncoder, x: Ref, w: Ref, sb: Ref, given: ?Sums, y: Ref, rows: u32) !void {
        if (rows == 0 or rows > p.max_rows) return error.InvalidRows;
        const blocks = (rows + 15) / 16;
        const stride: u32 = if (given) |g| g.stride else 16 * blocks;
        try checkRef(x, rows * p.k * 2, 2);
        try checkRef(w, p.weight_bytes, if (p.reg) 16 else 8);
        try checkRef(sb, p.metadata_bytes, 16);
        try checkRef(y, ((rows - 1) * p.y_stride + p.n) * p.output_bytes, p.output_bytes);
        if (given == null and !p.inline_sums and p.sums_pipe != null) _ = try p.encodeOwnSums(e, x, rows);
        e.setPipeline(p.pipe);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(sb.buf, sb.off, 2);
        e.setValue([2]i32{ @intCast(rows), @intCast(stride) }, 3);
        e.setBuffer(y.buf, y.off, 4);
        if (given) |g| e.setBuffer(g.ref.buf, g.ref.off, 5) else if (p.sums_buffer) |buffer| e.setBuffer(buffer, 0, 5);
        const gx = (p.tile_count + p.tile_mult - 1) / p.tile_mult;
        const gy = if (p.cooperative) @as(usize, 1) else (blocks + p.row_mult - 1) / p.row_mult;
        e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(p.threads_per_slice * p.sk * @as(usize, p.sg_m), 1, 1));
        if (given == null and p.sums_buffer != null and !p.inline_sums) e.barrier();
    }
};

/// Rows one reg encode takes, as 16-row blocks on the grid's y (a prompt chunk's rows in one weight read).
pub const reg_rows = 128;
/// Rows one reg encode may take when its layout says so (`Layout.rows`): a whole prompt chunk in one dispatch.
pub const max_reg_rows = 2048;

/// Group sums of a projection's input: XS[group * stride + row], fp32, each group's values added in order from zero.
pub const Sums = struct { ref: Ref, stride: u32 };

const checkRef = @import("lane_sums.zig").checkRef;

test {
    _ = qk; // qk_projection.zig's tests run with this module's
}

test "a reg layout's rows size its sums scratch, never its kernel source" {
    const base = Layout{ .n = 34816, .k = 5120, .format = .{ .bits = 4, .group = 64 }, .precompute_sums = true, .reg = true };
    var long = base;
    long.rows = max_reg_rows;
    try long.validate();
    const short_text = try source(std.testing.allocator, base);
    defer std.testing.allocator.free(short_text);
    const long_text = try source(std.testing.allocator, long);
    defer std.testing.allocator.free(long_text);
    try std.testing.expectEqualStrings(short_text, long_text);
    for ([_]usize{ 0, 64, 1000, max_reg_rows + 16 }) |rows| {
        long.rows = rows;
        try std.testing.expectError(error.InvalidSchedule, long.validate());
    }
    var plain = base;
    plain.reg = false;
    plain.rows = max_reg_rows + 16;
    try std.testing.expectError(error.InvalidSchedule, plain.validate());
}

test "layouts reject unsupported formats, schedules, cuts and overlapping tile reads" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const good = Layout{ .n = 64, .k = 256, .format = .{ .bits = 4, .group = 64 } };
    const s = try source(arena.allocator(), good);
    try std.testing.expect(std.mem.indexOf(u8, s, "#define TF_BITS 4\n#define TF_GROUP 64\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, s[0 .. s.len - ks.core_lane_projection.len], "TF_YS") == null);
    var bad = good;
    for ([_]u8{ 2, 3, 5, 6, 8 }) |bits| {
        bad.format.bits = bits;
        try bad.validate();
    }
    for ([_]u8{ 0, 1, 7, 9 }) |bits| {
        bad.format.bits = bits;
        try std.testing.expectError(error.UnsupportedBits, bad.validate());
    }
    bad = good;
    bad.y_stride = 96;
    try std.testing.expect(std.mem.indexOf(u8, try source(arena.allocator(), bad), "#define TF_YS 96\n") != null);
    bad.y_stride = 63;
    try std.testing.expectError(error.InvalidOutputStride, bad.validate());
    bad = good;
    bad.n = 48;
    bad.ranges = &.{.{ 1, 1 }};
    try bad.validate();
    try std.testing.expectEqual(2, bad.tileCount());
    bad.cooperative = true;
    try std.testing.expectError(error.InvalidShape, bad.validate());
    bad.cooperative = false;
    bad.reg = true;
    bad.precompute_sums = true;
    try std.testing.expectError(error.InvalidShape, bad.validate());
    bad = good;
    bad.ranges = &.{.{ 2, 1 }};
    try std.testing.expectError(error.InvalidTileRange, bad.validate());
    bad = good;
    bad.format.group = 16;
    try std.testing.expectError(error.UnsupportedGroup, bad.validate());
    bad = good;
    bad.n = 33;
    try std.testing.expectError(error.InvalidShape, bad.validate());
    bad = good;
    bad.k = 96;
    try std.testing.expectError(error.InvalidShape, bad.validate());
    bad = good;
    bad.sk = 0;
    try std.testing.expectError(error.InvalidSchedule, bad.validate());
    bad = good;
    bad.sk = 32;
    try std.testing.expectError(error.ThreadgroupMemoryLimit, bad.validate());
    bad = good;
    bad.pf = 3;
    try std.testing.expectError(error.InvalidSchedule, bad.validate());
    bad = good;
    bad.groups = .{ 3, 2 };
    try std.testing.expectError(error.InvalidGroupCut, bad.validate());
    bad = good;
    bad.groups = .{ 0, 2 };
    try std.testing.expectError(error.PartialOutputNeedsFloat, bad.validate());
    bad = good;
    bad.ranges = &.{ .{ 0, 1 }, .{ 0, 1 } };
    try std.testing.expectError(error.InvalidTileRange, bad.validate());
}

test "every width, group and 16-row member packs MLX codes, metadata and zero padding without changing a bit" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng: std.Random.DefaultPrng = .init(0x1a9e);
    for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |bits| for ([_]usize{ 32, 64, 128 }) |group| for ([_]usize{ 64, 48 }) |rows| {
        const l = Layout{ .n = rows, .k = 2 * group, .format = .{ .bits = bits, .group = group } };
        const codes = try a.alloc(u8, l.n * l.k);
        const w = try a.alloc(u32, l.sourceWords());
        @memset(w, 0);
        for (codes, 0..) |*v, i| {
            v.* = @intCast(prng.random().intRangeAtMost(u16, 0, (@as(u16, 1) << @intCast(bits)) - 1));
            // MLX's packing written bit by bit: row n is one low-bit-first stream of K codes.
            for (0..bits) |bit| w[(i * bits + bit) / 32] |= @as(u32, (v.* >> @intCast(bit)) & 1) << @intCast((i * bits + bit) % 32);
        }
        const s = try a.alloc(u16, l.n * 2);
        const b = try a.alloc(u16, l.n * 2);
        for (s, b, 0..) |*sv, *bv, i| {
            sv.* = @intCast(i);
            bv.* = @intCast(65535 - i);
        }
        const pw = try a.alloc(u32, l.weightWords());
        @memset(pw, 0xffff_ffff);
        const sb = try a.alloc(u16, l.metadataElements());
        try pack(l, w, s, b, pw, sb);
        const wp = group * bits / 32;
        for (0..l.tileCount() * 32) |n| for (0..l.k) |k| {
            const at = ((((n / 32) * 2 + k / group) * 32 + n % 32) * wp) * 32 + (k % group) * bits;
            var code: u32 = 0;
            for (0..bits) |bit| code |= ((pw[(at + bit) / 32] >> @intCast((at + bit) % 32)) & 1) << @intCast(bit);
            try std.testing.expectEqual(@as(u32, if (n < l.n) codes[n * l.k + k] else 0), code);
        };
        for (0..l.n) |n| for (0..2) |g| {
            try std.testing.expectEqual(s[n * 2 + g], sb[(g * l.n + n) * 2]);
            try std.testing.expectEqual(b[n * 2 + g], sb[(g * l.n + n) * 2 + 1]);
        };
        try std.testing.expectError(error.InvalidStorage, pack(l, w[1..], s, b, pw, sb));
        try std.testing.expectError(error.InvalidStorage, pack(l, w, s, b, pw[1..], sb));
        try std.testing.expectError(error.OverlappingStorage, pack(l, pw[0..w.len], s, b, pw, sb));
    };
}

test "reg order puts every code in the tensor op's right-input register for its lane" {
    var tiled: [256]u32 = undefined;
    for (&tiled, 0..) |*v, i| v.* = @as(u32, @intCast(i)) *% 0x9e3779b9 +% 0x7f4a7c15;
    var out: [256]u32 = undefined;
    regBlock(&tiled, &out);
    for (0..32) |lane| for (0..8) |w| for (0..8) |j| {
        // lane l's register 16 kc + 4 nj + e: K 4(l&1) + 8(l>>3&1) + 16 kc + e, column (l>>1&3) + 4(l>>4&1) + 8 nj
        const q = j & 3;
        const k = 4 * (lane & 1) + 8 * ((lane >> 3) & 1) + 16 * (2 * (w & 1) + (q >> 1)) + 2 * (q & 1) + (j >> 2);
        const col = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * (w >> 1);
        const want = (tiled[col * 8 + k / 8] >> @intCast(4 * (k % 8))) & 15;
        const got = (out[(w >> 2) * 128 + lane * 4 + (w & 3)] >> @intCast(4 * j)) & 15;
        try std.testing.expectEqual(want, got);
    };
    var bad = Layout{ .n = 64, .k = 256, .format = .{ .bits = 4, .group = 64 }, .reg = true };
    try std.testing.expectError(error.UnsupportedRegFormat, bad.validate());
    bad.precompute_sums = true;
    for ([_]u8{ 4, 5, 6, 8 }) |bits| {
        bad.format.bits = bits;
        try bad.validate();
    }
    for ([_]u8{ 2, 3 }) |bits| {
        bad.format.bits = bits;
        try std.testing.expectError(error.UnsupportedRegFormat, bad.validate());
    }
    bad.format = .{ .bits = 4, .group = 128 };
    try std.testing.expectError(error.UnsupportedRegFormat, bad.validate());
}
