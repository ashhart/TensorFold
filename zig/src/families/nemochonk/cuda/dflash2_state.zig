//! WDDM-safe GPU scratch and per-stream sliding/global K/V rings for NemoChonk DFlash2 on CUDA SM12.1.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("dflash2_config.zig");
const df2_graphs = @import("dflash2_graphs.zig");
const kernels = @import("kernels.zig");

const Driver = cuda.Driver;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;
const Ref = kernels.Ref;

pub const absorb_rows: usize = 512;
pub const key_block: u32 = 128;

pub const Scratch = struct {
    d: *const Driver,
    slabs: [4]DeviceBuffer = undefined,
    n_slabs: usize = 0,
    total_bytes: u64 = 0,

    ids: DeviceBuffer,
    resid: DeviceBuffer,
    x: DeviceBuffer,
    xc: DeviceBuffer,
    dyn: DeviceBuffer,
    qkv: DeviceBuffer,
    q: DeviceBuffer,
    pm: DeviceBuffer,
    pl: DeviceBuffer,
    po: DeviceBuffer,
    attn: DeviceBuffer,
    y: DeviceBuffer,
    gu: DeviceBuffer,
    act: DeviceBuffer,
    logits: DeviceBuffer,
    pval: DeviceBuffer,
    pid: DeviceBuffer,
    hid: DeviceBuffer,
    tval: DeviceBuffer,
    tid: DeviceBuffer,
    seq: DeviceBuffer,
    probs: DeviceBuffer,
    tree_parents: DeviceBuffer,
    tap_gather: DeviceBuffer,
    fcx: DeviceBuffer,
    hctx: DeviceBuffer,
    kv: DeviceBuffer,
    lbf11_tmp: DeviceBuffer,

    h_ids: HostBuffer,
    h_seq: HostBuffer,
    h_probs: HostBuffer,
    h_tree_parents: HostBuffer,
    graphs: *df2_graphs.Cache,

    pub fn init(d: *const Driver, c: *const cfg.Config, head_vocab: u32) !Scratch {
        const n: usize = c.block;
        const dm: usize = n - 1;
        const h: usize = c.hidden;
        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        const parts: usize = @as(usize, c.heads) * n * c.maxKeyBlocks();
        const chunks: usize = (@as(usize, head_vocab) + 2047) / 2048;
        const a: usize = absorb_rows;
        const tmp_bytes: usize = @max(@as(usize, h) * c.tapWidth() * 2, @as(usize, 2 * kvw) * h * 2);

        const dev_specs = .{
            .{ "ids", n * 4 },
            .{ "resid", n * h * 4 },
            .{ "x", n * h * 2 },
            .{ "xc", n * h * 2 },
            .{ "dyn", n * c.dyn() * 2 },
            .{ "qkv", n * (qw + 2 * kvw) * 2 },
            .{ "q", n * qw * 2 },
            .{ "pm", parts * 4 },
            .{ "pl", parts * 4 },
            .{ "po", parts * cfg.head_dim * 4 },
            .{ "attn", n * qw * 2 },
            .{ "y", n * h * 2 },
            .{ "gu", n * 2 * c.ffn * 2 },
            .{ "act", n * c.ffn * 2 },
            .{ "logits", dm * @as(usize, head_vocab) * 2 },
            .{ "pval", dm * chunks * c.top * 4 },
            .{ "pid", dm * chunks * c.top * 4 },
            .{ "hid", dm * c.rank * 2 },
            .{ "tval", dm * c.top * 4 },
            .{ "tid", dm * c.top * 4 },
            .{ "seq", n * 4 },
            .{ "probs", dm * 4 },
            .{ "tree_parents", n * 4 },
            .{ "tap_gather", n * @as(usize, c.tapWidth()) * 2 },
            .{ "fcx", a * h * 2 },
            .{ "hctx", a * h * 2 },
            .{ "kv", @as(usize, c.layers) * a * 2 * kvw * 2 },
            .{ "lbf11_tmp", tmp_bytes },
        };
        @setEvalBranchQuota(20000);

        var s: Scratch = undefined;
        s.d = d;
        s.n_slabs = 0;
        s.total_bytes = 0;

        const max_slab: usize = 384 * 1024 * 1024;
        var slab_sizes: [4]usize = @splat(0);
        var buf_slab: [dev_specs.len]usize = undefined;
        var buf_off: [dev_specs.len]usize = undefined;
        var n_slabs: usize = 1;
        inline for (dev_specs, 0..) |b, bi| {
            const aligned = (@max(b[1], 16) + 255) & ~@as(usize, 255);
            if (slab_sizes[n_slabs - 1] > 0 and slab_sizes[n_slabs - 1] + aligned > max_slab) n_slabs += 1;
            buf_slab[bi] = n_slabs - 1;
            buf_off[bi] = slab_sizes[n_slabs - 1];
            slab_sizes[n_slabs - 1] += aligned;
        }
        errdefer for (s.slabs[0..s.n_slabs]) |*b| b.free();
        for (0..n_slabs) |si| {
            s.slabs[si] = try DeviceBuffer.alloc(d, @max(slab_sizes[si], 256));
            s.n_slabs += 1;
            s.total_bytes += s.slabs[si].len;
        }
        inline for (dev_specs, 0..) |b, bi| {
            const sz = @max(b[1], 16);
            @field(s, b[0]) = .{ .d = d, .ptr = s.slabs[buf_slab[bi]].ptr + buf_off[bi], .len = sz, .borrowed = true };
        }

        s.h_ids = try HostBuffer.alloc(d, @max(n * 4, 16));
        errdefer s.h_ids.free();
        s.h_seq = try HostBuffer.alloc(d, @max(n * 4, 16));
        errdefer s.h_seq.free();
        s.h_probs = try HostBuffer.alloc(d, @max(dm * 4, 16));
        errdefer s.h_probs.free();
        s.h_tree_parents = try HostBuffer.alloc(d, @max(n * 4, 16));
        errdefer s.h_tree_parents.free();
        s.graphs = try std.heap.c_allocator.create(df2_graphs.Cache);
        s.graphs.* = .{};
        return s;
    }

    pub fn ref(s: *const Scratch, comptime field: []const u8) Ref {
        return Ref.fromBuf(@field(s, field));
    }

    pub fn deinit(s: *Scratch) void {
        s.graphs.deinit();
        std.heap.c_allocator.destroy(s.graphs);
        s.h_tree_parents.free();
        s.h_probs.free();
        s.h_seq.free();
        s.h_ids.free();
        for (s.slabs[0..s.n_slabs]) |*b| b.free();
    }
};

pub const Lane = struct {
    slab: DeviceBuffer = undefined,
    k: [cfg.max_layers]Ref = @splat(.{}),
    v: [cfg.max_layers]Ref = @splat(.{}),
    layers: u32 = 0,
    made: bool = false,
    from: u64 = 0,
    end: u64 = 0,
    held: [cfg.max_block]u32 = @splat(0),
    parents: [cfg.max_block]i32 = @splat(-1),
    held_len: u32 = 0,
    probs: [cfg.max_block]f32 = @splat(0),
    probs_valid: bool = false,
    sampled: bool = false,
    opened_early: bool = false,

    pub fn clear(l: *Lane) void {
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
        l.probs_valid = false;
        l.sampled = false;
    }

    pub fn streamBytes(c: *const cfg.Config) u64 {
        var total: u64 = 0;
        const row_bytes: u64 = @as(u64, c.kvWidth()) * 2;
        for (0..c.layers) |i| {
            const sz = (@as(u64, c.ring(i)) * row_bytes + 255) & ~@as(u64, 255);
            total += sz * 2;
        }
        return total;
    }

    pub fn makeRings(l: *Lane, d: *const Driver, c: *const cfg.Config) !void {
        if (l.made) return;
        const total = streamBytes(c);
        l.slab = try DeviceBuffer.alloc(d, @intCast(@max(total, 256)));
        var off: u64 = 0;
        const row_bytes: u64 = @as(u64, c.kvWidth()) * 2;
        for (0..c.layers) |i| {
            const sz = (@as(u64, c.ring(i)) * row_bytes + 255) & ~@as(u64, 255);
            l.k[i] = .{ .ptr = l.slab.ptr + off };
            off += sz;
            l.v[i] = .{ .ptr = l.slab.ptr + off };
            off += sz;
        }
        l.layers = c.layers;
        l.made = true;
    }

    pub fn deinit(l: *Lane) void {
        if (l.made) {
            l.slab.free();
            l.made = false;
        }
    }
};

/// Gather non-contiguous accepted tree rows from device TapStore buffer into contiguous `tap_gather`.
pub fn gatherTapRows(d: *const Driver, s: cuda.Stream, dst: DeviceBuffer, src_ptr: u64, src_off: usize, row_bytes: usize, rows: []const u32) !void {
    for (rows, 0..) |r, j| {
        try d.check(d.api.cuMemcpyDtoDAsync_v2(
            dst.ptr + j * row_bytes,
            src_ptr + src_off + @as(usize, r) * row_bytes,
            row_bytes,
            s.handle,
        ), "cuMemcpyDtoDAsync");
    }
}

/// Exact snapshot of a DFlash2 lane KV ring at `end` (only populated rows stored in host memory).
pub const Snap = struct {
    from: u64,
    end: u64,
    layers: u32,
    row_bytes: u32,
    counts: [cfg.max_layers]u32,
    data: []u8,

    pub fn byteLen(c: *const cfg.Config, at: u32) u64 {
        if (at == 0) return 0;
        const row: u64 = @as(u64, c.kvWidth()) * 2;
        var total: u64 = 0;
        for (0..c.layers) |i| total += @min(@as(u64, at), @as(u64, c.ring(i))) * row * 2;
        return total;
    }

    pub fn charge(s: *const Snap) u64 {
        return s.data.len;
    }

    pub fn deinit(s: *const Snap, a: std.mem.Allocator) void {
        a.free(s.data);
    }

    fn transfer(s: cuda.Stream, c: *const cfg.Config, l: *const Lane, end: u64, counts: [cfg.max_layers]u32, data: []u8, to_host: bool) !void {
        try s.synchronize();
        const row_bytes: usize = @as(usize, c.kvWidth()) * 2;
        var data_off: usize = 0;
        for (0..c.layers) |i| {
            const count: u64 = counts[i];
            if (count == 0) continue;
            const ring: u64 = c.ring(i);
            const start_pos: u64 = end - count;
            const slot0: usize = @intCast(start_pos % ring);
            const first_rows: usize = @intCast(@min(count, ring - slot0));
            const second_rows: usize = @as(usize, @intCast(count)) - first_rows;
            for ([_]Ref{ l.k[i], l.v[i] }) |buf| {
                const base_off: usize = @intCast(buf.ptr - l.slab.ptr);
                const spans = [_][2]usize{ .{ slot0 * row_bytes, first_rows * row_bytes }, .{ 0, second_rows * row_bytes } };
                for (spans) |sp| {
                    if (sp[1] == 0) continue;
                    if (to_host) {
                        try l.slab.download(base_off + sp[0], data[data_off..][0..sp[1]]);
                    } else {
                        try l.slab.upload(base_off + sp[0], data[data_off..][0..sp[1]]);
                    }
                    data_off += sp[1];
                }
            }
        }
    }

    pub fn capture(a: std.mem.Allocator, s: cuda.Stream, c: *const cfg.Config, l: *const Lane) !Snap {
        const row_bytes: usize = @as(usize, c.kvWidth()) * 2;
        var counts: [cfg.max_layers]u32 = @splat(0);
        const span = l.end -| l.from;
        var total: usize = 0;
        for (0..c.layers) |i| {
            const cnt: u32 = @intCast(@min(span, @as(u64, c.ring(i))));
            counts[i] = cnt;
            total += @as(usize, cnt) * row_bytes * 2;
        }
        const data = try a.alloc(u8, total);
        errdefer a.free(data);
        if (total > 0) try transfer(s, c, l, l.end, counts, data, true);
        return .{ .from = l.from, .end = l.end, .layers = c.layers, .row_bytes = @intCast(row_bytes), .counts = counts, .data = data };
    }

    pub fn restore(snap: *const Snap, s: cuda.Stream, c: *const cfg.Config, l: *Lane) !void {
        if (snap.layers != c.layers or snap.row_bytes != @as(u32, c.kvWidth()) * 2) return error.SnapshotIncompatible;
        if (snap.data.len > 0) try transfer(s, c, l, snap.end, snap.counts, snap.data, false);
        l.from = snap.from;
        l.end = snap.end;
        l.held_len = 0;
        l.probs_valid = false;
        l.sampled = false;
    }
};

test "NemoChonk CUDA DFlash2 Snap.byteLen tracks ring bounds" {
    const t = std.testing;
    var c = cfg.Config{
        .layers = 5,
        .heads = 24,
        .kv_heads = 8,
        .hidden = 3072,
        .ffn = 12288,
        .vocab = 262144,
        .block = 16,
        .mask = 39,
        .top = 32,
        .rank = 256,
        .conv = 4,
        .group = 16,
        .tap_count = 5,
        .window = 4096,
        .eps = 1e-6,
        .theta = 1e6,
        .softcap = 30.0,
    };
    c.global[4] = true;
    try t.expectEqual(@as(u64, 0), Snap.byteLen(&c, 0));
    try t.expectEqual(@as(u64, 43 * 5 * 2048 * 2), Snap.byteLen(&c, 43));
    try t.expectEqual(@as(u64, (4 * @as(u64, c.ring(0)) + 5000) * 2048 * 2), Snap.byteLen(&c, 5000));
}
