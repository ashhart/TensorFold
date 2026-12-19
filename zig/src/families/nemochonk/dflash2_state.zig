//! Fixed GPU scratch and per-stream sliding/global K/V rings for NemoChonk DFlash2 on Metal 4.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("dflash2_config.zig");

pub const absorb_rows: usize = 512;
pub const key_block: u32 = 256;

pub const Scratch = struct {
    ids: mtl.Buffer, // Shared: [block] u32
    resid: mtl.Buffer, // Private: [block, H] f32
    x: mtl.Buffer, // Private: [block, H] bf16
    xc: mtl.Buffer, // Private: [block, H] bf16
    dyn: mtl.Buffer, // Private: [block, dyn] bf16
    qkv: mtl.Buffer, // Private: [block, q_w + 2*kv_w] bf16
    q: mtl.Buffer, // Private: [block, q_w] bf16
    pm: mtl.Buffer, // Private: [heads, block, max_key_blocks] f32
    pl: mtl.Buffer, // Private: [heads, block, max_key_blocks] f32
    po: mtl.Buffer, // Private: [heads, block, max_key_blocks, 128] f32
    attn: mtl.Buffer, // Private: [block, q_w] bf16
    y: mtl.Buffer, // Private: [block, H] bf16
    x_wv: mtl.Buffer, // Private: [block, max(ffn, tapWidth)] wave-packed bf16
    gu: mtl.Buffer, // Private: [block, 2*ffn] bf16
    act: mtl.Buffer, // Private: [block, ffn] bf16
    logits: mtl.Buffer, // Private: [block-1, head_vocab] bf16
    pval: mtl.Buffer, // Private: [block-1, chunks, top_k] f32
    pid: mtl.Buffer, // Private: [block-1, chunks, top_k] u32
    hid: mtl.Buffer, // Shared: [block-1, rank] bf16 (read by CPU probs)
    tval: mtl.Buffer, // Shared: [block-1, top_k] f32 (read by CPU probs)
    tid: mtl.Buffer, // Shared: [block-1, top_k] u32 (read by CPU probs)
    seq: mtl.Buffer, // Shared: [block] u32 (read by CPU hold)
    probs: mtl.Buffer, // Shared: [block-1] f32 (computed on GPU in nc_df2_walk)
    fcx: mtl.Buffer, // Private: [absorb_rows, H] bf16
    hctx: mtl.Buffer, // Private: [absorb_rows, H] bf16
    kv: mtl.Buffer, // Private: [layers, absorb_rows, 2*kv_w] bf16
    sk_part: mtl.Buffer, // Private: [8, block, 8192] f32 (split-K LBF11 NAX scratch)
    tree_parents: mtl.Buffer, // Shared: [block] i32 (0..14 parents, [15] count)
    tap_gather: mtl.Buffer, // Shared: [block, tapWidth] bf16 (non-contiguous tree path taps)

    const shared_names = [_][]const u8{ "ids", "seq", "probs", "tree_parents", "tap_gather" };

    fn isShared(comptime name: []const u8) bool {
        inline for (shared_names) |s| if (comptime std.mem.eql(u8, name, s)) return true;
        return false;
    }

    pub fn sizes(c: *const cfg.Config, head_vocab: u32) [29]usize {
        const n: usize = c.block;
        const d: usize = n - 1;
        const h: usize = c.hidden;
        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        const parts: usize = @as(usize, c.heads) * n * c.maxKeyBlocks();
        const chunks: usize = (@as(usize, head_vocab) + 2047) / 2048;
        const a: usize = absorb_rows;
        const hw: usize = (h + 255) & ~@as(usize, 255);
        const qww: usize = (qw + 255) & ~@as(usize, 255);
        const ffnw: usize = (c.ffn + 255) & ~@as(usize, 255);
        return .{
            n * 4,
            n * h * 4,
            n * h * 2,
            n * hw * 2,
            n * c.dyn() * 2,
            n * (qw + 2 * kvw) * 2,
            n * qw * 2,
            parts * 4,
            parts * 4,
            parts * cfg.head_dim * 4,
            n * qww * 2,
            n * h * 2,
            @max(n, @as(usize, 16)) * hw * 2,
            n * 2 * c.ffn * 2,
            n * ffnw * 2,
            d * @as(usize, head_vocab) * 2,
            d * chunks * c.top * 4,
            d * chunks * c.top * 4,
            d * c.rank * 2,
            d * c.top * 4,
            d * c.top * 4,
            n * 4,
            d * 4,
            a * h * 2,
            a * h * 2,
            @as(usize, c.layers) * a * 2 * kvw * 2,
            8 * n * @max(@as(usize, 8192), @as(usize, qw + 2 * kvw)) * 4,
            n * 4,
            n * @as(usize, c.tapWidth()) * 2,
        };
    }

    pub fn totalBytes(c: *const cfg.Config, head_vocab: u32) u64 {
        var total: u64 = 0;
        for (sizes(c, head_vocab)) |sz| total += sz;
        return total;
    }

    pub fn init(device: mtl.Device, c: *const cfg.Config, head_vocab: u32) !Scratch {
        @setEvalBranchQuota(4000);
        const szs = sizes(c, head_vocab);
        const priv = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;
        const shared = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        var out: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            if (made > i) @field(out, name).deinit();
        };
        inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            const opts = if (comptime isShared(name)) shared else priv;
            @field(out, name) = try device.buffer(@max(szs[i], 16), opts);
            made += 1;
        }
        return out;
    }

    pub fn buffers(s: *const Scratch, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| {
            try out.append(a, @field(s, name));
        }
    }

    pub fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| {
            @field(s, name).deinit();
        }
    }
};

pub const Lane = struct {
    k: [cfg.max_layers]mtl.Buffer = undefined,
    v: [cfg.max_layers]mtl.Buffer = undefined,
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

    pub fn streamBytes(c: *const cfg.Config) u64 {
        var total: u64 = 0;
        const row_bytes: u64 = @as(u64, c.kvWidth()) * 2;
        for (0..c.layers) |i| total += @as(u64, c.ring(i)) * row_bytes * 2;
        return total;
    }

    pub fn makeRings(l: *Lane, device: mtl.Device, c: *const cfg.Config) !void {
        if (l.made) return;
        const priv = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;
        const row_bytes: usize = @as(usize, c.kvWidth()) * 2;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        };
        for (0..c.layers) |i| {
            const bytes = @as(usize, c.ring(i)) * row_bytes;
            l.k[i] = try device.buffer(bytes, priv);
            l.v[i] = device.buffer(bytes, priv) catch |err| {
                l.k[i].deinit();
                return err;
            };
            made += 1;
        }
        l.layers = c.layers;
        l.made = true;
    }

    pub fn clear(l: *Lane) void {
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
        l.probs_valid = false;
        l.sampled = false;
    }

    pub fn deinit(l: *Lane) void {
        if (l.made) {
            for (0..l.layers) |i| {
                l.k[i].deinit();
                l.v[i].deinit();
            }
            l.made = false;
        }
    }
};

/// Gather non-contiguous accepted tree rows from shared TapStore buffer into contiguous `tap_gather`.
pub fn gatherTapRows(dst_buf: mtl.Buffer, src_buf: mtl.Buffer, src_off: usize, src_rows: u32, row_bytes: usize, rows: []const u32) void {
    const src = src_buf.slice(u8, src_off + @as(usize, src_rows) * row_bytes);
    const dst = dst_buf.slice(u8, rows.len * row_bytes);
    for (rows, 0..) |r, j| {
        @memcpy(dst[j * row_bytes ..][0..row_bytes], src[src_off + @as(usize, r) * row_bytes ..][0..row_bytes]);
    }
}

pub const snap_stage_bytes: usize = 4 * 1024 * 1024;

/// Exact snapshot of a DFlash2 lane KV ring at `end` (only populated rows stored in CPU memory).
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

    const Seg = struct { buf: mtl.Buffer, ring_off: usize, data_off: usize, len: usize };

    fn runBatch(queue: mtl.Queue, stage: mtl.Buffer, data: []u8, segs: []const Seg, to_host: bool) !void {
        if (segs.len == 0) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var total: usize = 0;
        for (segs) |sg| total += sg.len;
        if (!to_host) {
            const st_s = stage.slice(u8, total);
            var off: usize = 0;
            for (segs) |sg| {
                @memcpy(st_s[off..][0..sg.len], data[sg.data_off..][0..sg.len]);
                off += sg.len;
            }
        }
        const cb = queue.commandBufferUnretained();
        const e = cb.blit();
        var off: usize = 0;
        for (segs) |sg| {
            if (to_host) e.copy(sg.buf, sg.ring_off, stage, off, sg.len) else e.copy(stage, off, sg.buf, sg.ring_off, sg.len);
            off += sg.len;
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.NemochonkGpuFailed;
        if (to_host) {
            const st_s = stage.slice(u8, total);
            off = 0;
            for (segs) |sg| {
                @memcpy(data[sg.data_off..][0..sg.len], st_s[off..][0..sg.len]);
                off += sg.len;
            }
        }
    }

    fn transfer(queue: mtl.Queue, stage: mtl.Buffer, c: *const cfg.Config, l: *const Lane, end: u64, counts: [cfg.max_layers]u32, data: []u8, to_host: bool) !void {
        const row_bytes: usize = @as(usize, c.kvWidth()) * 2;
        var batch: [32]Seg = undefined;
        var n_batch: usize = 0;
        var used: usize = 0;
        var data_off: usize = 0;
        for (0..c.layers) |i| {
            const count: u64 = counts[i];
            if (count == 0) continue;
            const ring: u64 = c.ring(i);
            const start_pos: u64 = end - count;
            const slot0: usize = @intCast(start_pos % ring);
            const first_rows: usize = @intCast(@min(count, ring - slot0));
            const second_rows: usize = @as(usize, @intCast(count)) - first_rows;
            for ([_]mtl.Buffer{ l.k[i], l.v[i] }) |buf| {
                const spans = [_][2]usize{ .{ slot0 * row_bytes, first_rows * row_bytes }, .{ 0, second_rows * row_bytes } };
                for (spans) |sp| {
                    var rem = sp[1];
                    var roff = sp[0];
                    while (rem > 0) {
                        const take = @min(rem, snap_stage_bytes);
                        if (used + take > snap_stage_bytes or n_batch == batch.len) {
                            try runBatch(queue, stage, data, batch[0..n_batch], to_host);
                            n_batch = 0;
                            used = 0;
                        }
                        batch[n_batch] = .{ .buf = buf, .ring_off = roff, .data_off = data_off, .len = take };
                        n_batch += 1;
                        used += take;
                        roff += take;
                        data_off += take;
                        rem -= take;
                    }
                }
            }
        }
        try runBatch(queue, stage, data, batch[0..n_batch], to_host);
    }

    pub fn capture(a: std.mem.Allocator, queue: mtl.Queue, stage: mtl.Buffer, c: *const cfg.Config, l: *const Lane) !Snap {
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
        if (total > 0) try transfer(queue, stage, c, l, l.end, counts, data, true);
        return .{ .from = l.from, .end = l.end, .layers = c.layers, .row_bytes = @intCast(row_bytes), .counts = counts, .data = data };
    }

    pub fn restore(s: *const Snap, queue: mtl.Queue, stage: mtl.Buffer, c: *const cfg.Config, l: *Lane) !void {
        if (s.layers != c.layers or s.row_bytes != @as(u32, c.kvWidth()) * 2) return error.SnapshotIncompatible;
        if (s.data.len > 0) try transfer(queue, stage, c, l, s.end, s.counts, s.data, false);
        l.from = s.from;
        l.end = s.end;
        l.held_len = 0;
        l.probs_valid = false;
        l.sampled = false;
    }
};
