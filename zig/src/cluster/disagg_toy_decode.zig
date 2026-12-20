//! Shared toy decode sink stages privately and publishes a complete slot only after all allocations succeed.
const std = @import("std");
const toy = @import("toy.zig");
const exchange = @import("exchange.zig");
const fabric = @import("fabric");
const dw = @import("disagg_wire.zig");
const handover = @import("disagg_handover.zig");

pub fn toyFingerprint(dims: toy.Dims) dw.Fingerprint {
    return .{
        .model_id = "toy-disagg-exact",
        .revision_sha256 = @splat(0x77),
        .quant_tag = "fp32",
        .backend = .cuda,
        .kv_layout_tag = 0x4d4b_5648_0001,
        .num_layers = dims.layers,
        .num_kv_heads = dims.heads,
        .head_dim = dims.hd,
        .kv_dtype = .float32,
        .block_size = 1,
        .vocab_size = dims.vocab,
    };
}

/// Node 1 (Decode): stages transferred KV pages privately and commits atomically into toy.Rank on verification.
pub const ToyDecodeNode = struct {
    gpa: std.mem.Allocator,
    weights: *const toy.Weights,
    rank: toy.Rank,
    mem: *exchange.Mem,
    target_slot: u32,
    active_staging: u32 = 0,
    commits: u32 = 0,
    aborts: u32 = 0,

    const Staging = struct {
        n_tok: usize,
        layers: [][]f32,
    };

    pub fn init(gpa: std.mem.Allocator, w: *const toy.Weights, slot: u32) !ToyDecodeNode {
        const mem = try exchange.Mem.init(gpa, 1);
        errdefer mem.deinit();
        const rank = try toy.Rank.init(gpa, w, 0, 1);
        return .{ .gpa = gpa, .weights = w, .rank = rank, .mem = mem, .target_slot = slot };
    }

    pub fn deinit(n: *ToyDecodeNode) void {
        n.rank.deinit();
        n.mem.deinit();
    }

    pub fn sink(n: *ToyDecodeNode) handover.DecodeSink {
        return .{ .ptr = n, .fingerprint_fn = fpFn, .begin_fn = beginFn, .put_chunk_fn = putFn, .commit_fn = commitFn, .abort_fn = abortFn };
    }

    fn fpFn(ptr: *anyopaque) dw.Fingerprint {
        const n: *ToyDecodeNode = @ptrCast(@alignCast(ptr));
        return toyFingerprint(n.weights.dims);
    }

    fn beginFn(ptr: *anyopaque, _: [16]u8, meta: dw.HandoverMeta, _: fabric.manifest.Manifest) anyerror!*anyopaque {
        const n: *ToyDecodeNode = @ptrCast(@alignCast(ptr));
        const dims = n.weights.dims;
        const st = try n.gpa.create(Staging);
        errdefer n.gpa.destroy(st);
        const layers = try n.gpa.alloc([]f32, dims.layers);
        errdefer n.gpa.free(layers);
        var built: usize = 0;
        errdefer for (layers[0..built]) |buf| n.gpa.free(buf);
        for (layers) |*buf| {
            buf.* = try n.gpa.alloc(f32, 2 * dims.heads * meta.state_tokens * dims.hd);
            @memset(buf.*, 0);
            built += 1;
        }
        st.* = .{ .n_tok = meta.state_tokens, .layers = layers };
        n.active_staging += 1;
        return st;
    }

    fn putFn(ptr: *anyopaque, slot_ptr: *anyopaque, layer: *const fabric.manifest.Layer, row_start: u64, rows: u64, bytes: []const u8) anyerror!void {
        const n: *ToyDecodeNode = @ptrCast(@alignCast(ptr));
        const st: *Staging = @ptrCast(@alignCast(slot_ptr));
        const dims = n.weights.dims;
        const dst = st.layers[layer.index];
        const src: []align(1) const f32 = std.mem.bytesAsSlice(f32, bytes);
        const outer: usize = 2 * dims.heads;
        const run: usize = @intCast(rows * dims.hd);
        for (0..outer) |o| {
            const dst_off = (o * st.n_tok + @as(usize, @intCast(row_start))) * dims.hd;
            for (0..run) |k| dst[dst_off + k] = src[o * run + k];
        }
    }

    fn commitFn(ptr: *anyopaque, slot_ptr: *anyopaque, _: []const u32, _: ?u32) anyerror!void {
        const n: *ToyDecodeNode = @ptrCast(@alignCast(ptr));
        const st: *Staging = @ptrCast(@alignCast(slot_ptr));
        const dims = n.weights.dims;
        const per_head = st.n_tok * 2 * dims.hd;
        const head_data = try n.gpa.alloc(f32, dims.layers * dims.heads * per_head);
        defer n.gpa.free(head_data);
        const heads = try n.gpa.alloc([]const f32, dims.layers * dims.heads);
        defer n.gpa.free(heads);
        for (0..dims.layers) |li| {
            const flat = st.layers[li];
            for (0..dims.heads) |h| {
                const head_buf = head_data[(li * dims.heads + h) * per_head ..][0..per_head];
                heads[li * dims.heads + h] = head_buf;
                for (0..st.n_tok) |t| {
                    const src_k = (h * st.n_tok + t) * dims.hd;
                    const src_v = ((dims.heads + h) * st.n_tok + t) * dims.hd;
                    @memcpy(head_buf[t * 2 * dims.hd ..][0..dims.hd], flat[src_k..][0..dims.hd]);
                    @memcpy(head_buf[t * 2 * dims.hd + dims.hd ..][0..dims.hd], flat[src_v..][0..dims.hd]);
                }
            }
        }
        try n.rank.installSlotHeads(n.target_slot, heads);
        freeStaging(n, st);
        n.commits += 1;
    }

    fn abortFn(ptr: *anyopaque, slot_ptr: *anyopaque) void {
        const n: *ToyDecodeNode = @ptrCast(@alignCast(ptr));
        const st: *Staging = @ptrCast(@alignCast(slot_ptr));
        freeStaging(n, st);
        n.aborts += 1;
    }

    fn freeStaging(n: *ToyDecodeNode, st: *Staging) void {
        for (st.layers) |buf| n.gpa.free(buf);
        n.gpa.free(st.layers);
        n.gpa.destroy(st);
        n.active_staging -= 1;
    }
};
