//! MOSS-Image's transformer tensors from a diffusers checkpoint folder, bf16 as stored, into shared Metal buffers.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../core/checkpoint_metal.zig");
const index_format = @import("../../core/checkpoint_index.zig");
const cfg = @import("config.zig");
const host = @import("host.zig");
const names = @import("weight_names.zig");
const Ref = @import("../../core/qwen_vl/weights.zig").Ref;

/// A joint block: attention projections, fused qkv, the MLP's (hidden | gate) and its down projection, then the norms.
pub const Block = struct { q: Ref, k: Ref, v: Ref, qkv: Ref, o: Ref, up_gate: Ref, down: Ref, norm1: Ref, norm2: Ref, q_norm: Ref, k_norm: Ref };
pub const TextBlock = names.TextBlock(Ref);

pub const Weights = struct {
    ck: ck.Checkpoint,
    qkv_buf: mtl.Buffer,
    blocks: [cfg.layers]Block,
    text: [cfg.text_layers]TextBlock,
    text_in: Ref,
    text_in_b: Ref,
    video_in: Ref,
    video_in_b: Ref,
    final_norm: Ref,
    final_out: Ref,
    /// The rotary's frequencies as the checkpoint stores them (fp32).
    bands: [cfg.bands]f32,
    modulation: host.Weights,

    pub fn deinit(w: *Weights) void {
        w.qkv_buf.deinit();
        w.ck.deinit();
    }
};

/// The transformer's shard files in `dir`: the index's weight map, else the one diffusion_pytorch_model.safetensors.
fn shards(arena: std.mem.Allocator, io: std.Io, dir: []const u8) ![][:0]const u8 {
    var files: std.StringArrayHashMapUnmanaged(void) = .empty;
    const index = try std.fs.path.join(arena, &.{ dir, names.index_file });
    if (std.Io.Dir.cwd().readFileAlloc(io, index, arena, .limited(16 << 20))) |text| {
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{});
        var it = (try index_format.weightMap(doc)).iterator();
        while (it.next()) |kv| try files.put(arena, kv.value_ptr.string, {});
    } else |err| {
        if (err != error.FileNotFound) return err;
        try files.put(arena, names.single_file, {});
    }
    const out = try arena.alloc([:0]const u8, files.count());
    for (files.keys(), out) |name, *path| path.* = try std.fmt.allocPrintSentinel(arena, "{s}/{s}", .{ dir, name }, 0);
    return out;
}

/// The tensor `name` of `dtype` and exactly `shape`.
fn typed(c: *const ck.Checkpoint, name: []const u8, dtype: ck.DType, shape: []const usize) !Ref {
    const t = try c.get(name);
    if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
        std.log.err("moss image: {s} is {t} {any}; the transformer reads {t} {any}", .{ name, t.dtype, t.shape[0..t.rank], dtype, shape });
        return error.UnexpectedTensor;
    }
    if (t.offset % 16 != 0) return error.UnalignedTensor;
    return .{ .buf = t.buffer, .off = t.offset };
}

const Loader = struct {
    c: *const ck.Checkpoint,

    pub fn take(l: Loader, name: []const u8, shape: []const usize) !Ref {
        return typed(l.c, name, .bf16, shape);
    }

    pub fn bands(l: Loader, name: []const u8, shape: []const usize) ![cfg.bands]f32 {
        const ref = try typed(l.c, name, .f32, shape);
        return @as(*const [cfg.bands]f32, @ptrCast(@alignCast(ref.addr()))).*;
    }

    pub fn values(l: Loader, name: []const u8, shape: []const usize) ![]const u16 {
        const ref = try typed(l.c, name, .bf16, shape);
        var n: usize = 1;
        for (shape) |s| n *= s;
        return @as([*]const u16, @ptrCast(@alignCast(ref.addr())))[0..n];
    }
};

/// The transformer folder `dir` (a checkpoint's transformer/): config checked, then every tensor this family reads.
pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !Weights {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const config_path = try std.fs.path.join(arena, &.{ dir, "config.json" });
    const config = try std.Io.Dir.cwd().readFileAlloc(io, config_path, arena, .limited(64 << 20));
    try cfg.check(gpa, config);
    var ckp = ck.Checkpoint.init(gpa);
    errdefer ckp.deinit();
    for (try shards(arena, io, dir)) |path| try ckp.addFile(device, path, "");
    const loaded = try names.load(Ref, Loader{ .c = &ckp });
    if (ckp.tensors.count() != names.expected_tensors) {
        std.log.err("moss image: the checkpoint has {d} transformer tensors; this family reads {d}", .{ ckp.tensors.count(), names.expected_tensors });
        return error.UnexpectedTensors;
    }
    // Pack each joint block's q, k, v into one [3*H, H] bf16 slab so non-LoRA blocks run one fused QKV GEMM.
    const mat_bytes = cfg.hidden * cfg.hidden * 2;
    const block_bytes = 3 * mat_bytes;
    const qkv_buf = try device.buffer(cfg.layers * block_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    const dst = qkv_buf.contents();
    var blocks: [cfg.layers]Block = undefined;
    for (loaded.blocks, &blocks, 0..) |lb, *b, i| {
        const base = i * block_bytes;
        @memcpy(dst[base..][0..mat_bytes], lb.q.addr()[0..mat_bytes]);
        @memcpy(dst[base + mat_bytes ..][0..mat_bytes], lb.k.addr()[0..mat_bytes]);
        @memcpy(dst[base + 2 * mat_bytes ..][0..mat_bytes], lb.v.addr()[0..mat_bytes]);
        b.* = .{
            .q = lb.q,
            .k = lb.k,
            .v = lb.v,
            .qkv = .{ .buf = qkv_buf, .off = base },
            .o = lb.o,
            .up_gate = lb.up_gate,
            .down = lb.down,
            .norm1 = lb.norm1,
            .norm2 = lb.norm2,
            .q_norm = lb.q_norm,
            .k_norm = lb.k_norm,
        };
    }
    return .{
        .ck = ckp,
        .qkv_buf = qkv_buf,
        .blocks = blocks,
        .text = loaded.text,
        .text_in = loaded.text_in,
        .text_in_b = loaded.text_in_b,
        .video_in = loaded.video_in,
        .video_in_b = loaded.video_in_b,
        .final_norm = loaded.final_norm,
        .final_out = loaded.final_out,
        .bands = loaded.bands,
        .modulation = loaded.modulation,
    };
}
