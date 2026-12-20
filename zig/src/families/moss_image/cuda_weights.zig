//! MOSS-Image's transformer tensors from a diffusers checkpoint folder on CUDA: bf16 as stored, each on the device.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");
const host = @import("host.zig");
const names = @import("weight_names.zig");

pub const Block = names.Block(u64);
pub const TextBlock = names.TextBlock(u64);

pub const Weights = struct {
    gpa: std.mem.Allocator,
    ck: core.Checkpoint,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    blocks: [cfg.layers]Block = undefined,
    text: [cfg.text_layers]TextBlock = undefined,
    text_in: u64 = 0,
    text_in_b: u64 = 0,
    video_in: u64 = 0,
    video_in_b: u64 = 0,
    final_norm: u64 = 0,
    final_out: u64 = 0,
    /// The rotary's frequencies as the checkpoint stores them (fp32).
    bands: [cfg.bands]f32 = undefined,
    /// The modulation's projections, read on the host from the mapped checkpoint (host.modulation).
    modulation: host.Weights = undefined,
    bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.ck.close();
    }

    /// The tensor `name` of `dtype` and exactly `shape`.
    fn typed(w: *Weights, name: []const u8, dtype: core.checkpoint.DType, shape: []const usize) !core.checkpoint.Tensor {
        const t = try w.ck.get(name);
        if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
            std.log.err("moss image: {s} is {t} {any}; the transformer reads {t} {any}", .{ name, t.dtype, t.shape[0..t.rank], dtype, shape });
            return error.UnexpectedTensor;
        }
        return t;
    }

    /// The bf16 tensor `name` of `shape` on the device.
    fn take(w: *Weights, d: *const cuda.Driver, name: []const u8, shape: []const usize) !u64 {
        const t = try w.typed(name, .bf16, shape);
        const b = try cuda.DeviceBuffer.fromHost(d, t.bytes);
        errdefer {
            var owned = b;
            owned.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.ptr;
    }

    /// The bf16 tensor `name` of `shape`, its values on the host (mapped from the checkpoint).
    fn values(w: *Weights, name: []const u8, shape: []const usize) ![]const u16 {
        const t = try w.typed(name, .bf16, shape);
        return @alignCast(std.mem.bytesAsSlice(u16, t.bytes));
    }
};

const Loader = struct {
    w: *Weights,
    d: *const cuda.Driver,

    pub fn take(l: Loader, name: []const u8, shape: []const usize) !u64 {
        return l.w.take(l.d, name, shape);
    }

    pub fn bands(l: Loader, name: []const u8, shape: []const usize) ![cfg.bands]f32 {
        const t = try l.w.typed(name, .f32, shape);
        var out: [cfg.bands]f32 = undefined;
        @memcpy(std.mem.asBytes(&out), t.bytes);
        return out;
    }

    pub fn values(l: Loader, name: []const u8, shape: []const usize) ![]const u16 {
        return l.w.values(name, shape);
    }
};

/// The transformer's shard files in `dir`: the index's weight map, else the one diffusion_pytorch_model.safetensors.
fn shards(arena: std.mem.Allocator, io: std.Io, dir: []const u8) ![]const []const u8 {
    var files: std.StringArrayHashMapUnmanaged(void) = .empty;
    const index = try std.fs.path.join(arena, &.{ dir, names.index_file });
    if (std.Io.Dir.cwd().readFileAlloc(io, index, arena, .limited(16 << 20))) |text| {
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{});
        const map = try core.safetensors.index.weightMap(doc);
        for (map.values()) |v| try files.put(arena, v.string, {});
    } else |err| {
        if (err != error.FileNotFound) return err;
        try files.put(arena, names.single_file, {});
    }
    return files.keys();
}

/// The transformer folder `dir` (a checkpoint's transformer/): config checked, then every tensor this family reads.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8) !*Weights {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const config = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ dir, "config.json" }), arena, .limited(64 << 20));
    try cfg.check(gpa, config);
    const w = try gpa.create(Weights);
    errdefer gpa.destroy(w);
    w.* = .{ .gpa = gpa, .ck = .{ .gpa = gpa, .io = io } };
    errdefer w.deinit();
    for (try shards(arena, io, dir)) |name| try w.ck.add(dir, name);
    const loaded = try names.load(u64, Loader{ .w = w, .d = d });
    w.blocks = loaded.blocks;
    w.text = loaded.text;
    w.text_in = loaded.text_in;
    w.text_in_b = loaded.text_in_b;
    w.video_in = loaded.video_in;
    w.video_in_b = loaded.video_in_b;
    w.final_norm = loaded.final_norm;
    w.final_out = loaded.final_out;
    w.bands = loaded.bands;
    w.modulation = loaded.modulation;
    if (w.ck.unused() != 0) {
        std.log.err("moss image: the checkpoint has {d} transformer tensors this family does not read", .{w.ck.unused()});
        return error.UnexpectedTensors;
    }
    return w;
}

test "moss image cuda weights: shards refuses shard path traversal in weight_map" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    for ([_][]const u8{ "{\"weight_map\":{\"w\":\"../victim.safetensors\"}}", "{\"weight_map\":{\"w\":\"/etc/passwd\"}}" }) |idx| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        try tmp.dir.writeFile(io, .{ .sub_path = names.index_file, .data = idx });
        try std.testing.expectError(error.BadIndex, shards(arena.allocator(), io, dir));
    }
}
