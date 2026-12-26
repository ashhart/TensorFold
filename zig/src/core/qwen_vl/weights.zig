//! A Qwen-VL tower's bf16 tensors (vision_tower.* or a given prefix) from a checkpoint's shards into one Metal buffer.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const shards = @import("shards.zig");

pub const prefix = shards.prefix;

/// A place in a buffer.
pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,

    pub fn at(r: Ref, n: usize) Ref {
        return .{ .buf = r.buf, .off = r.off + n };
    }

    pub fn addr(r: Ref) [*]u8 {
        return r.buf.contents() + r.off;
    }
};

/// A merger: LayerNorm (over the merged width for a DeepStack tap), then fc1, exact GELU and fc2, each with a bias.
pub const Merger = struct { norm_w: Ref, norm_b: Ref, fc1_w: Ref, fc1_b: Ref, fc2_w: Ref, fc2_b: Ref };

pub const Block = struct { norm1_w: Ref, norm1_b: Ref, qkv_w: Ref, qkv_b: Ref, proj_w: Ref, proj_b: Ref, norm2_w: Ref, norm2_b: Ref, fc1_w: Ref, fc1_b: Ref, fc2_w: Ref, fc2_b: Ref };

pub const Weights = struct {
    buf: mtl.Buffer,
    patch_w: Ref = undefined, // [hidden, channel x frame x y x x]: the patches' own order
    patch_b: Ref = undefined,
    pos: Ref = undefined, // [positions, hidden]
    blocks: []Block = &.{},
    norm_w: Ref = undefined, // the merger's
    norm_b: Ref = undefined,
    fc1_w: Ref = undefined,
    fc1_b: Ref = undefined,
    fc2_w: Ref = undefined, // [out_hidden, merged]
    fc2_b: Ref = undefined,
    deep: []Merger = &.{}, // one per DeepStack tap

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        gpa.free(w.deep);
        gpa.free(w.blocks);
        w.buf.deinit();
    }
};

const Want = struct { name: []const u8, shape: []const usize, ref: *Ref, abs_name: bool = false };

/// Every tower tensor in buffer order with its shape (the patch weight as stored by MLX) and the place it fills.
fn wanted(arena: std.mem.Allocator, c: Config, w: *Weights) !std.ArrayList(Want) {
    const h: usize = c.hidden;
    const m: usize = c.merged();
    const mid: usize = c.mergerMid();
    var out: std.ArrayList(Want) = .empty;
    try out.append(arena, .{ .name = "patch_embed.proj.weight", .shape = try arena.dupe(usize, &.{ h, c.temporal, c.patch, c.patch, 3 }), .ref = &w.patch_w });
    try out.append(arena, .{ .name = "patch_embed.proj.bias", .shape = try arena.dupe(usize, &.{h}), .ref = &w.patch_b });
    try out.append(arena, .{ .name = "pos_embed.weight", .shape = try arena.dupe(usize, &.{ c.positions, h }), .ref = &w.pos });
    for (w.blocks, 0..) |*b, i| {
        const fields = .{ .{ "norm1.weight", &b.norm1_w, &[_]usize{h} }, .{ "norm1.bias", &b.norm1_b, &[_]usize{h} }, .{ "attn.qkv.weight", &b.qkv_w, &[_]usize{ 3 * h, h } }, .{ "attn.qkv.bias", &b.qkv_b, &[_]usize{3 * h} }, .{ "attn.proj.weight", &b.proj_w, &[_]usize{ h, h } }, .{ "attn.proj.bias", &b.proj_b, &[_]usize{h} }, .{ "norm2.weight", &b.norm2_w, &[_]usize{h} }, .{ "norm2.bias", &b.norm2_b, &[_]usize{h} }, .{ "mlp.linear_fc1.weight", &b.fc1_w, &[_]usize{ c.intermediate, h } }, .{ "mlp.linear_fc1.bias", &b.fc1_b, &[_]usize{c.intermediate} }, .{ "mlp.linear_fc2.weight", &b.fc2_w, &[_]usize{ h, c.intermediate } }, .{ "mlp.linear_fc2.bias", &b.fc2_b, &[_]usize{h} } };
        inline for (fields) |f| try out.append(arena, .{ .name = try std.fmt.allocPrint(arena, "blocks.{d}.{s}", .{ i, f[0] }), .shape = try arena.dupe(usize, f[2]), .ref = f[1] });
    }
    try out.append(arena, .{ .name = "merger.norm.weight", .shape = try arena.dupe(usize, &.{h}), .ref = &w.norm_w });
    try out.append(arena, .{ .name = "merger.norm.bias", .shape = try arena.dupe(usize, &.{h}), .ref = &w.norm_b });
    if (c.external_proj) {
        const ext = .{ .{ "linear_proj.0.weight", &w.fc1_w, &[_]usize{ mid, m } }, .{ "linear_proj.0.bias", &w.fc1_b, &[_]usize{mid} }, .{ "linear_proj.2.weight", &w.fc2_w, &[_]usize{ c.out_hidden, mid } }, .{ "linear_proj.2.bias", &w.fc2_b, &[_]usize{c.out_hidden} } };
        inline for (ext) |f| try out.append(arena, .{ .name = f[0], .shape = try arena.dupe(usize, f[2]), .ref = f[1], .abs_name = true });
    } else {
        const tail = .{ .{ "merger.linear_fc1.weight", &w.fc1_w, &[_]usize{ m, m } }, .{ "merger.linear_fc1.bias", &w.fc1_b, &[_]usize{m} }, .{ "merger.linear_fc2.weight", &w.fc2_w, &[_]usize{ c.out_hidden, m } }, .{ "merger.linear_fc2.bias", &w.fc2_b, &[_]usize{c.out_hidden} } };
        inline for (tail) |f| try out.append(arena, .{ .name = f[0], .shape = try arena.dupe(usize, f[2]), .ref = f[1] });
    }
    for (w.deep, 0..) |*d, j| {
        const fields = .{ .{ "norm.weight", &d.norm_w, &[_]usize{m} }, .{ "norm.bias", &d.norm_b, &[_]usize{m} }, .{ "linear_fc1.weight", &d.fc1_w, &[_]usize{ m, m } }, .{ "linear_fc1.bias", &d.fc1_b, &[_]usize{m} }, .{ "linear_fc2.weight", &d.fc2_w, &[_]usize{ c.out_hidden, m } }, .{ "linear_fc2.bias", &d.fc2_b, &[_]usize{c.out_hidden} } };
        inline for (fields) |f| try out.append(arena, .{ .name = try std.fmt.allocPrint(arena, "deepstack_merger_list.{d}.{s}", .{ j, f[0] }), .shape = try arena.dupe(usize, f[2]), .ref = f[1] });
    }
    return out;
}

fn count(shape: []const usize) usize {
    var n: usize = 1;
    for (shape) |d| n *= d;
    return n;
}

/// The buffer's bytes: every tensor in bf16, each 256-aligned.
pub const Memory = struct { source: usize, device: usize };

pub fn plan(gpa: std.mem.Allocator, c: Config) !Memory {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var w: Weights = .{ .buf = undefined, .blocks = try arena.allocator().alloc(Block, c.depth), .deep = try arena.allocator().alloc(Merger, c.taps().len) };
    var out: Memory = .{ .source = 0, .device = 0 };
    for ((try wanted(arena.allocator(), c, &w)).items) |want| {
        const size = try std.math.mul(usize, 2, count(want.shape));
        out.source = try std.math.add(usize, out.source, size);
        out.device = try std.math.add(usize, std.mem.alignForward(usize, out.device, 256), size);
    }
    return out;
}

pub fn bytes(gpa: std.mem.Allocator, c: Config) !usize {
    return (try plan(gpa, c)).device;
}

/// Supported patch projection tensor shapes: MLX 5D [O, T, Y, X, C], HF 5D [O, C, T, Y, X], or flat 2D [O, C*T*Y*X].
pub const PatchLayout = enum { mlx_5d, torch_5d, flat_2d };

pub fn patchLayout(rank: usize, shape: []const usize, c: Config) ?PatchLayout {
    if (rank == 5 and std.mem.eql(usize, shape, &.{ c.hidden, c.temporal, c.patch, c.patch, 3 })) return .mlx_5d;
    if (rank == 5 and std.mem.eql(usize, shape, &.{ c.hidden, 3, c.temporal, c.patch, c.patch })) return .torch_5d;
    if (rank == 2 and std.mem.eql(usize, shape, &.{ c.hidden, c.patchWidth() })) return .flat_2d;
    return null;
}

const Src = shards.Src;

/// The tower's tensors from `dir` into one shared buffer; MLX's patch kernel [O, T, Y, X, C] turned to [O, C, T, Y, X].
pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, c: Config) !Weights {
    return loadWith(gpa, io, device, dir, c);
}

pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, factory: anytype, dir: []const u8, c: Config) !Weights {
    return loadWithPrefixes(gpa, io, factory, dir, c, &.{prefix});
}

/// Load one explicitly selected tensor prefix, including its configured DeepStack mergers.
pub fn loadAt(gpa: std.mem.Allocator, io: std.Io, factory: anytype, dir: []const u8, at_prefix: []const u8, c: Config) !Weights {
    return loadWithPrefixes(gpa, io, factory, dir, c, &.{at_prefix});
}

/// Search `prefixes` in order so Flash Next `"model.vision_tower."` and SenseNova `"model.visual."` opt in cleanly.
pub fn loadWithPrefixes(gpa: std.mem.Allocator, io: std.Io, factory: anytype, dir: []const u8, c: Config, prefixes: []const []const u8) !Weights {
    if (prefixes.len == 0) return error.NoVisionTower;
    var w: Weights = .{ .buf = undefined, .blocks = try gpa.alloc(Block, c.depth) };
    errdefer gpa.free(w.blocks);
    w.deep = try gpa.alloc(Merger, c.taps().len);
    errdefer gpa.free(w.deep);
    // Release shard index and safetensors header metadata before allocating the Metal weight buffer.
    const Item = struct { path: u16, off: u64, len: usize, ref: *Ref };
    var paths: std.ArrayList([:0]u8) = .empty;
    defer {
        for (paths.items) |p| gpa.free(p);
        paths.deinit(gpa);
    }
    var items: []Item = &.{};
    defer gpa.free(items);
    var total: usize = 0;
    var patch_layout: PatchLayout = undefined;
    {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var used_prefix: []const u8 = prefix;
        var found: std.StringArrayHashMapUnmanaged(Src) = .empty;
        for (prefixes, 0..) |pfx, pi| {
            found = shards.headersFor(arena, io, dir, pfx) catch |err| switch (err) {
                error.NoVisionTower => if (pi + 1 < prefixes.len) continue else return err,
                else => return err,
            };
            used_prefix = pfx;
            break;
        }
        if (c.external_proj) {
            const ext_found = try shards.headersFor(arena, io, dir, "linear_proj.");
            var it = ext_found.iterator();
            while (it.next()) |kv| try found.put(arena, kv.key_ptr.*, kv.value_ptr.*);
        }
        const wants = (try wanted(arena, c, &w)).items;
        if (found.count() != wants.len) {
            std.log.warn("qwen vision: the checkpoint has {d} {s}* tensors; this tower reads {d}", .{ found.count(), used_prefix, wants.len });
            return error.UnexpectedVisionTensors;
        }
        items = try gpa.alloc(Item, wants.len);
        var path_ids: std.StringHashMapUnmanaged(u16) = .empty;
        for (wants, items, 0..) |want, *it, i| {
            const name = if (want.abs_name) want.name else try std.fmt.allocPrint(arena, "{s}{s}", .{ used_prefix, want.name });
            const s = found.get(name) orelse {
                std.log.warn("qwen vision: the checkpoint has no tensor {s}", .{name});
                return error.MissingVisionTensor;
            };
            const layout = if (i == 0) patchLayout(s.e.rank, s.e.shape[0..s.e.rank], c) else null;
            const ok = if (i == 0)
                layout != null
            else
                s.e.rank == want.shape.len and std.mem.eql(usize, s.e.shape[0..s.e.rank], want.shape);
            if (s.e.dtype != .bf16 or !ok) {
                std.log.warn("qwen vision: {s} is {t} {any}; the tower reads bf16 {any}", .{ name, s.e.dtype, s.e.shape[0..s.e.rank], want.shape });
                return error.UnexpectedVisionTensor;
            }
            if (i == 0) patch_layout = layout.?;
            const pid = path_ids.get(s.path) orelse blk: {
                const id: u16 = @intCast(paths.items.len);
                try path_ids.ensureUnusedCapacity(arena, 1);
                const owned = try std.fmt.allocPrintSentinel(gpa, "{s}", .{s.path}, 0);
                errdefer gpa.free(owned);
                try paths.append(gpa, owned);
                path_ids.putAssumeCapacity(s.path, id);
                break :blk id;
            };
            const len = s.e.end - s.e.begin;
            it.* = .{ .path = pid, .off = s.off, .len = len, .ref = want.ref };
            total = std.mem.alignForward(usize, total, 256) + len;
        }
    }
    w.buf = try factory.buffer(total, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer w.buf.deinit();
    var at: usize = 0;
    for (items) |it| {
        at = std.mem.alignForward(usize, at, 256);
        it.ref.* = .{ .buf = w.buf, .off = at };
        try readInto(paths.items[it.path], w.buf.contents()[at..][0..it.len], it.off);
        at += it.len;
    }
    if (patch_layout == .mlx_5d) try turnPatch(gpa, w.patch_w, c);
    return w;
}

fn readInto(path: [:0]const u8, dst: []u8, off: u64) !void {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    _ = std.c.fcntl(fd, 48, @as(c_int, 1)); // F_NOCACHE, as the language model's shards are read
    try shards.readAll(fd, dst, off);
}

/// [O, T, Y, X, C] (MLX's Conv3d) to [O, C, T, Y, X], each output channel's row in place.
pub fn turnPatch(gpa: std.mem.Allocator, r: Ref, c: Config) !void {
    const width: usize = c.patchWidth();
    const row = try gpa.alloc(u16, width);
    defer gpa.free(row);
    const all: [*]u16 = @ptrCast(@alignCast(r.addr()));
    const plane: usize = c.patch * c.patch;
    for (0..c.hidden) |o| {
        const dst = all[o * width ..][0..width];
        @memcpy(row, dst);
        for (0..3) |ch| for (0..c.temporal) |t| for (0..plane) |yx| {
            dst[(ch * c.temporal + t) * plane + yx] = row[(t * plane + yx) * 3 + ch];
        };
    }
}

test "the buffer holds the 27B tower's 333 tensors in bf16" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const sample = @import("config.zig");
    const c = (try Config.parse(arena.allocator(), sample.sample_config, null, null)).?;
    var w: Weights = .{ .buf = undefined, .blocks = try arena.allocator().alloc(Block, c.depth) };
    const wants = try wanted(arena.allocator(), c, &w);
    try std.testing.expectEqual(@as(usize, 333), wants.items.len);
    const n = try bytes(std.testing.allocator, c);
    try std.testing.expect(n > 900_000_000 and n < 930_000_000); // about 460 million weights
}

test "loadWith keeps vision_tower. only; model.visual. requires explicit prefix opt-in" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const sample = @import("config.zig");
    const c = (try Config.parse(arena.allocator(), sample.sample_config, null, null)).?;
    const hdr = "{\"model.visual.patch_embed.proj.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
    var buf: [8 + hdr.len + 2]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    buf[8 + hdr.len ..][0..2].* = .{ 0, 0 };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &buf });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    try std.testing.expectError(error.NoVisionTower, loadWith(gpa, io, @as(mtl.Device, undefined), dir, c));
    const found = try shards.headersFor(arena.allocator(), io, dir, "model.visual.");
    try std.testing.expectEqual(@as(usize, 1), found.count());
    try std.testing.expect(found.contains("model.visual.patch_embed.proj.weight"));
    const mlxhdr = "{\"model.vision_tower.patch_embed.proj.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
    var mlxbuf: [8 + mlxhdr.len + 2]u8 = undefined;
    std.mem.writeInt(u64, mlxbuf[0..8], mlxhdr.len, .little);
    @memcpy(mlxbuf[8..][0..mlxhdr.len], mlxhdr);
    mlxbuf[8 + mlxhdr.len ..][0..2].* = .{ 0, 0 };
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &mlxbuf });
    try std.testing.expectError(error.NoVisionTower, loadWith(gpa, io, @as(mtl.Device, undefined), dir, c));
    const mlxfound = try shards.headersFor(arena.allocator(), io, dir, "model.vision_tower.");
    try std.testing.expectEqual(@as(usize, 1), mlxfound.count());
    try std.testing.expect(mlxfound.contains("model.vision_tower.patch_embed.proj.weight"));
    try std.testing.expectEqual(@as(?PatchLayout, .mlx_5d), patchLayout(5, &.{ c.hidden, c.temporal, c.patch, c.patch, 3 }, c));
    try std.testing.expectEqual(@as(?PatchLayout, .torch_5d), patchLayout(5, &.{ c.hidden, 3, c.temporal, c.patch, c.patch }, c));
    try std.testing.expectEqual(@as(?PatchLayout, .flat_2d), patchLayout(2, &.{ c.hidden, c.patchWidth() }, c));
    try std.testing.expectEqual(@as(?PatchLayout, null), patchLayout(2, &.{ c.hidden, c.patchWidth() - 1 }, c));
    try std.testing.expectEqual(@as(?PatchLayout, null), patchLayout(5, &.{ c.hidden, c.temporal, c.patch, c.patch, 4 }, c));
    try std.testing.expectEqual(@as(?PatchLayout, null), patchLayout(3, &.{ c.hidden, 3, c.patchWidth() / 3 }, c));
}

test "DeepStack's three mergers add HF Qwen3-VL's 18 tensors and their bytes; no taps keeps the plan" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sample = @import("config.zig");
    const plain = (try Config.parse(a, sample.sample_config, null, null)).?;
    const text = try std.mem.replaceOwned(u8, a, sample.sample_config, "[]", "[8, 16, 24]");
    const deep = (try Config.parseDeepStack(a, text, null, null)).?;
    var w: Weights = .{ .buf = undefined, .blocks = try a.alloc(Block, deep.depth), .deep = try a.alloc(Merger, 3) };
    const wants = (try wanted(a, deep, &w)).items;
    try std.testing.expectEqual(@as(usize, 351), wants.len); // 3 + 27 x 12 + 6, then 3 x 6
    try std.testing.expectEqualStrings("merger.linear_fc2.bias", wants[332].name);
    try std.testing.expectEqualStrings("deepstack_merger_list.0.norm.weight", wants[333].name);
    try std.testing.expectEqualSlices(usize, &.{4608}, wants[333].shape);
    try std.testing.expectEqualStrings("deepstack_merger_list.2.linear_fc2.weight", wants[349].name);
    try std.testing.expectEqualSlices(usize, &.{ 5120, 4608 }, wants[349].shape);
    const without = try plan(std.testing.allocator, plain);
    const with = try plan(std.testing.allocator, deep);
    // per merger: norm 2 x 4,608, fc1 4,608^2 + 4,608, fc2 5,120 x 4,608 + 5,120 bf16 values, every one 256-aligned
    try std.testing.expectEqual(@as(usize, 269_073_408), with.source - without.source);
    try std.testing.expectEqual(@as(usize, 269_073_408), with.device - without.device);
    try std.testing.expectEqual(without, try plan(std.testing.allocator, (try Config.parseDeepStack(a, sample.sample_config, null, null)).?));
}

/// Deterministic u16 payload value for tensor `wi`, element `k` and prefix `tag`.
fn testWord(wi: usize, k: usize, tag: u16) u16 {
    return @as(u16, @truncate((wi + 1) * 0x0101 +% (k + 1))) ^ tag;
}

/// Build a minimal single-shard safetensors file for a 1-block Qwen-VL config in host tests.
fn writeTestShard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: Config, specs: []const struct {
    pfx: []const u8,
    patch_shape: []const usize,
    patch_dtype: []const u8 = "BF16",
    patch_elem_bytes: usize = 2,
    tag: u16 = 0,
    extra_quant: bool = false,
}) !void {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var dummy: Weights = .{ .buf = undefined, .blocks = try ar.alloc(Block, c.depth), .deep = &.{} };
    const wants = (try wanted(ar, c, &dummy)).items;
    var hdr: std.ArrayList(u8) = .empty;
    var payload: std.ArrayList(u8) = .empty;
    try hdr.append(ar, '{');
    var first = true;
    for (specs) |sp| {
        for (wants, 0..) |want, wi| {
            const shape = if (wi == 0) sp.patch_shape else want.shape;
            const dtype = if (wi == 0) sp.patch_dtype else "BF16";
            const elem_bytes: usize = if (wi == 0) sp.patch_elem_bytes else 2;
            const n = count(shape);
            const begin = payload.items.len;
            const end = begin + n * elem_bytes;
            const slot = try payload.addManyAsSlice(ar, n * elem_bytes);
            if (elem_bytes == 2) {
                for (0..n) |k| std.mem.writeInt(u16, slot[k * 2 ..][0..2], testWord(wi, k, sp.tag), .little);
            } else @memset(slot, 0);
            if (!first) try hdr.append(ar, ',');
            first = false;
            try hdr.print(ar, "\"{s}{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ sp.pfx, want.name, dtype });
            for (shape, 0..) |d, di| try hdr.print(ar, "{s}{d}", .{ if (di > 0) "," else "", d });
            try hdr.print(ar, "],\"data_offsets\":[{d},{d}]}}", .{ begin, end });
        }
        if (sp.extra_quant) {
            const begin = payload.items.len;
            const slot = try payload.addManyAsSlice(ar, 4);
            @memset(slot, 0);
            try hdr.print(ar, ",\"{s}blocks.0.attn.proj.scales\":{{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[{d},{d}]}}", .{ sp.pfx, begin, begin + 4 });
        }
    }
    try hdr.append(ar, '}');
    const out = try ar.alloc(u8, 8 + hdr.items.len + payload.items.len);
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8..][0..hdr.items.len], hdr.items);
    @memcpy(out[8 + hdr.items.len ..], payload.items);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = out });
}

/// Assert every byte of every loaded tensor matches the expected payload (with optional MLX patch transpose).
fn expectLoadedBytes(a: std.mem.Allocator, c: Config, w: *Weights, tag: u16, transposed_patch: bool) !void {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const wants = (try wanted(ar, c, w)).items;
    const pw: usize = c.patchWidth();
    const plane: usize = c.patch * c.patch;
    for (wants, 0..) |want, wi| {
        const n = count(want.shape);
        const want_bytes = try ar.alloc(u8, n * 2);
        if (wi == 0 and transposed_patch) {
            for (0..c.hidden) |o| for (0..3) |ch| for (0..c.temporal) |t| for (0..plane) |yx| {
                const dst_idx = o * pw + (ch * c.temporal + t) * plane + yx;
                const src_idx = o * pw + (t * plane + yx) * 3 + ch;
                std.mem.writeInt(u16, want_bytes[dst_idx * 2 ..][0..2], testWord(0, src_idx, tag), .little);
            };
        } else {
            for (0..n) |k| std.mem.writeInt(u16, want_bytes[k * 2 ..][0..2], testWord(wi, k, tag), .little);
        }
        try std.testing.expectEqualSlices(u8, want_bytes, want.ref.addr()[0 .. n * 2]);
    }
}

test "Flash Next vision memory: loadWithPrefixes enforces prefix priority, patch layouts and bf16-only weights" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const c: Config = .{
        .depth = 1,
        .hidden = 2,
        .heads = 1,
        .intermediate = 2,
        .out_hidden = 4,
        .patch = 2,
        .temporal = 2,
        .merge = 2,
        .positions = 1,
        .image_token = 1,
        .vision_start = 2,
        .vision_end = 3,
        .min_pixels = 16,
        .max_pixels = 64,
        .rescale = 1,
        .mean = @splat(0),
        .std = @splat(1),
    };
    const prefixes = [_][]const u8{ prefix, "model.vision_tower." };
    var record: if (@hasDecl(mtl, "Record")) mtl.Record else void = if (@hasDecl(mtl, "Record")) .{ .gpa = gpa } else {};
    defer if (@hasDecl(mtl, "Record")) record.deinit();
    const pool = if (!@hasDecl(mtl, "Record")) mtl.objc.Pool.push() else {};
    defer if (!@hasDecl(mtl, "Record")) pool.pop();
    const factory: mtl.Device = if (@hasDecl(mtl, "Record")) record.device() else mtl.Device.init() catch return error.SkipZigTest;
    defer if (!@hasDecl(mtl, "Record")) factory.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const pw = c.patchWidth();
    // Fallback to model.vision_tower. with flat_2d preserves every byte of all 21 tensors verbatim.
    try writeTestShard(gpa, io, tmp.dir, c, &.{.{ .pfx = "model.vision_tower.", .patch_shape = &.{ c.hidden, pw }, .tag = 0x2200 }});
    {
        var w = try loadWithPrefixes(gpa, io, factory, dir, c, &prefixes);
        defer w.deinit(gpa);
        try expectLoadedBytes(gpa, c, &w, 0x2200, false);
    }
    // Prefix priority: vision_tower. wins when both prefixes exist; torch_5d preserves every byte verbatim.
    try writeTestShard(gpa, io, tmp.dir, c, &.{
        .{ .pfx = "model.vision_tower.", .patch_shape = &.{ c.hidden, pw }, .tag = 0x2222 },
        .{ .pfx = prefix, .patch_shape = &.{ c.hidden, 3, c.temporal, c.patch, c.patch }, .tag = 0x1111 },
    });
    {
        var w = try loadWithPrefixes(gpa, io, factory, dir, c, &prefixes);
        defer w.deinit(gpa);
        try expectLoadedBytes(gpa, c, &w, 0x1111, false);
    }
    // mlx_5d transposes [O, T, Y, X, C] to [O, C, T, Y, X] while preserving all other tensors' bytes.
    try writeTestShard(gpa, io, tmp.dir, c, &.{.{ .pfx = "model.vision_tower.", .patch_shape = &.{ c.hidden, c.temporal, c.patch, c.patch, 3 }, .tag = 0x3333 }});
    {
        var w = try loadWithPrefixes(gpa, io, factory, dir, c, &prefixes);
        defer w.deinit(gpa);
        try expectLoadedBytes(gpa, c, &w, 0x3333, true);
    }
    // Non-BF16 dtypes (F16, F32, U32) and quantized vision towers with extra scales tensors are refused.
    for ([_]struct { dt: []const u8, eb: usize }{ .{ .dt = "F16", .eb = 2 }, .{ .dt = "F32", .eb = 4 }, .{ .dt = "U32", .eb = 4 } }) |bad| {
        try writeTestShard(gpa, io, tmp.dir, c, &.{.{ .pfx = "model.vision_tower.", .patch_shape = &.{ c.hidden, pw }, .patch_dtype = bad.dt, .patch_elem_bytes = bad.eb }});
        try std.testing.expectError(error.UnexpectedVisionTensor, loadWithPrefixes(gpa, io, factory, dir, c, &prefixes));
    }
    try writeTestShard(gpa, io, tmp.dir, c, &.{.{ .pfx = "model.vision_tower.", .patch_shape = &.{ c.hidden, pw }, .extra_quant = true }});
    try std.testing.expectError(error.UnexpectedVisionTensors, loadWithPrefixes(gpa, io, factory, dir, c, &prefixes));
    if (@hasDecl(mtl, "Record")) try record.allFreed();
}
