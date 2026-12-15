//! Inkling 2 Mini TFQ6 routed experts on Metal: mapped `moe_L*.tffp6` shards, their descriptors and the MoE launches.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const shards = @import("../tfp6_shards.zig");

pub const Ref = @import("inkling2_metal_ref").Ref;

/// One layer's shard, mapped read-only and bound without a copy, beside its `[projection][expert]` descriptors.
pub const Layer = struct {
    map: std.Io.File.MemoryMap,
    sidecar: mtl.Buffer,
    descs: mtl.Buffer,
    scales_offset: usize,
    vectors_offset: usize,
    words_offset: usize,

    fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, path: []const u8, g: shards.Geometry) !Layer {
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const stat = try f.stat(io);
        const len = std.math.cast(usize, stat.size) orelse return error.InvalidTfq6Shard;
        if (len < shards.format.align_16k or len % shards.format.align_16k != 0) return error.InvalidTfq6Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        const views = try shards.open(gpa, map.memory, g);
        defer views.deinit(gpa);
        const descs = try gpa.alloc(shards.Desc, shards.projections * g.experts);
        defer gpa.free(descs);
        try shards.describe(views, descs);
        const sidecar = try device.bufferNoCopy(map.memory.ptr, len, mtl.ResourceOptions.shared);
        errdefer sidecar.deinit();
        const table = try device.buffer(descs.len * @sizeOf(shards.Desc), mtl.ResourceOptions.shared);
        @memcpy(table.contents()[0 .. descs.len * @sizeOf(shards.Desc)], std.mem.sliceAsBytes(descs));
        const header = views.shard.header;
        return .{
            .map = map,
            .sidecar = sidecar,
            .descs = table,
            .scales_offset = @intCast(header.off_scales),
            .vectors_offset = @intCast(header.off_su_sv),
            .words_offset = @intCast(header.off_weights),
        };
    }

    fn deinit(l: *Layer, io: std.Io) void {
        l.descs.deinit();
        l.sidecar.deinit();
        l.map.destroy(io);
    }
};

const names = [_][:0]const u8{ "tfq6_moe_bucket_tokens", "tf_ink2_tfq6_gu_softcap_a8", "tfq6_moe_down_batched_a8_bf16" };

/// Every layer's shard with the bucket, softcapped gate/up and down pipelines, for at most `rows` rows a launch.
pub const Store = struct {
    io: std.Io,
    g: shards.Geometry,
    gate_cap: f32,
    up_cap: f32,
    rows: usize,
    layers: []Layer,
    pipes: [names.len]mtl.Pipeline,
    tiles: mtl.Buffer,
    slots: mtl.Buffer,
    shard_bytes: u64,
    gpa: std.mem.Allocator,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, layers: u32, g: shards.Geometry, gate_cap: f32, up_cap: f32, rows: usize) !Store {
        try g.check();
        if (rows == 0) return error.InvalidTfq6Geometry;
        const pipes = try buildPipes(device);
        errdefer for (pipes) |p| p.deinit();
        const tiles = try device.buffer(@intCast(shards.routedTiles(rows, g) * @sizeOf(shards.Tile)), mtl.ResourceOptions.private);
        errdefer tiles.deinit();
        const slots = try device.buffer(rows * g.topk * @sizeOf(u32), mtl.ResourceOptions.private);
        errdefer slots.deinit();
        const held = try gpa.alloc(Layer, layers);
        errdefer gpa.free(held);
        var made: usize = 0;
        errdefer for (held[0..made]) |*l| l.deinit(io);
        var total: u64 = 0;
        for (held, 0..) |*l, i| {
            const path = (try shards.findShard(gpa, io, dir, i)) orelse return error.MissingTfq6Shard;
            defer gpa.free(path);
            l.* = try Layer.load(gpa, io, device, path, g);
            made += 1;
            total += l.map.memory.len;
        }
        return .{ .io = io, .g = g, .gate_cap = gate_cap, .up_cap = up_cap, .rows = rows, .layers = held, .pipes = pipes, .tiles = tiles, .slots = slots, .shard_bytes = total, .gpa = gpa };
    }

    /// Metal 4 with tensor units (M5 and later), else the Metal 3.1 integer path, as the shared TFQ6 owner compiles.
    fn buildPipes(device: mtl.Device) ![names.len]mtl.Pipeline {
        const options: mtl.CompileOptions = if (device.tensorUnits()) mtl.CompileOptions.mlx() else .{ .language = mtl.types.languageVersion(3, 1) };
        const lib = try mtl.Library.fromSource(device, sources.inkling2_tfq6, options);
        defer lib.deinit();
        var out: [names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (out[0..made]) |p| p.deinit();
        for (&out, names) |*p, name| {
            p.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            if (p.maxThreads() < 256 or p.simdWidth() != 32) return error.Inkling2Threads;
        }
        return out;
    }

    pub fn residentBytes(s: *const Store) u64 {
        return shards.storeBytes(s.shard_bytes, @intCast(s.layers.len), s.rows, s.g);
    }

    pub fn deinit(s: *Store) void {
        for (s.layers) |*l| l.deinit(s.io);
        s.gpa.free(s.layers);
        for (s.pipes) |p| p.deinit();
        s.slots.deinit();
        s.tiles.deinit();
        s.* = undefined;
    }

    fn common(e: mtl.ComputeEncoder, l: *const Layer) void {
        e.setBuffer(l.sidecar, l.words_offset, 0);
        e.setBuffer(l.sidecar, l.scales_offset, 1);
        e.setBuffer(l.sidecar, l.vectors_offset, 2);
        // Descriptors refuse row-block rates, so the kernels never read these two bindings.
        e.setBuffer(l.sidecar, 0, 3);
        e.setBuffer(l.sidecar, 0, 4);
    }

    /// Buckets `picks` [rows, topk], then writes `gu` [rows * topk, inter] and `down` [rows * topk, hidden] in BF16.
    pub fn dispatch(s: *const Store, e: mtl.ComputeEncoder, layer: usize, x: Ref, picks: Ref, gu: Ref, down: Ref, rows: usize) !void {
        if (rows == 0 or rows > s.rows or layer >= s.layers.len) return error.Inkling2RowsExceeded;
        const l = &s.layers[layer];
        const g = s.g;
        const tiles: usize = @intCast(shards.routedTiles(rows, g));
        const bucket: shards.Bucket = .{ .rows = @intCast(rows), .top_k = g.topk, .experts = g.experts };
        e.setPipeline(s.pipes[0]);
        e.setBuffer(picks.buf, picks.off, 0);
        e.setBuffer(s.tiles, 0, 1);
        e.setBuffer(s.slots, 0, 2);
        e.setValue(bucket, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        const up: shards.GuParams = .{ .p = .{ .rows = @intCast(rows), .top_k = g.topk, .n = g.inter, .k = g.hidden, .orig_n = g.inter, .orig_k = g.hidden }, .gate_cap = s.gate_cap, .up_cap = s.up_cap };
        e.setPipeline(s.pipes[1]);
        common(e, l);
        e.setBuffer(l.descs, shards.descOffset(g.experts, .gate), 5);
        e.setBuffer(l.descs, shards.descOffset(g.experts, .up), 6);
        e.setBuffer(x.buf, x.off, 7);
        e.setBuffer(s.tiles, 0, 8);
        e.setBuffer(s.slots, 0, 9);
        e.setBuffer(gu.buf, gu.off, 10);
        e.setValue(up, 11);
        e.dispatchGroups(mtl.Size.of(tiles, g.inter / 128, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        const dn: shards.Params = .{ .rows = @intCast(rows), .top_k = g.topk, .n = g.hidden, .k = g.inter, .orig_n = g.hidden, .orig_k = g.inter };
        e.setPipeline(s.pipes[2]);
        common(e, l);
        e.setBuffer(l.descs, shards.descOffset(g.experts, .down), 5);
        e.setBuffer(gu.buf, gu.off, 6);
        e.setBuffer(s.tiles, 0, 7);
        e.setBuffer(s.slots, 0, 8);
        e.setBuffer(down.buf, down.off, 9);
        e.setValue(dn, 10);
        e.dispatchGroups(mtl.Size.of(tiles, g.hidden / 128, 1), mtl.Size.of(256, 1, 1));
    }
};
