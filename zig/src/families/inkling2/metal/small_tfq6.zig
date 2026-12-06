//! Inkling 2 Small TFP6 routed-expert bridge over the shared TFQ6 Metal kernels (issue #5948).
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const cfg = @import("../config.zig");
const state = @import("small_state.zig");
const format = core.tfq6_format;
const layout = core.tfq6_moe_layout;

const Ref = @import("inkling2_metal_ref").Ref;

const tfq6_source = @import("kernel_sources").tfq6;
pub const source = tfq6_source.source;

const tile_rows = 16;
const Tile = extern struct { expert: u32, offset: u32, count: u32, reserved: u32 };
const Bucket = extern struct { rows: u32, top_k: u32, experts: u32, tile_bm: u32 = tile_rows };
// Tfq6MoeParams in tfq6.metal; the last three fields carry the activation.
const Params = tfq6_source.Params;

comptime {
    if (@sizeOf(Tile) != 16 or @sizeOf(Bucket) != 16 or @sizeOf(Params) != 44)
        @compileError("Metal TFP6 launch ABI changed");
}

const projections = 3;
const expert_count = state.expert_count;
const descriptor_bytes = projections * expert_count * @sizeOf(ExpertDesc);
const Projection = enum(usize) { gate, up, down };

// Matches Tfq6ExpertDesc in the TFQ6 Metal kernels.
pub const ExpertDesc = extern struct {
    word_off: u64,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    rate_x2: u32,
    flags: u32,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(ExpertDesc) != 40) @compileError("Metal TFP6 descriptor ABI changed");
}

fn descriptor(m: *align(1) const format.Tfp6TensorMeta) !ExpertDesc {
    if (!m.hasA8()) return error.Tfq6ExpectedA8;
    if (m.isMixed() or m.r != m.origR() or m.c != m.origC())
        return error.Tfq6UnsupportedGeometry;
    return .{
        .word_off = m.word_off,
        .sc_off = m.sc_off,
        .su_off = m.su_off,
        .sv_off = m.sv_off,
        .rate_x2 = m.rate_x2,
        .flags = m.flags,
    };
}

fn shardName(buf: []u8, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "moe_L{d:0>2}.tffp6", .{layer});
}

fn roundedTiles(rows: usize) usize {
    return (rows + tile_rows - 1) / tile_rows;
}
fn routedTiles(rows: usize) usize {
    return roundedTiles(rows * state.experts_per_token) + expert_count;
}

/// True when the pack carries TFP6 routed-expert shards at the top level.
pub fn hasFirst(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    var buf: [48]u8 = undefined;
    const name = shardName(&buf, 0) catch return false;
    const file = std.fs.path.join(a, &.{ dir, name }) catch return false;
    defer a.free(file);
    std.Io.Dir.cwd().access(io, file, .{}) catch return false;
    return true;
}

/// The shard probe discriminates: published TFQ packs keep their dense lineage's ModelOpt declaration.
pub fn admitsQuant(q: cfg.Quant) bool {
    return q == .tfq6 or q == .modelopt_nvfp4;
}

/// The Metal buffer borrows the file map. The engine must drain before destroying the layer.
pub const Layer = struct {
    mapping: std.Io.File.MemoryMap,
    sidecar: mtl.Buffer,
    descs: mtl.Buffer,
    scales_offset: usize,
    vectors_offset: usize,
    words_offset: usize,

    fn offset(_: Layer, comptime proj: Projection) usize {
        return @backingInt(proj) * expert_count * @sizeOf(ExpertDesc);
    }

    fn residentBytes(self: *const Layer) usize {
        return self.mapping.memory.len + descriptor_bytes;
    }

    fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, layer: usize) !Layer {
        var buf: [48]u8 = undefined;
        const name = try shardName(&buf, layer);
        const path = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(path);
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const stat = try f.stat(io);
        const len = std.math.cast(usize, stat.size) orelse return error.Tfq6ShardTooLarge;
        if (stat.kind != .file or len < format.align_16k or len % format.align_16k != 0) return error.InvalidTfq6Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        const views = try layout.read(a, map.memory, .{
            .experts = @intCast(expert_count),
            .hidden = @intCast(state.hidden),
            .intermediate = @intCast(state.intermediate),
        });
        defer views.deinit(a);
        const descs = try device.buffer(descriptor_bytes, mtl.ResourceOptions.shared);
        errdefer descs.deinit();
        const slots = descs.slice(ExpertDesc, projections * expert_count);
        for (views.routed, 0..) |expert, i| {
            slots[@backingInt(Projection.gate) * expert_count + i] = try descriptor(expert.gate);
            slots[@backingInt(Projection.up) * expert_count + i] = try descriptor(expert.up);
            slots[@backingInt(Projection.down) * expert_count + i] = try descriptor(expert.down);
        }
        const sidecar = try device.bufferNoCopy(map.memory.ptr, map.memory.len, mtl.ResourceOptions.shared);
        errdefer sidecar.deinit();
        const header = views.shard.header;
        return .{
            .mapping = map,
            .sidecar = sidecar,
            .descs = descs,
            .scales_offset = @intCast(header.off_scales),
            .vectors_offset = @intCast(header.off_su_sv),
            .words_offset = @intCast(header.off_weights),
        };
    }

    fn deinit(self: *Layer, io: std.Io) void {
        self.descs.deinit();
        self.sidecar.deinit();
        self.mapping.destroy(io);
    }
};

pub const Experts = struct {
    const names = [_][]const u8{
        "tfq6_moe_bucket_tokens", "tfq6_moe_gu_swiglu_batched_a8", "tfq6_moe_down_batched_a8_bf16",
    };
    io: std.Io,
    tiles: mtl.Buffer,
    slots: mtl.Buffer,
    layers: []Layer,
    pipes: [names.len]mtl.Pipeline,
    rows: usize,
    gate_cap: f32,
    up_cap: f32,

    /// `dir` holds moe_L*.tffp6; `max_rows` is the largest forward batch (prompt_rows).
    pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, n_layers: usize, max_rows: usize, gate_cap: f32, up_cap: f32) !Experts {
        if (max_rows == 0 or state.hidden % 128 != 0 or state.intermediate % 128 != 0)
            return error.Tfq6LaunchGeometry;
        const options = mtl.CompileOptions.mlx();
        var pipes: [names.len]mtl.Pipeline = undefined;
        // NAX only with tensor units (M5+); any Metal 4 failure falls back to Metal 3.1.
        if (!device.tensorUnits() or !naxPipes(device, options, &pipes)) {
            const lib = try mtl.Library.fromSource(device, source, .{ .language = mtl.types.languageVersion(3, 1) });
            defer lib.deinit();
            try build(device, lib, &pipes, false);
        }
        errdefer for (pipes) |pipe| pipe.deinit();
        const tiles = try device.buffer(routedTiles(max_rows) * @sizeOf(Tile), mtl.ResourceOptions.private);
        errdefer tiles.deinit();
        const slots = try device.buffer(max_rows * state.experts_per_token * @sizeOf(u32), mtl.ResourceOptions.private);
        errdefer slots.deinit();
        const layers = try a.alloc(Layer, n_layers);
        errdefer a.free(layers);
        var n: usize = 0;
        errdefer for (layers[0..n]) |*layer| layer.deinit(io);
        for (layers, 0..) |*layer, i| {
            layer.* = try Layer.load(a, io, device, dir, i);
            n += 1;
        }
        return .{ .io = io, .tiles = tiles, .slots = slots, .layers = layers, .pipes = pipes, .rows = max_rows, .gate_cap = gate_cap, .up_cap = up_cap };
    }

    fn naxPipes(device: mtl.Device, options: mtl.CompileOptions, out: []mtl.Pipeline) bool {
        const lib = mtl.Library.fromSourceNoLog(device, source, options) catch return false;
        defer lib.deinit();
        build(device, lib, out, true) catch return false;
        return true;
    }

    fn build(device: mtl.Device, lib: mtl.Library, out: []mtl.Pipeline, optional: bool) !void {
        const threads = [names.len]usize{ 256, 256, 256 };
        var made: usize = 0;
        errdefer for (out[0..made]) |pipe| pipe.deinit();
        for (out, 0..) |*pipe, i| {
            pipe.* = if (optional) try mtl.Pipeline.initOptional(device, lib, names[i], false) else try mtl.Pipeline.init(device, lib, names[i], false);
            made += 1;
            if (pipe.maxThreads() < threads[i] or pipe.simdWidth() != 32) return error.Tfq6ThreadLimit;
        }
    }

    pub fn residentBytes(self: *const Experts) usize {
        return residentTotal(self.layers, self.tiles.length(), self.slots.length());
    }

    pub fn deinit(self: *Experts, a: std.mem.Allocator) void {
        for (self.layers) |*layer| layer.deinit(self.io);
        a.free(self.layers);
        for (self.pipes) |pipe| pipe.deinit();
        self.slots.deinit();
        self.tiles.deinit();
    }

    fn common(e: mtl.ComputeEncoder, layer: Layer) void {
        e.setBuffer(layer.sidecar, layer.words_offset, 0);
        e.setBuffer(layer.sidecar, layer.scales_offset, 1);
        e.setBuffer(layer.sidecar, layer.vectors_offset, 2);
        // Layout validation rules out row-block mixed rates before binding.
        e.setBuffer(layer.sidecar, 0, 3);
        e.setBuffer(layer.sidecar, 0, 4);
    }

    /// Run gate/up (softcap SwiGLU) + down on the router's picks; combine stays in the caller.
    pub fn encode(self: *const Experts, e: mtl.ComputeEncoder, layer: usize, x: Ref, ids: Ref, acts: Ref, out: Ref, rows: usize) !void {
        if (rows == 0 or rows > self.rows or layer >= self.layers.len) return error.Tfq6RouterShape;
        const hidden = state.hidden;
        const inter = state.intermediate;
        const top = state.experts_per_token;
        const l = self.layers[layer];

        e.setPipeline(self.pipes[0]);
        const bucket: Bucket = .{ .rows = @intCast(rows), .top_k = @intCast(top), .experts = @intCast(expert_count) };
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(self.tiles, 0, 1);
        e.setBuffer(self.slots, 0, 2);
        e.setBytes(std.mem.asBytes(&bucket), 3);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        e.barrier();

        const gu: Params = .{
            .rows = @intCast(rows),
            .top_k = @intCast(top),
            .n = @intCast(inter),
            .k = @intCast(hidden),
            .orig_n = @intCast(inter),
            .orig_k = @intCast(hidden),
            .act_mode = @backingInt(format.MoeActMode.swiglu_softcap),
            .cap0 = self.gate_cap,
            .cap1 = self.up_cap,
        };
        const dn: Params = .{ .rows = gu.rows, .top_k = gu.top_k, .n = gu.k, .k = gu.n, .orig_n = gu.orig_k, .orig_k = gu.orig_n };
        const tile_count = routedTiles(rows);

        e.setPipeline(self.pipes[1]);
        common(e, l);
        e.setBuffer(l.descs, l.offset(.gate), 5);
        e.setBuffer(l.descs, l.offset(.up), 6);
        e.setBuffer(x.buf, x.off, 7);
        e.setBuffer(self.tiles, 0, 8);
        e.setBuffer(self.slots, 0, 9);
        e.setBuffer(acts.buf, acts.off, 10);
        e.setBytes(tfq6_source.encoderBytes(&gu), 11);
        e.dispatchGroups(.{ .width = tile_count, .height = inter / 128 }, .{ .width = 256 });
        e.barrier();

        e.setPipeline(self.pipes[2]);
        common(e, l);
        e.setBuffer(l.descs, l.offset(.down), 5);
        e.setBuffer(acts.buf, acts.off, 6);
        e.setBuffer(self.tiles, 0, 7);
        e.setBuffer(self.slots, 0, 8);
        e.setBuffer(out.buf, out.off, 9);
        e.setBytes(tfq6_source.encoderBytes(&dn), 10);
        e.dispatchGroups(.{ .width = tile_count, .height = hidden / 128 }, .{ .width = 256 });
        e.barrier();
    }
};

pub fn scratchBytes(rows: usize) usize {
    return routedTiles(rows) * @sizeOf(Tile) + rows * state.experts_per_token * @sizeOf(u32);
}

test "Small TFP6 probe requires the first routed-expert shard" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try std.testing.expect(!hasFirst(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp5", .data = "" });
    try std.testing.expect(!hasFirst(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp6", .data = "" });
    try std.testing.expect(!hasFirst(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = "" });
    try std.testing.expect(hasFirst(a, io, dir));
}

test "Small TFP6 admission follows the shard probe, not the config's quant declaration" {
    try std.testing.expect(admitsQuant(.tfq6));
    try std.testing.expect(admitsQuant(.modelopt_nvfp4));
    try std.testing.expect(!admitsQuant(.exl3_kortexa_v1));
    try std.testing.expect(!admitsQuant(.exl3_mini_v1));
}

pub fn admitConfig(c: *const cfg.Config, why: *cfg.Why) !void {
    if (!admitsQuant(c.quant)) return error.UnsupportedQuant;
    try @import("../small_config.zig").admit(c.text, why);
    if (!std.math.isFinite(c.text.gate_cap) or !std.math.isFinite(c.text.up_cap) or c.text.gate_cap <= 0 or c.text.up_cap <= 0)
        return error.UnsupportedInkling2Constants;
}

fn residentTotal(layers: []const Layer, tiles: usize, slots: usize) usize {
    var total = tiles + slots;
    for (layers) |*layer| total += layer.residentBytes();
    return total;
}

test "Small TFP6 resident aggregate counts maps descriptors tiles and slots" {
    var layers: [2]Layer = undefined;
    var bytes: [format.align_16k]u8 align(format.align_16k) = undefined;
    for (&layers) |*layer| layer.mapping.memory = &bytes;
    const tiles = routedTiles(256) * @sizeOf(Tile);
    const slots = 256 * state.experts_per_token * @sizeOf(u32);
    try std.testing.expectEqual(@as(usize, 16384), tiles + slots);
    try std.testing.expectEqual(2 * (format.align_16k + descriptor_bytes) + 16384, residentTotal(&layers, tiles, slots));
}

test "Small TFP6 descriptor refuses A16 mixed rates and padding" {
    var meta = std.mem.zeroes(format.Tfp6TensorMeta);
    meta.r = 2304;
    meta.c = 4608;
    meta.rate_x2 = 6;
    meta.flags = format.flag_a8_hadamard;
    _ = try descriptor(&meta);
    meta.flags = 0;
    try std.testing.expectError(error.Tfq6ExpectedA8, descriptor(&meta));
    meta.flags = format.flag_a8_hadamard | format.flag_per_rowblk_rate;
    try std.testing.expectError(error.Tfq6UnsupportedGeometry, descriptor(&meta));
    meta.flags = format.flag_a8_hadamard;
    meta.orig_r = 2303;
    try std.testing.expectError(error.Tfq6UnsupportedGeometry, descriptor(&meta));
    meta.orig_r = 0;
    meta.orig_c = 4607;
    try std.testing.expectError(error.Tfq6UnsupportedGeometry, descriptor(&meta));
}
