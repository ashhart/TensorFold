//! A native Gemma 4 model: admitted config, packed weights, glue pipelines, lane projections.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const ckpt = @import("../../core/checkpoint_metal.zig");
const shards = @import("../../core/checkpoint.zig");
const weights = @import("weights.zig");
const weight_loader = @import("weight_loader.zig");
const kernels = @import("kernels.zig");
const affine_mm = @import("affine_mm.zig");
const round = @import("tree_round_gpu");
const vision = @import("vision.zig");
const vision_unified = @import("vision_unified.zig");
const image = @import("image.zig");
const lane = @import("../../core/lane_projection.zig");
const fuse_rows = @import("fuse_rows.zig");

/// The image input: the 31B's tower (27 encoder layers, pooling) or the 12B's embedder (48-px patches, no layers).
pub const Tower = union(enum) {
    encoder: *vision.Vision,
    embedder: *vision_unified.Embedder,

    /// An image's patches (image.prepare's, in `layout`'s order) to `out` [gh * gw / 9, the model's hidden].
    pub fn encode(t: Tower, e: mtl.ComputeEncoder, pixels: []const f32, gh: u32, gw: u32, out: lane.Ref) !void {
        switch (t) {
            inline else => |v| try v.encode(e, pixels, gh, gw, out, null),
        }
    }

    pub fn inject(t: Tower, e: mtl.ComputeEncoder, src: lane.Ref, dst: lane.Ref, n: u32) void {
        switch (t) {
            inline else => |v| v.inject(e, src, dst, n),
        }
    }

    /// The patches' order the processor writes for this input.
    pub fn layout(t: Tower) image.Layout {
        return if (t == .encoder) .patches else .merged;
    }

    /// The working buffers a residency set holds, appended to `list`.
    pub fn appendBuffers(t: Tower, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        switch (t) {
            .encoder => |v| try list.appendSlice(gpa, &.{ v.scratch, v.patches, v.cos, v.sin }),
            .embedder => |v| try list.appendSlice(gpa, &.{ v.scratch, v.patches }),
        }
    }

    pub fn deinit(t: Tower) void {
        switch (t) {
            inline else => |v| v.deinit(),
        }
    }
};

/// What this backend serves: the E-series (per-layer inputs), else the dense models; else `requireDense` refuses.
pub fn admit(c: cfg.Config) cfg.Error!void {
    if (c.geo.layer_input != 0 and c.geo.shared_layers != 0 and !c.geo.keys_are_values) return;
    return c.requireDense();
}

/// The E-series runs on the row path of chips without tensor units (M1 to M4); a chip with them (M5) is refused.
pub fn admitChip(geo: cfg.Geometry, tensor_units: bool) error{GemmaE4bNotQualifiedWithTensorUnits}!void {
    if (geo.layer_input != 0 and tensor_units) return error.GemmaE4bNotQualifiedWithTensorUnits;
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: cfg.Config,
    checkpoint: ckpt.Checkpoint,
    weights: weights.Weights,
    kernels: kernels.Kernels,
    projections: weights.Projections,
    /// core/affine_mm's pipelines for prompt chunks, one set per width the checkpoint's linears have (by bit_widths).
    mm: [cfg.widths.bit_widths.len]?affine_mm.Pipes = @splat(null),
    /// RoPE inverse frequencies, float32 [dim / 2], for sliding and for global layers.
    inv_sliding: mtl.Buffer,
    inv_global: mtl.Buffer,
    /// The core's bf16 argmax: a window's greedy tokens on the GPU (the lowest index among ties, as mx.argmax).
    picks: round.Ops,
    /// A drafter's tapped layers: each layer's index among the taps (-1: untapped), and how many there are.
    tap_of: [cfg.max_layers]i8 = @splat(-1),
    taps: u32 = 0,
    /// One-row windows take the fused pipelines (glue as prologues) when every linear is 4/64; the bench may not.
    fuse: bool = true,
    /// TF_GEMMA4_FUSE_ROWS=1: windows of 2 to 16 rows take them too. Off, those windows keep the unfused route.
    fuse_rows: bool = false,
    /// The image input, once loadVision read it (serve --vision).
    vision: ?Tower = null,
    exlr8: ?*@import("exlr8_gpu.zig").Runtime = null,

    /// Whether a forward of `rows` rows takes the fused pipelines.
    pub fn fusedFor(m: *const Model, rows: usize) bool {
        return (fuse_rows.Choice{ .fuse = m.fuse, .rows = m.fuse_rows }).takes(rows);
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Model {
        return loadVariant(gpa, io, dir, null);
    }
    pub fn loadVariant(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8) !*Model {
        const reader = try @import("exlr8_reader.zig").open(@import("core").exlr8, gpa, io, dir, variant);
        defer if (reader) |r| r.deinit(io);
        if (reader == null and variant != null) return error.GemmaVariantNeedsExlr8;
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = undefined;
        m.gpa = gpa;
        m.tap_of = @splat(-1);
        m.taps = 0;
        m.vision = null;
        m.exlr8 = null;
        m.mm = @splat(null);
        m.config = if (reader != null) try @import("exlr8_config.zig").read(cfg, gpa, io, dir) else try cfg.Config.read(gpa, io, dir);
        if (reader == null) try admit(m.config);
        m.projections = .{ .gpa = gpa, .geo = m.config.geo };
        m.device = try mtl.Device.init();
        errdefer m.device.deinit();
        if (reader == null) try admitChip(m.config.geo, m.device.tensorUnits());
        // Fused rows are the reg lane kernel: M5 only, dense models only. Before it the row path serves.
        const units = @import("fused_lane.zig").available(m.device);
        const dense = reader == null and m.config.geo.layer_input == 0;
        m.fuse = dense and fuse_rows.available(units, &m.config.widths, m.config.geo.layers);
        m.fuse_rows = try fuse_rows.setting((@import("sys").environment.Process{}).get(fuse_rows.name));
        m.queue = try m.device.queue();
        errdefer m.queue.deinit();
        m.checkpoint = ckpt.Checkpoint.init(gpa);
        errdefer m.checkpoint.deinit();
        if (reader) |r| {
            m.weights = try @import("exlr8_weights.zig").load(gpa, m.device, r);
        } else if (m.config.geo.layer_input != 0) {
            const files = try shards.shardFiles(gpa, io, dir);
            defer shards.freeShardFiles(gpa, files);
            // A chip without tensor units leaves the tied table in its files until the head pack.
            const lean = !m.device.tensorUnits();
            for (files) |path| {
                if (lean) {
                    try m.checkpoint.addFileSplit(m.device, path, "", "language_model.", weight_loader.laterLean);
                } else {
                    try m.checkpoint.addFileSplit(m.device, path, "", "language_model.", weight_loader.later);
                }
            }
            m.weights = try weight_loader.load(gpa, m.device, &m.checkpoint, m.config, lean);
            m.checkpoint.closeFiles();
        } else {
            const files = try shards.shardFiles(gpa, io, dir);
            defer shards.freeShardFiles(gpa, files);
            // Legacy linears stay in their files; the shards retain the embedding and norms.
            for (files) |path| try m.checkpoint.addFileSplit(m.device, path, "", "language_model.", weights.later);
            m.weights = try weights.load(gpa, m.device, &m.checkpoint, m.config.geo, &m.config.widths);
            m.checkpoint.closeFiles();
        }
        errdefer m.weights.deinit(gpa);
        if (reader != null) m.exlr8 = try @import("exlr8_gpu.zig").Runtime.init(gpa, m.device);
        errdefer if (m.exlr8) |r| r.deinit(gpa);
        const mlx_ple = reader == null and m.config.geo.layer_input != 0;
        m.kernels = try kernels.Kernels.init(gpa, m.device, m.config.geo, m.weights.embed_bits, mlx_ple);
        errdefer m.kernels.deinit();
        m.picks = try round.Ops.init(m.device);
        errdefer m.picks.deinit();
        try m.loadPromptPipelines();
        return m;
    }

    pub fn loadPromptPipelines(m: *Model) !void {
        try @import("model_parts.zig").load(m, PromptOps);
    }
    const PromptOps = struct {
        pub fn pipelines(m: *Model) !void {
            if (m.exlr8 != null) return;
            for (m.config.widths.layers[0..m.config.geo.layers]) |l| for (l) |w| try m.pipesFor(w.bits);
            try m.pipesFor(m.config.widths.vision.bits);
        }
        pub fn releasePipelines(m: *Model) void {
            for (&m.mm) |*set| if (set.*) |ps| {
                for (ps) |pipe| pipe.deinit();
                set.* = null;
            };
        }
        pub fn buffer(m: *Model, global: bool) !mtl.Buffer {
            return m.device.buffer((if (global) @as(usize, cfg.global_dim) else cfg.sliding_dim) / 2 * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        }
        pub fn inverse(m: *Model, global: bool, buf: mtl.Buffer) !void {
            try kernels.inverseFrequencies(&m.kernels, m.queue, m.device, global, buf.slice(f32, (if (global) @as(usize, cfg.global_dim) else cfg.sliding_dim) / 2));
        }
    };

    /// affine_mm's pipelines at `bits` (groups of 64), compiled the first time a width needs them.
    fn pipesFor(m: *Model, bits: u8) !void {
        const i = std.mem.indexOfScalar(u8, &cfg.widths.bit_widths, bits).?;
        if (m.mm[i] != null) return;
        const text = try affine_mm.source(m.device, m.gpa, .{ .bits = bits, .group = cfg.group });
        defer m.gpa.free(text);
        const lib = try mtl.Library.fromSource(m.device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var ps: affine_mm.Pipes = undefined;
        var made: usize = 0;
        errdefer for (ps[0..made]) |p| p.deinit();
        for (&ps, affine_mm.names) |*p, name| {
            p.* = try mtl.Pipeline.init(m.device, lib, name, false);
            made += 1;
        }
        m.mm[i] = ps;
    }

    /// Bytes a whole-span load held that this one does not: the linears' shard span, and the row path's copies.
    pub fn released(m: *const Model) u64 {
        return (m.checkpoint.selected_bytes -| m.checkpoint.residentBytes()) + m.weights.aliased;
    }

    /// affine_mm's pipelines for a linear of `bits`.
    pub fn pipes(m: *const Model, bits: u8) affine_mm.Pipes {
        return m.mm[std.mem.indexOfScalar(u8, &cfg.widths.bit_widths, bits).?].?;
    }

    /// The checkpoint's image input (the 12B's embedder, the 31B's tower); error.NoGemmaVision when it has none.
    pub fn loadVision(m: *Model, io: std.Io, dir: []const u8) !void {
        if (m.vision != null) return;
        if (m.exlr8 != null) return error.NoGemmaVision;
        const files = try shards.shardFiles(m.gpa, io, dir);
        defer shards.freeShardFiles(m.gpa, files);
        if (m.config.geo.unified()) {
            try vision_unified.addTensors(&m.checkpoint, m.device, files);
            if (!vision_unified.present(&m.checkpoint)) return error.NoGemmaVision;
            // bound first: a failed load must leave m.vision null, not a tag with no embedder behind it
            const e = try vision_unified.Embedder.load(m.gpa, m.device, &m.checkpoint, m.config.geo.hidden, m.pipes(m.config.widths.vision.bits), m.config.widths.vision);
            m.vision = .{ .embedder = e };
            return;
        }
        try vision.addTensors(&m.checkpoint, m.device, files);
        if (!vision.present(&m.checkpoint)) return error.NoGemmaVision;
        const v = try vision.Vision.load(m.gpa, m.device, &m.checkpoint, m.pipes(m.config.widths.vision.bits), m.config.widths.vision, m.config.geo.hidden);
        m.vision = .{ .encoder = v };
    }

    /// The drafter's taps, in its feature order: each a layer whose output (layer scalar applied) it reads.
    pub fn setTaps(m: *Model, layers: []const u32) !void {
        if (layers.len == 0 or layers.len > 8) return error.BadGemmaTaps;
        m.tap_of = @splat(-1);
        for (layers, 0..) |l, t| {
            if (l >= m.config.geo.layers or m.tap_of[l] >= 0) return error.BadGemmaTaps;
            m.tap_of[l] = @intCast(t);
        }
        m.taps = @intCast(layers.len);
    }

    /// First layer whose output feeds no cache and no tap: past owners and the drafter's last tap.
    pub fn deepFrom(m: *const Model) usize {
        var from = m.config.geo.cacheLayers();
        for (m.tap_of[0..m.config.geo.layers], 0..) |t, i| {
            if (t >= 0) from = @max(from, i + 1);
        }
        return from;
    }

    pub fn deinit(m: *Model) void {
        if (m.vision) |v| v.deinit();
        m.inv_sliding.deinit();
        m.inv_global.deinit();
        m.projections.deinit(m.gpa);
        m.picks.deinit();
        for (m.mm) |o| if (o) |ps| for (ps) |p| p.deinit();
        m.kernels.deinit();
        if (m.exlr8) |r| r.deinit(m.gpa);
        m.weights.deinit(m.gpa);
        m.checkpoint.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }
};

test "a tower that fails to load leaves the model without one, so deinit frees nothing that was never made" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // the name vision_unified.present() looks for, so loadVision reaches Embedder.load
    const header =
        \\{"vision_embedder.patch_dense.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}
    ;
    var data: [8 + header.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, data[0..8], header.len, .little);
    @memcpy(data[8..][0..header.len], header);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = &data });
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);
    var m: Model = undefined;
    m.gpa = gpa;
    m.device = device;
    m.checkpoint = ckpt.Checkpoint.init(gpa);
    defer m.checkpoint.deinit();
    m.vision = null;
    m.exlr8 = null;
    m.config = .{ .geo = cfg.unified12b, .context = 1 };
    m.config.geo.hidden = vision_unified.width + 1; // a width the embedder cannot project to: Embedder.load refuses it
    for (&m.mm) |*p| p.* = @as(affine_mm.Pipes, undefined); // never read: the refusal comes first
    try std.testing.expectError(error.UnexpectedGemmaVisionTensor, m.loadVision(std.testing.io, dir));
    try std.testing.expect(m.vision == null);
}

test "the E-series is admitted whole and every other layout keeps its refusal" {
    for ([_]cfg.Geometry{ cfg.dense31b, cfg.unified12b, cfg.e4b }) |g| try admit(.{ .geo = g, .context = 1 });
    var geo = cfg.e4b;
    geo.layer_input = 0;
    try std.testing.expectError(error.GemmaSharedKvNotServed, admit(.{ .geo = geo, .context = 1 }));
    geo = cfg.e4b;
    geo.shared_layers = 0;
    try std.testing.expectError(error.GemmaPerLayerInputsNotServed, admit(.{ .geo = geo, .context = 1 }));
    geo = cfg.e4b;
    geo.keys_are_values = true;
    try std.testing.expectError(error.GemmaPerLayerInputsNotServed, admit(.{ .geo = geo, .context = 1 }));
    geo = cfg.dense31b;
    geo.shared_layers = 18;
    try std.testing.expectError(error.GemmaSharedKvNotServed, admit(.{ .geo = geo, .context = 1 }));
    geo = cfg.dense31b;
    geo.keys_are_values = false;
    try std.testing.expectError(error.GemmaKeysNotValues, admit(.{ .geo = geo, .context = 1 }));
}

test "the E-series is refused on a chip with tensor units, the dense models are not" {
    try std.testing.expectError(error.GemmaE4bNotQualifiedWithTensorUnits, admitChip(cfg.e4b, true));
    try admitChip(cfg.e4b, false);
    for ([_]cfg.Geometry{ cfg.dense31b, cfg.unified12b }) |g| for ([_]bool{ true, false }) |units| try admitChip(g, units);
}

test "an EXLR8 E4B chunk nothing reads goes through run's EXLR8 branch, not the E-series pass" {
    const prompt = @import("prompt.zig");
    var m: Model = undefined;
    m.config.geo = cfg.e4b;
    m.exlr8 = @ptrFromInt(4096); // tested for null only: run refuses the image before it reaches the runtime
    const span: prompt.Span = .{ .at = 0, .n = 1, .rows = undefined };
    // pass would answer BadChunk (layer_input != 0); NoGemmaVision is run's EXLR8 branch.
    try std.testing.expectError(error.NoGemmaVision, prompt.fill(&m, undefined, undefined, &.{ 1, 2 }, &.{span}));
}
