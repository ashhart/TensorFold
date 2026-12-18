//! A native Qwen3.5-2B model: validated config, shared affine checkpoint views and Metal pipelines.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const ckpt = @import("../../core/checkpoint_metal.zig");
const shards = @import("../../core/checkpoint.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const twin = @import("twin.zig");
const ane_share = @import("ane_share.zig");
const ane_policy = @import("ane_policy.zig");

/// The language model's tensors pack into their own buffer, not the file span between them that holds the vision tower.
fn never(_: []const u8, _: usize) bool {
    return false;
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    fence: mtl.Fence, // a pass's kernels to its state copies: the buffers are untracked
    config: cfg.Config,
    checkpoint: ckpt.Checkpoint,
    weights: weights.Weights,
    kernels: kernels.Kernels,
    head_pair: ?mtl.Pipeline = null,
    twins: ?twin.Twins = null, // 1-2 row projections where core's scalar twin gives the tiles' bits
    /// The Neural Engine's prompt-row share, when TF_ANE_COLUMNS selects it and the chip answers.
    ane: ?*ane_share.Share,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Model {
        const config = try cfg.Config.read(gpa, io, dir);
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.config = config;
        m.device = try mtl.Device.init();
        errdefer m.device.deinit();
        m.queue = try m.device.queue();
        errdefer m.queue.deinit();
        m.fence = try m.device.fence();
        errdefer m.fence.deinit();
        m.checkpoint = ckpt.Checkpoint.init(gpa);
        errdefer m.checkpoint.deinit();
        const files = try shards.shardFiles(gpa, io, dir);
        defer shards.freeShardFiles(gpa, files);
        for (files) |path| try m.checkpoint.addFileSplit(m.device, path, "", "language_model.", never);
        m.weights = try weights.load(&m.checkpoint, config.tied);
        m.kernels = try kernels.load(m.device);
        errdefer m.kernels.deinit();
        // The override is refused before the twin loads, so a bad value needs no unwind of its pipelines.
        const ane_columns = try ane_policy.columns((@import("sys").environment.Process{}).get("TF_ANE_COLUMNS"));
        m.head_pair = null;
        if (try @import("sys").environment.read(bool, "TF_QWEN35_HEAD_PAIR", false)) {
            const lib = try mtl.Library.fromSource(m.device, @import("kernel_sources").qwen35_head_pair, kernels.options());
            defer lib.deinit();
            m.head_pair = try mtl.Pipeline.init(m.device, lib, "qwen35_head_pair", false);
        }
        errdefer if (m.head_pair) |p| p.deinit();
        m.twins = try twin.load(m.device, &m.kernels, &m.weights);
        m.ane = null;
        if (ane_policy.requested(ane_columns) and mtl.ane.available()) {
            m.ane = ane_share.init(gpa, m.device, m.queue, &m.checkpoint, ane_columns) catch |err| blk: {
                std.log.warn("qwen35: the Neural Engine's prompt share did not load ({s}); prompts run on the GPU alone", .{@errorName(err)});
                break :blk null;
            };
        }
        const loaded_columns = if (m.ane) |sh| sh.columns else 0;
        std.log.info("qwen35: Neural Engine prompt share requested_columns={d} loaded_columns={d} program_weight_bytes={d} loaded={any} exact_output_qualified={any}", .{ ane_columns, loaded_columns, if (m.ane != null) ane_share.bytes(ane_columns) else 0, m.ane != null, ane_policy.exact_output_qualified });
        return m;
    }

    /// The loaded share's price still absent from the process footprint; no loaded share reserves nothing.
    pub fn shareCacheBytes(m: *const Model) !u64 {
        return if (m.ane) |share| ane_share.cacheBytes(share) else 0;
    }

    pub fn deinit(m: *Model) void {
        if (m.head_pair) |p| p.deinit();
        if (m.twins) |*t| t.deinit();
        if (m.ane) |share| share.deinit();
        m.kernels.deinit();
        m.checkpoint.deinit();
        m.fence.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }
};

test "the language model's tensors are held without the vision tower stored between them" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // the order a Qwen3.5 checkpoint stores: a language-model tensor, the vision tower, then the next one
    const header =
        \\{"language_model.a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
        \\ "vision_tower.x":{"dtype":"U8","shape":[4096],"data_offsets":[4,4100]},
        \\ "language_model.b":{"dtype":"BF16","shape":[3],"data_offsets":[4100,4106]}}
    ;
    var data: [8 + header.len + 4106]u8 = undefined;
    std.mem.writeInt(u64, data[0..8], header.len, .little);
    @memcpy(data[8..][0..header.len], header);
    for (data[8 + header.len ..], 0..) |*b, i| b.* = @truncate(i);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = &data });
    const path = try std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}/model.safetensors", .{tmp.sub_path}, 0);
    defer gpa.free(path);
    var span = ckpt.Checkpoint.init(gpa);
    defer span.deinit();
    try span.addFileSelected(device, path, "", "language_model.");
    try std.testing.expectEqual(@as(usize, 4106), span.residentBytes());
    var packed_ = ckpt.Checkpoint.init(gpa);
    defer packed_.deinit();
    try packed_.addFileSplit(device, path, "", "language_model.", never);
    try std.testing.expectEqual(@as(usize, ckpt.alignment + 6), packed_.residentBytes());
    try std.testing.expect(!packed_.has("vision_tower.x"));
    inline for (.{ "language_model.a", "language_model.b" }) |name|
        try std.testing.expectEqualSlices(u16, (try span.get(name)).host(u16), (try packed_.get(name)).host(u16));
}
