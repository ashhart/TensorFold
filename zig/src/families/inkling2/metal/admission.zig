//! Inkling 2 Mini admission the native opener runs before Model.load creates a device: config, headers and layout.
const std = @import("std");
const cfg = @import("../config.zig");
const layer_plan = @import("../plan.zig");
const st = @import("core").safetensors;
const shards = @import("core").checkpoint_host;
const ink2_tfq3 = @import("tfq3.zig");
const tfq5_store = @import("../../../core/tfq5_metal_store.zig");
const tfq6_sidecars = @import("../tfq6_sidecars.zig");

/// Every namespace a supported layout stores an image tower under: NVFP4 and TFQ packs, then affine packs.
pub const vision_prefixes = [_][]const u8{ "model.visual.", "model.vision_tower." };
/// The one namespace NVFP4, MXFP8 and TFQ packs load text weights from.
pub const text_prefix = "model.llm.";
/// The namespaces an affine pack loads text weights from.
pub const affine_prefixes = [_][]const u8{ "model.language_model.", "lm_head." };

/// The shard namespaces Model.load selects for `quant` (model.zig); names outside them are never read into a buffer.
pub fn selectedPrefixes(quant: cfg.Quant) []const []const u8 {
    return if (quant == .mlx_affine4) &affine_prefixes else &.{text_prefix};
}

/// Model.load's own geometry and constant admission (model.zig), for Instruct and Base alike.
pub const admitConfig = @import("model.zig").admitConfig;

/// The tensors under `prefixes` that shard `path`'s safetensors header lists.
fn shardHeader(arena: std.mem.Allocator, io: std.Io, path: []const u8, prefixes: []const []const u8) !st.Header {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const size = std.math.cast(usize, try f.length(io)) orelse return error.BadSafetensors;
    var prefix: [8]u8 = undefined;
    if (try f.readPositionalAll(io, &prefix, 0) != 8) return error.BadSafetensors;
    const hlen = try st.headerSize(std.mem.readInt(u64, &prefix, .little), size);
    const json = try arena.alloc(u8, hlen);
    if (try f.readPositionalAll(io, json, 8) != hlen) return error.BadSafetensors;
    return st.parseHeaderPrefixes(arena, json, size - 8 - hlen, prefixes);
}

/// A config that declares no vision refuses any shard whose header names an image-tower tensor, in either layout.
pub fn admitVisionHeaders(
    gpa: std.mem.Allocator,
    io: std.Io,
    files: []const [:0]const u8,
    config: *const cfg.Config,
) !void {
    if (config.has_vision) return;
    for (files) |path| {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const tower = try shardHeader(arena.allocator(), io, path, &vision_prefixes);
        if (tower.count() != 0) {
            const why = "inkling2_loop: config.json declares no vision_config, but {s} holds {s}";
            std.log.warn(why, .{ path, tower.keys()[0] });
            return error.UnexpectedVisionWeights;
        }
    }
}

/// The routed-expert format of each layer the loader reads from `dir`, and the visit plan they give.
pub const Layout = struct {
    precisions: [24]layer_plan.Precision,
    has_tfq3: bool = false,
    has_tfq5: bool = false,
    has_tables: bool,
    has_tables4: bool,
    plan: layer_plan.Plan,
};

/// Model.load's layer formats: TFQ5, TFQ3/TFQ4, else NVFP4 (0-19) / MXFP8 (20-23); the binding test pins the mirror.
pub fn layout(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, config: *const cfg.Config) !Layout {
    var out: Layout = .{
        .precisions = undefined,
        .has_tables = ink2_tfq3.hasTables(dir),
        .has_tables4 = ink2_tfq3.hasTables4(dir),
        .plan = undefined,
    };
    for (&out.precisions, 0..) |*p, i| {
        if (config.quant != .mlx_affine4 and tfq5_store.hasMoeLayer(gpa, io, dir, i)) {
            p.* = .tfq5;
            out.has_tfq5 = true;
        } else if (config.quant != .mlx_affine4 and ink2_tfq3.hasLayer(dir, i)) {
            if (!out.has_tables and !out.has_tables4) return error.MissingTfq3Tables;
            p.* = .tfq3;
            out.has_tfq3 = true;
        } else {
            p.* = if (i < 20) .nvfp4 else .mxfp8;
        }
    }
    out.plan = try layer_plan.build(&config.text, &out.precisions);
    if (out.plan.n_visits != 48) return error.UnsupportedInkling2Loop;
    return out;
}

/// Refuses .tffp6 experts only for the layers `lay` reads from safetensors whose shards lack them; else ignored.
pub fn admitTfqSidecars(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    files: []const [:0]const u8,
    config: *const cfg.Config,
    lay: *const Layout,
) !void {
    if (config.quant == .mlx_affine4) return;
    var need: [24]bool = undefined;
    var any = false;
    for (&need, lay.precisions, 0..) |*n, p, i| {
        n.* = p == .nvfp4 or p == .mxfp8;
        any = any or (n.* and tfq6_sidecars.present(gpa, io, dir, i));
    }
    if (!any) return;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    for (files) |path| {
        const header = try shardHeader(arena.allocator(), io, path, &.{text_prefix});
        for (&need, 0..) |*n, i| {
            var buf: [64]u8 = undefined;
            const w13 = try std.fmt.bufPrint(&buf, text_prefix ++ "layers.{d}.mlp.experts.w13_weight", .{i});
            if (header.contains(w13)) n.* = false;
        }
    }
    var why: cfg.Why = .{};
    tfq6_sidecars.check(gpa, io, dir, &need, config.text.experts, &why) catch |err| {
        std.log.warn("inkling2_loop: {s}", .{why.text()});
        return err;
    };
}

/// What the native opener admits from `dir` before Model.load creates a Metal device: config, shards and layout.
pub const Admitted = struct {
    config: cfg.Config,
    files: [][:0]u8,
    layout: Layout,

    pub fn deinit(a: *Admitted, gpa: std.mem.Allocator) void {
        shards.freeShardFiles(gpa, a.files);
    }
};

/// The pre-device admission: config.json, Model.load's geometry, no-vision headers, layout and .tffp6 refusal.
pub fn admitDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Admitted {
    const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(config_path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    var why: cfg.Why = .{};
    const config = cfg.parse(gpa, text, &why) catch |err| {
        std.log.err("inkling2_loop: {s}", .{why.text()});
        return err;
    };
    try admitConfig(&config);
    const files = try shards.shardFiles(gpa, io, dir);
    errdefer shards.freeShardFiles(gpa, files);
    try admitVisionHeaders(gpa, io, files, &config);
    const lay = try layout(gpa, io, dir, &config);
    try admitTfqSidecars(gpa, io, dir, files, &config, &lay);
    return .{ .config = config, .files = files, .layout = lay };
}
