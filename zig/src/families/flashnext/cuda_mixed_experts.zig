//! Whole routed experts per rank and a shared expert with optional exact output-column partitioning.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const routed = @import("cuda_modelopt_experts.zig");
const projections = @import("cuda_projection_load.zig");

const has_thor_qtip = @hasDecl(cuda, "thor_qtip");
pub const QtipLayer = if (has_thor_qtip) cuda.thor_qtip.OwnedLayer else struct {
    pub fn deinit(_: *@This()) void {}
};

fn qtipDirFromEnv() ?[]const u8 {
    if (comptime has_thor_qtip) return cuda.thor_qtip.dirFromEnv();
    const v = std.c.getenv("TF_THOR_QTIP_DIR") orelse return null;
    const s = std.mem.span(v);
    return if (s.len > 0) s else null;
}

/// Parses decoder layer index `0..39` from `prefix` (e.g. `language_model.model.layers.17.mlp`); rejects `.mtp.`.
pub fn parseDecoderLayerIdx(prefix: []const u8) ?usize {
    if (std.mem.indexOf(u8, prefix, ".mtp.") != null) return null;
    const needle = ".layers.";
    const pos = std.mem.indexOf(u8, prefix, needle) orelse return null;
    const rest = prefix[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse rest.len;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

pub const Owned = struct {
    experts: routed.Owned,
    tfq3: ?cuda.tfq3.OwnedMoeLayer = null,
    tfq3_tables: ?cuda.DeviceBuffer = null,
    tfq4_tables: ?cuda.tfq4.UploadedTables = null,
    tfq5: ?cuda.tfq5.OwnedMoeLayer = null,
    tfq5_tables: ?cuda.tfq5.UploadedTables = null,
    /// Optional dual-resident 3.25-bpw Had-64 QTIP LUT4 decode MoE layer (`TF_THOR_QTIP_DIR`, `M <= 64`).
    qtip: ?QtipLayer = null,
    shared: [3]wt.Q4,
    rank: usize,
    world: usize,
    split_shared: bool = false,
    /// The shared expert's intermediate width: its gate_proj's rows (cuda_widths.zig's supported shared widths).
    shared_width: usize = wt.moe_w,

    pub fn free(self: *Owned) void {
        if (self.qtip) |*q| q.deinit();
        if (self.tfq5) |*t| t.deinit();
        if (self.tfq5_tables) |*t| t.deinit();
        if (self.tfq3) |*t| t.deinit();
        if (self.tfq4_tables) |*b| b.free();
        if (self.tfq3_tables) |*b| b.free();
        self.experts.free();
        for (&self.shared) |*p| p.free();
    }
};

pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool) !Owned {
    var e = try routed.load(a, d, store, prefix, world, rank);
    errdefer e.free();
    var owned = try finish(a, d, store, prefix, world, rank, split, e);
    errdefer owned.free();
    // Optional dual-resident QTIP decode MoE alongside NVFP4 prefill experts (TP=1, 35B 256E/512/2048 decoder layers).
    if (qtipDirFromEnv()) |qtip_dir| {
        if (world == 1 and wt.dims == 2048 and wt.moe_w == 512 and wt.experts_n == 256) {
            if (parseDecoderLayerIdx(prefix)) |layer_idx| {
                if (comptime has_thor_qtip) {
                    owned.qtip = try cuda.thor_qtip.loadLayerFromDir(a, store.io, d, qtip_dir, layer_idx);
                } else {
                    std.log.err("thor_qtip: TF_THOR_QTIP_DIR={s} requested, but zig/src/cuda/root.zig does not yet export `pub const thor_qtip = @import(\"thor_qtip.zig\");`", .{qtip_dir});
                    return error.UnsupportedQuantization;
                }
            }
        }
    }
    return owned;
}

/// Load fused BF16 routed experts (`experts.gate_up_proj` + `experts.down_proj`, e.g. Qwen4-35B MTP) quantized to block-128 FP8.
pub fn loadFusedBf16(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool) !Owned {
    var e = try @import("cuda_bf16_mtp_experts.zig").load(a, d, store, prefix, world, wt.dims, wt.moe_w, wt.experts_n);
    errdefer e.free();
    return finish(a, d, store, prefix, world, rank, split, e);
}

fn finish(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool, e: routed.Owned) !Owned {
    var shared: [3]wt.Q4 = @splat(wt.Q4.empty(d));
    errdefer for (&shared) |*p| p.free();
    var buf: [256]u8 = undefined;
    const gate = try std.fmt.bufPrint(&buf, "{s}.shared_expert.gate_proj.weight", .{prefix});
    const width = (try store.tensor(gate)).dim(0);
    if (!@import("cuda_widths.zig").sharedSupported(width)) {
        std.log.err("flashnext: {s} has {d} rows; the supported shared expert widths are {d} and {d}", .{ gate, width, wt.moe_w, 2 * wt.moe_w });
        return error.UnexpectedTensor;
    }
    // The shared branch participates exactly once in the sum across ranks.
    if (rank == 0 or split) {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |name, i| {
            const n = if (i == 2) wt.dims else width;
            const k = if (i == 2) width else wt.dims;
            const key = try std.fmt.bufPrint(&buf, "{s}.shared_expert.{s}", .{ prefix, name });
            shared[i] = if (split) try projections.loadCut(a, d, store, key, n, k, try routed.Cut.init(n, world, rank), .rows) else try projections.load(a, d, store, key, n, k);
            if (shared[i].native == null) return error.UnsupportedQuantization;
        }
    }
    return .{ .experts = e, .shared = shared, .rank = rank, .world = world, .split_shared = split, .shared_width = width };
}

test "parseDecoderLayerIdx extracts decoder layer 0..39 and excludes MTP layers" {
    try std.testing.expectEqual(@as(?usize, 0), parseDecoderLayerIdx("language_model.model.layers.0.mlp"));
    try std.testing.expectEqual(@as(?usize, 39), parseDecoderLayerIdx("language_model.model.layers.39.mlp"));
    try std.testing.expectEqual(@as(?usize, 17), parseDecoderLayerIdx("model.language_model.layers.17.mlp"));
    try std.testing.expectEqual(@as(?usize, null), parseDecoderLayerIdx("language_model.mtp.layers.0.mlp"));
}

test {
    _ = @import("cuda_bf16_mtp_experts.zig");
}
