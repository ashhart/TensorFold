//! Whole lm_head weight load for a pair rank's drafter, split from gpu_weights.zig to keep it within 600 lines.
const std = @import("std");
const mtl = @import("metal");
const cp = @import("core").checkpoint_metal;
const cfg = @import("config.zig");
const projection = @import("projection.zig");
const widths = @import("widths.zig");
const gpu_weights = @import("gpu_weights.zig");

/// The whole lm_head from the checkpoint files: a pair rank's drafter compresses its vocabulary spans from it.
pub const FullHead = struct { linear: projection.Linear, owned: std.ArrayList(mtl.Buffer) };

pub fn fullHead(allocator: std.mem.Allocator, device: mtl.Device, checkpoint: *const cp.Checkpoint, s: *const cfg.Shard, w: widths.Width) !FullHead {
    const g = s.global;
    const prefix: []const u8 = @import("checkpoint_config").minicpmo.textNamespace(cp.Checkpoint.has, checkpoint, "lm_head.weight") catch "";
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    errdefer {
        for (owned.items) |*b| b.deinit();
        owned.deinit(allocator);
    }
    var stage = cp.Stage{ .device = device };
    defer stage.deinit();
    var runs: std.ArrayList([]projection.Run) = .empty;
    defer {
        for (runs.items) |r| allocator.free(r);
        runs.deinit(allocator);
    }
    var none = widths.Widths{ .allocator = allocator, .layers = &.{}, .embed = w, .head = w };
    const b = gpu_weights.Builder{ .allocator = allocator, .device = device, .checkpoint = checkpoint, .prefix = prefix, .owned = &owned, .stage = &stage, .runs = &runs, .widths = &none };
    const linear = try b.linear(&.{.{ .module = "lm_head", .n = g.vocab, .w = w, .span = .{ .from = 0, .len = g.vocab } }}, g.hidden);
    return .{ .linear = linear, .owned = owned };
}
