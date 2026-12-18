//! Single-owner pipeline cleanup and ownership transfer across model initialization.
const std = @import("std");
const kgdn_chunk = @import("kernels_gdn_chunk.zig");
const kops = @import("kernels_ops.zig");

/// Owns a pipeline set until transferred into a Model; errdefer cleans only the active owner once.
pub fn Transfer(comptime T: type) type {
    return struct {
        value: ?T,

        pub fn init(value: T) @This() {
            return .{ .value = value };
        }

        pub fn ptr(self: *@This()) *T {
            return &(self.value.?);
        }

        pub fn move(self: *@This()) T {
            const out = self.value.?;
            self.value = null;
            return out;
        }

        pub fn deinitIfOwned(self: *@This()) void {
            if (self.value) |*v| {
                v.deinit();
                self.value = null;
            }
        }
    };
}

/// Owns one standalone pipeline handle until moved into a pipeline set; errdefer destroys it once.
pub fn Slot(comptime Ctx: type, comptime Pipe: type) type {
    return struct {
        ctx: *Ctx,
        handle: ?Pipe,

        pub fn init(ctx: *Ctx, handle: Pipe) @This() {
            return .{ .ctx = ctx, .handle = handle };
        }

        pub fn move(self: *@This()) Pipe {
            const out = self.handle.?;
            self.handle = null;
            return out;
        }

        pub fn deinitIfOwned(self: *@This()) void {
            if (self.handle) |h| {
                self.ctx.destroyPipeline(h);
                self.handle = null;
            }
        }
    };
}

/// Compiles the three GDN pipelines directly into caller-owned `out` (default or opt-in chunked scan).
pub fn compileGdn(a: std.mem.Allocator, ctx: anytype, out: anytype, env_val: ?[]const u8) !void {
    const c_spv = try kops.buildGdnConv1dSilu(a);
    defer a.free(c_spv);
    out.gdn_conv1d_silu = try ctx.createPipeline(c_spv, "gdn_conv1d_silu", false);

    const chunked_scan = kgdn_chunk.requested(env_val);
    const r_spv = if (chunked_scan) try kgdn_chunk.buildGdnRecurrenceChunked(a) else try kops.buildGdnRecurrence(a);
    defer a.free(r_spv);
    out.gdn_recurrence = try ctx.createPipeline(r_spv, "gdn_recurrence", true);

    const n_spv = try kops.buildGdnNormGate(a);
    defer a.free(n_spv);
    out.gdn_norm_gate = try ctx.createPipeline(n_spv, "gdn_norm_gate", true);
}
