//! Initial CUDA prices for a single DFlash2 slot. Config.init copies the verifier table.
const std = @import("std");
const environment = @import("sys").environment;
const Problem = @import("config.zig").Problem;
const name = "TF_QWEN4_DFLASH_PRICES_MS";

pub fn Prices(comptime L: type) type {
    return struct {
        forward: [8]L.config.Cost,
        block_ms: f64,
        input: []const u8,

        pub fn init(input: []const u8, width: usize, shared_heads: bool, p: *Problem) !@This() {
            const values = environment.dflashPrices(input) catch
                return p.reject(name ++ " expects nine positive finite milliseconds (w1,...,w8,full_block)");
            if (width < 8)
                return p.reject(name ++ " requires at least 8 verifier rows");
            if (shared_heads)
                return p.reject(name ++ " requires lone heads (unset TF_QWEN4_DFLASH_SHARED_2)");
            var prices: @This() = .{ .forward = undefined, .block_ms = values[8], .input = input };
            for (&prices.forward, values[0..8], 1..) |*cost, ms, w| cost.* = .{ .width = @intCast(w), .ms = ms };
            return prices;
        }

        pub fn install(self: *const @This(), m: *L.Model, d: anytype) void {
            if (!d.lone_only or d.entries.len != 1 or m.window_costs.len != 0 or m.shared_costs.len != 0) return;
            std.debug.assert(d.depth == 7 and m.exact_width >= 8);
            m.window_costs = &self.forward;
            m.window_costs_lone = true;
            // The lane rule charges all seven steps once at every positive depth for a fixed block.
            d.step_ms = self.block_ms / 7;
            std.log.info("Qwen4 CUDA DFlash2 lone prices w1..8,block (ms) {s}", .{self.input});
        }
    };
}
