//! Exact per-pattern outputs retained across eager and graph replays.
const std = @import("std");

pub const PatternOutputs = struct {
    outputs: [2]?[]u8 = .{ null, null },

    pub fn deinit(self: *PatternOutputs, allocator: std.mem.Allocator) void {
        for (&self.outputs) |*output| {
            if (output.*) |bytes| allocator.free(bytes);
            output.* = null;
        }
    }

    pub fn compareOrRemember(self: *PatternOutputs, allocator: std.mem.Allocator, phase: usize, bytes: []const u8) !void {
        if (phase >= self.outputs.len) return error.InvalidProductionActivationPattern;
        if (self.outputs[phase]) |previous| {
            if (!std.mem.eql(u8, previous, bytes)) return error.ProductionHeadPatternOutputChanged;
        } else {
            self.outputs[phase] = try allocator.dupe(u8, bytes);
        }
    }
};
