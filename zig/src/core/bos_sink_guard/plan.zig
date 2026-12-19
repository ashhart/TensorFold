const std = @import("std");
const p = @import("profile.zig");

pub const Options = struct {
    mode: p.GuardMode = .off,
    safety: p.Safety = .{},
};

pub const ReceiptTag = struct {
    mode: p.GuardMode = .off,
    active: bool = false,
    profile_sha256: ?[32]u8 = null,
};

pub const LayerBias = struct {
    bias_non_bos: ?[]const f32 = null,
};

pub const RouterBiasPlan = struct {
    allocator: std.mem.Allocator,
    binding: p.Binding,
    bias_orig: []const []const f32,
    layers: []const LayerBias = &.{},
    receipt: ReceiptTag = .{},

    // Original rows and their descriptor slice are borrowed and must remain immutable until deinit.
    pub fn init(
        allocator: std.mem.Allocator,
        binding: p.Binding,
        bias_orig: []const []const f32,
        options: Options,
        profile: ?*const p.Profile,
    ) !RouterBiasPlan {
        try binding.validate();
        if (options.mode != .off) {
            const selected = profile orelse return error.MissingProfile;
            try selected.validate(binding, options.safety);
        }
        if (bias_orig.len < binding.num_layers) return error.MissingBiasRows;
        for (bias_orig[0..binding.num_layers]) |row| {
            if (row.len != binding.num_experts) return error.InvalidBiasWidth;
        }
        var result: RouterBiasPlan = .{
            .allocator = allocator,
            .binding = binding,
            .bias_orig = bias_orig,
        };
        if (options.mode == .off) return result;
        const selected = profile.?;
        result.receipt = .{
            .mode = options.mode,
            .active = selected.masked.len != 0,
            .profile_sha256 = selected.profile_sha256,
        };
        if (!result.receipt.active) return result;
        const layers = try allocator.alloc(LayerBias, binding.num_layers);
        @memset(layers, .{});
        result.layers = layers;
        errdefer result.deinit();
        for (selected.masked) |pair| {
            if (layers[pair.layer].bias_non_bos == null)
                layers[pair.layer].bias_non_bos = try allocator.dupe(f32, bias_orig[pair.layer]);
            const row = @constCast(layers[pair.layer].bias_non_bos.?);
            row[pair.expert] = -std.math.inf(f32);
        }
        return result;
    }

    pub fn deinit(self: *RouterBiasPlan) void {
        for (self.layers) |layer| {
            if (layer.bias_non_bos) |row| self.allocator.free(row);
        }
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    // Null means no input row exists; padding and draft rows retain the caller's original slice.
    pub fn selectBiasRow(self: RouterBiasPlan, layer: usize, token_id: u32, is_live_row: bool) ?[]const f32 {
        if (layer >= self.bias_orig.len) return null;
        const original = self.bias_orig[layer];
        if (!self.receipt.active or !is_live_row or token_id == self.binding.bos_token_id or
            layer >= self.binding.num_layers) return original;
        return self.layers[layer].bias_non_bos orelse original;
    }
};
