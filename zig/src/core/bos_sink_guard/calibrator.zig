const std = @import("std");
const p = @import("profile.zig");

pub const Thresholds = struct {
    min_bos_fire_rate: f64 = 0.8,
    min_amplification: f64 = 20,
    max_normal_reuse_rate: f64 = 0.05,

    fn validate(self: Thresholds) !void {
        if (!std.math.isFinite(self.min_bos_fire_rate) or self.min_bos_fire_rate <= 0 or
            self.min_bos_fire_rate > 1) return error.InvalidThreshold;
        if (!std.math.isFinite(self.min_amplification) or self.min_amplification < 1)
            return error.InvalidThreshold;
        if (!std.math.isFinite(self.max_normal_reuse_rate) or self.max_normal_reuse_rate < 0 or
            self.max_normal_reuse_rate > 1) return error.InvalidThreshold;
    }
};

pub const Firing = struct {
    expert: u16,
    // The caller supplies a nonnegative activation magnitude divided by its positive row reference.
    activation_ratio: f64,
};

pub const ExpertStats = struct {
    bos_fire_count: u64 = 0,
    bos_max_activation_ratio: f64 = 0,
    normal_token_fire_count: u64 = 0,

    pub fn bosFireRate(self: ExpertStats, samples: u64) f64 {
        return rate(self.bos_fire_count, samples);
    }

    pub fn normalTokenFireRate(self: ExpertStats, samples: u64) f64 {
        return rate(self.normal_token_fire_count, samples);
    }
};

const Samples = struct { bos: u64 = 0, normal: u64 = 0 };

pub const Calibrator = struct {
    allocator: std.mem.Allocator,
    binding: p.Binding,
    safety: p.Safety,
    thresholds: Thresholds,
    stats: []ExpertStats,
    samples: []Samples,

    pub fn init(
        allocator: std.mem.Allocator,
        binding: p.Binding,
        safety: p.Safety,
        thresholds: Thresholds,
    ) !Calibrator {
        try safety.validate(binding);
        try thresholds.validate();
        const count = try std.math.mul(usize, binding.num_layers, binding.num_experts);
        const stats = try allocator.alloc(ExpertStats, count);
        errdefer allocator.free(stats);
        const samples = try allocator.alloc(Samples, binding.num_layers);
        @memset(stats, .{});
        @memset(samples, .{});
        return .{
            .allocator = allocator,
            .binding = binding,
            .safety = safety,
            .thresholds = thresholds,
            .stats = stats,
            .samples = samples,
        };
    }

    pub fn deinit(self: *Calibrator) void {
        self.allocator.free(self.stats);
        self.allocator.free(self.samples);
        self.* = undefined;
    }

    // Observe one live token at one base layer; rejected observations leave all counters unchanged.
    pub fn observe(self: *Calibrator, layer: u16, token_id: u32, fired: []const Firing) !void {
        if (layer >= self.binding.num_layers) return error.LayerOutOfRange;
        if (fired.len > self.safety.top_k) return error.TooManyFirings;
        for (fired, 0..) |fire, i| {
            if (fire.expert >= self.binding.num_experts) return error.ExpertOutOfRange;
            if (!std.math.isFinite(fire.activation_ratio) or fire.activation_ratio < 0)
                return error.InvalidActivationRatio;
            for (fired[0..i]) |previous| {
                if (previous.expert == fire.expert) return error.DuplicateFiring;
            }
        }
        const bos = token_id == self.binding.bos_token_id;
        const samples = &self.samples[layer];
        const counter = if (bos) &samples.bos else &samples.normal;
        if (counter.* == std.math.maxInt(u64)) return error.SampleCountOverflow;
        counter.* += 1;
        for (fired) |fire| {
            const stat = &self.stats[@as(usize, layer) * self.binding.num_experts + fire.expert];
            if (bos) {
                stat.bos_fire_count += 1;
                stat.bos_max_activation_ratio = @max(stat.bos_max_activation_ratio, fire.activation_ratio);
            } else {
                stat.normal_token_fire_count += 1;
            }
        }
    }

    // Canonical layer/expert order resolves safety-cap ties without sample-order dependence.
    pub fn buildProfile(self: *const Calibrator, allocator: std.mem.Allocator) !p.Profile {
        const limit = try self.safety.maskLimit(self.binding);
        var masked: std.ArrayList(p.MaskedExpert) = .empty;
        defer masked.deinit(allocator);
        for (self.samples, 0..) |samples, layer| {
            if (samples.bos == 0 or samples.normal == 0) continue;
            var in_layer: usize = 0;
            for (0..self.binding.num_experts) |expert| {
                if (masked.items.len == limit or in_layer == self.binding.num_experts - self.safety.top_k) break;
                const stat = self.stats[layer * self.binding.num_experts + expert];
                if (stat.bos_fire_count == 0 or
                    stat.bosFireRate(samples.bos) < self.thresholds.min_bos_fire_rate or
                    stat.bos_max_activation_ratio < self.thresholds.min_amplification or
                    stat.normalTokenFireRate(samples.normal) > self.thresholds.max_normal_reuse_rate) continue;
                try masked.append(allocator, .{ .layer = @intCast(layer), .expert = @intCast(expert) });
                in_layer += 1;
            }
        }
        return p.Profile.init(allocator, self.binding, masked.items, self.safety);
    }
};

fn rate(fires: u64, samples: u64) f64 {
    if (samples == 0) return 0;
    return @as(f64, @floatFromInt(fires)) / @as(f64, @floatFromInt(samples));
}
