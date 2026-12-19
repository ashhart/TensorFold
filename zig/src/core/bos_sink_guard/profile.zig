const std = @import("std");

pub const GuardMode = enum { off, calibrated, explicit_mask };

pub const Binding = struct {
    pack_digest: [32]u8,
    num_layers: u16,
    num_experts: u16,
    bos_token_id: u32,

    pub fn validate(self: Binding) !void {
        if (self.num_layers == 0 or self.num_experts == 0) return error.InvalidGeometry;
    }

    pub fn matches(self: Binding, other: Binding) bool {
        return std.mem.eql(u8, &self.pack_digest, &other.pack_digest) and
            self.num_layers == other.num_layers and self.num_experts == other.num_experts and
            self.bos_token_id == other.bos_token_id;
    }
};

pub const MaskedExpert = struct {
    layer: u16,
    expert: u16,

    fn lessThan(_: void, a: MaskedExpert, b: MaskedExpert) bool {
        return a.layer < b.layer or (a.layer == b.layer and a.expert < b.expert);
    }
};

pub const Safety = struct {
    top_k: u16 = 1,
    max_masked_fraction: f64 = 0.01,

    pub fn validate(self: Safety, binding: Binding) !void {
        try binding.validate();
        if (self.top_k == 0 or self.top_k > binding.num_experts) return error.InvalidTopK;
        if (!std.math.isFinite(self.max_masked_fraction) or self.max_masked_fraction < 0 or
            self.max_masked_fraction > 0.01) return error.InvalidMaskedFraction;
    }

    pub fn maskLimit(self: Safety, binding: Binding) !usize {
        try self.validate(binding);
        const total = @as(u64, binding.num_layers) * binding.num_experts;
        return @intFromFloat(@floor(@as(f64, @floatFromInt(total)) * self.max_masked_fraction));
    }
};

pub const Profile = struct {
    allocator: std.mem.Allocator,
    binding: Binding,
    masked: []const MaskedExpert,
    profile_sha256: [32]u8,

    pub fn init(
        allocator: std.mem.Allocator,
        binding: Binding,
        masked: []const MaskedExpert,
        safety: Safety,
    ) !Profile {
        if (masked.len > try safety.maskLimit(binding)) return error.MaskFractionExceeded;
        const sorted = try allocator.dupe(MaskedExpert, masked);
        errdefer allocator.free(sorted);
        std.mem.sort(MaskedExpert, sorted, {}, MaskedExpert.lessThan);
        try validatePairs(binding, sorted, safety);
        return .{
            .allocator = allocator,
            .binding = binding,
            .masked = sorted,
            .profile_sha256 = canonicalHash(binding, sorted),
        };
    }

    pub fn deinit(self: *Profile) void {
        self.allocator.free(self.masked);
        self.* = undefined;
    }

    pub fn validate(self: Profile, loaded: Binding, safety: Safety) !void {
        if (!self.binding.matches(loaded)) return error.ProfileMismatch;
        try validatePairs(loaded, self.masked, safety);
        if (!std.mem.eql(u8, &self.profile_sha256, &canonicalHash(loaded, self.masked)))
            return error.ProfileHashMismatch;
    }
};

fn validatePairs(binding: Binding, masked: []const MaskedExpert, safety: Safety) !void {
    if (masked.len > try safety.maskLimit(binding)) return error.MaskFractionExceeded;
    var previous: ?MaskedExpert = null;
    var in_layer: usize = 0;
    for (masked) |pair| {
        if (pair.layer >= binding.num_layers or pair.expert >= binding.num_experts)
            return error.MaskIndexOutOfRange;
        if (previous) |prev| {
            if (!MaskedExpert.lessThan({}, prev, pair)) return error.NonCanonicalMask;
            if (prev.layer != pair.layer) in_layer = 0;
        }
        in_layer += 1;
        if (in_layer > binding.num_experts - safety.top_k) return error.TopKCapacityExceeded;
        previous = pair;
    }
}

// Hash bytes are digest, u16 layers, u16 experts, u32 BOS, then sorted u16 layer/expert pairs, all LE.
fn canonicalHash(binding: Binding, masked: []const MaskedExpert) [32]u8 {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(&binding.pack_digest);
    var geometry: [8]u8 = undefined;
    std.mem.writeInt(u16, geometry[0..2], binding.num_layers, .little);
    std.mem.writeInt(u16, geometry[2..4], binding.num_experts, .little);
    std.mem.writeInt(u32, geometry[4..8], binding.bos_token_id, .little);
    hash.update(&geometry);
    for (masked) |pair| {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u16, bytes[0..2], pair.layer, .little);
        std.mem.writeInt(u16, bytes[2..4], pair.expert, .little);
        hash.update(&bytes);
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return digest;
}
