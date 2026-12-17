const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const max_hidden_dim = 65536;
pub const max_classes = 4096;
pub const max_weights = 16777216;

pub const Mode = enum(u8) { readout_only, steering, mutation, _ };

pub const ProbeSpec = struct {
    layer_index: u32,
    hidden_dim: u32,
    num_classes: u32,
    content_sha256: [32]u8,
    weights: []const f32,
    bias: []const f32,
    normalize_l2: bool,
    mode: Mode = .readout_only,
};

pub const Error = error{
    UnsupportedMode,
    ZeroDimension,
    CapacityExceeded,
    ShapeMismatch,
    NonFinite,
    DigestMismatch,
    AliasedOutput,
};

fn validateValues(spec: ProbeSpec) Error!void {
    if (spec.mode != .readout_only) return error.UnsupportedMode;
    if (spec.hidden_dim == 0 or spec.num_classes == 0) return error.ZeroDimension;
    if (spec.hidden_dim > max_hidden_dim or spec.num_classes > max_classes) return error.CapacityExceeded;
    const count = std.math.mul(usize, spec.hidden_dim, spec.num_classes) catch return error.CapacityExceeded;
    if (count > max_weights) return error.CapacityExceeded;
    if (spec.weights.len != count or spec.bias.len != spec.num_classes) return error.ShapeMismatch;
    for (spec.weights) |v| if (!std.math.isFinite(v)) return error.NonFinite;
    for (spec.bias) |v| if (!std.math.isFinite(v)) return error.NonFinite;
}

fn hashWord(hash: *Sha256, word: u32) void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, word, .little);
    hash.update(&bytes);
}

// Wire bytes: domain, mode u8, layer/hidden/classes u32 LE, normalize u8, row-major weights then bias f32 LE.
pub fn contentDigest(spec: ProbeSpec) Error![32]u8 {
    try validateValues(spec);
    var hash = Sha256.init(.{});
    hash.update("weight-readout-v1\x00");
    hash.update(&.{@backingInt(spec.mode)});
    hashWord(&hash, spec.layer_index);
    hashWord(&hash, spec.hidden_dim);
    hashWord(&hash, spec.num_classes);
    hash.update(&.{@intFromBool(spec.normalize_l2)});
    for (spec.weights) |v| hashWord(&hash, @bitCast(v));
    for (spec.bias) |v| hashWord(&hash, @bitCast(v));
    return hash.finalResult();
}

pub fn validate(spec: ProbeSpec) Error!void {
    const actual = try contentDigest(spec);
    if (!std.mem.eql(u8, &actual, &spec.content_sha256)) return error.DigestMismatch;
}

pub const Readout = struct {
    scores: []const f64,
    top_class: u32,
};

// An initialized probe owns its immutable descriptor arrays; deinit requires exclusive ownership.
pub const Probe = struct {
    spec: ProbeSpec,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, spec: ProbeSpec) (Error || std.mem.Allocator.Error)!Probe {
        try validate(spec);
        const weights = try allocator.dupe(f32, spec.weights);
        errdefer allocator.free(weights);
        const bias = try allocator.dupe(f32, spec.bias);
        var owned = spec;
        owned.weights = weights;
        owned.bias = bias;
        return .{ .spec = owned, .allocator = allocator };
    }

    pub fn deinit(self: *Probe) void {
        self.allocator.free(self.spec.bias);
        self.allocator.free(self.spec.weights);
        self.* = undefined;
    }

    pub fn evaluateReadout(self: *const Probe, hidden: []const f32, scores: []f64) Error!Readout {
        @setFloatMode(.strict);
        try validate(self.spec);
        if (hidden.len != self.spec.hidden_dim or scores.len != self.spec.num_classes) return error.ShapeMismatch;
        if (overlaps(hidden, scores) or overlaps(self.spec.weights, scores) or overlaps(self.spec.bias, scores))
            return error.AliasedOutput;
        for (hidden) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        var norm: f64 = 1;
        if (self.spec.normalize_l2) {
            var squared: f64 = 0;
            for (hidden) |v| {
                const x: f64 = v;
                squared = squared + x * x;
            }
            if (squared != 0) norm = @sqrt(squared);
        }
        var top: u32 = 0;
        for (scores, 0..) |*score, c| {
            var sum: f64 = 0;
            const row = self.spec.weights[c * hidden.len ..][0..hidden.len];
            for (hidden, row) |v, w| {
                const x: f64 = @as(f64, v) / norm;
                const product: f64 = x * @as(f64, w);
                sum = sum + product;
            }
            score.* = sum + @as(f64, self.spec.bias[c]);
            if (!std.math.isFinite(score.*)) return error.NonFinite;
            if (score.* > scores[top]) top = @intCast(c);
        }
        return .{ .scores = scores, .top_class = top };
    }
};

fn overlaps(input: []const f32, output: []f64) bool {
    const a = @intFromPtr(input.ptr);
    const b = @intFromPtr(output.ptr);
    return if (a <= b) b - a < input.len * @sizeOf(f32) else a - b < output.len * @sizeOf(f64);
}

pub const OptionalProbe = ?*const Probe;

pub inline fn observe(probe: OptionalProbe, hidden: []const f32, scores: []f64) Error!?Readout {
    const enabled = probe orelse return null;
    return try enabled.evaluateReadout(hidden, scores);
}
