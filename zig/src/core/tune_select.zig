//! Opt-in recipe selection: the fastest exact-verified tune profile measured on this device, checkpoint and build.
const std = @import("std");
const sys = @import("sys");
const tune_catalog = sys.tune_catalog;
const tune_profile = @import("tune_profile.zig");
const Allocator = std.mem.Allocator;
const Profile = tune_profile.Profile;
const Override = tune_profile.Override;

/// What a recipe must have been measured against: this device, checkpoint, backend, binary and stock logits.
pub const Signature = struct {
    device_fingerprint: []const u8,
    checkpoint_id: []const u8,
    /// A concrete backend; `.all` admits only knobs every backend reads.
    backend: tune_catalog.BackendScope,
    binary_version: []const u8,
    baseline_logit_sha256: []const u8,
};

/// `stock`, the default, never applies a recipe; only `auto` selects one.
pub const Mode = enum { stock, auto };

pub const Options = struct {
    mode: Mode = .stock,
    /// The least measured gain a recipe needs, the runner's own floor; a recipe must also be faster than stock.
    min_gain_pct: f64 = 2.0,
};

/// A candidate's standing, by the first check it fails in this order; `eligible` passes every check.
pub const Verdict = enum {
    eligible,
    malformed,
    other_device,
    other_checkpoint,
    stale_binary,
    stale_baseline,
    not_exact_verified,
    lossy_override,
    invalid_override,
    other_backend,
    no_overrides,
    insufficient_gain,
};

/// Judges one candidate against `sig`; anything not proven exact for exactly this signature is refused.
pub fn judge(sig: Signature, p: Profile, min_gain_pct: f64) Verdict {
    tune_profile.validateStructure(p) catch return .malformed;
    if (!std.mem.eql(u8, p.device_fingerprint, sig.device_fingerprint)) return .other_device;
    if (!std.mem.eql(u8, p.checkpoint_id, sig.checkpoint_id)) return .other_checkpoint;
    if (!std.mem.eql(u8, p.binary_version, sig.binary_version)) return .stale_binary;
    if (!std.ascii.eqlIgnoreCase(p.baseline_logit_sha256, sig.baseline_logit_sha256)) return .stale_baseline;
    if (!p.exact_verified) return .not_exact_verified;
    for (p.overrides) |ov| tune_catalog.validateOverride(ov.name, ov.value, false) catch |e| return switch (e) {
        error.OrderAffectingBlocked => .lossy_override,
        error.UnknownKnob, error.InvalidCandidateValue, error.InvalidEnvironmentValue => .invalid_override,
    };
    for (p.overrides) |ov| {
        const scope = tune_catalog.find(ov.name).?.backend; // validateOverride found every name
        if (scope != .all and scope != sig.backend) return .other_backend;
    }
    if (p.overrides.len == 0) return .no_overrides;
    if (!(p.median_gain_pct > 0 and p.median_gain_pct >= min_gain_pct)) return .insufficient_gain;
    return .eligible;
}

pub const Choice = union(enum) { stock, recipe: usize };

/// The recipe to run, as an index into `candidates`, or stock; allocation-free and stock unless mode is auto.
pub fn pick(sig: Signature, candidates: []const Profile, options: Options) Choice {
    if (options.mode != .auto) return .stock;
    var best: ?usize = null;
    for (candidates, 0..) |p, i| {
        if (judge(sig, p, options.min_gain_pct) != .eligible) continue;
        if (best == null or ahead(p, candidates[best.?])) best = i;
    }
    return if (best) |i| .{ .recipe = i } else .stock;
}

/// Whether eligible `x` ranks before `y`: more gain, then fewer overrides, then the smaller sorted override list.
fn ahead(x: Profile, y: Profile) bool {
    if (x.median_gain_pct != y.median_gain_pct) return x.median_gain_pct > y.median_gain_pct;
    if (x.overrides.len != y.overrides.len) return x.overrides.len < y.overrides.len;
    for (0..x.overrides.len) |k| switch (order(nth(x.overrides, k), nth(y.overrides, k))) {
        .lt => return true,
        .gt => return false,
        .eq => {},
    };
    return false; // the same recipe: the earlier candidate stays, and either applies the same values
}

fn order(x: Override, y: Override) std.math.Order {
    const by_name = std.mem.order(u8, x.name, y.name);
    return if (by_name != .eq) by_name else std.mem.order(u8, x.value, y.value);
}

/// The `k`th smallest override; an eligible recipe names each knob once, so every rank is held exactly once.
fn nth(ovs: []const Override, k: usize) Override {
    for (ovs) |ov| {
        var below: usize = 0;
        for (ovs) |other| {
            if (order(other, ov) == .lt) below += 1;
        }
        if (below == k) return ov;
    }
    unreachable;
}

/// Each candidate's verdict, in input order, for a report; the pick itself never needs it.
pub fn explain(a: Allocator, sig: Signature, candidates: []const Profile, options: Options) Allocator.Error![]Verdict {
    const out = try a.alloc(Verdict, candidates.len);
    for (out, candidates) |*v, p| v.* = judge(sig, p, options.min_gain_pct);
    return out;
}

/// The overrides a start applies; `overrides` borrows the user's and the recipe's strings.
pub const Applied = struct {
    choice: Choice,
    overrides: []const Override,
    owned: bool,

    pub fn deinit(s: Applied, a: Allocator) void {
        if (s.owned) a.free(s.overrides);
    }
};

/// The user's explicit values, then the picked recipe's other knobs; out of memory falls back to stock whole.
pub fn apply(a: Allocator, sig: Signature, candidates: []const Profile, options: Options, user: []const Override) Applied {
    const stock: Applied = .{ .choice = .stock, .overrides = user, .owned = false };
    const i = switch (pick(sig, candidates, options)) {
        .stock => return stock,
        .recipe => |i| i,
    };
    const merged = tune_profile.resolveOverrides(a, candidates[i], user) catch return stock;
    return .{ .choice = .{ .recipe = i }, .overrides = merged, .owned = true };
}

test {
    _ = @import("tune_select_test.zig");
}
