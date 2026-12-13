//! The typed exact-knob registry: catalog knobs that keep every output bit, behind backend, family and GPU guards.

const std = @import("std");
const sys = @import("sys");
const tune_catalog = sys.tune_catalog;
const profile = @import("profile");
const Allocator = std.mem.Allocator;

pub const Knob = tune_catalog.Knob;

/// The backends a recipe can be measured on; the catalog's `.all` knobs apply to each.
pub const Backend = enum {
    cuda,
    metal,
    hip,

    pub fn label(b: Backend) []const u8 {
        return @tagName(b);
    }

    pub fn scope(b: Backend) tune_catalog.BackendScope {
        return switch (b) {
            .cuda => .cuda,
            .metal => .metal,
            .hip => .hip,
        };
    }

    /// Serve's backend names: mlx serves through Metal, rocm through HIP.
    pub fn parse(text: []const u8) ?Backend {
        if (std.mem.eql(u8, text, "cuda")) return .cuda;
        if (std.mem.eql(u8, text, "metal") or std.mem.eql(u8, text, "mlx")) return .metal;
        if (std.mem.eql(u8, text, "hip") or std.mem.eql(u8, text, "rocm")) return .hip;
        return null;
    }
};

/// What a knob is checked against: the serving backend, its CUDA compute capability and the checkpoint's family.
pub const Target = struct {
    backend: Backend,
    /// 10 * major + minor; 0 when unknown or not CUDA (an unknown capability fails every `min_sm` guard).
    sm: u32 = 0,
    model_type: []const u8,
};

/// Why a cataloged knob is not offered to, or not accepted from, a recipe on a target.
pub const Exclusion = enum {
    order_affecting,
    reviewed_not_identical,
    backend,
    family,
    compute_capability,

    pub fn label(e: Exclusion) []const u8 {
        return @tagName(e);
    }
};

pub const OverrideError = error{ UnknownKnob, NotExact, InvalidCandidateValue, InvalidEnvironmentValue, GuardRefused };

pub const Candidate = struct { name: [:0]const u8, value: []const u8 };

/// Whether a reviewed switch row (core/profile.zig) names `name`, as its id or as one of its grouped members.
fn rowNames(e: profile.Entry, name: []const u8) bool {
    if (std.mem.eql(u8, e.name(), name)) return true;
    for (e.members orelse return false) |m| if (std.mem.eql(u8, m.name, name)) return true;
    return false;
}

/// True when every reviewed switch row naming `name` is class identical, or no row names it.
pub fn reviewedIdentical(name: []const u8) bool {
    for (profile.entries) |e| if (rowNames(e, name) and e.class != .identical) return false;
    return true;
}

/// Exactness alone: order-preserving in the catalog and never classed otherwise by the reviewed switch table.
pub fn exactness(k: Knob) ?Exclusion {
    if (k.exactness != .order_preserving) return .order_affecting;
    if (!reviewedIdentical(k.name)) return .reviewed_not_identical;
    return null;
}

fn reviewedFamilies(name: []const u8, family: []const u8, backend: Backend) ?bool {
    var any = false;
    for (profile.entries) |e| {
        if (!rowNames(e, name)) continue;
        any = true;
        if (e.applies(family, backend.label())) return true;
    }
    return if (any) false else null;
}

/// The first reason `k` is not offered on `t`, or null when its non-default candidates may be measured there.
pub fn exclusion(k: Knob, t: Target) ?Exclusion {
    if (exactness(k)) |why| return why;
    if (k.backend != .all and k.backend != t.backend.scope()) return .backend;
    if (k.families) |families| {
        const named = for (families) |f| {
            if (std.mem.eql(u8, f, t.model_type)) break true;
        } else false;
        if (!named) return .family;
    } else if (reviewedFamilies(k.name, t.model_type, t.backend)) |applies| {
        if (!applies) return .family;
    }
    if (k.min_sm != 0 and (t.backend != .cuda or t.sm < k.min_sm)) return .compute_capability;
    return null;
}

/// Whether `value` is worth a trial: a candidate other than the unset-equivalent default.
pub fn measurable(k: Knob, value: []const u8) bool {
    if (k.default) |d| if (std.mem.eql(u8, d, value)) return false;
    return tune_catalog.isCandidate(k, value);
}

/// The knobs a sweep may try on `t`, each narrowed to its non-default candidates; free with `freeKnobs`.
pub fn eligibleKnobs(a: Allocator, t: Target) ![]Knob {
    var out: std.ArrayList(Knob) = .empty;
    errdefer freeKnobs(a, out.items);
    for (tune_catalog.knobs) |k| {
        if (exclusion(k, t) != null) continue;
        var values: std.ArrayList([]const u8) = .empty;
        errdefer values.deinit(a);
        for (k.candidates) |c| if (measurable(k, c)) try values.append(a, c);
        if (values.items.len == 0) {
            values.deinit(a);
            continue;
        }
        var narrowed = k;
        narrowed.candidates = try values.toOwnedSlice(a);
        out.append(a, narrowed) catch |e| {
            a.free(narrowed.candidates);
            return e;
        };
    }
    return out.toOwnedSlice(a);
}

pub fn freeKnobs(a: Allocator, ks: []const Knob) void {
    for (ks) |k| a.free(k.candidates);
    a.free(ks);
}

/// Every single-knob setting a sweep may try on `t`, in catalog order.
pub fn candidates(a: Allocator, t: Target) ![]Candidate {
    var out: std.ArrayList(Candidate) = .empty;
    errdefer out.deinit(a);
    for (tune_catalog.knobs) |k| {
        if (exclusion(k, t) != null) continue;
        for (k.candidates) |c| if (measurable(k, c)) try out.append(a, .{ .name = k.name, .value = c });
    }
    return out.toOwnedSlice(a);
}

/// A recipe's override as the loader admits it: exact, cataloged, parseable and allowed on this target.
pub fn checkOverride(name: []const u8, value: []const u8, t: Target) OverrideError!void {
    const k = tune_catalog.find(name) orelse return error.UnknownKnob;
    if (exactness(k) != null) return error.NotExact;
    try catalogValue(name, value);
    if (exclusion(k, t) != null) return error.GuardRefused;
}

/// Structural check without a target: exact, cataloged and parseable (`tensorfold tune --verify-recipe`).
pub fn checkOverrideShape(name: []const u8, value: []const u8) OverrideError!void {
    const k = tune_catalog.find(name) orelse return error.UnknownKnob;
    if (exactness(k) != null) return error.NotExact;
    try catalogValue(name, value);
}

fn catalogValue(name: []const u8, value: []const u8) OverrideError!void {
    tune_catalog.validateOverride(name, value, false) catch |e| return switch (e) {
        error.OrderAffectingBlocked => error.NotExact,
        error.UnknownKnob => error.UnknownKnob,
        error.InvalidCandidateValue => error.InvalidCandidateValue,
        error.InvalidEnvironmentValue => error.InvalidEnvironmentValue,
    };
}
