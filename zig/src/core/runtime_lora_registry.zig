//! Runtime adapters served off one resident base: each by a checked ID, admitted to bounds, with its cache identity.
const std = @import("std");
const rl = @import("runtime_lora.zig");
const un = @import("runtime_lora_unmerged.zig");
const CacheIdentity = @import("runtime_lora_cache.zig").CacheIdentity;

/// The most adapters one registry serves at once.
pub const max_adapters = 64;

/// The longest adapter ID.
pub const max_id = 64;

pub const Error = un.Error || std.mem.Allocator.Error || error{
    InvalidAdapterId,
    ReservedAdapterId,
    DuplicateAdapterId,
    UnknownAdapterId,
    BaseMismatch,
    RegistryFull,
    EmptyAdapter,
    MissingOverlay,
    IdentityCollision,
};

pub const Entry = struct {
    id: []const u8,
    prepared: rl.Prepared,
    identity: CacheIdentity,
};

/// An ID of 1 to `max_id` bytes from A-Z, a-z, 0-9, '.', '_' and '-'; "none" is the sentinel and never an adapter.
pub fn checkId(id: []const u8) Error!void {
    if (id.len == 0 or id.len > max_id) return error.InvalidAdapterId;
    for (id) |c| if (!std.ascii.isAlphanumeric(c) and c != '.' and c != '_' and c != '-') return error.InvalidAdapterId;
    if (std.ascii.eqlIgnoreCase(id, "none")) return error.ReservedAdapterId;
}

pub const Registry = struct {
    gpa: std.mem.Allocator,
    base: rl.BaseIdentity,
    entries: std.ArrayList(Entry) = .empty,

    pub fn init(gpa: std.mem.Allocator, base: rl.BaseIdentity) Registry {
        return .{ .gpa = gpa, .base = base };
    }

    pub fn deinit(r: *Registry) void {
        for (r.entries.items) |*e| {
            r.gpa.free(e.id);
            e.prepared.deinit();
        }
        r.entries.deinit(r.gpa);
    }

    /// Serves `prepared` as adapter `id` and returns its cache identity; on any refusal the caller still owns it.
    pub fn add(r: *Registry, id: []const u8, prepared: rl.Prepared) Error!CacheIdentity {
        try checkId(id);
        if (r.get(id) != null) return error.DuplicateAdapterId;
        if (r.entries.items.len >= max_adapters) return error.RegistryFull;
        if (!std.mem.eql(u8, &prepared.base.digest, &r.base.digest)) return error.BaseMismatch;
        if (prepared.overlays.len == 0) return error.EmptyAdapter;
        for (prepared.overlays) |*o| {
            if (o.rank != prepared.rank or o.scale != prepared.scale) return error.InvalidRank;
            try un.admit(o, prepared.alpha);
        }
        const added = CacheIdentity.of(id, prepared.adapter.digest, prepared.cache_key.digest, prepared.rank, prepared.scale);
        for (r.entries.items) |e| if (e.identity.eql(added)) return error.IdentityCollision;
        try r.entries.ensureUnusedCapacity(r.gpa, 1);
        const owned = try r.gpa.dupe(u8, id);
        r.entries.appendAssumeCapacity(.{ .id = owned, .prepared = prepared, .identity = added });
        return added;
    }

    pub fn get(r: *const Registry, id: []const u8) ?*const Entry {
        for (r.entries.items) |*e| if (std.mem.eql(u8, e.id, id)) return e;
        return null;
    }

    /// A request's cache identity: `none` without an adapter, the served adapter's otherwise, refused when unknown.
    pub fn identity(r: *const Registry, id: ?[]const u8) Error!CacheIdentity {
        const name = id orelse return .none;
        return (r.get(name) orelse return error.UnknownAdapterId).identity;
    }

    /// Adds adapter `id`'s unmerged delta for projection `module` to FP32 rows `y` (runtime_lora_unmerged.zig).
    pub fn apply(r: *const Registry, id: []const u8, module: []const u8, x: []const f32, x_stride: usize, y: []f32, y_stride: usize, rows: usize, work: []f32) Error!void {
        const e = r.get(id) orelse return error.UnknownAdapterId;
        const o = e.prepared.find(module) orelse return error.MissingOverlay;
        return un.applyF32(o, x, x_stride, y, y_stride, rows, work);
    }
};
