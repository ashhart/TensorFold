//! #3619: sessions spill to SSD and resume without re-prefill, on by default where the family keeps an exact image.
const std = @import("std");
const api = @import("engine_api");

/// What the default asks a family to keep on disk: whole conversations, and where it takes them, evicted states too.
pub const Shape = enum { none, conversations, spilled };

/// Whether the command line named a disk-state flag: a serve then keeps the flags' explicit semantics.
pub fn requested(learn: bool, learn_conversations: bool, spill_gib: ?f64) bool {
    return learn or learn_conversations or spill_gib != null;
}

/// The family's answer through `refusals.family`: flags it takes; .spilled first, then conversations alone (GLM).
pub fn shape(comptime refusals: type, comptime registry: anytype, o: api.Open) Shape {
    inline for (registry) |F| if (matches(F, o.model_type)) {
        var learned = o;
        learned.learn = "spill";
        learned.learn_conversations = true;
        learned.spill = .evicted;
        if (same(refusals.family(F, o), refusals.family(F, learned))) return .spilled;
        learned.spill = .off;
        return if (same(refusals.family(F, o), refusals.family(F, learned))) .conversations else .none;
    };
    return .none;
}

/// The flags the default writes for a Shape once `root` resolves: what --spill-gib/--learn give today.
pub fn flags(o: *api.Open, root: []const u8, s: Shape) void {
    o.automatic_spill = true;
    o.learn = root;
    o.learn_conversations = true;
    if (s == .spilled) o.spill = .evicted;
}

/// #7447: the line a serve logs when the default root is on tmpfs or ramfs, whose "disk" is RAM.
pub fn ramLine(v: volume.Volume) []const u8 {
    return switch (v) {
        .ramfs => ram_note ++ "ramfs" ++ ram_hint,
        else => ram_note ++ "tmpfs" ++ ram_hint,
    };
}

const ram_note = "serve: the default disk spill is off: $HOME/.cache/tensorfold/spilled is on ";
const ram_hint = ", which keeps its files in RAM; --prompt-cache-disk DIR names a disk for it (#7447)";

/// The default on a root whose volume is `v`: the flags, or on a RAM-backed volume none and the line saying so.
pub fn take(o: *api.Open, root: []const u8, s: Shape, v: volume.Volume) ?[]const u8 {
    if (volume.ram(v)) return ramLine(v);
    flags(o, root, s);
    return null;
}

pub const volume = @import("spill_volume.zig");

fn matches(comptime F: type, model_type: []const u8) bool {
    if (std.mem.eql(u8, model_type, F.model_type)) return true;
    if (@hasDecl(F, "cuda_also_model_types")) inline for (F.cuda_also_model_types) |t| {
        if (std.mem.eql(u8, model_type, t)) return true;
    };
    return false;
}

fn same(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null or b == null) return a == null and b == null;
    return std.mem.eql(u8, a.?, b.?);
}
