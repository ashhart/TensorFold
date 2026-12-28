//! Entropy-coded MXFP4 and FP8 groups under a Checkpoint's plain names: found at open, decoded once, kept.
const std = @import("std");
const st = @import("safetensors.zig");
const load = @import("entropy_weight_load.zig");
const Checkpoint = @import("checkpoint.zig").Checkpoint;

const Name = struct { group: u32, scales: bool };
const Group = struct {
    base: []const u8,
    form: load.Group,
    /// The plain codes, then MXFP4's plain scales, from the first `get` until close, as a mapped tensor lives.
    decoded: ?[]align(64) u8 = null,
};

pub const Entropy = struct {
    arena: std.heap.ArenaAllocator,
    names: std.StringHashMapUnmanaged(Name) = .empty,
    groups: std.ArrayList(Group) = .empty,

    /// Coded `name` with the very bytes it was coded from, alive until the checkpoint closes; null: not coded.
    pub fn get(e: *Entropy, ck: *Checkpoint, name: []const u8) !?st.Tensor {
        const at = e.names.get(name) orelse return null;
        const g = &e.groups.items[at.group];
        if (g.decoded == null) g.decoded = try decodeGroup(ck, g);
        const n = g.form.codes.bytes;
        if (at.scales) return g.form.scales.?.tensor(g.decoded.?[n..]);
        return g.form.codes.tensor(g.decoded.?[0..n]);
    }

    pub fn deinit(e: *Entropy, gpa: std.mem.Allocator) void {
        for (e.groups.items) |g| if (g.decoded) |bytes| gpa.free(bytes);
        e.arena.deinit();
        gpa.destroy(e);
    }

    /// Whether a group codes `name`.
    pub fn holds(e: *const Entropy, name: []const u8) bool {
        return e.names.contains(name);
    }

    /// A coded tensor asked for by byte range: its stored bytes are not its plain ones, so it is refused by name.
    pub fn refuseRange(_: *const Entropy, name: []const u8) error{EntropyCodedRange} {
        refuse("{s} is entropy-coded: its plain bytes come only from get, not from a range of its file", .{name});
        return error.EntropyCodedRange;
    }

    fn add(e: *Entropy, ck: *const Checkpoint, f: *const st.File, base: []const u8) !void {
        const a = e.arena.allocator();
        var buf: [load.max_name + 16]u8 = undefined;
        const meta = (try f.tensor(try part(&buf, base, load.tails.meta))) orelse return error.EntropyGroupPartial;
        if (meta.dtype != .u32) return refused(base, error.BadEntropyMeta);
        const form = load.parse(meta.bytes) catch |err| return refused(base, err);
        const parts = [_]struct { []const u8, load.Part }{ .{ load.tails.words, .words }, .{ load.tails.starts, .starts }, .{ load.tails.table, .table } };
        for (parts) |p| {
            const entry = f.names.get(try part(&buf, base, p[0])) orelse return refused(base, error.EntropyGroupPartial);
            load.checkPart(form, p[1], entry.dtype, entry.rank, entry.shape[0]) catch |err| return refused(base, err);
        }
        const named = try f.tensor(try part(&buf, base, load.tails.scales));
        var scales: ?[]const u8 = null;
        if (form.kind == .mxfp4) {
            const t = named orelse return refused(base, error.EntropyGroupPartial);
            if (t.dtype != .u8 or t.rank != 1 or !load.plainName(t.bytes)) return refused(base, error.BadEntropyPart);
            scales = try a.dupe(u8, t.bytes);
        } else if (named != null) return refused(base, error.BadEntropyPart);
        const group: u32 = @intCast(e.groups.items.len);
        const own = try a.dupe(u8, base);
        try e.groups.append(a, .{ .base = own, .form = form });
        for ([_]?[]const u8{ own, scales }, [_]bool{ false, true }) |plain, is_scales| if (plain) |name| {
            // a name stored plain as well, or coded by two groups, has no one answer
            if (e.names.contains(name) or stored(ck, name)) return refused(name, error.EntropyNameStored);
            try e.names.put(a, name, .{ .group = group, .scales = is_scales });
        };
    }
};

/// Has `ck` answer the plain names of the groups in its files from `first` on; a file without one costs a scan.
pub fn attach(ck: *Checkpoint, first: usize) !void {
    for (ck.files.items[first..]) |*f| for (f.names.keys()) |k| {
        if (!std.mem.endsWith(u8, k, load.tails.meta)) continue;
        const e = ck.entropy orelse try create(ck);
        try e.add(ck, f, k[0 .. k.len - load.tails.meta.len]);
    };
    const e = ck.entropy orelse return;
    for (ck.files.items[first..]) |*f| for (f.names.keys()) |k| {
        if (e.holds(k)) return refused(k, error.EntropyNameStored);
    };
}

fn create(ck: *Checkpoint) !*Entropy {
    const e = try ck.gpa.create(Entropy);
    e.* = .{ .arena = .init(ck.gpa) };
    ck.entropy = e;
    return e;
}

fn decodeGroup(ck: *Checkpoint, g: *const Group) ![]align(64) u8 {
    var buf: [load.max_name + 16]u8 = undefined;
    const meta = try partBytes(ck, &buf, g.base, load.tails.meta);
    // the header read at open must be the one decoded now: a file changed between them is refused
    const now = load.parse(meta) catch |err| return refused(g.base, err);
    if (!std.mem.eql(u8, std.mem.asBytes(&now.meta), std.mem.asBytes(&g.form.meta))) return refused(g.base, error.BadEntropyMeta);
    if (g.form.kind == .mxfp4) _ = try partBytes(ck, &buf, g.base, load.tails.scales);
    const parts: load.Parts = .{
        .words = try partBytes(ck, &buf, g.base, load.tails.words),
        .starts = try partBytes(ck, &buf, g.base, load.tails.starts),
        .table = try partBytes(ck, &buf, g.base, load.tails.table),
    };
    const out = try ck.gpa.alignedAlloc(u8, .@"64", g.form.bytes());
    errdefer ck.gpa.free(out);
    const n = g.form.codes.bytes;
    load.decode(ck.gpa, g.form, parts, out[0..n], out[n..]) catch |err| return refused(g.base, err);
    return out;
}

/// A part's bytes from the file holding it, marked used; they live in the file, so `buf` may be reused.
fn partBytes(ck: *Checkpoint, buf: []u8, base: []const u8, tail: []const u8) ![]const u8 {
    const full = try part(buf, base, tail);
    for (ck.files.items) |*f| if (try f.tensor(full)) |t| {
        try ck.used.put(ck.gpa, f.names.getKey(full).?, {});
        return t.bytes;
    };
    return refused(base, error.EntropyGroupPartial);
}

fn part(buf: []u8, base: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ base, tail }) catch error.BadEntropyPart;
}

fn stored(ck: *const Checkpoint, name: []const u8) bool {
    for (ck.files.items) |*f| if (f.names.contains(name)) return true;
    return false;
}

fn refused(name: []const u8, err: anytype) @TypeOf(err) {
    refuse("entropy-coded {s}: {t}", .{ name, err });
    return err;
}

/// A refusal's line for the log; host tests refuse on purpose, and a logged error fails their run.
fn refuse(comptime fmt: []const u8, args: anytype) void {
    if (!@import("builtin").is_test) std.log.err(fmt, args);
}
