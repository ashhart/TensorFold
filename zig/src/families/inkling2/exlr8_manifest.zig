//! Kindling AI's EXLR8 manifests for Inkling 2 Mini and the variant to serve, read from the exlr8 spec's FORMAT.md.
const std = @import("std");
const config = @import("config.zig");

/// The K2/K3/K4 card's default variant; a folder holding one manifest serves that one.
pub const card_default = "bit325";
/// FORMAT.md's manifests/exlr8-manifest-NAME.json.
pub const prefix = "exlr8-manifest-";

/// Whether dir/rel exists.
pub fn has(io: std.Io, dir: []const u8, rel: []const u8) bool {
    var b: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&b, "{s}/{s}", .{ dir, rel }) catch return false;
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

/// dir/sub opened for iteration, or null.
pub fn open(io: std.Io, dir: []const u8, sub: []const u8) ?std.Io.Dir {
    var b: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&b, "{s}/{s}", .{ dir, sub }) catch return null;
    return std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch null;
}

/// NAME of manifests/exlr8-manifest-NAME.json, or null.
pub fn manifestName(file: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, file, prefix) or !std.mem.endsWith(u8, file, ".json")) return null;
    const n = file[prefix.len .. file.len - ".json".len];
    return if (n.len == 0) null else n;
}

/// The manifest NAME to serve: `variant` when given, else the folder's only manifest, else the card's default.
pub fn choose(io: std.Io, dir: []const u8, variant: ?[]const u8, buf: []u8, why: *config.Why) ![]const u8 {
    if (variant) |v| {
        var ok = v.len > 0 and v.len <= buf.len;
        for (v) |ch| ok = ok and (std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '-');
        var b: [256]u8 = undefined;
        const rel = if (ok) try std.fmt.bufPrint(&b, "manifests/" ++ prefix ++ "{s}.json", .{v}) else "";
        if (!ok or !has(io, dir, rel)) {
            why.set("--variant {s}: the release has no manifests/" ++ prefix ++ "{s}.json", .{ v, v });
            return error.Exlr8Variant;
        }
        @memcpy(buf[0..v.len], v);
        return buf[0..v.len];
    }
    var d = open(io, dir, "manifests") orelse return error.Exlr8Variant;
    defer d.close(io);
    var count: usize = 0;
    var len: usize = 0;
    var default = false;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        const n = manifestName(e.name) orelse continue;
        count += 1;
        default = default or std.mem.eql(u8, n, card_default);
        if (n.len <= buf.len) {
            @memcpy(buf[0..n.len], n);
            len = n.len;
        }
    }
    if (count == 1 and len > 0) return buf[0..len];
    if (default) {
        @memcpy(buf[0..card_default.len], card_default);
        return buf[0..card_default.len];
    }
    why.set("the release holds {d} manifests and none is the card's default {s}: pick one with --variant", .{ count, card_default });
    return error.Exlr8Variant;
}

/// One manifest's widths for Inkling 2 Mini's geometry: E routed experts, U = I / 128 units, no shared expert.
pub const Manifest = struct {
    arena: std.heap.ArenaAllocator,
    name: []const u8 = "",
    set_id: []const u8 = "",
    /// Declared routed bits per weight: whole model, loop core, prelude and coda; the widths stay authoritative.
    declared: [3]?f64 = .{ null, null, null },
    layers: usize = 0,
    experts: usize = 0,
    units: usize = 0,
    /// Twice K of every unit, [layer][expert][proj][unit]; down repeats its one width over its units.
    twice: []u8 = &.{},

    pub fn at(m: *const Manifest, layer: usize, expert: usize, proj: usize, u: usize) u8 {
        return m.twice[((layer * m.experts + expert) * 3 + proj) * m.units + u];
    }

    /// Mean K over every unit of layers [first, end), from the widths themselves.
    pub fn bpw(m: *const Manifest, first: usize, end: usize) f64 {
        const per = m.experts * 3 * m.units;
        var sum: u64 = 0;
        for (m.twice[first * per .. end * per]) |w| sum += w;
        return @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(2 * (end - first) * per));
    }

    pub fn deinit(m: *Manifest) void {
        m.arena.deinit();
        m.* = undefined;
    }
};

/// FORMAT.md's manifest keys, then the summaries the Inkling releases' manifests add (`model` to `counts`).
const manifest_keys = [_][]const u8{ "format", "name", "version", "set_id", "rule", "mtp_layer", "source", "changelog", "layers", "model", "avg_routed_bpw", "loop_core_bpw", "prelude_coda_bpw", "counts" };
const declared_keys = [3][]const u8{ "avg_routed_bpw", "loop_core_bpw", "prelude_coda_bpw" };

fn refuse(why: *config.Why, comptime fmt: []const u8, args: anytype) error{Exlr8Manifest} {
    why.set(fmt, args);
    return error.Exlr8Manifest;
}

/// `file`'s text as an exlr8-v2-manifest for `t`; a key, width or layer no document defines is refused by name.
pub fn parseManifest(gpa: std.mem.Allocator, text: []const u8, t: *const config.Text, file: []const u8, why: *config.Why) !Manifest {
    var m: Manifest = .{ .arena = .init(gpa) };
    errdefer m.arena.deinit();
    const a = m.arena.allocator();
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return refuse(why, "{s} is not JSON", .{file});
    if (root != .object) return refuse(why, "{s} is not a JSON object", .{file});
    const o = root.object;
    for (o.keys()) |k| {
        if (std.mem.eql(u8, k, "requires") or std.mem.eql(u8, k, "dense")) return refuse(why, "{s}: {s} is FORMAT.md's v4 manifest feature, not served here", .{ file, k });
        for (manifest_keys) |known| {
            if (std.mem.eql(u8, k, known)) break;
        } else return refuse(why, "{s}: key {s} is in neither FORMAT.md's manifest table nor the release's manifests", .{ file, k });
    }
    const format = str(o.get("format")) orelse "";
    if (!std.mem.eql(u8, format, "exlr8-v2-manifest")) return refuse(why, "{s}: format {s}: only exlr8-v2-manifest is read here", .{ file, format });
    if (o.get("model")) |v| if (!std.mem.eql(u8, str(v) orelse "", "Inkling2LoopForConditionalGeneration")) return refuse(why, "{s}: model is not Inkling2LoopForConditionalGeneration", .{file});
    m.name = str(o.get("name")) orelse return refuse(why, "{s}: no name", .{file});
    m.set_id = str(o.get("set_id")) orelse "";
    for (declared_keys, &m.declared) |k, *d| if (o.get(k)) |v| {
        d.* = switch (v) {
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            else => return refuse(why, "{s}: {s} is not a number", .{ file, k }),
        };
    };
    if (o.get("counts")) |v| if (v != .object) return refuse(why, "{s}: counts is not an object", .{file});
    if (t.expert_inter % 128 != 0) return refuse(why, "{s}: intermediate size {d} is not whole 128-channel units", .{ file, t.expert_inter });
    m.layers = t.layers;
    m.experts = t.experts;
    m.units = t.expert_inter / 128;
    m.twice = try a.alloc(u8, m.layers * m.experts * 3 * m.units);
    const ls = o.get("layers") orelse return refuse(why, "{s}: no layers", .{file});
    if (ls != .object or ls.object.count() != m.layers) return refuse(why, "{s}: layers must hold exactly layers 0-{d}", .{ file, m.layers - 1 });
    for (0..m.layers) |l| {
        var b: [8]u8 = undefined;
        const v = ls.object.get(try std.fmt.bufPrint(&b, "{d}", .{l})) orelse return refuse(why, "{s}: no layer {d}", .{ file, l });
        if (v != .object) return refuse(why, "{s}: layer {d} is not an object", .{ file, l });
        for (v.object.keys()) |k| if (!std.mem.eql(u8, k, "gate") and !std.mem.eql(u8, k, "up") and !std.mem.eql(u8, k, "down"))
            return refuse(why, "{s}: layer {d} key {s}: Inkling 2 Mini has no shared expert and FORMAT.md no such key", .{ file, l, k });
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
            const rows = v.object.get(proj) orelse return refuse(why, "{s}: layer {d} has no {s}", .{ file, l, proj });
            if (rows != .array or rows.array.items.len != m.experts) return refuse(why, "{s}: layer {d} {s} is not {d} experts", .{ file, l, proj, m.experts });
            for (rows.array.items, 0..) |row, e| for (0..m.units) |u| {
                const item = if (p == 2) row else if (row == .array and row.array.items.len == m.units) row.array.items[u] else return refuse(why, "{s}: layer {d} {s} expert {d} is not {d} units", .{ file, l, proj, e, m.units });
                if (item == .string) return refuse(why, "{s}: layer {d} names native store {s} (FORMAT.md, native stores), not served for Inkling 2 Mini", .{ file, l, item.string });
                m.twice[((l * m.experts + e) * 3 + p) * m.units + u] = twiceK(item) orelse return refuse(why, "{s}: layer {d} {s} expert {d}: a width FORMAT.md does not define", .{ file, l, proj, e });
            };
        }
    }
    return m;
}

fn str(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

/// K as twice its value (K4.5 is 9): FORMAT.md's widths run from K0.5 to K6 in half steps.
fn twiceK(v: std.json.Value) ?u8 {
    const k: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return null,
    };
    const two = 2 * k;
    if (two != @round(two) or two < 1 or two > 12) return null;
    return @intFromFloat(two);
}

/// The chosen manifest of the folder, read and parsed for `t`.
pub fn loadManifest(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, t: *const config.Text, why: *config.Why) !Manifest {
    var b: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&b, "{s}/manifests/" ++ prefix ++ "{s}.json", .{ dir, name });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    return parseManifest(gpa, text, t, std.fs.path.basename(path), why);
}

/// Twice K of a width name: `k` + K, with `p5` for the half (k4p5 is 9).
pub fn widthTag(tag: []const u8) ?u8 {
    if (tag.len < 2 or tag[0] != 'k') return null;
    const half = std.mem.endsWith(u8, tag, "p5");
    const whole = std.fmt.parseInt(u8, tag[1 .. tag.len - if (half) @as(usize, 2) else 0], 10) catch return null;
    const two = 2 * @as(u16, whole) + @intFromBool(half);
    return if (two >= 1 and two <= 12) @intCast(two) else null;
}
