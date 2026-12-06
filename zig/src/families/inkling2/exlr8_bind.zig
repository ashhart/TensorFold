//! Inkling 2 Mini EXLR8 routed experts through the core, from Kindling AI's FORMAT.md and headers; thanks, Kindling AI.
const std = @import("std");
const ex = @import("core").exlr8;
const config = @import("config.zig");
const manifest = @import("exlr8_manifest.zig");

pub const Proj = ex.experts.Proj;
pub const Book = ex.codec.Trellis.Book;
const projs = [_]Proj{ .gate, .up, .down };

/// One width file of a layer: its codebook, each projection tensor's first byte and length, and the unit stride.
pub const File = struct { twice_k: u8, book: Book, start: [3]usize, len: [3]usize, stride: usize };

/// Where one unit is served from: its width and codebook, and its first byte in that width's file.
pub const Slot = struct { twice_k: u8, book: Book, at: usize };

/// Every routed unit of every physical layer; looped passes reuse their physical layer's slots.
pub const Table = struct {
    arena: std.heap.ArenaAllocator,
    layers: usize,
    experts: usize,
    units: usize,
    hidden: usize,
    /// [layer][expert][proj][unit]
    slots: []Slot,

    pub fn at(t: *const Table, l: usize, e: usize, p: Proj, u: usize) Slot {
        return t.slots[((l * t.experts + e) * 3 + @backingInt(p)) * t.units + u];
    }

    /// Units served at width twice_k (K4.5 is 9).
    pub fn count(t: *const Table, twice_k: u8) usize {
        var n: usize = 0;
        for (t.slots) |s| n += @intFromBool(s.twice_k == twice_k);
        return n;
    }

    /// Trellis bytes of every served unit: B = H * 8 * twice K each.
    pub fn bytes(t: *const Table) usize {
        var n: usize = 0;
        for (t.slots) |s| n += t.hidden * 8 * s.twice_k;
        return n;
    }

    pub fn deinit(t: *Table) void {
        t.arena.deinit();
        t.* = undefined;
    }
};

fn refuse(why: *config.Why, comptime fmt: []const u8, args: anytype) error{Exlr8Bind} {
    why.set(fmt, args);
    return error.Exlr8Bind;
}

/// Each unit's width from `d`, placed in its layer's file at FORMAT.md's byte (U * e + u) * S.
pub fn build(gpa: std.mem.Allocator, d: ex.manifest.Document, per: []const []const File, experts: usize, units: usize, hidden: usize, why: *config.Why) !Table {
    var t: Table = .{ .arena = .init(gpa), .layers = per.len, .experts = experts, .units = units, .hidden = hidden, .slots = &.{} };
    errdefer t.arena.deinit();
    t.slots = try t.arena.allocator().alloc(Slot, per.len * experts * 3 * units);
    for (per, 0..) |layer, l| for (0..experts) |e| for (projs) |p| for (0..units) |u| {
        const store = d.selected(l, e, @fromBackingInt(@intCast(@backingInt(p))), u) catch |err|
            return refuse(why, "manifest {s}: layer {d} expert {d} {s} unit {d}: {s}", .{ d.name, l, e, @tagName(p), u, @errorName(err) });
        const w = switch (store) {
            .trellis => |w| w,
            else => return refuse(why, "manifest {s}: layer {d} selects a native store; the Inkling 2 Mini releases store none", .{ d.name, l }),
        };
        const f = for (layer) |*x| {
            if (x.twice_k == w) break x;
        } else return refuse(why, "manifest {s}: layer {d} expert {d} selects K{d}{s}, whose width file the release does not have", .{ d.name, l, e, w / 2, if (w % 2 == 1) ".5" else "" });
        const pi = @backingInt(p);
        const at = f.start[pi] + (units * e + u) * f.stride;
        if (at + hidden * 8 * w > f.start[pi] + f.len[pi]) return refuse(why, "layer {d} K{d}: unit {d} of expert {d} lies past its {s} tensor", .{ l, w / 2, u, e, @tagName(p) });
        t.slots[((l * experts + e) * 3 + pi) * units + u] = .{ .twice_k = w, .book = f.book, .at = at };
    };
    return t;
}

/// The variant's widths through the core: a JSON manifest, or a qheal manifest whose every target this release has.
pub const Widths = struct {
    document: ex.manifest.Document,
    /// A qheal manifest's mapping, which the document's payload reads.
    healed: ?ex.manifest.File = null,

    pub fn deinit(w: *Widths, io: std.Io) void {
        if (w.healed) |*f| f.deinit(io);
    }
};

/// A JSON manifest's `name` may differ from NAME (bit225's reads bit225_kl_k23); FORMAT.md ties only qheal names.
pub fn widths(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, why: *config.Why) !Widths {
    var b: [std.fs.max_path_bytes]u8 = undefined;
    const healed = try std.fmt.bufPrint(&b, "manifests/" ++ manifest.prefix ++ "{s}.safetensors", .{name});
    if (manifest.has(io, dir, healed)) {
        try targets(a, io, dir, healed, why);
        var f = ex.manifest.File.open(gpa, io, dir, name) catch |err| return refuse(why, "{s}: {s} (FORMAT.md, manifest safetensors)", .{ healed, @errorName(err) });
        errdefer f.deinit(io);
        return .{ .document = f.document, .healed = f };
    }
    const path = try std.fmt.bufPrint(&b, "{s}/manifests/" ++ manifest.prefix ++ "{s}.json", .{ dir, name });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    const d = ex.manifest.Document.parse(a, text) catch |err| return refuse(why, "manifests/" ++ manifest.prefix ++ "{s}.json: {s} (FORMAT.md, manifests)", .{ name, @errorName(err) });
    return .{ .document = d };
}

/// FORMAT.md heals dense.Lnnn, vocab and extra tensors in dense/exlr8-*.safetensors; without dense/, refused.
fn targets(a: std.mem.Allocator, io: std.Io, dir: []const u8, rel: []const u8, why: *config.Why) !void {
    if (manifest.has(io, dir, "dense")) return;
    var file = try std.Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ dir, rel }), .{});
    defer file.close(io);
    var prefix: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &prefix, 0) != 8) return refuse(why, "{s}: not safetensors", .{rel});
    const n = ex.safetensors.headerSize(std.mem.readInt(u64, &prefix, .little), try file.length(io)) catch return refuse(why, "{s}: not safetensors", .{rel});
    const text = try a.alloc(u8, n);
    if (try file.readPositionalAll(io, text, 8) != n) return refuse(why, "{s}: not safetensors", .{rel});
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return refuse(why, "{s}: not safetensors", .{rel});
    if (root != .object) return refuse(why, "{s}: not safetensors", .{rel});
    for (root.object.keys()) |k| {
        const target: ?[]const u8 = if (std.mem.startsWith(u8, k, "dense.")) "dense/exlr8-dense-LLL" else if (std.mem.startsWith(u8, k, "vocab.")) "dense/exlr8-vocab" else if (std.mem.startsWith(u8, k, "extra.")) "dense/exlr8-extra-NAME" else null;
        if (target) |tf| return refuse(why, "{s}: {s} heals {s}.safetensors, which this release does not have; FORMAT.md (manifest safetensors) defines no other target", .{ rel, k, tf });
    }
}

/// Whether a safetensors header names `__metadata__`, read without touching its data.
fn hasMetadata(a: std.mem.Allocator, io: std.Io, path: []const u8) !bool {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var prefix: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &prefix, 0) != 8) return false;
    const n = ex.safetensors.headerSize(std.mem.readInt(u64, &prefix, .little), try file.length(io)) catch return false;
    const text = try a.alloc(u8, n);
    if (try file.readPositionalAll(io, text, 8) != n) return false;
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return false;
    return root == .object and root.object.get("__metadata__") != null;
}

/// Layer l's index and width files opened by the core; an index without FORMAT.md's metadata is refused by name.
pub fn openLayer(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, l: usize, why: *config.Why) !ex.experts.Layer {
    const rel = try std.fmt.allocPrint(a, "experts/exlr8-layer-{d:0>3}.index.safetensors", .{l});
    if (!try hasMetadata(a, io, try std.fs.path.join(a, &.{ dir, rel })))
        return refuse(why, "{s}: no __metadata__; FORMAT.md (all safetensors files) requires its format, and the index's geometry and widths", .{rel});
    return ex.experts.Layer.open(gpa, io, dir, @intCast(l)) catch |err| return refuse(why, "{s} or its width files: {s} (FORMAT.md, experts)", .{ rel, @errorName(err) });
}

/// Each width file the core opened in `layer`, from the core's own codebook selection and tensor views.
pub fn widthFiles(a: std.mem.Allocator, layer: *const ex.experts.Layer, why: *config.Why) ![]const File {
    var out: std.ArrayList(File) = .empty;
    const units = layer.shape.units();
    const experts = layer.shape.experts;
    for (1..13) |w| {
        const file = layer.files[w] orelse continue;
        var f: File = .{ .twice_k = @intCast(w), .book = undefined, .start = undefined, .len = undefined, .stride = 0 };
        for (projs, 0..) |p, pi| {
            const s = layer.selections[w][0][pi] orelse return refuse(why, "layer {d} K{d}: no {s} trellis", .{ layer.number, w / 2, @tagName(p) });
            if (s.ids != null) return refuse(why, "layer {d} K{d}: a mixed-codebook file (FORMAT.md) is not served here", .{ layer.number, w / 2 });
            if (pi > 0 and s.single.book != f.book) return refuse(why, "layer {d} K{d}: its projections name two codebooks", .{ layer.number, w / 2 });
            f.book = s.single.book;
            f.start[pi] = @intFromPtr(s.tensor.bytes.ptr) - @intFromPtr(file.map.memory.ptr);
            f.len[pi] = s.tensor.bytes.len;
        }
        f.stride = f.len[0] / (experts * units);
        try out.append(a, f);
    }
    return out.items;
}

/// Every served unit's index record against its place; with `sums`, its xxhash64 and any heal through the core.
pub fn verify(t: *const Table, layers: []const ex.experts.Layer, d: ex.manifest.Document, sums: bool, why: *config.Why) !void {
    for (layers, 0..) |*layer, l| for (0..t.experts) |e| for (projs) |p| for (0..t.units) |u| {
        const s = t.at(l, e, p, u);
        const store: ex.metadata.Store = .{ .trellis = s.twice_k };
        const en = layer.storeEntry(e, p, u, store) catch |err| return refuse(why, "experts/exlr8-layer-{d:0>3}.index.safetensors: expert {d} {s} unit {d}: {s}", .{ l, e, @tagName(p), u, @errorName(err) });
        if (en.off != s.at or en.len != t.hidden * 8 * s.twice_k)
            return refuse(why, "experts/exlr8-layer-{d:0>3}.index.safetensors: expert {d} {s} unit {d} is at {d}+{d}; FORMAT.md places it at {d}", .{ l, e, @tagName(p), u, en.off, en.len, s.at });
        if (sums) _ = layer.selected(d, e, p, u) catch |err| return refuse(why, "experts/exlr8-layer-{d:0>3}.k{d}: expert {d} {s} unit {d}: {s}", .{ l, s.twice_k / 2, e, @tagName(p), u, @errorName(err) });
    };
}

/// A release folder's experts at `name`: every layer opened by the core, every unit placed, checked and summed.
pub const Bound = struct {
    arena: std.heap.ArenaAllocator,
    widths: Widths,
    layers: []ex.experts.Layer,
    table: Table,

    pub fn deinit(b: *Bound, io: std.Io) void {
        for (b.layers) |*l| l.close(io);
        b.table.deinit();
        b.widths.deinit(io);
        b.arena.deinit();
    }
};

pub fn bind(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, c: *const config.Text, sums: bool, why: *config.Why) !Bound {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    var w = try widths(a, gpa, io, dir, name, why);
    errdefer w.deinit(io);
    const layers = try a.alloc(ex.experts.Layer, c.layers);
    var n: usize = 0;
    errdefer for (layers[0..n]) |*l| l.close(io);
    const per = try a.alloc([]const File, c.layers);
    for (layers, per, 0..) |*layer, *f, l| {
        layer.* = try openLayer(a, gpa, io, dir, l, why);
        n += 1;
        const g = layer.shape;
        if (g.hidden != c.hidden or g.experts != c.experts or g.intermediate != c.expert_inter)
            return refuse(why, "experts/exlr8-layer-{d:0>3}.index.safetensors: geometry {d}/{d}/{d} is not config.json's", .{ l, g.hidden, g.experts, g.intermediate });
        f.* = try widthFiles(a, layer, why);
    }
    var t = try build(gpa, w.document, per, c.experts, c.expert_inter / 128, c.hidden, why);
    errdefer t.deinit();
    try verify(&t, layers, w.document, sums, why);
    return .{ .arena = arena, .widths = w, .layers = layers, .table = t };
}

/// The manifest to serve: a qheal manifest `variant` names, else #6599's choice among the JSON manifests.
pub fn pick(io: std.Io, dir: []const u8, variant: ?[]const u8, buf: []u8, why: *config.Why) ![]const u8 {
    if (variant) |v| if (v.len <= buf.len and std.mem.indexOfAny(u8, v, "/\\.") == null) {
        var b: [std.fs.max_path_bytes]u8 = undefined;
        if (manifest.has(io, dir, try std.fmt.bufPrint(&b, "manifests/" ++ manifest.prefix ++ "{s}.safetensors", .{v}))) {
            @memcpy(buf[0..v.len], v);
            return buf[0..v.len];
        }
    };
    return manifest.choose(io, dir, variant, buf, why);
}

/// Why a release folder does not serve on `backend`: a named file, record or sum, else the dispatch this build lacks.
pub fn refusal(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8, backend: []const u8) ![]const u8 {
    var problem: []const u8 = "";
    var nb: [64]u8 = undefined;
    var r = bindFolder(a, gpa, io, dir, variant, &nb, &problem) catch |e| return if (problem.len > 0) problem else e;
    defer r.bound.deinit(io);
    const t = &r.bound.table;
    return std.fmt.allocPrint(a, head ++ " {s}: {d} routed units bind through the EXLR8 core ({d} K2, {d} K3, {d} K4), records and sums checked; {s} has no Inkling 2 Mini EXLR8 expert dispatch in this build", .{ r.name, t.slots.len, t.count(4), t.count(6), t.count(8), backend });
}

/// The release bound for `backend` to serve, its counts logged; else the error, `problem` saying why when it can.
pub fn serve(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8, backend: []const u8, problem: *[]const u8) !Bound {
    var nb: [64]u8 = undefined;
    const r = try bindFolder(a, gpa, io, dir, variant, &nb, problem);
    const t = &r.bound.table;
    std.log.info(head ++ " {s}: {d} routed units bind through the EXLR8 core ({d} K2, {d} K3, {d} K4), records and sums checked; {s} serves them", .{ r.name, t.slots.len, t.count(4), t.count(6), t.count(8), backend });
    return r.bound;
}

const head = "inkling2_loop EXLR8 release";

/// The folder's config, chosen variant and bound units; a refused step's reason goes to `problem`.
fn bindFolder(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8, nb: *[64]u8, problem: *[]const u8) !struct { bound: Bound, name: []const u8 } {
    var why: config.Why = .{};
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
    defer gpa.free(text);
    const c = config.parse(gpa, text, &why) catch |e| {
        problem.* = try std.fmt.allocPrint(a, head ++ ": config.json: {s} ({s})", .{ why.text(), @errorName(e) });
        return e;
    };
    const name = pick(io, dir, variant, nb, &why) catch |e| {
        problem.* = try std.fmt.allocPrint(a, head ++ ": {s}", .{if (why.len > 0) why.text() else @errorName(e)});
        return e;
    };
    const b = load(gpa, io, dir, name, &c, &why) catch |e| {
        problem.* = try std.fmt.allocPrint(a, head ++ ": {s}", .{if (why.len > 0) why.text() else @errorName(e)});
        return e;
    };
    return .{ .bound = b, .name = name };
}

/// The folder's files and non-expert tensors, #6599's header checks for a JSON manifest, then the core's bind.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, c: *const config.Config, why: *config.Why) !Bound {
    try @import("exlr8_release.zig").check(gpa, io, dir, c, why);
    var b: [std.fs.max_path_bytes]u8 = undefined;
    if (!manifest.has(io, dir, try std.fmt.bufPrint(&b, "manifests/" ++ manifest.prefix ++ "{s}.safetensors", .{name}))) {
        var s = try @import("exlr8_experts.zig").resolve(gpa, io, dir, name, c, why);
        s.deinit();
    }
    return bind(gpa, io, dir, name, &c.text, true, why);
}
