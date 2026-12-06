//! Kindling AI's EXLR8 specifications define these units; the core validates their immutable bytes and codebooks.
const std = @import("std");
const ex = @import("core").exlr8;
const cfg = @import("config.zig");
pub const Proj = ex.experts.Proj;
pub const Unit = struct { twice_k: u8, codebook: []const u8 };
pub const Source = struct {
    manifest: []const u8,
    bytes: usize,
    experts: usize,
    units: usize,
    table: []const Unit,
    owner: ?*Owner = null,
    identity: [32]u8 = @splat(0),
    /// Down's one manifest width repeats across its four stored units.
    pub fn unit(s: *const Source, layer: usize, expert: usize, proj: Proj, u: usize) Unit {
        return s.table[((layer * s.experts + expert) * 3 + @backingInt(proj)) * s.units + u];
    }
    pub fn half(s: *const Source, layer: usize, expert: usize, proj: Proj, u: usize) ex.experts.Half {
        return s.owner.?.halves[((layer * s.experts + expert) * 3 + @backingInt(proj)) * s.units + u];
    }
    pub fn signs(s: *const Source, layer: usize) struct { input: []const i8, output: []const i8 } {
        const l = &s.owner.?.layers.items[layer];
        return .{ .input = l.signs_in, .output = l.signs_out };
    }
    pub fn deinit(s: *Source) void {
        if (s.owner) |o| o.destroy();
        s.* = undefined;
    }
};
const Owner = struct {
    a: std.mem.Allocator,
    io: std.Io,
    profile: ?ex.manifest.File = null,
    layers: std.ArrayList(ex.experts.Layer) = .empty,
    halves: []ex.experts.Half = &.{},
    table: []Unit = &.{},
    fn destroy(o: *Owner) void {
        for (o.layers.items) |*l| l.close(o.io);
        o.layers.deinit(o.a);
        if (o.profile) |*p| p.deinit(o.io);
        o.a.free(o.halves);
        o.a.free(o.table);
        o.a.destroy(o);
    }
};
fn fail(p: *cfg.Problem, file: []const u8, err: anyerror) error{UnsupportedQwen4} {
    var b: [384]u8 = undefined;
    return p.reject(std.fmt.bufPrint(&b, "EXLR8 {s}: {s}; see FORMAT.md expert units and release card", .{ file, @errorName(err) }) catch file);
}
/// A null variant prefers a supported JSON profile when the release also ships packed profiles.
pub fn profile(a: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8, p: *cfg.Problem) ![]u8 {
    if (variant) |v| {
        if (v.len == 0 or v.len > 100 or std.mem.indexOfAny(u8, v, "/\\\x00") != null or std.mem.eql(u8, v, ".") or std.mem.eql(u8, v, ".."))
            return fail(p, v, error.BadExlr8ProfileName);
        var b: [256]u8 = undefined;
        for ([_][]const u8{ "json", "safetensors" }) |ext| {
            const rel = try std.fmt.bufPrint(&b, "manifests/exlr8-manifest-{s}.{s}", .{ v, ext });
            if (exists(io, dir, rel)) return a.dupe(u8, v);
        }
        return fail(p, v, error.UnknownExlr8Profile);
    }
    if (exists(io, dir, "manifests/exlr8-manifest-k4.safetensors")) {
        for ([_][]const u8{ "k3", "k2" }) |name| {
            var b: [128]u8 = undefined;
            const rel = try std.fmt.bufPrint(&b, "manifests/exlr8-manifest-{s}.json", .{name});
            if (exists(io, dir, rel)) return a.dupe(u8, name);
        }
        return p.reject("EXLR8 packed K4 default is unsupported; select a supported JSON profile with --variant");
    }
    const path = try std.fs.path.join(a, &.{ dir, "manifests" });
    defer a.free(path);
    var d = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |e| return fail(p, "manifests", e);
    defer d.close(io);
    var name: ?[]u8 = null;
    errdefer if (name) |n| a.free(n);
    var it = d.iterate();
    while (try it.next(io)) |item| {
        const prefix = "exlr8-manifest-";
        const suffix = ".json";
        if (!std.mem.startsWith(u8, item.name, prefix) or !std.mem.endsWith(u8, item.name, suffix)) continue;
        if (name != null) return p.reject("EXLR8 manifests: --variant is required by the multi-manifest release card");
        name = try a.dupe(u8, item.name[prefix.len .. item.name.len - suffix.len]);
    }
    return name orelse p.reject("EXLR8 manifests: no documented profile file");
}
fn exists(io: std.Io, dir: []const u8, rel: []const u8) bool {
    var b: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&b, "{s}/{s}", .{ dir, rel }) catch return false;
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

/// FORMAT.md's Manifest safetensors permits vectors and matrix side data, not full BF16 weight replacements.
pub fn checkPacked(a: std.mem.Allocator, io: std.Io, dir: []const u8, rel: []const u8, p: *cfg.Problem) !void {
    const path = try std.fs.path.join(a, &.{ dir, rel });
    defer a.free(path);
    var head = @import("core").safetensors.Metadata.read(a, io, path) catch |e| return fail(p, rel, e);
    defer head.deinit();
    for (head.names.keys(), head.names.values()) |name, entry| {
        if (!std.mem.startsWith(u8, name, "dense.") or entry.rank < 2 or !std.mem.endsWith(u8, name, ".weight")) continue;
        var b: [384]u8 = undefined;
        return p.reject(try std.fmt.bufPrint(&b, "EXLR8 {s}: {s}; full matrix overrides are undefined in FORMAT.md Manifest safetensors", .{ rel, name }));
    }
}
fn hash(a: std.mem.Allocator, io: std.Io, dir: []const u8, rel: []const u8, p: *cfg.Problem) !void {
    const ok = ex.release.checkFile(a, io, dir, rel) catch |e| return fail(p, rel, e);
    if (!ok) return fail(p, rel, error.Exlr8FileDigestMismatch);
}
pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8, c: *const cfg.Config, p: *cfg.Problem) !Source {
    if (c.layers != 40 or c.hidden != 2048 or c.intermediate != 512 or c.experts != 256 or c.top_k != 8)
        return p.reject("EXLR8 expert geometry: release card requires L40/H2048/I512/E256/top8");
    const selected = try profile(a, io, dir, variant, p);
    defer a.free(selected);
    const o = try a.create(Owner);
    o.* = .{ .a = a, .io = io };
    errdefer o.destroy();
    var manifest_name: [160]u8 = undefined;
    const is_packed = blk: {
        const name = try std.fmt.bufPrint(&manifest_name, "manifests/exlr8-manifest-{s}.safetensors", .{selected});
        break :blk exists(io, dir, name);
    };
    const manifest_file = try std.fmt.bufPrint(&manifest_name, "manifests/exlr8-manifest-{s}.{s}", .{ selected, if (is_packed) "safetensors" else "json" });
    if (is_packed) try checkPacked(a, io, dir, manifest_file, p);
    o.profile = ex.manifest.File.open(a, io, dir, selected) catch |e| return fail(p, manifest_file, e);
    const doc = o.profile.?.document;
    validateProfile(doc, c) catch |e| return fail(p, manifest_file, e);
    const count = c.layers * c.experts * 3 * 4;
    o.halves = try a.alloc(ex.experts.Half, count);
    o.table = try a.alloc(Unit, count);
    try o.layers.ensureTotalCapacity(a, c.layers);
    var device_bytes: usize = 0;
    var identity = std.crypto.hash.sha2.Sha256.init(.{});
    identity.update("qwen4-exlr8-units-v1\x00");
    for (0..c.layers) |layer| {
        const mask = selectedStores(doc, layer, c.experts, 4) catch |e| return fail(p, "manifest expert selection", e);
        const loaded = try openLayer(a, io, dir, layer, c, p, mask);
        o.layers.appendAssumeCapacity(loaded);
        const l = &o.layers.items[layer];
        identity.update(l.index.map.memory);
        for (0..c.experts) |expert| for ([_]Proj{ .gate, .up, .down }) |proj| for (0..4) |u| {
            const at = ((layer * c.experts + expert) * 3 + @backingInt(proj)) * 4 + u;
            const got = try checkedUnit(l, doc, layer, expert, proj, u, p);
            var h = got;
            h.base_verified = true;
            o.halves[at] = h;
            o.table[at] = .{ .twice_k = (try h.spec()).halves, .codebook = @tagName(h.book) };
            device_bytes = try std.math.add(usize, device_bytes, h.trellis.len);
        };
    }
    // Side vectors, duplicated down input scales, bases, descriptors, alignment and bounded execution scratch.
    device_bytes = try std.math.add(usize, device_bytes, c.layers * (c.experts * (3 * 4 * (128 + c.hidden / 128) * 2 + c.intermediate * 2 + 3 * 4 * (c.hidden / 128) * 8 + 1536) + 2 * c.hidden + 4096) + 4 * 1024 * 1024);
    identity.update(&selectionIdentity(o.table));
    return .{ .manifest = doc.name, .bytes = device_bytes, .experts = c.experts, .units = 4, .table = o.table, .owner = o, .identity = identity.finalResult() };
}
pub fn selectedStores(doc: ex.manifest.Document, layer: usize, experts: usize, units: usize) ![15]bool {
    var out: [15]bool = @splat(false);
    for (0..experts) |e| for ([_]Proj{ .gate, .up, .down }) |proj| for (0..units) |u| {
        const s = try doc.selected(layer, e, switch (proj) {
            .gate => .gate,
            .up => .up,
            .down => .down,
        }, u);
        if (s != .trellis) return error.UndocumentedQwen4ExpertStore;
        out[s.trellis] = true;
    };
    return out;
}

pub fn openLayer(a: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize, c: *const cfg.Config, p: *cfg.Problem, mask: [15]bool) !ex.experts.Layer {
    var label: [128]u8 = undefined;
    const index = try std.fmt.bufPrint(&label, "experts/exlr8-layer-{d:0>3}.index.safetensors", .{layer});
    try hash(a, io, dir, index, p);
    var l = ex.experts.Layer.openSelected(a, io, dir, @intCast(layer), mask) catch |e| return fail(p, index, e);
    errdefer l.close(io);
    if (l.view.meta.get("layer")) |value| if ((std.fmt.parseInt(usize, ex.metadata.string(value) catch return fail(p, index, error.BadExlr8Layer), 10) catch return fail(p, index, error.BadExlr8Layer)) != layer) return fail(p, index, error.BadExlr8Layer);
    if (l.shape.hidden != c.hidden or l.shape.intermediate != c.intermediate or l.shape.experts != c.experts or l.shape.units() != 4 or l.projections != 3)
        return fail(p, index, error.BadExlr8Geometry);
    for (1..15) |slot| if (mask[slot]) {
        var width: [16]u8 = undefined;
        const store: ex.metadata.Store = .{ .trellis = @intCast(slot) };
        const rel = try std.fmt.bufPrint(&label, "experts/exlr8-layer-{d:0>3}.{s}.safetensors", .{ layer, try store.name(&width) });
        try hash(a, io, dir, rel, p);
    };
    return l;
}
pub fn checkedUnit(l: *const ex.experts.Layer, doc: ex.manifest.Document, layer: usize, expert: usize, proj: Proj, u: usize, p: *cfg.Problem) !ex.experts.Half {
    var label: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&label, "experts/exlr8-layer-{d:0>3}.index.safetensors expert {d} {s} unit {d}", .{ layer, expert, @tagName(proj), u });
    const got = l.selected(doc, expert, proj, u) catch |e| return fail(p, name, e);
    if (got != .trellis) return fail(p, name, error.UndocumentedQwen4ExpertStore);
    if (doc.root.get("requires")) |requirements| {
        const required = try ex.metadata.object(requirements);
        const entries = try ex.metadata.array(required.get("trellis"));
        var width: [16]u8 = undefined;
        var text: [64]u8 = undefined;
        const store: ex.metadata.Store = .{ .trellis = (try got.trellis.spec()).halves };
        const want = try std.fmt.bufPrint(&text, "{s} {s}", .{ try store.name(&width), got.trellis.book.name() });
        for (entries) |entry| {
            if (std.mem.eql(u8, try ex.metadata.string(entry), want)) break;
        } else return fail(p, name, error.Exlr8RequirementMismatch);
    }
    return got.trellis;
}

/// Scalar v2 and explicit v4 tables must describe exactly this release's routed units.
pub fn validateProfile(doc: ex.manifest.Document, c: *const cfg.Config) !void {
    if (doc.payload != null or doc.dense != null or doc.layers.count() != c.layers) return error.BadExlr8Layer;
    for ([_][]const u8{ "hidden_size", "moe_intermediate_size", "nh", "num_experts" }, [_]usize{ c.hidden, c.intermediate, 4, c.experts }) |key, want| if (doc.root.get(key)) |v| {
        if (v != .integer or v.integer != want) return error.BadExlr8Geometry;
    };
    for (0..c.layers) |l| {
        var key: [16]u8 = undefined;
        const row = try ex.metadata.object(doc.layers.get(try std.fmt.bufPrint(&key, "{d}", .{l})));
        for ([_][]const u8{ "gate", "up", "down" }) |proj| {
            const v = row.get(proj) orelse return error.MissingExlr8Projection;
            if (v != .array) continue;
            if (v.array.items.len != c.experts) return error.BadExlr8Expert;
            if (!std.mem.eql(u8, proj, "down")) for (v.array.items) |units| {
                if (units != .array or units.array.items.len != 4) return error.BadExlr8Unit;
            };
        }
    }
}

/// The resolved per-unit widths and books distinguish different tables choosing the same set of shard files.
pub fn selectionIdentity(table: []const Unit) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (table) |u| {
        h.update(&.{u.twice_k});
        h.update(u.codebook);
        h.update("\x00");
    }
    return h.finalResult();
}
