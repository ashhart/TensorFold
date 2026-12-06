//! An EXLR8 release's routed experts through the one interface the EXLR8 core fills: units, widths, files.
const std = @import("std");
const st = @import("core").safetensors;
const config = @import("config.zig");
const manifest = @import("exlr8_manifest.zig");

pub const Proj = enum(u2) { gate, up, down };

/// One width a layer stores: its file, the codebook its trellis names carry, and the bytes between units.
pub const Width = struct { twice_k: u8, file: []const u8, codebook: []const u8, stride: usize };

/// One MoE layer: its index file and each width the manifest selects there, ascending.
pub const Layer = struct { index: []const u8, widths: []const Width };

/// What the core is given: the variant's manifest, each unit's width, and each layer's files.
pub const Source = struct {
    arena: std.heap.ArenaAllocator,
    variant: []const u8,
    manifest: manifest.Manifest,
    hidden: usize,
    layers: []const Layer,

    /// Twice K of unit u of an expert's projection (K4.5 is 9).
    pub fn unit(s: *const Source, l: usize, expert: usize, proj: Proj, u: usize) u8 {
        return s.manifest.at(l, expert, @backingInt(proj), u);
    }

    /// The layer's file for a width, by twice K.
    pub fn width(s: *const Source, l: usize, twice_k: u8) ?*const Width {
        for (s.layers[l].widths) |*w| if (w.twice_k == twice_k) return w;
        return null;
    }

    /// Trellis bytes of every selected unit: B = H * 16 * K each.
    pub fn bytes(s: *const Source) usize {
        var sum: usize = 0;
        for (s.manifest.twice) |w| sum += s.hidden * 8 * w;
        return sum;
    }

    pub fn deinit(s: *Source) void {
        s.manifest.deinit();
        s.arena.deinit();
        s.* = undefined;
    }
};

/// A release folder at load: its files and non-expert tensors checked, then the experts, which refuse until the core.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8, c: *const config.Config, why: *config.Why) !Source {
    try @import("exlr8_release.zig").check(gpa, io, dir, c, why);
    return open(gpa, io, dir, variant, c, why);
}

/// Why a release folder does not serve here, as text in `a`: a named file or tensor, else the missing expert decode.
pub fn refusal(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8) ![]const u8 {
    var why: config.Why = .{};
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
    defer gpa.free(text);
    const c = config.parse(gpa, text, &why) catch |e| return std.fmt.allocPrint(a, "inkling2_loop EXLR8 release: config.json: {s} ({s})", .{ why.text(), @errorName(e) });
    var s = load(gpa, io, dir, variant, &c, &why) catch |e| return std.fmt.allocPrint(a, "inkling2_loop EXLR8 release: {s}", .{if (why.len > 0) why.text() else @errorName(e)});
    s.deinit();
    return "inkling2_loop EXLR8 release: no engine decodes its experts here";
}

/// The experts at `variant` (null: the card's default); refused, naming the missing feature, until the core lands.
pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8, c: *const config.Config, why: *config.Why) !Source {
    var s = try resolve(gpa, io, dir, variant, c, why);
    defer s.deinit();
    why.set("EXLR8 {s} expert decode is not in this build", .{s.layers[0].widths[0].codebook});
    return error.Exlr8ExpertDecode;
}

fn refuse(why: *config.Why, comptime fmt: []const u8, args: anytype) error{Exlr8Experts} {
    why.set(fmt, args);
    return error.Exlr8Experts;
}

/// The variant's manifest and every file it selects, from headers alone: no expert byte is read.
pub fn resolve(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8, c: *const config.Config, why: *config.Why) !Source {
    var nb: [64]u8 = undefined;
    const name = try manifest.choose(io, dir, variant, &nb, why);
    var m = try manifest.loadManifest(gpa, io, dir, name, &c.text, why);
    errdefer m.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const h: usize = c.text.hidden;
    if (h % 128 != 0) return refuse(why, "hidden size {d} is not whole 128-channel blocks", .{h});
    const layers = try a.alloc(Layer, m.layers);
    for (layers, 0..) |*out, l| out.* = try layer(a, io, dir, l, &m, h, why);
    return .{ .arena = arena, .variant = try a.dupe(u8, name), .manifest = m, .hidden = h, .layers = layers };
}

/// Layer l's index and the width files its units select, checked against FORMAT.md from their headers.
pub fn layer(a: std.mem.Allocator, io: std.Io, dir: []const u8, l: usize, m: *const manifest.Manifest, h: usize, why: *config.Why) !Layer {
    var used: [13]bool = @splat(false);
    const per = m.experts * 3 * m.units;
    for (m.twice[l * per ..][0..per]) |w| used[w] = true;
    const index = try std.fmt.allocPrint(a, "experts/exlr8-layer-{d:0>3}.index.safetensors", .{l});
    try indexNames((try head(a, io, dir, index, why)).names, index, &used, m, h, why);
    var widths: std.ArrayList(Width) = .empty;
    for (used, 0..) |on, w| if (on) try widths.append(a, try trellis(a, io, dir, l, @intCast(w), m, h, why));
    return .{ .index = index, .widths = widths.items };
}

const Head = struct { names: st.Header, meta: ?std.json.ObjectMap };

/// A safetensors file's header and `__metadata__`, read without touching its data.
fn head(a: std.mem.Allocator, io: std.Io, dir: []const u8, rel: []const u8, why: *config.Why) !Head {
    const path = try std.fs.path.join(a, &.{ dir, rel });
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch |e| return if (e == error.FileNotFound) refuse(why, "{s}: missing", .{rel}) else e;
    defer file.close(io);
    const size = try file.length(io);
    var prefix: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &prefix, 0) != prefix.len) return refuse(why, "{s}: not safetensors", .{rel});
    const n = st.headerSize(std.mem.readInt(u64, &prefix, .little), size) catch return refuse(why, "{s}: not safetensors", .{rel});
    const text = try a.alloc(u8, n);
    if (try file.readPositionalAll(io, text, 8) != n) return refuse(why, "{s}: not safetensors", .{rel});
    const names = st.parseHeader(a, text, @intCast(size - 8 - n)) catch return refuse(why, "{s}: not safetensors", .{rel});
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return refuse(why, "{s}: not safetensors", .{rel});
    if (root != .object) return refuse(why, "{s}: not safetensors", .{rel});
    const meta = if (root.object.get("__metadata__")) |v| (if (v == .object) v.object else null) else null;
    return .{ .names = names, .meta = meta };
}

/// FORMAT.md's index block per stored width, side vectors and errors included.
const fields = [_][]const u8{ "index", "checksum", "gate.su_block", "up.su_block", "down.sv_block", "gate.svh", "up.svh", "down.suh", "err_gate", "err_up", "err_down" };

/// Every index tensor is one FORMAT.md's index table names; each selected width's block has the layer's shapes.
fn indexNames(names: st.Header, rel: []const u8, used: *const [13]bool, m: *const manifest.Manifest, h: usize, why: *config.Why) !void {
    for (names.keys(), names.values()) |k, e| {
        if (std.mem.eql(u8, k, "signs.in") or std.mem.eql(u8, k, "signs.out") or std.mem.eql(u8, k, "heldout_tokens")) continue;
        if (std.mem.startsWith(u8, k, "__pad.") and e.dtype == .u8 and e.rank == 1) continue;
        if (std.mem.startsWith(u8, k, "shared.")) return refuse(why, "{s}: {s}: Inkling 2 Mini has no shared expert", .{ rel, k });
        const dot = std.mem.indexOfScalar(u8, k, '.') orelse return refuse(why, "{s}: {s} is not in FORMAT.md's index table", .{ rel, k });
        if (manifest.widthTag(k[0..dot]) == null) return refuse(why, "{s}: {s} is not in FORMAT.md's index table", .{ rel, k });
        for (fields) |f| {
            if (std.mem.eql(u8, k[dot + 1 ..], f)) break;
        } else return refuse(why, "{s}: {s} is not in FORMAT.md's index table", .{ rel, k });
    }
    const e = m.experts;
    const u = m.units;
    try shaped(names, rel, "signs.in", .i8, &.{h}, why);
    try shaped(names, rel, "signs.out", .i8, &.{h}, why);
    for (used, 0..) |on, w| if (on) {
        var tb: [8]u8 = undefined;
        const tag = tagOf(&tb, @intCast(w));
        const want = [_]struct { []const u8, st.DType, []const usize }{
            .{ "index", .i64, &.{ e, 3, u, 2 } },         .{ "checksum", .u64, &.{ e, 3, u } },
            .{ "gate.su_block", .f16, &.{ e, h / 128 } }, .{ "up.su_block", .f16, &.{ e, h / 128 } },
            .{ "down.sv_block", .f16, &.{ e, h / 128 } }, .{ "gate.svh", .f16, &.{ e, u * 128 } },
            .{ "up.svh", .f16, &.{ e, u * 128 } },        .{ "down.suh", .f16, &.{ e, u * 128 } },
        };
        for (want) |x| {
            var nb: [48]u8 = undefined;
            try shaped(names, rel, try std.fmt.bufPrint(&nb, "{s}.{s}", .{ tag, x[0] }), x[1], x[2], why);
        }
    };
}

fn shaped(names: st.Header, rel: []const u8, name: []const u8, dtype: st.DType, dims: []const usize, why: *config.Why) !void {
    const e = names.get(name) orelse return refuse(why, "{s}: no {s}", .{ rel, name });
    var ok = e.dtype == dtype and e.rank == dims.len;
    if (ok) for (dims, e.shape[0..e.rank]) |want, got| {
        ok = ok and want == got;
    };
    if (!ok) return refuse(why, "{s}: {s} is not the layer's dtype and shape", .{ rel, name });
}

/// A width name from twice K: k2, k4p5.
fn tagOf(buf: *[8]u8, twice_k: u8) []const u8 {
    return if (twice_k % 2 == 0)
        std.fmt.bufPrint(buf, "k{d}", .{twice_k / 2}) catch unreachable
    else
        std.fmt.bufPrint(buf, "k{d}p5", .{twice_k / 2}) catch unreachable;
}

/// FORMAT.md's single codebooks; `mix` files and any other suffix are refused by name.
const codebooks = [_][]const u8{ "mul1", "pmcgx", "pmul1x", "mcg-f16", "mul1-f16", "pmcgx-f16", "pmul1x-f16" };

/// The width file of layer l: exlr8-v2, three trellis tensors of one codebook, E * U units of S bytes each.
fn trellis(a: std.mem.Allocator, io: std.Io, dir: []const u8, l: usize, w: u8, m: *const manifest.Manifest, h: usize, why: *config.Why) !Width {
    var tb: [8]u8 = undefined;
    const tag = tagOf(&tb, w);
    const rel = try std.fmt.allocPrint(a, "experts/exlr8-layer-{d:0>3}.{s}.safetensors", .{ l, tag });
    const f = try head(a, io, dir, rel, why);
    const meta = f.meta orelse return refuse(why, "{s}: no __metadata__ (FORMAT.md: every file has format)", .{rel});
    const format = if (meta.get("format")) |v| (if (v == .string) v.string else "") else "";
    if (!std.mem.eql(u8, format, "exlr8-v2")) return refuse(why, "{s}: format {s}; this reader takes exlr8-v2 files", .{ rel, format });
    if (meta.get("k")) |v| if (!halfText(v, w)) return refuse(why, "{s}: metadata k does not match its name", .{rel});
    const padded = if (meta.get("pad_halves")) |v| v == .string and std.mem.eql(u8, v.string, "true") else false;
    const b = h * 8 * w;
    const stride = if (padded) std.mem.alignForward(usize, b, 65536) else b;
    var book: ?[]const u8 = null;
    for (f.names.keys(), f.names.values()) |k, e| {
        if (std.mem.startsWith(u8, k, "__pad.") and e.dtype == .u8 and e.rank == 1) continue;
        var named: ?[]const u8 = null;
        for ([_][]const u8{ "trellis.gate", "trellis.up", "trellis.down" }) |p| if (std.mem.startsWith(u8, k, p)) {
            const rest = k[p.len..];
            if (rest.len == 0) named = "mcg" else if (rest[0] == '.') named = rest[1..];
        };
        const cb = named orelse return refuse(why, "{s}: {s} is not in FORMAT.md's width file table", .{ rel, k });
        if (std.mem.eql(u8, cb, "mix")) return refuse(why, "{s}: mixed codebooks (FORMAT.md) are not served here", .{rel});
        var known = std.mem.eql(u8, cb, "mcg");
        for (codebooks) |n| known = known or std.mem.eql(u8, cb, n);
        if (!known) return refuse(why, "{s}: {s}: a codebook FORMAT.md does not define", .{ rel, k });
        if (book) |prev| if (!std.mem.eql(u8, prev, cb)) return refuse(why, "{s}: its projections name two codebooks", .{rel});
        book = cb;
        if (e.dtype != .u8 or e.rank != 1 or e.shape[0] != m.experts * m.units * stride) return refuse(why, "{s}: {s} is not {d} units of {d} bytes", .{ rel, k, m.experts * m.units, stride });
    }
    const cb = book orelse return refuse(why, "{s}: no trellis tensors", .{rel});
    for ([_][]const u8{ "gate", "up", "down" }) |p| {
        const full = if (std.mem.eql(u8, cb, "mcg")) try std.fmt.allocPrint(a, "trellis.{s}", .{p}) else try std.fmt.allocPrint(a, "trellis.{s}.{s}", .{ p, cb });
        if (!f.names.contains(full)) return refuse(why, "{s}: no {s}", .{ rel, full });
    }
    const pair = std.mem.startsWith(u8, cb, "pmcgx") or std.mem.startsWith(u8, cb, "pmul1x");
    if (w % 2 == 1 and !pair) return refuse(why, "{s}: a half width needs a pair codebook (FORMAT.md, widths)", .{rel});
    if (w > 10 and !std.mem.endsWith(u8, cb, "-f16")) return refuse(why, "{s}: a width above K5 needs an -f16 codebook (FORMAT.md, widths)", .{rel});
    return .{ .twice_k = w, .file = rel, .codebook = cb, .stride = stride };
}

/// Metadata k as FORMAT.md writes it: a decimal such as `4` or `4.5`.
fn halfText(v: std.json.Value, w: u8) bool {
    if (v != .string) return false;
    var b: [8]u8 = undefined;
    const want = if (w % 2 == 0) std.fmt.bufPrint(&b, "{d}", .{w / 2}) catch return false else std.fmt.bufPrint(&b, "{d}.5", .{w / 2}) catch return false;
    return std.mem.eql(u8, v.string, want);
}
