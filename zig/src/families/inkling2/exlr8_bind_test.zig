//! The EXLR8 core binds Inkling 2 Mini's routed experts: written layers with real records and sums, and each refusal.
const std = @import("std");
const t = std.testing;
const ex = @import("core").exlr8;
const config = @import("config.zig");
const bind = @import("exlr8_bind.zig");
const fixture = @import("exlr8_fixture.zig");
const a = t.allocator;

pub const Geo = struct { hidden: usize, units: usize, experts: usize, layers: usize };

pub const codebook = "pmcgx V2 L20 0xCBAC1FED/0xBCA14C51, every value rounded to E4M3 inside the search";

fn geometry(mem: std.mem.Allocator, g: Geo, l: usize) ![]const u8 {
    return std.fmt.allocPrint(mem, "\"model\":\"Inkling2LoopForConditionalGeneration\",\"hidden_size\":\"{d}\",\"moe_intermediate_size\":\"{d}\",\"n_routed_experts\":\"{d}\",\"num_hidden_layers\":\"{d}\",\"first_moe_layer\":\"0\",\"layer\":\"{d}\"", .{ g.hidden, g.units * 128, g.experts, g.layers, l });
}

fn dims(mem: std.mem.Allocator, d: []const usize) ![]const usize {
    return mem.dupe(usize, d);
}

/// Layer l as FORMAT.md writes it: a pmcgx width file per K in `ks`; the index has blocks for every `listed` width.
pub fn writeLayer(tmp: t.TmpDir, mem: std.mem.Allocator, root: []const u8, g: Geo, l: usize, ks: []const u8, listed: []const u8, meta: bool) !void {
    const h = g.hidden;
    const u = g.units;
    const e = g.experts;
    var index: std.ArrayList(fixture.Item) = .empty;
    const signs = try mem.alloc(u8, 2 * h);
    for (signs, 0..) |*s, i| s.* = if (i % 3 == 0) 0xFF else 1;
    try index.append(mem, .{ .name = "signs.in", .dtype = "I8", .shape = try dims(mem, &.{h}), .bytes = signs[0..h] });
    try index.append(mem, .{ .name = "signs.out", .dtype = "I8", .shape = try dims(mem, &.{h}), .bytes = signs[h..] });
    var lw = std.mem.tokenizeScalar(u8, listed, ',');
    while (lw.next()) |kt| {
        const k = try std.fmt.parseInt(u8, kt, 10);
        const bytes = h * 16 * k;
        const records = try mem.alloc(i64, e * 3 * u * 2);
        const sums = try mem.alloc(u64, e * 3 * u);
        const chan = try mem.alloc(f16, 3 * e * u * 128);
        const block = try mem.alloc(f16, 3 * e * (h / 128));
        for (chan, 0..) |*v, i| v.* = 1.0 + @as(f16, @floatFromInt((i * 7 + k) % 16)) / 32.0;
        for (block, 0..) |*v, i| v.* = 0.5 + @as(f16, @floatFromInt(i % 4)) / 8.0;
        @memset(records, 0);
        @memset(sums, 0);
        if (std.mem.indexOfScalar(u8, ks, k) != null) {
            var w: [3]fixture.Item = undefined;
            for (&w, [_][]const u8{ "gate", "up", "down" }, 0..) |*x, p, pi| {
                const data = try mem.alloc(u8, e * u * bytes);
                for (data, 0..) |*d, i| d.* = @truncate(i *% 131 +% pi * 17 +% k * 7 +% l * 3);
                x.* = .{ .name = try std.fmt.allocPrint(mem, "trellis.{s}.pmcgx", .{p}), .dtype = "U8", .shape = try dims(mem, &.{e * u * bytes}), .bytes = data };
            }
            const wm = try std.fmt.allocPrint(mem, "{{\"format\":\"exlr8-v2\",\"contents\":\"trellis\",{s},\"codebook\":\"{s}\",\"k\":\"{d}\",\"pad_halves\":\"false\"}}", .{ try geometry(mem, g, l), codebook, k });
            const image = try fixture.image(mem, &w, wm);
            const start = 8 + std.mem.readInt(u64, image[0..8], .little);
            try fixture.write(tmp, try std.fmt.allocPrint(mem, "{s}/experts/exlr8-layer-{d:0>3}.k{d}.safetensors", .{ root, l, k }), image);
            for (0..e) |x| for (0..3) |p| for (0..u) |y| {
                const at = (x * 3 + p) * u + y;
                const off = start + p * e * u * bytes + (u * x + y) * bytes;
                records[at * 2] = @intCast(off);
                records[at * 2 + 1] = @intCast(bytes);
                var hs = ex.xxhash64.Hasher.init(0);
                hs.update(image[off..][0..bytes]);
                hs.update(std.mem.sliceAsBytes(chan[(p * e + x) * u * 128 + y * 128 ..][0..128]));
                hs.update(std.mem.sliceAsBytes(block[(p * e + x) * (h / 128) ..][0 .. h / 128]));
                sums[at] = hs.final();
            };
        }
        const tables = [_]struct { []const u8, []const u8, []const usize, []const u8 }{
            .{ "index", "I64", &.{ e, 3, u, 2 }, std.mem.sliceAsBytes(records) },
            .{ "checksum", "U64", &.{ e, 3, u }, std.mem.sliceAsBytes(sums) },
            .{ "gate.svh", "F16", &.{ e, u * 128 }, std.mem.sliceAsBytes(chan[0 .. e * u * 128]) },
            .{ "up.svh", "F16", &.{ e, u * 128 }, std.mem.sliceAsBytes(chan[e * u * 128 ..][0 .. e * u * 128]) },
            .{ "down.suh", "F16", &.{ e, u * 128 }, std.mem.sliceAsBytes(chan[2 * e * u * 128 ..]) },
            .{ "gate.su_block", "F16", &.{ e, h / 128 }, std.mem.sliceAsBytes(block[0 .. e * h / 128]) },
            .{ "up.su_block", "F16", &.{ e, h / 128 }, std.mem.sliceAsBytes(block[e * h / 128 ..][0 .. e * h / 128]) },
            .{ "down.sv_block", "F16", &.{ e, h / 128 }, std.mem.sliceAsBytes(block[2 * e * h / 128 ..]) },
        };
        for (tables) |x| try index.append(mem, .{ .name = try std.fmt.allocPrint(mem, "k{d}.{s}", .{ k, x[0] }), .dtype = x[1], .shape = try dims(mem, x[2]), .bytes = x[3] });
    }
    const im = try std.fmt.allocPrint(mem, "{{\"format\":\"exlr8-v2\",\"contents\":\"index\",{s},\"widths\":\"{s}\",\"shared_widths\":\"\"}}", .{ try geometry(mem, g, l), listed });
    try fixture.write(tmp, try std.fmt.allocPrint(mem, "{s}/experts/exlr8-layer-{d:0>3}.index.safetensors", .{ root, l }), try fixture.image(mem, index.items, if (meta) im else null));
}

/// A folder of `g.layers` layers, K2 and K3 stored, with one manifest per entry of `manifests` (name, digits).
pub fn folder(tmp: t.TmpDir, mem: std.mem.Allocator, root: []const u8, g: Geo, manifests: []const [2][]const u8) ![]const u8 {
    try tmp.dir.createDirPath(t.io, try std.fmt.allocPrint(mem, "{s}/experts", .{root}));
    try tmp.dir.createDirPath(t.io, try std.fmt.allocPrint(mem, "{s}/manifests", .{root}));
    for (0..g.layers) |l| try writeLayer(tmp, mem, root, g, l, &.{ 2, 3 }, "2,3,4", true);
    for (manifests) |m| try fixture.write(tmp, try std.fmt.allocPrint(mem, "{s}/manifests/exlr8-manifest-{s}.json", .{ root, m[0] }), try fixture.manifest(mem, m[0], "", g.experts, g.units, m[1]));
    return std.fmt.allocPrint(mem, "{s}/{s}", .{ try tmp.dir.realPathFileAlloc(t.io, ".", mem), root });
}

pub fn text(g: Geo) !config.Text {
    var why: config.Why = .{};
    var c = try config.parse(a, @import("config_test.zig").mini, &why);
    c.text.layers = @intCast(g.layers);
    c.text.hidden = @intCast(g.hidden);
    c.text.experts = @intCast(g.experts);
    c.text.expert_inter = @intCast(g.units * 128);
    return c.text;
}

test "Inkling 2 EXLR8 bind: at Mini's hidden 2304 and 9 units, every unit binds through the core, records and sums checked" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const g: Geo = .{ .hidden = 2304, .units = 9, .experts = 2, .layers = 2 };
    const dir = try folder(tmp, mem, "r", g, &.{.{ "mix", "2332" }});
    const c = try text(g);
    var why: config.Why = .{};
    var b = bind.bind(a, t.io, dir, "mix", &c, true, &why) catch |e| {
        std.debug.print("{s}\n", .{why.text()});
        return e;
    };
    defer b.deinit(t.io);
    const tb = &b.table;
    try t.expectEqual(@as(usize, 2 * 2 * 3 * 9), tb.slots.len);
    try t.expectEqual(@as(usize, 54), tb.count(4));
    try t.expectEqual(@as(usize, 54), tb.count(6));
    try t.expectEqual(@as(usize, 54 * 2304 * 16 * 2 + 54 * 2304 * 16 * 3), tb.bytes());
    try t.expectEqual(@as(u8, 6), tb.at(0, 1, .down, 8).twice_k);
    try t.expectEqual(@as(u8, 6), tb.at(1, 0, .gate, 0).twice_k);
    try t.expectEqual(bind.Book.pmcgx, tb.at(1, 1, .up, 4).book);
    // The core decodes a unit at Mini's geometry: gate (2304 x 128 in HF orientation) and down, from the bound slot.
    for ([_]bind.Proj{ .gate, .down }) |p| {
        const unit = try b.layers[1].selected(b.widths.document, 0, p, 8);
        const out = try mem.alloc(f32, 2304 * 128);
        try ex.experts.decodeUnit(a, unit, out);
        var nonzero: usize = 0;
        for (out) |v| {
            try t.expect(std.math.isFinite(v));
            nonzero += @intFromBool(v != 0);
        }
        try t.expect(nonzero > out.len / 2);
    }
}

fn expectRefusal(dir: []const u8, name: []const u8, c: *const config.Text, sums: bool, want: []const u8) !void {
    var why: config.Why = .{};
    try t.expectError(error.Exlr8Bind, bind.bind(a, t.io, dir, name, c, sums, &why));
    try t.expectEqualStrings(want, why.text());
}

test "Inkling 2 EXLR8 bind: a changed byte, a moved record, an index without metadata and a missing width are refused by name" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const g: Geo = .{ .hidden = 256, .units = 2, .experts = 4, .layers = 1 };
    const c = try text(g);
    const dir = try folder(tmp, mem, "r", g, &.{ .{ "mix", "2323" }, .{ "k3", "3333" } });
    var why: config.Why = .{};
    var ok = try bind.bind(a, t.io, dir, "mix", &c, true, &why);
    ok.deinit(t.io);
    // One trellis byte of expert 1's K3 gate unit 0: the record still places it, the core's xxhash64 does not match.
    const k3 = try std.fmt.allocPrint(mem, "{s}/experts/exlr8-layer-000.k3.safetensors", .{dir});
    var image = try std.Io.Dir.cwd().readFileAlloc(t.io, k3, mem, .unlimited);
    const start = 8 + std.mem.readInt(u64, image[0..8], .little);
    image[start + 2 * 256 * 16 * 3] ^= 1;
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = k3, .data = image });
    try expectRefusal(dir, "mix", &c, true, "experts/exlr8-layer-000.k3: expert 1 gate unit 0: Exlr8ChecksumMismatch");
    var records = try bind.bind(a, t.io, dir, "mix", &c, false, &why);
    records.deinit(t.io);
    // A record one stride off FORMAT.md's place.
    const g2: Geo = .{ .hidden = 256, .units = 2, .experts = 4, .layers = 1 };
    const moved = try folder(tmp, mem, "m", g2, &.{.{ "mix", "2323" }});
    const ip = try std.fmt.allocPrint(mem, "{s}/experts/exlr8-layer-000.index.safetensors", .{moved});
    var index = try std.Io.Dir.cwd().readFileAlloc(t.io, ip, mem, .unlimited);
    const istart = 8 + std.mem.readInt(u64, index[0..8], .little);
    // k2.index follows the two 256-byte sign vectors; expert 0's gate unit 1 is its second record.
    const rec = index[istart + 512 + 16 ..][0..8];
    const was = std.mem.readInt(i64, rec, .little);
    std.mem.writeInt(i64, rec, was + 256 * 16 * 2, .little);
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = ip, .data = index });
    const want = try std.fmt.allocPrint(mem, "experts/exlr8-layer-000.index.safetensors: expert 0 gate unit 1 is at {d}+8192; FORMAT.md places it at {d}", .{ was + 8192, was });
    try expectRefusal(moved, "mix", &c, false, want);
    // The K2/K3/K4 release's index files carry no __metadata__.
    const bare = try folder(tmp, mem, "b", g, &.{.{ "mix", "2323" }});
    try writeLayer(tmp, mem, "b", g, 0, &.{ 2, 3 }, "2,3", false);
    try expectRefusal(bare, "mix", &c, false, "experts/exlr8-layer-000.index.safetensors: no __metadata__; FORMAT.md (all safetensors files) requires its format, and the index's geometry and widths");
    // The index lists K4, as the bit225 release's do, but no K4 file exists: a manifest picking K4 is refused.
    const k4 = try folder(tmp, mem, "w", g, &.{.{ "k4", "4444" }});
    try expectRefusal(k4, "k4", &c, false, "manifest k4: layer 0 expert 0 selects K4, whose width file the release does not have");
}

test "Inkling 2 EXLR8 bind: a qheal manifest healing dense files this release lacks is refused; a JSON name may differ from NAME" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const g: Geo = .{ .hidden = 256, .units = 2, .experts = 4, .layers = 1 };
    const c = try text(g);
    // As in the bit225 release: manifests/exlr8-manifest-bit225.json names itself bit225_kl_k23.
    const dir = try folder(tmp, mem, "r", g, &.{.{ "bit225", "2323" }});
    const renamed = try fixture.manifest(mem, "bit225_kl_k23", "", 4, 2, "2323");
    try fixture.write(tmp, "r/manifests/exlr8-manifest-bit225.json", renamed);
    var why: config.Why = .{};
    var ok = try bind.bind(a, t.io, dir, "bit225", &c, true, &why);
    ok.deinit(t.io);
    // qh225's first tensors: a BF16 attention matrix for a dense/ file, then expert side vectors.
    const m = try fixture.manifest(mem, "qh225", "", 4, 2, "2323");
    const meta = try std.json.Stringify.valueAlloc(mem, .{ .format = "exlr8-v4-manifest", .name = "qh225", .manifest = m }, .{});
    const items = [_]fixture.Item{
        .{ .name = "dense.L000.attn.gate_attn.weight", .dtype = "BF16", .shape = &.{ 4, 256 } },
        .{ .name = "experts.L000.k2.gate.svh", .dtype = "F16", .shape = &.{ 4, 256 } },
    };
    try fixture.write(tmp, "r/manifests/exlr8-manifest-qh225.safetensors", try fixture.image(mem, &items, meta));
    try expectRefusal(dir, "qh225", &c, false, "manifests/exlr8-manifest-qh225.safetensors: dense.L000.attn.gate_attn.weight heals dense/exlr8-dense-LLL.safetensors, which this release does not have; FORMAT.md (manifest safetensors) defines no other target");
    var nb: [64]u8 = undefined;
    try t.expectEqualStrings("qh225", try bind.pick(t.io, dir, "qh225", &nb, &why));
    try t.expectError(error.Exlr8Variant, bind.pick(t.io, dir, "nope", &nb, &why));
    try t.expectEqualStrings("--variant nope: the release has no manifests/exlr8-manifest-nope.json", why.text());
}

test "Inkling 2 EXLR8 bind: a release folder's opener refusal says how far it binds, or names the unit that fails" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var why: config.Why = .{};
    const c = try config.parse(a, try fixture.configText(mem), &why);
    const f = try fixture.folders(tmp, mem, &c);
    // #6599's folder (bit325: expert e of layer l at K2 when l + e is even), its expert files rewritten as FORMAT.md's.
    const g: Geo = .{ .hidden = c.text.hidden, .units = c.text.expert_inter / 128, .experts = c.text.experts, .layers = c.text.layers };
    for (0..g.layers) |l| try writeLayer(tmp, mem, "release", g, l, &.{ 2, 3 }, "2,3", true);
    const units = g.layers * g.experts * 3 * g.units;
    const want = try std.fmt.allocPrint(mem, "inkling2_loop EXLR8 release bit325: {d} routed units bind through the EXLR8 core ({d} K2, {d} K3, 0 K4), records and sums checked; Metal has no Inkling 2 Mini EXLR8 expert dispatch in this build", .{ units, units / 2, units / 2 });
    try t.expectEqualStrings(want, try bind.refusal(mem, a, t.io, f.release, null, "Metal"));
    const k2 = try bind.refusal(mem, a, t.io, f.release, "k2", "CUDA");
    try t.expect(std.mem.indexOf(u8, k2, try std.fmt.allocPrint(mem, "release k2: {d} routed units bind through the EXLR8 core ({d} K2, 0 K3, 0 K4)", .{ units, units })) != null);
    // Layer 3's K3 file, one byte changed: the refusal names the unit whose sum fails.
    const k3 = try std.fmt.allocPrint(mem, "{s}/experts/exlr8-layer-003.k3.safetensors", .{f.release});
    var image = try std.Io.Dir.cwd().readFileAlloc(t.io, k3, mem, .unlimited);
    image[8 + std.mem.readInt(u64, image[0..8], .little)] ^= 0x40;
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = k3, .data = image });
    try t.expectEqualStrings("inkling2_loop EXLR8 release: experts/exlr8-layer-003.k3: expert 0 gate unit 0: Exlr8ChecksumMismatch", try bind.refusal(mem, a, t.io, f.release, null, "Metal"));
}
