//! Host unit tests for direct safetensors Engram streaming and boot fallback policy (no Metal GPU required).
const std = @import("std");
const host = @import("dsv41");
const boot = @import("boot.zig");
const eng_st = @import("engram_safetensors.zig");
const eng_layers = @import("engram_safetensors_layers.zig");
const sys = @import("sys");

const t = std.testing;
const er = host.engram_rows;
const ep = host.engram_pack;
const em = host.engram_manifest;
const pk = host.pack;
const environment = sys.environment;

const test_rows: usize = 300;

test "language_model FP8 Engram reads indexed FP8 codes and plural scales directly without preloading" {
    const a = t.allocator;
    var ck = t.tmpDir(.{});
    defer ck.cleanup();
    const key = "language_model.layers.14.engram.embed.";
    const img = try pk.image(a, &.{
        .{ .name = key ++ "weight", .dtype = "F8_E4M3", .shape = &.{ 2, 256 }, .fill = 0x38 },
        .{ .name = key ++ "scales", .dtype = "F8_E8M0", .shape = &.{ 2, 8 }, .fill = 127 },
    });
    defer a.free(img);
    img[img.len - 1] = 128;
    try ck.dir.writeFile(t.io, .{ .sub_path = "e.safetensors", .data = img });
    const index =
        \\{"weight_map":{"language_model.layers.14.engram.embed.weight":"e.safetensors",
        \\"language_model.layers.14.engram.embed.scales":"e.safetensors"}}
    ;
    try ck.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    const dir = try ck.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    var p = try pk.Pack.open(a, t.io, dir);
    defer p.deinit();
    try t.expect(eng_st.hasIndexedEngram(&p, &.{14}));
    try t.expect(!eng_st.hasIndexedEngram(&p, &.{ 1, 14 }));
    const rows = try eng_st.SafetensorsRows.open(a, &p, &.{14}, .{ .workers = 0, .cache_slots = 256, .max_ram_scale_bytes = 16, .max_ram_pin_bytes = 512 });
    defer rows.deinit();
    try t.expect(!rows.isPinned(0));
    try t.expectEqual(0, rows.layers[0].scales.len);
    var out: [512]u16 = undefined;
    try rows.rows(0, &.{ 1, 0 }, 256, &out);
    for (out, 0..) |v, i| try t.expectEqual(er.bf16(if (i >= 224 and i < 256) 2 else 1), v);
    for ([_]i64{ -1, 2 }) |id| try t.expectError(error.EngramRowOutsideShard, rows.rows(0, &.{id}, 256, out[0..256]));
    const cold = try eng_st.SafetensorsRows.open(a, &p, &.{14}, .{ .workers = 0, .cache_slots = 256 });
    defer cold.deinit();
    const f = try ck.dir.openFile(t.io, "e.safetensors", .{ .mode = .read_write });
    defer f.close(t.io);
    try f.setLength(t.io, img.len - 1);
    try t.expectError(error.EngramReadFailed, cold.rows(0, &.{1}, 256, out[0..256]));
    try p.owner.put(p.arena.allocator(), key ++ "scale", "e.safetensors");
    try t.expect(!eng_st.hasIndexedEngram(&p, &.{14}));
}

test "dsv41 engram safetensors: four named published releases retain exact shared layout and BF16 rows" {
    const fixture = @import("engram_release_fixture.zig");
    const saved = try SavedEnv.save("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    defer saved.restore();
    try std.testing.expectEqual(@as(c_int, 0), sys.env.unsetenv("TF_DSV41_ENGRAM_DIR"));
    const profiles = [_][]const u8{
        "TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.00bpw",
        "TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw",
        "TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Pro-4.00bpw",
        "TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Ultra-4.60bpw",
    };
    // Each named release uses shard 47/48, F8_E4M3/F8_E8M0, Engram siblings and the DSENGR01 map.
    for (profiles) |profile| {
        errdefer std.debug.print("published Engram profile: {s}\n", .{profile});
        try fixture.checkProfile(profile);
    }
}

fn writeRandomShard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, filename: []const u8, specs: []const pk.Spec, fill_offset_tensors: usize, seed: u64) !void {
    const img = try pk.image(a, specs);
    defer a.free(img);
    const hdr_len: usize = @intCast(std.mem.readInt(u64, img[0..8], .little));
    var at: usize = 8 + hdr_len;
    for (specs[0..fill_offset_tensors]) |s| {
        var n = pk.DType.parse(s.dtype).?.size();
        for (s.shape) |d| n *= d;
        at += n;
    }
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(img[at..]);
    try dir.writeFile(io, .{ .sub_path = filename, .data = img });
}

pub fn writeTwoLayerCheckpoint(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    try writeRandomShard(a, io, dir, "model-00047-of-00048.safetensors", &.{
        .{ .name = "norm1.weight", .dtype = "BF16", .shape = &.{5}, .fill = 0 },
        .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ test_rows, 256 }, .fill = 0 },
        .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ test_rows, 8 }, .fill = 0 },
    }, 1, 101);
    try writeRandomShard(a, io, dir, "model-00048-of-00048.safetensors", &.{
        .{ .name = "norm14.weight", .dtype = "BF16", .shape = &.{7}, .fill = 0 },
        .{ .name = "layers.14.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ test_rows, 256 }, .fill = 0 },
        .{ .name = "layers.14.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ test_rows, 8 }, .fill = 0 },
    }, 1, 202);
    const index_json =
        \\{"weight_map":{
        \\"norm1.weight":"model-00047-of-00048.safetensors",
        \\"layers.1.engram.embed.weight":"model-00047-of-00048.safetensors",
        \\"layers.1.engram.embed.scale":"model-00047-of-00048.safetensors",
        \\"norm14.weight":"model-00048-of-00048.safetensors",
        \\"layers.14.engram.embed.weight":"model-00048-of-00048.safetensors",
        \\"layers.14.engram.embed.scale":"model-00048-of-00048.safetensors"
        \\}}
    ;
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });
}

pub fn packCheckpoint(a: std.mem.Allocator, io: std.Io, src_dir: []const u8, out_dir: std.Io.Dir) !void {
    var p = try pk.Pack.open(a, io, src_dir);
    defer p.deinit();
    const layers = try ep.layersOf(a, &p);
    defer a.free(layers);
    var plans: std.ArrayList(ep.Plan) = .empty;
    defer plans.deinit(a);
    var spans: std.ArrayList(ep.Span) = .empty;
    defer spans.deinit(a);
    for (layers) |l| {
        const tab = try ep.tableOf(&p, l);
        _ = try ep.pack(a, io, &p, out_dir, l, ep.Span.whole(tab.rows), 64, null);
        try plans.append(a, tab);
        try spans.append(a, ep.Span.whole(tab.rows));
    }
    const odir = try out_dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    const m = try em.Manifest.build(a, io, odir, &p, plans.items, spans.items, 19);
    defer m.deinit();
    try m.write(a, io, odir);
}

const SavedEnv = struct {
    name: [*:0]const u8,
    saved: ?[:0]u8,

    fn save(name: [*:0]const u8, current: ?[:0]const u8) !SavedEnv {
        return .{ .name = name, .saved = if (current) |v| try t.allocator.dupeSentinel(u8, v, 0) else null };
    }

    fn restore(self: SavedEnv) void {
        const rc = if (self.saved) |v| sys.env.setenv(self.name, v.ptr, 1) else sys.env.unsetenv(self.name);
        std.debug.assert(rc == 0);
        if (self.saved) |v| t.allocator.free(v);
    }
};

test "dsv41 engram safetensors: bit-exact parity with packed engram_rows across single and multi-layer queries" {
    const a = t.allocator;
    const io = t.io;
    var ck = t.tmpDir(.{});
    defer ck.cleanup();
    var packed_tmp = t.tmpDir(.{});
    defer packed_tmp.cleanup();
    try writeTwoLayerCheckpoint(a, io, ck.dir);
    const ck_dir = try ck.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    try packCheckpoint(a, io, ck_dir, packed_tmp.dir);
    const packed_dir = try packed_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(packed_dir);

    var p = try pk.Pack.open(a, io, ck_dir);
    defer p.deinit();
    const layers = [_]u32{ 1, 14 };
    try std.testing.expect(eng_st.hasIndexedEngram(&p, &layers));

    const ref_rows = try er.Rows.open(a, packed_dir, 0, 1, &layers, 4096);
    defer ref_rows.close();

    var query_long: [320]i64 = undefined;
    for (&query_long, 0..) |*id, k| id.* = @intCast((k * 37 + 13) % test_rows);
    const queries = [_][]const i64{
        &.{ 0, test_rows - 1, 42, 42, 7, 199, 0 },
        &query_long,
    };
    const configs = [_]eng_st.Options{
        .{ .cache_slots = 64, .workers = 0, .max_ram_scale_bytes = 0 },
        .{ .cache_slots = 64, .workers = 4, .max_ram_scale_bytes = 0 },
        .{ .cache_slots = 128, .workers = 4, .max_ram_scale_bytes = 1 << 20 },
    };

    for (configs) |opts| {
        const st_rows = try eng_st.SafetensorsRows.open(a, &p, &layers, opts);
        defer st_rows.deinit();
        const src = st_rows.source();
        const ref_src = ref_rows.source();

        for (queries) |idx| {
            for (0..layers.len) |li| try src.vtable.issue(src.ptr, li, idx);
            for ([_]usize{ 256, 64 }) |dim| {
                const want = try a.alloc(u16, idx.len * dim);
                defer a.free(want);
                const got = try a.alloc(u16, idx.len * dim);
                defer a.free(got);
                for (0..layers.len) |li| {
                    try ref_src.vtable.rows(ref_src.ptr, li, idx, dim, want);
                    try src.vtable.rows(src.ptr, li, idx, dim, got);
                    try std.testing.expectEqualSlices(u16, want, got);
                }
            }
        }
        // Warm a small hot set, then re-query it to prove cache hits return identical bits.
        const hot = [_]i64{ 0, 7, 42, test_rows - 1 };
        var want_hot: [hot.len * 256]u16 = undefined;
        var got_hot: [hot.len * 256]u16 = undefined;
        try src.vtable.rows(src.ptr, 0, &hot, 256, &got_hot);
        const hits_before = st_rows.stats.hits;
        try ref_src.vtable.rows(ref_src.ptr, 0, &hot, 256, &want_hot);
        try src.vtable.rows(src.ptr, 0, &hot, 256, &got_hot);
        try std.testing.expectEqualSlices(u16, &want_hot, &got_hot);
        try std.testing.expectEqual(hits_before + hot.len, st_rows.stats.hits);
    }

    // Single-layer query directly on layer 14 matches packed layer 14 bit-for-bit.
    const single = try eng_st.SafetensorsRows.open(a, &p, &.{14}, .{ .cache_slots = 64, .workers = 2 });
    defer single.deinit();
    const ids = [_]i64{ 5, 100, 299, 5 };
    var want_s: [ids.len * 256]u16 = undefined;
    var got_s: [ids.len * 256]u16 = undefined;
    try ref_rows.source().vtable.rows(ref_rows, 1, &ids, 256, &want_s);
    try single.source().vtable.rows(single, 0, &ids, 256, &got_s);
    try std.testing.expectEqualSlices(u16, &want_s, &got_s);
}

test "dsv41 engram safetensors: split weight and scale shards match Table.row bit-for-bit" {
    const a = t.allocator;
    const io = t.io;
    var ck = t.tmpDir(.{});
    defer ck.cleanup();
    try writeRandomShard(a, io, ck.dir, "w.safetensors", &.{
        .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ 32, 256 }, .fill = 0 },
    }, 0, 77);
    try writeRandomShard(a, io, ck.dir, "s.safetensors", &.{
        .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ 32, 8 }, .fill = 0 },
    }, 0, 88);
    const index_json =
        \\{"weight_map":{
        \\"layers.1.engram.embed.weight":"w.safetensors",
        \\"layers.1.engram.embed.scale":"s.safetensors"
        \\}}
    ;
    try ck.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });
    const ck_dir = try ck.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    var p = try pk.Pack.open(a, io, ck_dir);
    defer p.deinit();
    const st_rows = try eng_st.SafetensorsRows.open(a, &p, &.{1}, .{ .cache_slots = 64, .workers = 2 });
    defer st_rows.deinit();

    const idx = [_]i64{ 0, 15, 31 };
    var got: [idx.len * 256]u16 = undefined;
    try st_rows.rows(0, &idx, 256, &got);
    for (idx, 0..) |raw, k| {
        var codes: [256]u8 = undefined;
        var scales: [8]u8 = undefined;
        const r: u64 = @intCast(raw);
        try p.read(io, p.get("layers.1.engram.embed.weight").?, .{ .offset = r * 256, .len = 256 }, &codes);
        try p.read(io, p.get("layers.1.engram.embed.scale").?, .{ .offset = r * 8, .len = 8 }, &scales);
        var exp: [256]u16 = undefined;
        try (er.Table{ .weights = &codes, .scales = &scales, .rows = 1 }).row(0, &exp);
        try std.testing.expectEqualSlices(u16, &exp, got[k * 256 ..][0..256]);
    }
}

test "dsv41 engram safetensors: missing, truncated, malformed, and out-of-bounds shards fail closed" {
    const a = t.allocator;
    const io = t.io;

    // Missing shard listed in index fails closed on open with zero leaks.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try writeRandomShard(a, io, tmp.dir, "model-00047-of-00048.safetensors", &.{
            .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ 16, 256 }, .fill = 0 },
            .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ 16, 8 }, .fill = 0 },
        }, 0, 11);
        const idx_json =
            \\{"weight_map":{
            \\"layers.1.engram.embed.weight":"model-00047-of-00048.safetensors",
            \\"layers.1.engram.embed.scale":"model-00047-of-00048.safetensors",
            \\"layers.14.engram.embed.weight":"model-00048-of-00048.safetensors",
            \\"layers.14.engram.embed.scale":"model-00048-of-00048.safetensors"
            \\}}
        ;
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        var p = try pk.Pack.open(a, io, dir);
        defer p.deinit();
        try std.testing.expect(eng_st.hasIndexedEngram(&p, &.{ 1, 14 }));
        try std.testing.expectError(error.MissingTensor, eng_st.SafetensorsRows.open(a, &p, &.{ 1, 14 }, .{ .workers = 0 }));
    }

    // Truncated shard on disk fails closed at open even when headers were already parsed.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const hdr = try pk.headerOnly(a, &.{
            .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ 16, 256 }, .fill = 0 },
            .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ 16, 8 }, .fill = 0 },
        });
        defer a.free(hdr);
        try tmp.dir.writeFile(io, .{ .sub_path = "trunc.safetensors", .data = hdr });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        var p = pk.Pack.init(a);
        defer p.deinit();
        p.dir = try p.arena.allocator().dupe(u8, dir);
        try p.addHeaderDump("trunc.safetensors", hdr);
        try std.testing.expectError(error.TruncatedEngramShard, eng_st.SafetensorsRows.open(a, &p, &.{1}, .{ .workers = 0 }));
    }

    // Wrong dtype and bad shapes fail closed at open; out-of-bounds queries and mid-run truncation fail closed.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try writeRandomShard(a, io, tmp.dir, "bad.safetensors", &.{
            .{ .name = "layers.1.engram.embed.weight", .dtype = "BF16", .shape = &.{ 8, 256 }, .fill = 0 },
            .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ 8, 8 }, .fill = 0 },
            .{ .name = "layers.14.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ 8, 256 }, .fill = 0 },
            .{ .name = "layers.14.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ 4, 8 }, .fill = 0 },
        }, 0, 21);
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        var p = try pk.Pack.open(a, io, dir);
        defer p.deinit();
        try std.testing.expectError(error.BadEngramShape, eng_st.SafetensorsRows.open(a, &p, &.{1}, .{ .workers = 0 }));
        try std.testing.expectError(error.BadEngramShape, eng_st.SafetensorsRows.open(a, &p, &.{14}, .{ .workers = 0 }));
        try std.testing.expectError(error.BadEngramLayers, eng_st.SafetensorsRows.open(a, &p, &.{}, .{ .workers = 0 }));
    }

    // Out-of-bounds row IDs, bad dims, and shard truncated after open fail closed cleanly.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try writeRandomShard(a, io, tmp.dir, "good.safetensors", &.{
            .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ 16, 256 }, .fill = 0 },
            .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ 16, 8 }, .fill = 0 },
        }, 0, 31);
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        var p = try pk.Pack.open(a, io, dir);
        defer p.deinit();
        const st_rows = try eng_st.SafetensorsRows.open(a, &p, &.{1}, .{ .cache_slots = 64, .workers = 2 });
        defer st_rows.deinit();

        var out: [256]u16 = undefined;
        try std.testing.expectError(error.EngramRowOutsideShard, st_rows.rows(0, &.{-1}, 256, &out));
        try std.testing.expectError(error.EngramRowOutsideShard, st_rows.rows(0, &.{16}, 256, &out));
        try std.testing.expectError(error.EngramRowOutsideShard, st_rows.issue(0, &.{-1}));
        try std.testing.expectError(error.EngramRowOutsideShard, st_rows.issue(0, &.{16}));
        try std.testing.expectError(error.BadEngramRows, st_rows.rows(1, &.{0}, 256, &out));
        try std.testing.expectError(error.BadEngramRows, st_rows.rows(0, &.{0}, 0, &.{}));
        try std.testing.expectError(error.BadEngramRows, st_rows.rows(0, &.{0}, 48, out[0..48]));
        try std.testing.expectError(error.BadEngramRows, st_rows.rows(0, &.{0}, 256, out[0..128]));

        // Truncate the open shard underneath and confirm an uncached row read fails closed.
        const f = try tmp.dir.openFile(io, "good.safetensors", .{ .mode = .read_write });
        defer f.close(io);
        try f.setLength(io, 0);
        try std.testing.expectError(error.EngramReadFailed, st_rows.rows(0, &.{3}, 256, &out));
    }
}

test "dsv41 engram safetensors: allocation failures during open release owned memory" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeTwoLayerCheckpoint(a, io, tmp.dir);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var p = try pk.Pack.open(a, io, dir);
    defer p.deinit();

    const Check = struct {
        fn run(alloc: std.mem.Allocator, pack_ptr: *const pk.Pack) !void {
            const st_rows = try eng_st.SafetensorsRows.open(alloc, pack_ptr, &.{ 1, 14 }, .{ .cache_slots = 64, .workers = 0, .max_ram_scale_bytes = 1 << 20 });
            st_rows.deinit();
        }
    };
    try t.checkAllAllocationFailures(a, Check.run, .{&p});
}

test "dsv41 engram safetensors: dangling manifest symlink stays packed until its entry is removed" {
    const a = t.allocator;
    const io = t.io;
    const saved = try SavedEnv.save("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    defer saved.restore();
    try std.testing.expectEqual(@as(c_int, 0), sys.env.unsetenv("TF_DSV41_ENGRAM_DIR"));

    var ck = t.tmpDir(.{});
    defer ck.cleanup();
    try writeTwoLayerCheckpoint(a, io, ck.dir);
    const ck_dir = try ck.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    var p = try pk.Pack.open(a, io, ck_dir);
    defer p.deinit();
    const layers = [_]u32{ 1, 14 };
    try std.testing.expect(eng_st.hasIndexedEngram(&p, &layers));
    var packed_sub = try ck.dir.createDirPathOpen(io, "packed", .{});
    defer packed_sub.close(io);

    // A genuinely absent manifest permits fallback even when its configured directory exists.
    {
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "packed");
        defer plan.deinit(a);
        try std.testing.expect(plan == .safetensors);
    }
    const bad_manifest =
        \\{"format":"dsv41-engram-manifest","version":99,"row_bytes":264,"values":256,"seed":1,"samples":[0],"sources":[],"tables":[]}
    ;
    try packed_sub.writeFile(io, .{ .sub_path = "manifest-target.json", .data = bad_manifest });
    try packed_sub.symLink(io, "manifest-target.json", em.filename, .{});
    {
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "packed");
        defer plan.deinit(a);
        try std.testing.expect(plan == .packed_rows);
        try std.testing.expectError(error.EngramManifestBad, em.check(a, io, ck_dir, plan.packed_rows, false));
    }

    // Losing the target must preserve packed verification and its missing-manifest refusal.
    try packed_sub.deleteFile(io, "manifest-target.json");
    {
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "packed");
        defer plan.deinit(a);
        try std.testing.expect(plan == .packed_rows);
        try std.testing.expectError(error.EngramManifestMissing, em.check(a, io, ck_dir, plan.packed_rows, false));
    }
    try packed_sub.deleteFile(io, em.filename);
    {
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "packed");
        defer plan.deinit(a);
        try std.testing.expect(plan == .safetensors);
    }

    // A symlink loop is also a present entry and must reach manifest verification.
    try packed_sub.symLink(io, em.filename, em.filename, .{});
    const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "packed");
    defer plan.deinit(a);
    try std.testing.expect(plan == .packed_rows);
    try std.testing.expectError(error.EngramManifestBad, em.check(a, io, ck_dir, plan.packed_rows, false));
}

test "dsv41 engram safetensors: malformed manifest verification releases its arena exactly once" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    for ([_][]const u8{ "{", "null", "{}" }) |text| {
        try tmp.dir.writeFile(io, .{ .sub_path = em.filename, .data = text });
        try std.testing.expectError(error.EngramManifestBad, em.check(a, io, dir, dir, false));
    }
}

test "dsv41 engram safetensors: boot fallback policy triggers only when manifest absent and index has Engram" {
    const a = t.allocator;
    const io = t.io;
    const saved = try SavedEnv.save("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    defer saved.restore();
    try std.testing.expectEqual(@as(c_int, 0), sys.env.unsetenv("TF_DSV41_ENGRAM_DIR"));

    var ck = t.tmpDir(.{});
    defer ck.cleanup();
    try writeTwoLayerCheckpoint(a, io, ck.dir);
    const ck_dir = try ck.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    var p = try pk.Pack.open(a, io, ck_dir);
    defer p.deinit();
    const layers = [_]u32{ 1, 14 };

    // 1. Unset env/option + empty table_dir + indexed Engram -> safetensors fallback.
    {
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "");
        defer plan.deinit(a);
        try std.testing.expect(plan == .safetensors);
    }

    // 2. Unset env/option + table_dir without manifest + indexed Engram -> safetensors fallback.
    {
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "packed");
        defer plan.deinit(a);
        try std.testing.expect(plan == .safetensors);
    }

    // 3. Present manifest (even bad version) in table_dir -> stays packed and em.check refuses it.
    {
        var packed_sub = try ck.dir.createDirPathOpen(io, "packed", .{});
        defer packed_sub.close(io);
        const bad_manifest =
            \\{"format":"dsv41-engram-manifest","version":99,"row_bytes":264,"values":256,"seed":1,"samples":[0],"sources":[],"tables":[]}
        ;
        try packed_sub.writeFile(io, .{ .sub_path = em.filename, .data = bad_manifest });
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "packed");
        defer plan.deinit(a);
        try std.testing.expect(plan == .packed_rows);
        try std.testing.expectError(error.EngramManifestBad, em.check(a, io, ck_dir, plan.packed_rows, false));
    }

    // 4. Explicit broken TF_DSV41_ENGRAM_DIR never falls back to safetensors.
    {
        var broken = t.tmpDir(.{});
        defer broken.cleanup();
        const broken_dir = try broken.dir.realPathFileAlloc(io, ".", a);
        defer a.free(broken_dir);
        const broken_z = try a.dupeSentinel(u8, broken_dir, 0);
        defer a.free(broken_z);
        try std.testing.expectEqual(@as(c_int, 0), sys.env.setenv("TF_DSV41_ENGRAM_DIR", broken_z.ptr, 1));
        defer _ = sys.env.unsetenv("TF_DSV41_ENGRAM_DIR");
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, null, "");
        defer plan.deinit(a);
        try std.testing.expect(plan == .packed_rows);
        try std.testing.expectEqualStrings(broken_dir, plan.packed_rows);
        try std.testing.expectError(error.EngramManifestMissing, em.check(a, io, ck_dir, plan.packed_rows, false));
    }

    // 5. Explicit --engram-dir option never falls back to safetensors.
    {
        var broken = t.tmpDir(.{});
        defer broken.cleanup();
        const broken_dir = try broken.dir.realPathFileAlloc(io, ".", a);
        defer a.free(broken_dir);
        const plan = try boot.resolveEngramPlan(a, io, ck_dir, &p, &layers, broken_dir, "");
        defer plan.deinit(a);
        try std.testing.expect(plan == .packed_rows);
        try std.testing.expectEqualStrings(broken_dir, plan.packed_rows);
    }

    // 6. Checkpoint index without Engram tensors preserves EngramRowsUnset and missing-manifest packed path.
    {
        var no_eng = t.tmpDir(.{});
        defer no_eng.cleanup();
        try writeRandomShard(a, io, no_eng.dir, "model-00001.safetensors", &.{
            .{ .name = "norm.weight", .dtype = "BF16", .shape = &.{4}, .fill = 0 },
        }, 0, 99);
        try no_eng.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"norm.weight\":\"model-00001.safetensors\"}}" });
        const no_dir = try no_eng.dir.realPathFileAlloc(io, ".", a);
        defer a.free(no_dir);
        var p_no = try pk.Pack.open(a, io, no_dir);
        defer p_no.deinit();
        try std.testing.expect(!eng_st.hasIndexedEngram(&p_no, &layers));
        try std.testing.expectError(error.EngramRowsUnset, boot.resolveEngramPlan(a, io, no_dir, &p_no, &layers, null, ""));
        const plan = try boot.resolveEngramPlan(a, io, no_dir, &p_no, &layers, null, "packed");
        defer plan.deinit(a);
        try std.testing.expect(plan == .packed_rows);
        try std.testing.expectError(error.EngramManifestMissing, em.check(a, io, no_dir, plan.packed_rows, false));
    }

    // 7. Unindexed safetensors (no model.safetensors.index.json) does not trigger index-backed fallback.
    {
        var unidx = t.tmpDir(.{});
        defer unidx.cleanup();
        try writeRandomShard(a, io, unidx.dir, "single.safetensors", &.{
            .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ 8, 256 }, .fill = 0 },
            .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ 8, 8 }, .fill = 0 },
        }, 0, 55);
        const udir = try unidx.dir.realPathFileAlloc(io, ".", a);
        defer a.free(udir);
        var p_unidx = try pk.Pack.open(a, io, udir);
        defer p_unidx.deinit();
        try std.testing.expect(!eng_st.hasIndexedEngram(&p_unidx, &.{1}));
        try std.testing.expectError(error.EngramRowsUnset, boot.resolveEngramPlan(a, io, udir, &p_unidx, &.{1}, null, ""));
    }
}

test "dsv41 engram safetensors: the row cache and scale preload fit the RAM they are given" {
    const rows: u64 = 384_006_168; // the release's Engram table: 2.86 GiB of scales a layer
    // a layer's slots never exceed its rows, its budget, or the release's ceiling
    try std.testing.expectEqual(@as(u32, 1 << 24), eng_layers.slotsFor(1 << 24, rows, 64 << 30));
    try std.testing.expectEqual(@as(u32, 1 << 18), eng_layers.slotsFor(1 << 18, rows, 64 << 30));
    // 2 GiB over 272 bytes a slot
    try std.testing.expectEqual(@as(u32, 1 << 22), eng_layers.slotsFor(1 << 24, rows, 2 << 30));
    try std.testing.expectEqual(@as(u32, 1 << 14), eng_layers.slotsFor(1 << 24, 1 << 14, 64 << 30)); // the rows bound them
    try std.testing.expectEqual(@as(u32, 64), eng_layers.slotsFor(0, rows, 0)); // the floor, as before
    // no RAM cap asked for: the slot count alone bounds them, as the option documents
    try std.testing.expectEqual(@as(u32, 1 << 18), eng_layers.slotsFor(262_144, rows, null));
    try std.testing.expectEqual(@as(u32, 1 << 24), eng_layers.slotsFor(1 << 24, rows, null));
    // ... and an exhausted finite budget is still the floor, not an unbounded cache
    try std.testing.expectEqual(@as(u32, 64), eng_layers.slotsFor(262_144, rows, 0));
    // 16 KiB holds 60 slots: under the floor
    try std.testing.expectEqual(@as(u32, 64), eng_layers.slotsFor(262_144, rows, 16 << 10));
    // a key, then the row's FP8 codes and scales
    try std.testing.expectEqual(@as(u64, 8 + 256 + 8), eng_layers.slot_bytes);
    // 8 GiB over 8 layers is 1 GiB each: a 2.86 GiB table does not fit its share, so the first two take it whole
    try std.testing.expectEqual(@as(u64, 8 * rows), eng_layers.scalePreload(rows, 8 << 30, 8).?);
    // 2 GiB left over 8 layers covers no whole 2.86 GiB table: those layers pread their scales on demand
    try std.testing.expectEqual(@as(?u64, null), eng_layers.scalePreload(rows, 2 << 30, 8));
    // nothing budgeted, or nothing left to count: on demand
    try std.testing.expectEqual(@as(?u64, null), eng_layers.scalePreload(rows, 0, 8));
    try std.testing.expectEqual(@as(?u64, null), eng_layers.scalePreload(rows, 8 << 30, 0));
    // a small table inside its share is preloaded whole
    try std.testing.expectEqual(@as(u64, 1024 * 8), eng_layers.scalePreload(1024, 8 << 30, 8).?);
}
