const std = @import("std");
const only = @import("prepared_only.zig");
const prepared = @import("prepared.zig");
const pk = @import("pack.zig");
const fixture = @import("prepared_only_test.zig");
const geometry = @import("prepared_geometry.zig");
const json = @import("prepared_json.zig");
const Config = @import("config.zig").Config;
const names = @import("names.zig");
const a = std.testing.allocator;
const t = std.testing;
const io = std.testing.io;
const env = @import("prepared_env_test.zig");

fn manifest(c: *const prepared.Cache) !std.json.Parsed(only.Manifest) {
    const path = try std.fs.path.join(a, &.{ c.root, "manifest.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(json.manifest_limit));
    defer a.free(bytes);
    return std.json.parseFromSlice(only.Manifest, a, bytes, .{ .allocate = .alloc_always });
}

fn save(c: *const prepared.Cache, m: only.Manifest) !void {
    const path = try std.fs.path.join(a, &.{ c.root, "manifest.json" });
    defer a.free(path);
    const bytes = try std.json.Stringify.valueAlloc(a, m, .{});
    defer a.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
}

fn refused(gpa: std.mem.Allocator, root: []const u8, want: anyerror) !void {
    var boot = only.open(gpa, io, root, 0, 1, null) catch |err| {
        if (err == error.OutOfMemory) return err;
        try t.expectEqual(want, err);
        return;
    };
    defer boot.deinit();
    return error.ExpectedRefusal;
}

fn checkRefusedAllocFailures(root: []const u8, want: anyerror) !void {
    // Refusing resizes keeps ArenaAllocator growth counts deterministic across SafeAllocator buckets.
    var growth = t.FailingAllocator.init(a, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(growth.allocator(), refused, .{ root, want });
}

fn tensorInfo(dtype: pk.DType, dims: []const usize) pk.Info {
    var info: pk.Info = .{ .file = 0, .dtype = dtype, .rank = @intCast(dims.len), .shape = @splat(1), .start = 8, .nbytes = dtype.size() };
    @memcpy(info.shape[0..dims.len], dims);
    for (dims) |d| info.nbytes *= d;
    return info;
}

test "prepared safety: confidence admission bounds every named rank and cleans up refusals" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var c = try fixture.publish(&tmp, root, fixture.fixture_key);
    defer c.deinit();
    var parsed = try manifest(&c);
    defer parsed.deinit();
    const cfg = try Config.parse(a, parsed.value.config_json);
    const count = cfg.hidden + cfg.dspark_markov_rank;
    const tensors = try a.dupe(only.Tensor, parsed.value.tensors);
    defer a.free(tensors);
    const files = try a.dupe(geometry.File, parsed.value.files);
    defer a.free(files);
    var idx: usize = 0;
    for (tensors, 0..) |entry, n| if (std.mem.eql(u8, entry.name, "q.weight")) {
        idx = n;
    };
    var changed = parsed.value;
    changed.tensors = tensors;
    changed.files = files;
    const descriptors = try fixture.descriptorCount();
    for ([_]pk.DType{ .f32, .bf16, .f16 }) |dtype| {
        for (1..6) |rank| {
            var info = tensorInfo(dtype, &.{count});
            info.rank = @intCast(rank);
            info.start = parsed.value.files[0].size;
            files[0].size = info.start + info.nbytes;
            tensors[idx] = .{ .name = "mtp.0.confidence_head.proj.weight", .info = info };
            try save(&c, changed);
            if (rank <= 4) {
                var boot = try only.open(a, io, root, 0, 1, null);
                defer boot.deinit();
                try t.expectEqual(rank, (try boot.pack.need(tensors[idx].name)).rank);
            } else {
                try t.expectError(error.BadPreparedManifest, only.open(a, io, root, 0, 1, null));
                try checkRefusedAllocFailures(root, error.BadPreparedManifest);
                tensors[idx].name = "unrecognized.weight";
                try save(&c, changed);
                try t.expectError(error.BadPreparedManifest, only.open(a, io, root, 0, 1, null));
            }
        }
    }
    for ([_]pk.Info{ tensorInfo(.i32, &.{count}), tensorInfo(.bf16, &.{count - 1}) }) |value| {
        var info = value;
        info.start = parsed.value.files[0].size;
        files[0].size = info.start + info.nbytes;
        tensors[idx] = .{ .name = "mtp.0.confidence_head.proj.weight", .info = info };
        try save(&c, changed);
        try t.expectError(error.BadPreparedManifest, only.open(a, io, root, 0, 1, null));
    }
    try t.expectEqual(descriptors, try fixture.descriptorCount());
}

test "prepared safety: supported float projections retain their native half storage and shape rules" {
    const cfg = try Config.parse(a, @embedFile("fixtures/config.json"));
    var supported: usize = 0;
    for ((try names.blockGroups(&cfg, 2, 0, 1, true)).items()) |spec| {
        const plain = names.plainOf(spec);
        var group_buf: [128]u8 = undefined;
        const group = try names.groupName(spec, "layers.2", &group_buf);
        var buf: [128]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}.weight", .{group});
        for ([_]pk.DType{ .bf16, .f16, .f32, .i16 }) |dtype| {
            const info = tensorInfo(dtype, &.{ spec.n, spec.k });
            const files = [_]geometry.File{.{ .name = "weights.safetensors", .size = info.start + info.nbytes, .data_start = 8 }};
            if (plain != null and plain.?.store.accepts(dtype)) {
                try geometry.tensor(&cfg, name, info, &files);
            } else if (dtype != .bf16) {
                try t.expectError(error.BadPreparedManifest, geometry.tensor(&cfg, name, info, &files));
            }
            if (plain != null and dtype == .f16) {
                var wrong = info;
                std.mem.swap(usize, &wrong.shape[0], &wrong.shape[1]);
                try t.expectError(error.BadPreparedManifest, geometry.tensor(&cfg, name, wrong, &files));
            }
        }
        supported += @intFromBool(plain != null);
    }
    try t.expectEqual(@as(usize, 5), supported);
    // an Engram layer's float wkv: its half storage in [N, K]; F32 or the transposed shape stay refused
    const ek: usize = cfg.hashCols() * cfg.engram_head_dim;
    const en: usize = (cfg.engram_max_ngram + 1) * cfg.hidden;
    for ([_]pk.DType{ .bf16, .f16, .f32 }) |dtype| for ([_][2]usize{ .{ en, ek }, .{ ek, en } }, 0..) |shape, i| {
        const info = tensorInfo(dtype, &shape);
        const files = [_]geometry.File{.{ .name = "weights.safetensors", .size = info.start + info.nbytes, .data_start = 8 }};
        const checked = geometry.tensor(&cfg, "layers.14.engram.wkv.weight", info, &files);
        if (dtype != .f32 and i == 0) try checked else try t.expectError(error.BadPreparedManifest, checked);
    };
    const mtp = tensorInfo(.f16, &.{ cfg.q_lora, cfg.hidden });
    const files = [_]geometry.File{.{ .name = "weights.safetensors", .size = mtp.start + mtp.nbytes, .data_start = 8 }};
    try t.expectError(error.BadPreparedManifest, geometry.tensor(&cfg, "mtp.0.attn.wq_a.weight", mtp, &files));
}

test "prepared safety: published BF16 and F16 float projections admit after removing the checkpoint" {
    const cfg = try Config.parse(a, @embedFile("fixtures/config.json"));
    for ([_][]const u8{ "BF16", "F16" }, [_]pk.DType{ .bf16, .f16 }) |dtype, want| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(root);
        const checkpoint = try fixture.checkpoint(&tmp);
        defer a.free(checkpoint);
        const name = "layers.0.attn.wq_a.weight";
        const data = try pk.image(a, &.{.{ .name = name, .dtype = dtype, .shape = &.{ cfg.q_lora, cfg.hidden } }});
        defer a.free(data);
        try tmp.dir.writeFile(io, .{ .sub_path = "checkpoint/float.safetensors", .data = data });
        var p = try pk.Pack.open(a, io, checkpoint);
        defer p.deinit();
        var c = try prepared.Cache.open(a, io, root, try prepared.packDigest(io, &p), fixture.fixture_key, true, false);
        defer c.deinit();
        try only.write(&c, &p, fixture.fixture_key);
        try tmp.dir.deleteTree(io, "checkpoint");
        var boot = try only.open(a, io, root, 0, 1, null);
        defer boot.deinit();
        const got = try boot.pack.need(name);
        try t.expect(got.is(want, &.{ cfg.q_lora, cfg.hidden }));
        var parsed = try manifest(&c);
        defer parsed.deinit();
        const tensors = try a.dupe(only.Tensor, parsed.value.tensors);
        defer a.free(tensors);
        for (tensors) |*entry| if (std.mem.eql(u8, entry.name, name)) {
            entry.info.dtype = .i16;
        };
        parsed.value.tensors = tensors;
        try save(&c, parsed.value);
        try t.expectError(error.BadPreparedManifest, only.open(a, io, root, 0, 1, null));
    }
}

fn legacyFolderHex() [64]u8 {
    // Freeze the pre-prepared-only key algorithm, while hashing the current builders as the base does.
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("TFDSV41P\x02\x00\x00\x00");
    inline for (.{
        "named.zig",      "plan.zig",  "partition.zig",    "stage.zig",         "pack.zig",          "pack_read.zig",
        "projection.zig", "names.zig", "plan_release.zig", "stage_release.zig", "release_shard.zig",
    }) |file| h.update(@embedFile(file));
    h.update(@import("core").exl3_layout.source_bytes);
    h.update(@import("core").exl3_prepare.source_bytes);
    h.update(&@as([32]u8, @splat(7)));
    for ([_]u32{ 0, 1, 8, 0, 1, 0, 8, 0 }) |word| {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, word, .little);
        h.update(&bytes);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

test "prepared safety: ordinary cache caller preserves the base folder and tolerates publication failures" {
    var scope = try env.Scope.init();
    defer scope.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const sentinel = try a.dupeSentinel(u8, root, 0);
    defer a.free(sentinel);
    const checkpoint = try fixture.checkpoint(&tmp);
    defer a.free(checkpoint);
    var p = try pk.Pack.open(a, io, checkpoint);
    defer p.deinit();
    var baseline = try prepared.Cache.open(a, io, root, @splat(7), fixture.fixture_key, false, false);
    defer baseline.deinit();
    try t.expectEqualStrings(&legacyFolderHex(), std.fs.path.basename(std.fs.path.dirname(baseline.root).?));
    try env.set("TF_DSV41_PREPARED", sentinel);
    try env.set("TF_DSV41_PREPARED_WRITE", "1");
    try env.set("TF_DSV41_PREPARED_VERIFY", "0");
    for (0..2) |explicit_zero| {
        if (explicit_zero == 0) try env.unset("TF_DSV41_PREPARED_ONLY") else try env.set("TF_DSV41_PREPARED_ONLY", "0");
        var c = (try prepared.Cache.fromEnv(a, io, &p, fixture.fixture_key)).?;
        defer c.deinit();
        var images = try fixture.images(&p);
        defer images.deinit();
        try c.put(&images, "top");
        const path = try std.fs.path.join(a, &.{ c.root, "manifest.json" });
        defer a.free(path);
        try std.Io.Dir.cwd().deleteFile(io, path);
        try std.Io.Dir.cwd().createDirPath(io, path);
        var still_usable = (try prepared.Cache.fromEnv(a, io, &p, fixture.fixture_key)).?;
        defer still_usable.deinit();
        try t.expectEqualStrings(c.root, still_usable.root);
        var loaded: @import("named.zig").Builder = .{ .gpa = a, .io = io, .pack = &p };
        defer loaded.deinit();
        try t.expect(try still_usable.get(&loaded, "top", images.out.items));
        try t.expectEqualSlices(u8, images.out.items[0].bytes, loaded.out.items[0].bytes);
        try t.expectEqual(@as(u32, 1), still_usable.stats.hits);
        const partial = try std.fmt.allocPrint(a, "{s}.tmp", .{path});
        defer a.free(partial);
        try t.expectError(error.FileNotFound, std.Io.Dir.cwd().openFile(io, partial, .{}));
        try std.Io.Dir.cwd().deleteTree(io, path);
        try std.Io.Dir.cwd().createDirPath(io, partial);
        var write_failure = (try prepared.Cache.fromEnv(a, io, &p, fixture.fixture_key)).?;
        write_failure.deinit();
        try std.Io.Dir.cwd().deleteTree(io, partial);
        const config = try std.fs.path.join(a, &.{ checkpoint, "config.json" });
        defer a.free(config);
        try std.Io.Dir.cwd().deleteFile(io, config);
        var missing_config = (try prepared.Cache.fromEnv(a, io, &p, fixture.fixture_key)).?;
        missing_config.deinit();
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config, .data = @embedFile("fixtures/config.json") });
    }
}

test "prepared safety: nested outer and decoded config JSON refuse before materializing their trees" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var c = try fixture.publish(&tmp, root, fixture.fixture_key);
    defer c.deinit();
    var parsed = try manifest(&c);
    defer parsed.deinit();
    var nested: [2 * (json.depth_limit + 1)]u8 = undefined;
    @memset(nested[0 .. json.depth_limit + 1], '[');
    @memset(nested[json.depth_limit + 1 ..], ']');
    parsed.value.config_json = &nested;
    try save(&c, parsed.value);
    try t.expectError(error.PreparedJsonTooDeep, only.open(a, io, root, 0, 1, null));
    try checkRefusedAllocFailures(root, error.PreparedJsonTooDeep);
    const large = try a.alloc(u8, json.config_limit + 1);
    defer a.free(large);
    @memset(large, ' ');
    parsed.value.config_json = large;
    try save(&c, parsed.value);
    try t.expectError(error.PreparedJsonTooLarge, only.open(a, io, root, 0, 1, null));
    const path = try std.fs.path.join(a, &.{ c.root, "manifest.json" });
    defer a.free(path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = &nested });
    try t.expectError(error.PreparedJsonTooDeep, only.open(a, io, root, 0, 1, null));
    try checkRefusedAllocFailures(root, error.PreparedJsonTooDeep);
    const f = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write });
    defer f.close(io);
    try f.setLength(io, json.manifest_limit + 1);
    try t.expectError(error.StreamTooLong, only.open(a, io, root, 0, 1, null));
}

test "prepared safety: geometry, ranges, dtypes, dimensions and file truncation refuse cleanly" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var c = try fixture.publish(&tmp, root, fixture.fixture_key);
    defer c.deinit();
    var parsed = try manifest(&c);
    defer parsed.deinit();
    const tensors = try a.dupe(only.Tensor, parsed.value.tensors);
    defer a.free(tensors);
    const files = try a.dupe(geometry.File, parsed.value.files);
    defer a.free(files);
    var idx: usize = 0;
    for (tensors, 0..) |entry, n| if (std.mem.eql(u8, entry.name, "q.weight")) {
        idx = n;
    };
    const descriptors = try fixture.descriptorCount();
    for (0..18) |fault| {
        @memcpy(tensors, parsed.value.tensors);
        @memcpy(files, parsed.value.files);
        const i = &tensors[idx].info;
        switch (fault) {
            0 => i.nbytes += 1,
            1 => i.start = std.math.maxInt(u64),
            2 => i.start = files[i.file].size,
            3 => i.file = @intCast(files.len),
            4 => i.rank = @intCast(i.shape.len + 1),
            5 => i.shape[0] = std.math.maxInt(usize),
            6 => i.dtype = .f32,
            7 => files[i.file].size = i.start + i.nbytes - 1,
            8 => i.start = 0,
            9 => i.shape[0] = 0,
            10 => tensors[idx].name = "norm.weight",
            11 => i.shape[i.rank] = 2,
            12 => files[i.file].name = "../weights",
            13 => {
                tensors[idx].name = "norm.weight";
                i.shape[0] = 2;
                i.shape[1] = 4;
                i.rank = 2;
                i.dtype = .u8;
            },
            14 => {
                tensors[idx].name = "head.weight";
                i.shape[0] = 2;
                i.shape[1] = 2;
                i.rank = 2;
            },
            15 => {
                tensors[idx].name = "layers.0.ffn.experts.0.w1.weight";
                i.shape[0] = 2;
                i.shape[1] = 2;
                i.rank = 2;
            },
            16 => {
                const other: usize = if (idx == 0) 1 else 0;
                i.start = tensors[other].info.start;
                files[i.file].size += 8;
            },
            17 => {
                i.rank = 3;
                @memset(i.shape[0..3], std.math.maxInt(u32));
            },
            else => unreachable,
        }
        var changed = parsed.value;
        changed.tensors = tensors;
        changed.files = files;
        try save(&c, changed);
        try t.expectError(error.BadPreparedManifest, only.open(a, io, root, 0, 1, null));
        if (fault == 14) try checkRefusedAllocFailures(root, error.BadPreparedManifest);
    }
    try t.expectEqual(descriptors, try fixture.descriptorCount());
    try save(&c, parsed.value);
    var boot = try only.open(a, io, root, 0, 1, null);
    defer boot.deinit();
    var owned = boot.takePack();
    defer owned.deinit();
    try t.expect(!boot.owns_pack and boot.owns_cache);
    try t.expect(owned.has("q.weight"));
}

test "prepared safety: marker snapshots resist writes and truncation and direct reads keep the codebook" {
    var scope = try env.Scope.init();
    defer scope.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var c = try fixture.publish(&tmp, root, fixture.fixture_key);
    defer c.deinit();
    for ([_][:0]const u8{ "0", "1" }) |direct| {
        try env.set("TF_LOAD_DIRECT", direct);
        var boot = try only.open(a, io, root, 0, 1, null);
        defer boot.deinit();
        const linux = std.os.linux;
        const fd = boot.pack.handles.items[0].handle;
        try t.expectEqual(linux.E.PERM, linux.errno(linux.write(fd, "bad", 3)));
        try t.expectEqual(linux.E.PERM, linux.errno(linux.ftruncate(fd, 0)));
        try t.expectEqual(@import("core").exl3_layout.Codebook.mul1, try boot.pack.codebook(io, "head"));
    }
    var parsed = try manifest(&c);
    defer parsed.deinit();
    const tensors = try a.dupe(only.Tensor, parsed.value.tensors);
    defer a.free(tensors);
    for (tensors) |*entry| entry.marker = null;
    parsed.value.tensors = tensors;
    try save(&c, parsed.value);
    try t.expectError(error.BadPreparedManifest, only.open(a, io, root, 0, 1, null));
}
