const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Where the PLE n-gram table lives: the main index (S1) or the header set of `<model_dir>/ple-table/` (S2).
        const std = @import("std");
        const core = @import("core");
        const ple = @import("cuda_ple.zig").NS(S);

        const Tensor = core.safetensors.Tensor;
        const dir_name = "ple-table";
        const marker = ".ple.ple_embedding.ngram_embedding.";

        pub const Source = enum { index, split };

        const Kind = union(enum) {
            /// `shard_<i>.<part>` or `shards.<i>.<part>`.
            shard: struct { index: usize, nested: bool, part: []const u8 },
            /// Any other name under the table's prefix (the scale tensors).
            table: []const u8,
        };

        const Parsed = struct { modelopt: bool, layer: usize, kind: Kind };

        threadlocal var detail_buf: [768]u8 = undefined;
        threadlocal var detail_len: usize = 0;

        /// The detail line of the most recent refusal on this thread.
        pub fn detail() []const u8 {
            return detail_buf[0..detail_len];
        }

        fn refuse(comptime fmt: []const u8, args: anytype, err: anyerror) anyerror {
            const text = std.fmt.bufPrint(&detail_buf, "flashnext: PLE n-gram table refused: " ++ fmt, args) catch blk: {
                const cut = "flashnext: PLE n-gram table refused: (detail too long)";
                @memcpy(detail_buf[0..cut.len], cut);
                break :blk detail_buf[0..cut.len];
            };
            detail_len = text.len;
            std.log.warn("{s}", .{text});
            return err;
        }

        fn parse(name: []const u8) ?Parsed {
            const modelopt = std.mem.startsWith(u8, name, "model.language_model.layers.");
            const head = if (modelopt) "model.language_model.layers." else "language_model.model.layers.";
            if (!std.mem.startsWith(u8, name, head)) return null;
            const rest = name[head.len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
            const layer = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
            const after = rest[dot..];
            if (!std.mem.startsWith(u8, after, marker)) return null;
            const tail = after[marker.len..];
            if (std.mem.startsWith(u8, tail, "shards.")) {
                const t = tail["shards.".len..];
                const d = std.mem.indexOfScalar(u8, t, '.') orelse return .{ .modelopt = modelopt, .layer = layer, .kind = .{ .table = tail } };
                const i = std.fmt.parseInt(usize, t[0..d], 10) catch return .{ .modelopt = modelopt, .layer = layer, .kind = .{ .table = tail } };
                return .{ .modelopt = modelopt, .layer = layer, .kind = .{ .shard = .{ .index = i, .nested = true, .part = t[d + 1 ..] } } };
            }
            if (std.mem.startsWith(u8, tail, "shard_")) {
                const t = tail["shard_".len..];
                const d = std.mem.indexOfScalar(u8, t, '.') orelse return .{ .modelopt = modelopt, .layer = layer, .kind = .{ .table = tail } };
                const i = std.fmt.parseInt(usize, t[0..d], 10) catch return .{ .modelopt = modelopt, .layer = layer, .kind = .{ .table = tail } };
                return .{ .modelopt = modelopt, .layer = layer, .kind = .{ .shard = .{ .index = i, .nested = false, .part = t[d + 1 ..] } } };
            }
            return .{ .modelopt = modelopt, .layer = layer, .kind = .{ .table = tail } };
        }

        fn isScale(rest: []const u8) bool {
            return std.mem.eql(u8, rest, "weight_scale") or std.mem.eql(u8, rest, "weight_scale_2");
        }

        /// One source's table facts: which shards' weight tensors it maps, and whether it supplies the table scale.
        const Census = struct {
            has: [128]bool = @splat(false),
            count: usize = 0,
            scale: bool = false,

            fn add(c: *Census, i: usize) void {
                if (!c.has[i]) c.count += 1;
                c.has[i] = true;
            }
        };

        pub const Located = struct {
            gpa: std.mem.Allocator,
            source: Source,
            /// Split source only: every table-prefix tensor name in `ple-table/` -> the file that holds it.
            paths: std.StringHashMapUnmanaged([]const u8) = .empty,
            arena: std.heap.ArenaAllocator,

            pub fn deinit(l: *Located) void {
                l.paths.deinit(l.gpa);
                l.arena.deinit();
            }

            /// The file a table tensor resolves to in the split directory.
            pub fn pathOf(l: *const Located, name: []const u8) ?[]const u8 {
                return l.paths.get(name);
            }
        };

        /// Decide where the table lives. Refuses before any shard is opened.
        pub fn locate(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, wm: std.json.ObjectMap, shards: usize) !Located {
            var l: Located = .{ .gpa = gpa, .source = .index, .arena = .init(gpa) };
            errdefer l.deinit();
            const a = l.arena.allocator();

            var s1: Census = .{};
            for (wm.keys()) |key| {
                const p = parse(key) orelse continue;
                if (p.layer != ple.layer) continue;
                switch (p.kind) {
                    .shard => |s| {
                        if (s.index >= shards) return refuse("layer {d} tensor {s} has shard index {d}, outside [0, {d}) (main index)", .{ ple.layer, key, s.index, shards }, error.UnexpectedTensor);
                        if (std.mem.eql(u8, s.part, "weight")) s1.add(s.index);
                    },
                    .table => |t| if (isScale(t)) {
                        s1.scale = true;
                    },
                }
            }

            var s2: Census = .{};
            var owner: [128][]const u8 = undefined; // the file that holds each split shard's weight
            var flat_seen = false;
            var nested_seen = false;
            var modelopt_seen = false;
            var legacy_seen = false;
            var scale_file: []const u8 = "";
            var files: usize = 0;
            var absent = true;

            const table_dir = try std.fs.path.join(a, &.{ model_dir, dir_name });
            var dir_opt: ?std.Io.Dir = std.Io.Dir.cwd().openDir(io, table_dir, .{ .iterate = true }) catch |err| switch (err) {
                error.FileNotFound => null,
                else => return refuse("cannot open the split directory {s}: {s}", .{ table_dir, @errorName(err) }, error.UnexpectedTensor),
            };
            if (dir_opt) |*dir| {
                defer dir.close(io);
                absent = false;
                var names: std.ArrayList([]const u8) = .empty;
                var it = dir.iterate();
                while (it.next(io) catch |err| return refuse("cannot list the split directory {s}: {s}", .{ table_dir, @errorName(err) }, error.UnexpectedTensor)) |e| {
                    if (e.kind != .file and e.kind != .sym_link) continue;
                    if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
                    try names.append(a, try a.dupe(u8, e.name));
                }
                std.mem.sort([]const u8, names.items, {}, struct {
                    fn lt(_: void, x: []const u8, y: []const u8) bool {
                        return std.mem.lessThan(u8, x, y);
                    }
                }.lt);
                for (names.items) |fname| {
                    const path = try std.fs.path.join(a, &.{ table_dir, fname });
                    var meta = core.safetensors.Metadata.read(gpa, io, path) catch |err|
                        return refuse("cannot read the header of {s}: {s}", .{ path, @errorName(err) }, error.UnexpectedTensor);
                    defer meta.deinit();
                    var kept = false;
                    for (meta.names.keys()) |key| {
                        const p = parse(key) orelse continue; // I4: nothing outside the table's prefix is taken
                        if (p.layer != ple.layer)
                            return refuse("tensor {s} in {s} is a layer {d} table; this engine serves layer {d}", .{ key, path, p.layer, ple.layer }, error.UnexpectedTensor);
                        switch (p.kind) {
                            .shard => |s| {
                                if (s.index >= shards)
                                    return refuse("tensor {s} in {s} has shard index {d}, outside [0, {d})", .{ key, path, s.index, shards }, error.UnexpectedTensor);
                                if (s.nested) nested_seen = true else flat_seen = true;
                            },
                            .table => |t| if (isScale(t)) {
                                if (s2.scale and !std.mem.eql(u8, scale_file, path))
                                    return refuse("the table scale is in two files: {s} and {s}", .{ scale_file, path }, error.UnexpectedTensor);
                                s2.scale = true;
                                scale_file = path;
                            } else continue,
                        }
                        if (p.modelopt) modelopt_seen = true else legacy_seen = true;
                        const gop = try l.paths.getOrPut(gpa, try a.dupe(u8, key));
                        if (gop.found_existing and !std.mem.eql(u8, gop.value_ptr.*, path))
                            return refuse("{s} is in two files: {s} and {s}", .{ key, gop.value_ptr.*, path }, error.UnexpectedTensor);
                        gop.value_ptr.* = path;
                        kept = true;
                        switch (p.kind) {
                            .shard => |s| if (std.mem.eql(u8, s.part, "weight")) {
                                s2.add(s.index);
                                owner[s.index] = path;
                            },
                            .table => {},
                        }
                    }
                    if (kept) files += 1;
                }
            }
            if (nested_seen and flat_seen)
                return refuse("the split directory {s} mixes the shard_<i> and shards.<i> spellings", .{table_dir}, error.UnexpectedTensor);
            if (modelopt_seen and legacy_seen)
                return refuse("the split directory {s} mixes two name prefixes", .{table_dir}, error.UnexpectedTensor);

            // 1. duplicated: a shard in both sources
            var dup_first: ?usize = null;
            for (0..shards) |i| if (s1.has[i] and s2.has[i]) {
                dup_first = i;
                break;
            };
            if (dup_first) |i|
                return refuse("shard {d} is in the main index and in {s}", .{ i, owner[i] }, error.UnexpectedTensor);

            if (s1.count == shards and s2.count == 0) {
                // 2. index-resident: the loader's own path. A scale only in S2 is a mixed table.
                if (s2.scale and !s1.scale)
                    return refuse("the shards are in the main index but the table scale is only in {s}", .{scale_file}, error.MissingTensor);
                if (s2.scale)
                    return refuse("the table scale is in the main index and in {s}", .{scale_file}, error.UnexpectedTensor);
                l.source = .index;
                return l;
            }
            if (s1.count == 0 and s2.count == shards) {
                // 3. split-directory-resident
                if (s1.scale and !s2.scale)
                    return refuse("the shards are in {s} but the table scale is only in the main index", .{table_dir}, error.MissingTensor);
                if (s1.scale)
                    return refuse("the table scale is in the main index and in {s}", .{scale_file}, error.UnexpectedTensor);
                l.source = .split;
                return l;
            }
            if (s1.count == 0 and s2.count == 0) {
                // 4. missing
                return refuse("shard 0 of layer {d} is in neither the main index nor the split directory {s} ({s})", .{
                    ple.layer, table_dir, if (absent) "the directory is not there" else "the directory holds no table tensor",
                }, error.MissingTensor);
            }
            if (s2.count == 0) {
                // 5. partial, in the index
                return refuse("the main index maps {d} of {d} shards; missing {f}", .{ s1.count, shards, MissingList{ .c = &s1, .n = shards } }, error.MissingTensor);
            }
            if (s1.count == 0) {
                // 6. partial, in the split directory
                return refuse("the split directory {s} holds {d} of {d} shards in {d} files; missing {f}", .{ table_dir, s2.count, shards, files, MissingList{ .c = &s2, .n = shards } }, error.MissingTensor);
            }
            // 7. mixed
            return refuse("the table is split between the sources: shards only in the main index {f}; shards only in {s}: {f}", .{
                ListOf{ .c = &s1, .n = shards }, table_dir, ListOf{ .c = &s2, .n = shards },
            }, error.UnexpectedTensor);
        }

        const MissingList = struct {
            c: *const Census,
            n: usize,

            pub fn format(m: MissingList, w: *std.Io.Writer) std.Io.Writer.Error!void {
                var shown: usize = 0;
                for (0..m.n) |i| if (!m.c.has[i]) {
                    if (shown == 8) return w.writeAll(", ...");
                    if (shown > 0) try w.writeAll(", ");
                    try w.print("{d}", .{i});
                    shown += 1;
                };
            }
        };

        const ListOf = struct {
            c: *const Census,
            n: usize,

            pub fn format(m: ListOf, w: *std.Io.Writer) std.Io.Writer.Error!void {
                var shown: usize = 0;
                for (0..m.n) |i| if (m.c.has[i]) {
                    if (shown == 8) return w.writeAll(", ...");
                    if (shown > 0) try w.writeAll(", ");
                    try w.print("{d}", .{i});
                    shown += 1;
                };
            }
        };

        /// The file a shard's weight resolves to, and the spelling that matched; the index route is the loader's own.
        pub fn shardPath(l: *const Located, gpa: std.mem.Allocator, model_dir: []const u8, wm: std.json.ObjectMap, shard: usize, modelopt: bool) !struct { path: []u8, nested: bool } {
            var key: [180]u8 = undefined;
            switch (l.source) {
                .index => {
                    var nested = false;
                    const mapped = if (wm.get(try ple.partNameFor(&key, shard, false, "weight", modelopt))) |v|
                        v.string
                    else blk: {
                        nested = true;
                        break :blk (wm.get(try ple.partNameFor(&key, shard, true, "weight", modelopt)) orelse return error.MissingTensor).string;
                    };
                    return .{ .path = try std.fs.path.join(gpa, &.{ model_dir, mapped }), .nested = nested };
                },
                .split => {
                    if (l.pathOf(try ple.partNameFor(&key, shard, false, "weight", modelopt))) |p| return .{ .path = try gpa.dupe(u8, p), .nested = false };
                    if (l.pathOf(try ple.partNameFor(&key, shard, true, "weight", modelopt))) |p| return .{ .path = try gpa.dupe(u8, p), .nested = true };
                    return refuse("shard {d} weight is not in the split directory", .{shard}, error.MissingTensor);
                },
            }
        }

        /// Per-tensor admission for a split-resident shard: dtype, rank, rows, width and extent, each refusal named.
        pub fn admit(path: []const u8, name: []const u8, w: Tensor, dtype: core.safetensors.DType, rows: usize, width: ?usize) !void {
            if (w.dtype != dtype)
                return refuse("tensor {s} in {s} has dtype {s}, expected {s}", .{ name, path, @tagName(w.dtype), @tagName(dtype) }, error.UnexpectedTensor);
            if (w.rank != 2)
                return refuse("tensor {s} in {s} has rank {d}, expected 2", .{ name, path, w.rank }, error.UnexpectedTensor);
            if (w.dim(0) != rows)
                return refuse("tensor {s} in {s} has {d} rows, expected {d}", .{ name, path, w.dim(0), rows }, error.UnexpectedTensor);
            if (width) |dh| {
                if (w.dim(1) != dh)
                    return refuse("tensor {s} in {s} has width {d}, expected {d}", .{ name, path, w.dim(1), dh }, error.UnexpectedTensor);
                if (w.bytes.len != rows * dh)
                    return refuse("tensor {s} in {s} holds {d} bytes, expected {d}", .{ name, path, w.bytes.len, rows * dh }, error.UnexpectedTensor);
            }
        }

        /// A split-resident scale: present in the table's source, one element, f32, f64 or bf16, finite.
        pub fn scalePath(l: *const Located, name: []const u8, required: bool) !?[]const u8 {
            return l.pathOf(name) orelse if (required)
                refuse("the table scale {s} is not in the split directory", .{name}, error.MissingTensor)
            else
                null;
        }

        /// A scale that could not be read: not one element, not f32/f64/bf16, or its file unreadable.
        pub fn scaleFailed(path: []const u8, name: []const u8, err: anyerror) anyerror {
            return refuse("the table scale {s} in {s} is not a one-element f32, f64 or bf16 tensor ({s})", .{ name, path, @errorName(err) }, err);
        }

        pub fn checkScale(path: []const u8, name: []const u8, value: f32) !void {
            if (!std.math.isFinite(value))
                return refuse("the table scale {s} in {s} is not finite", .{ name, path }, error.UnexpectedTensor);
        }

        test {
            _ = @import("cuda_ple_split_test.zig").NS(S);
        }
    };
}
