const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The PLE n-gram table's location: index versus split directory, refusals by name, target layout, real table.
        const std = @import("std");
        const core = @import("core");
        const ple = @import("cuda_ple.zig").NS(S);
        const split = @import("cuda_ple_split.zig").NS(S);
        const gpa = std.testing.allocator;
        const io = std.testing.io;
        const base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";

        const Cfg = struct { shards: usize, per: usize, ngram: usize, dim: usize, base: u64, divisor: u64, vocab: u64, eos: u64 };
        const small: Cfg = .{ .shards = 2, .per = 2, .ngram = 2, .dim = 32, .base = 13, .divisor = 2, .vocab = 100, .eos = 99 };
        // the target checkpoint's table geometry (16 heads of width 160, 128 shards), with a small vocabulary
        const target: Cfg = .{ .shards = 128, .per = 8, .ngram = 3, .dim = 2560, .base = 13, .divisor = 128, .vocab = 1000, .eos = 999 };

        const Where = enum { index, split, both, none };
        const Mutate = enum { none, dtype_u8, dtype_bf16, rows, width, foreign_layer, shard_oob, scale_nan, scale_vector, truncate, scale_f32 };

        const Opts = struct {
            cfg: Cfg = small,
            /// Where each shard goes: the first `first_index` to the index, the rest to the split dir.
            shards: Where = .split,
            odd: ?usize = null,
            odd_where: Where = .none,
            scale: Where = .split,
            per_file: usize = 2,
            target_names: bool = false,
            decoys: bool = false,
            mutate: Mutate = .none,
            mutate_shard: usize = 1,
        };

        const scale_bits: u16 = 0xBE53;

        fn codeAt(id: usize, col: usize) u8 {
            return @intCast((id * 7 + col * 13) % 256);
        }

        fn e4m3(byte: u8) f64 {
            const mag = byte & 127;
            if (mag == 127) return std.math.nan(f64);
            const e: i32 = @as(i32, mag >> 3) - 7;
            const value = if (mag < 8) @as(f64, @floatFromInt(mag)) / 512 else std.math.ldexp(1 + @as(f64, @floatFromInt(mag & 7)) / 8, e);
            return if (byte & 128 != 0) -value else value;
        }

        fn rounded(value: f64) u16 {
            const v: f32 = @floatCast(value);
            const bits: u32 = @bitCast(v);
            const high = bits >> 16;
            const low = bits & 65535;
            return @intCast(high + @intFromBool(low > 32768 or (low == 32768 and high % 2 == 1)));
        }

        const Ent = struct { name: []const u8, dtype: []const u8, shape: [2]usize, rank: usize, data: []const u8 };

        const Files = struct {
            arena: std.heap.ArenaAllocator,
            map: std.StringArrayHashMapUnmanaged(std.ArrayList(Ent)) = .empty,

            fn add(f: *Files, path: []const u8, e: Ent) !void {
                const a = f.arena.allocator();
                const gop = try f.map.getOrPut(a, path);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                try gop.value_ptr.append(a, e);
            }
        };

        fn splitFile(a: std.mem.Allocator, o: Opts, shard: usize) ![]const u8 {
            if (o.target_names) {
                const n: usize = if (shard < 2) 5 else if (shard >= 126) 37 else 6 + (shard - 2) / 4;
                return std.fmt.allocPrint(a, "ple-table/model-{d:0>5}-of-00131.safetensors", .{n});
            }
            return std.fmt.allocPrint(a, "ple-table/part-{d}.safetensors", .{shard / o.per_file});
        }

        fn imageOf(a: std.mem.Allocator, ents: []const Ent, reverse: bool, cut: usize) ![]u8 {
            var header: std.Io.Writer.Allocating = .init(a);
            var data: std.ArrayList(u8) = .empty;
            try header.writer.writeByte('{');
            for (0..ents.len) |k| {
                const e = if (reverse) ents[ents.len - 1 - k] else ents[k];
                if (k > 0) try header.writer.writeByte(',');
                const begin = data.items.len;
                try data.appendSlice(a, e.data);
                if (e.rank == 2)
                    try header.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ e.name, e.dtype, e.shape[0], e.shape[1], begin, data.items.len })
                else
                    try header.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ e.name, e.dtype, e.shape[0], begin, data.items.len });
            }
            try header.writer.writeByte('}');
            var image: std.ArrayList(u8) = .empty;
            try image.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u64, header.written().len)));
            try image.appendSlice(a, header.written());
            try image.appendSlice(a, data.items);
            return image.items[0 .. image.items.len - cut];
        }

        /// Writes a model directory: config, index, the index's table file and the split directory, as `o` says.
        fn build(dir: std.Io.Dir, o: Opts) !void {
            var f: Files = .{ .arena = .init(gpa) };
            defer f.arena.deinit();
            const a = f.arena.allocator();
            const c = o.cfg;
            const config = try std.fmt.allocPrint(a,
                \\{{"text_config":{{"num_hidden_layers":2,"hidden_size":{d},"vocab_size":{d},"ple_layer_ids":[2],
                \\ "ngram_size":{d},"heads_per_ngram":{d},"ngram_vocab_size_base":{d},"make_ngram_vocab_size_divisible_by":{d},
                \\ "split_ngram_parts":{d},"ple_embed_dim":{d},"eos_token_id":{d}}}}}
            , .{ c.dim, c.vocab, c.ngram, c.per, c.base, c.divisor, c.shards, c.dim, c.eos });
            try dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
            const h = try ple.Hash.init(.{ .vocab = c.vocab, .ngram = c.ngram, .per = c.per, .base = c.base, .divisor = c.divisor, .shards = c.shards, .seed = 1234, .eos = @intCast(c.eos), .ple_dim = c.dim, .ple_index = 0 });
            const width = h.dh;
            var cut_file: []const u8 = "";
            for (0..c.shards) |shard| {
                const w: Where = if (o.odd != null and o.odd.? == shard) o.odd_where else o.shards;
                const rows: usize = @intCast(h.starts[shard + 1] - h.starts[shard]);
                var m = o.mutate;
                if (shard != o.mutate_shard) m = .none;
                var name: []const u8 = try std.fmt.allocPrint(a, "{s}.shard_{d}.weight", .{ base, shard });
                if (m == .foreign_layer) name = try std.fmt.allocPrint(a, "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{shard});
                if (m == .shard_oob) name = try std.fmt.allocPrint(a, "{s}.shard_{d}.weight", .{ base, c.shards });
                const r = if (m == .rows) rows + 1 else rows;
                const wd = if (m == .width) width + 1 else width;
                const esize: usize = if (m == .dtype_bf16) 2 else 1;
                const bytes = try a.alloc(u8, r * wd * esize);
                for (0..r) |row| for (0..wd) |col| {
                    const id: usize = @intCast(h.starts[shard] + @as(i64, @intCast(row)));
                    const code = codeAt(id, col);
                    for (0..esize) |k| bytes[(row * wd + col) * esize + k] = code;
                };
                const dtype: []const u8 = switch (m) {
                    .dtype_u8 => "U8",
                    .dtype_bf16 => "BF16",
                    else => "F8_E4M3",
                };
                const e: Ent = .{ .name = name, .dtype = dtype, .shape = .{ r, wd }, .rank = 2, .data = bytes };
                if (w == .index or w == .both) try f.add("table.safetensors", e);
                if (w == .split or w == .both) {
                    const sp = try splitFile(a, o, shard);
                    try f.add(sp, e);
                    if (m == .truncate) cut_file = sp;
                }
            }
            {
                const sbytes: []const u8 = switch (o.mutate) {
                    .scale_nan => &std.mem.toBytes(std.mem.nativeToLittle(u16, 0x7fc0)),
                    .scale_vector => &[4]u8{ 0x53, 0xBE, 0x53, 0xBE },
                    .scale_f32 => &std.mem.toBytes(std.mem.nativeToLittle(u32, @as(u32, scale_bits) << 16)),
                    else => &std.mem.toBytes(std.mem.nativeToLittle(u16, scale_bits)),
                };
                const e: Ent = .{
                    .name = base ++ ".weight_scale",
                    .dtype = if (o.mutate == .scale_f32) "F32" else "BF16",
                    .shape = .{ if (o.mutate == .scale_vector) 2 else 1, 0 },
                    .rank = 1,
                    .data = sbytes,
                };
                if (o.scale == .index or o.scale == .both) try f.add("table.safetensors", e);
                if (o.scale == .split or o.scale == .both) try f.add(try splitFile(a, o, 0), e);
            }
            if (o.decoys) {
                // every file carries tensors the main index maps too: never resolve them through the split directory
                const decoy: Ent = .{ .name = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers", .dtype = "I64", .shape = .{ 3, 0 }, .rank = 1, .data = &@as([24]u8, @splat(7)) };
                const other: Ent = .{ .name = "model.layers.10.mlp.down_proj.weight", .dtype = "U8", .shape = .{ 2, 2 }, .rank = 2, .data = &@as([4]u8, @splat(9)) };
                var keys: std.ArrayList([]const u8) = .empty;
                for (f.map.keys()) |k| try keys.append(a, k);
                for (keys.items) |k| {
                    try f.add(k, decoy);
                    try f.add(k, other);
                }
            }
            try f.add("main.safetensors", .{ .name = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers", .dtype = "I64", .shape = .{ 3, 0 }, .rank = 1, .data = &@as([24]u8, @splat(7)) });
            var index: std.Io.Writer.Allocating = .init(a);
            try index.writer.writeAll("{\"weight_map\":{");
            var first = true;
            var it = f.map.iterator();
            while (it.next()) |kv| {
                const path = kv.key_ptr.*;
                const in_split = std.mem.startsWith(u8, path, "ple-table/");
                const cut: usize = if (std.mem.eql(u8, path, cut_file)) 8 else 0;
                if (std.mem.indexOfScalar(u8, path, '/')) |_| try dir.createDirPath(io, "ple-table");
                try dir.writeFile(io, .{ .sub_path = path, .data = try imageOf(a, kv.value_ptr.items, o.target_names, cut) });
                if (in_split) continue;
                for (kv.value_ptr.items) |e| {
                    if (!first) try index.writer.writeByte(',');
                    first = false;
                    try index.writer.print("\"{s}\":\"{s}\"", .{ e.name, path });
                }
            }
            try index.writer.writeAll("}}");
            try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
        }

        fn pathOf(tmp: *std.testing.TmpDir) ![]u8 {
            return std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        }

        fn load(o: Opts) !ple.Ngram {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try build(tmp.dir, o);
            const path = try pathOf(&tmp);
            defer gpa.free(path);
            return ple.Ngram.init(gpa, io, path);
        }

        /// Loads under `o` and expects the refusal `err` whose detail line contains every needle.
        fn expectRefused(o: Opts, err: anyerror, needles: []const []const u8) !void {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try build(tmp.dir, o);
            const path = try pathOf(&tmp);
            defer gpa.free(path);
            try expectRefusedAt(path, err, needles);
        }

        fn expectRefusedAt(path: []const u8, err: anyerror, needles: []const []const u8) !void {
            try std.testing.expectError(err, ple.Ngram.init(gpa, io, path));
            for (needles) |n| {
                if (std.mem.indexOf(u8, split.detail(), n) == null) {
                    std.debug.print("detail {s} lacks {s}\n", .{ split.detail(), n });
                    return error.TestExpectedEqual;
                }
            }
        }

        fn expectRowsEqualOracle(g: *const ple.Ngram, tokens: []const u32) !void {
            const w = g.width();
            const out = try gpa.alloc(u16, tokens.len * w);
            defer gpa.free(out);
            const xs = try gpa.alloc(f32, tokens.len);
            defer gpa.free(xs);
            var hist: [8]i64 = @splat(0);
            const n = g.hash.n - 1;
            @memset(hist[0..n], @intCast(g.hash.eos));
            var first = hist;
            try g.rows(first[0..n], tokens, out, xs);
            const scale: f32 = @bitCast(@as(u32, scale_bits) << 16);
            for (tokens, 0..) |token, t| {
                var ids: [ple.max_heads]i64 = undefined;
                try ple.lastIds(g.hash, hist[0..n], token, ids[0..g.hash.heads]);
                for (0..n - 1) |i| hist[i] = hist[i + 1];
                hist[n - 1] = token;
                for (ids[0..g.hash.heads], 0..) |id, head| for (0..g.hash.dh) |col| {
                    const code = codeAt(@intCast(id), col);
                    const want = if (code & 127 == 127) @as(u16, 0x7fc0) else rounded(e4m3(code) * scale);
                    const got = out[t * w + head * g.hash.dh + col];
                    if (code & 127 == 127) try std.testing.expect(got & 0x7fc0 == 0x7fc0) else try std.testing.expectEqual(want, got);
                };
            }
        }

        test "PLE split: a table in ple-table/ loads and every row equals the index-resident load, in both read modes" {
            var a = try load(.{ .shards = .index, .scale = .index });
            defer a.deinit();
            var b = try load(.{ .shards = .split, .scale = .split });
            defer b.deinit();
            try std.testing.expectEqual(a.format, b.format);
            try std.testing.expectEqual(ple.Format.fp8, b.format);
            try std.testing.expectEqual(a.scale, b.scale);
            try std.testing.expectEqual(@as(usize, 1), a.files.items.len);
            try std.testing.expectEqual(@as(usize, 1), b.files.items.len);
            for (0..2) |s| try std.testing.expectEqualSlices(u8, a.tables8[s].codes, b.tables8[s].codes);
            const tokens = [_]u32{ 7, 7, 12, 7, 3, 9, 12, 7, 1, 44, 63, 98 };
            var xa: [tokens.len * 32]u16 = undefined;
            var xb: [tokens.len * 32]u16 = undefined;
            var sa: [tokens.len]f32 = undefined;
            var sb: [tokens.len]f32 = undefined;
            for ([_]@TypeOf(a.read_mode){ .mmap, .pread }) |mode| {
                a.read_mode = mode;
                b.read_mode = mode;
                var ha = [_]i64{99};
                var hb = [_]i64{99};
                try a.rows(&ha, &tokens, &xa, &sa);
                try b.rows(&hb, &tokens, &xb, &sb);
                try std.testing.expectEqualSlices(u16, &xa, &xb);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&sa), std.mem.sliceAsBytes(&sb));
                try std.testing.expectEqualSlices(i64, &ha, &hb);
            }
            // the scale's arithmetic is the index-resident one: e4m3(code) times the scale, rounded once to BF16
            try expectRowsEqualOracle(&b, &tokens);
        }

        test "PLE split: a scale stored as f32 is read through the split directory" {
            var g = try load(.{ .mutate = .scale_f32, .mutate_shard = 99 });
            defer g.deinit();
            try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, scale_bits) << 16)), g.scale);
        }

        test "PLE split: a missing table names shard 0 and says whether the directory was absent or empty" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try build(tmp.dir, .{ .shards = .none, .scale = .none });
            const path = try pathOf(&tmp);
            defer gpa.free(path);
            try expectRefusedAt(path, error.MissingTensor, &.{ "shard 0", "not there" });
            try tmp.dir.createDirPath(io, "ple-table");
            try expectRefusedAt(path, error.MissingTensor, &.{ "shard 0", "holds no table tensor" });
        }

        test "PLE split: a partial table names the missing shards (in the index, and in the split directory)" {
            try expectRefused(.{ .shards = .index, .scale = .index, .odd = 1, .odd_where = .none }, error.MissingTensor, &.{ "main index maps 1 of 2", "missing 1" });
            try expectRefused(.{ .shards = .split, .odd = 0, .odd_where = .none }, error.MissingTensor, &.{ "holds 1 of 2 shards", "missing 0" });
        }

        test "PLE split: a table split between the two sources is refused naming both sets" {
            try expectRefused(.{ .shards = .index, .odd = 1, .odd_where = .split, .scale = .index }, error.UnexpectedTensor, &.{ "split between", "main index 0", "ple-table: 1" });
        }

        test "PLE split: a shard in both sources is a duplicate naming the shard and the file" {
            try expectRefused(.{ .shards = .index, .odd = 1, .odd_where = .both, .scale = .index }, error.UnexpectedTensor, &.{ "shard 1 is in the main index and in", "part-0.safetensors" });
        }

        test "PLE split: the scale must come from the shards' own source, once" {
            try expectRefused(.{ .shards = .index, .scale = .split }, error.MissingTensor, &.{"table scale is only in"});
            try expectRefused(.{ .shards = .split, .scale = .index }, error.MissingTensor, &.{"table scale is only in the main index"});
            try expectRefused(.{ .shards = .split, .scale = .both }, error.UnexpectedTensor, &.{"table scale is in the main index and in"});
            try expectRefused(.{ .shards = .split, .scale = .none }, error.MissingTensor, &.{"weight_scale"});
        }

        test "PLE split: a wrong dtype, row count and width are refused naming expected and found" {
            try expectRefused(.{ .mutate = .dtype_u8 }, error.UnexpectedTensor, &.{ "shard_1.weight", "dtype u8", "expected f8_e4m3" });
            try expectRefused(.{ .mutate = .dtype_bf16 }, error.UnexpectedTensor, &.{ "dtype bf16", "expected f8_e4m3" });
            try expectRefused(.{ .mutate = .rows }, error.UnexpectedTensor, &.{ "shard_1.weight", "rows, expected" });
            try expectRefused(.{ .mutate = .width }, error.UnexpectedTensor, &.{ "shard_1.weight", "width 17, expected 16" });
        }

        test "PLE split: a non-finite or non-scalar scale is refused" {
            try expectRefused(.{ .mutate = .scale_nan, .mutate_shard = 99 }, error.UnexpectedTensor, &.{"not finite"});
            try expectRefused(.{ .mutate = .scale_vector, .mutate_shard = 99 }, error.UnexpectedTensor, &.{ "weight_scale", "one-element" });
        }

        test "PLE split: a shard index of split_ngram_parts and a table under another layer are refused by name" {
            try expectRefused(.{ .mutate = .shard_oob }, error.UnexpectedTensor, &.{ "shard_2.weight", "shard index 2", "outside [0, 2)" });
            try expectRefused(.{ .mutate = .foreign_layer }, error.UnexpectedTensor, &.{ "layers.2.ple", "layer 2 table" });
        }

        test "PLE split: a truncated shard file is refused naming the file" {
            try expectRefused(.{ .mutate = .truncate }, error.UnexpectedTensor, &.{ "part-0.safetensors", "cannot read the header" });
        }

        test "PLE split: a symlink loop in the split directory is refused, not waited on" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try build(tmp.dir, .{});
            try tmp.dir.symLink(io, "loop.safetensors", "ple-table/loop.safetensors", .{});
            const path = try pathOf(&tmp);
            defer gpa.free(path);
            try expectRefusedAt(path, error.UnexpectedTensor, &.{"loop.safetensors"});
        }

        test "PLE split: a README, a subdirectory and a table-free safetensors file in ple-table/ are ignored" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try build(tmp.dir, .{});
            try tmp.dir.writeFile(io, .{ .sub_path = "ple-table/README_upstream_table.md", .data = "docs" });
            try tmp.dir.createDirPath(io, "ple-table/sub.safetensors.d");
            try tmp.dir.writeFile(io, .{ .sub_path = "ple-table/notes.txt", .data = "x" });
            const path = try pathOf(&tmp);
            defer gpa.free(path);
            var g = try ple.Ngram.init(gpa, io, path);
            g.deinit();
        }

        test "PLE split: the target checkpoint's layout (33 files, 128 shards, decoys) admits and resolves each shard to its file" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const o: Opts = .{ .cfg = target, .shards = .split, .scale = .split, .target_names = true, .decoys = true };
            try build(tmp.dir, o);
            const path = try pathOf(&tmp);
            defer gpa.free(path);
            var g = try ple.Ngram.init(gpa, io, path);
            defer g.deinit();
            try std.testing.expectEqual(ple.Format.fp8, g.format);
            try std.testing.expectEqual(@as(usize, 160), g.hash.dh);
            try std.testing.expectEqual(@as(usize, 33), g.files.items.len);
            for (0..128) |s| {
                try std.testing.expectEqual(@as(usize, 160), g.tables8[s].width);
                const want = try std.fmt.allocPrint(gpa, "model-{d:0>5}-of-00131.safetensors", .{@as(usize, if (s < 2) 5 else if (s >= 126) 37 else 6 + (s - 2) / 4)});
                defer gpa.free(want);
                var found = false;
                for (g.files.items) |*f| if (std.mem.endsWith(u8, f.file.path, want)) {
                    found = true;
                    const rows = g.tables8[s].rows;
                    const tname = try std.fmt.allocPrint(gpa, "{s}.shard_{d}.weight", .{ base, s });
                    defer gpa.free(tname);
                    const t = f.file.get(tname) orelse return error.MissingTensor;
                    try std.testing.expectEqual(rows, t.dim(0));
                    try std.testing.expectEqual(@intFromPtr(t.bytes.ptr), @intFromPtr(g.tables8[s].codes.ptr));
                };
                try std.testing.expect(found);
            }
            // the decoys are never resolved through the split directory
            const index_path = try std.fs.path.join(gpa, &.{ path, "model.safetensors.index.json" });
            defer gpa.free(index_path);
            const text = try std.Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(1 << 20));
            defer gpa.free(text);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
            defer parsed.deinit();
            var loc = try split.locate(gpa, io, path, try core.safetensors.index.weightMap(parsed.value), 128);
            defer loc.deinit();
            try std.testing.expectEqual(split.Source.split, loc.source);
            try std.testing.expectEqual(@as(usize, 129), loc.paths.count());
            try std.testing.expect(loc.pathOf("model.language_model.layers.1.ple.ple_embedding.layer_multipliers") == null);
            try std.testing.expect(loc.pathOf("model.layers.10.mlp.down_proj.weight") == null);
        }

        test "PLE split: both TP ranks load the same table from the same directory; a rank with no table is refused by name" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try build(tmp.dir, .{});
            const path = try pathOf(&tmp);
            defer gpa.free(path);
            var r0 = try ple.Ngram.init(gpa, io, path);
            defer r0.deinit();
            var r1 = try ple.Ngram.init(gpa, io, path);
            defer r1.deinit();
            for (0..2) |s| try std.testing.expectEqualSlices(u8, r0.tables8[s].codes, r1.tables8[s].codes);
            var empty = std.testing.tmpDir(.{});
            defer empty.cleanup();
            try build(empty.dir, .{ .shards = .none, .scale = .none });
            const p2 = try pathOf(&empty);
            defer gpa.free(p2);
            try expectRefusedAt(p2, error.MissingTensor, &.{"shard 0"});
        }

        test "PLE split: the real target snapshot (TF_QWEN_DIR) holds 33 files and 128 shards of 2500012 x 160 f8_e4m3 and loads" {
            const dir = @import("sys").getenv("TF_QWEN_DIR") orelse return error.SkipZigTest;
            std.debug.print("PLE table: azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound @ 1464274120d36a4d8fcaa934552334a7d83ce0fd, dir {s}\n", .{dir});
            var g = try ple.Ngram.init(gpa, io, dir);
            defer g.deinit();
            try std.testing.expectEqual(ple.Format.fp8, g.format);
            try std.testing.expectEqual(@as(usize, 33), g.files.items.len);
            try std.testing.expectEqual(@as(usize, 128), g.hash.shards);
            for (0..128) |s| {
                try std.testing.expectEqual(@as(usize, 2_500_012), g.tables8[s].rows);
                try std.testing.expectEqual(@as(usize, 160), g.tables8[s].width);
            }
            try std.testing.expect(std.math.isFinite(g.scale) and g.scale > 0);
            const tokens = [_]u32{12345};
            var out: [2560]u16 = undefined;
            var xs: [1]f32 = undefined;
            var hist = [_]i64{ 248044, 248044 };
            try g.rows(&hist, &tokens, &out, &xs);
            var hist2 = [_]i64{ 248044, 248044 };
            var ids: [16]i64 = undefined;
            try ple.lastIds(g.hash, &hist2, 12345, &ids);
            for (ids, 0..) |id, head| {
                const loc = try g.hash.locate(id);
                for (0..160) |col| {
                    const code = g.tables8[loc.shard].codes[loc.local * 160 + col];
                    const want = rounded(e4m3(code) * g.scale);
                    const got = out[head * 160 + col];
                    if (code & 127 == 127) try std.testing.expect(got & 0x7fc0 == 0x7fc0) else try std.testing.expectEqual(want, got);
                }
            }
        }
    };
}
