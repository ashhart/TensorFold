const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! NF4 PLE rows: quantize oracle, bounds/alias refusals, cache header checks, and a checkpoint through Ngram.
        const std = @import("std");
        const core = @import("core");
        const ple = @import("cuda_ple.zig").NS(S);
        const fp8 = @import("cuda_ple_fp8.zig").NS(S);
        const nf4 = @import("cuda_ple_nf4.zig").NS(S);
        const quant = core.quant;
        const a = std.testing.allocator;
        const io = std.testing.io;
        const base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";

        /// The NF4 codebook in f64, the oracle's independent copy.
        const oracle_levels = [16]f64{
            -1,                   -0.6961928009986877,  -0.5250730514526367,  -0.39491748809814453,
            -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0,
            0.07958029955625534,  0.16093020141124725,  0.24611230194568634,  0.33791524171829224,
            0.44070982933044434,  0.5626170039176941,   0.7229568362236023,   1,
        };

        fn e4m3(byte: u8) f64 {
            const mag = byte & 127;
            if (mag == 127) return std.math.nan(f64);
            const e: i32 = @as(i32, mag >> 3) - 7;
            const value = if (mag < 8) @as(f64, @floatFromInt(mag)) / 512 else std.math.ldexp(1 + @as(f64, @floatFromInt(mag & 7)) / 8, e);
            return if (byte & 128 != 0) -value else value;
        }

        /// The f32 a BF16 bit pattern holds, for the oracle's independent decode.
        fn bf16f(bits: u16) f32 {
            return @bitCast(@as(u32, bits) << 16);
        }

        /// One e4m3 code's FP8-decoded value the way the shard LUT holds it: one BF16 rounding.
        fn sourceValue(code: u8, scale: f32) f64 {
            return bf16f(quant.convert.bf16(@as(f32, @floatCast(e4m3(code))) * scale));
        }

        /// The NF4 codebook as BF16-rounded f64 values: the oracle's search grid.
        fn oracleGrid(i: usize) f64 {
            return bf16f(quant.convert.bf16(@floatCast(oracle_levels[i])));
        }

        /// Quantize `values` the oracle's way: bf16(amax), the first index winning each argmin, BF16 LUT products.
        fn oracleRow(values: []const f64, out: []u16) void {
            var amax: f64 = 0;
            for (values) |v| amax = @max(amax, @abs(v));
            const row_scale_bits = quant.convert.bf16(@floatCast(amax));
            const scale: f32 = bf16f(row_scale_bits);
            for (values, out) |v, *o| {
                var best: usize = 7;
                if (scale != 0) {
                    var dist: f64 = std.math.inf(f64);
                    const q = v / scale;
                    for (0..16) |i| {
                        const d = @abs(q - oracleGrid(i));
                        if (d < dist) {
                            dist = d;
                            best = i;
                        }
                    }
                }
                o.* = quant.convert.bf16(bf16f(nf4.lut[best]) * scale);
            }
        }

        test "NF4 PLE rows: packed nibbles round-trip through scale against the f64 oracle" {
            const width = 16;
            var codes: [96 * width]u8 = undefined;
            for (&codes, 0..) |*c, i| {
                const v = (i * 37 + 11) % 254;
                c.* = @intCast(if (v == 0x7f) 0x7e else v); // the two NaN e4m3 codes stay out
            }
            for ([_]f32{ 1.0, 0.37123456, 0x1.0p-4 }) |scale| {
                const lut8 = try fp8.Lut.init(scale);
                const rb = comptime nf4.rowBytes(width);
                var packed_rows: [96 * rb]u8 = undefined;
                for (0..96) |r| nf4.packRow(codes[r * width ..][0..width], &lut8, packed_rows[r * rb ..][0..rb]);
                const table = try nf4.Table.init(&packed_rows, 96, width);
                var ids: [96]usize = undefined;
                for (&ids, 0..) |*id, i| id.* = 95 - i; // reversed order still decodes each row in place
                var got: [96 * width]u16 = undefined;
                try table.gather(&ids, &got);
                var want: [width]u16 = undefined;
                for (ids, 0..) |id, row| {
                    var values: [width]f64 = undefined;
                    for (0..width) |col| values[col] = sourceValue(codes[id * width + col], scale);
                    oracleRow(&values, &want);
                    try std.testing.expectEqualSlices(u16, &want, got[row * width ..][0..width]);
                }
            }
        }

        test "NF4 PLE rows: scale is bf16(amax), nibbles sit low-then-high, zero rows stay zero" {
            const width = 8;
            const lut8 = try fp8.Lut.init(1);
            var codes: [width]u8 = @splat(0);
            codes[3] = 0x38; // +1.0 in e4m3
            codes[7] = 0xb8; // -1.0
            var row: [nf4.rowBytes(width)]u8 = undefined;
            nf4.packRow(&codes, &lut8, &row);
            try std.testing.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, row[0..2], .little));
            try std.testing.expectEqual(@as(u8, 15), row[3] >> 4); // col 3 is the high nibble of byte 3
            try std.testing.expectEqual(@as(u8, 0), row[5] >> 4); // col 7 (-1.0) is the lowest level's nibble
            var zero: [nf4.rowBytes(width)]u8 = undefined;
            nf4.packRow(&@as([width]u8, @splat(0)), &lut8, &zero);
            try std.testing.expectEqual(@as(u16, 0), std.mem.readInt(u16, zero[0..2], .little));
            var out: [width]u16 = undefined;
            nf4.decodeRow(&zero, &out);
            try std.testing.expectEqualSlices(u16, &@as([width]u16, @splat(0)), &out);
        }

        test "NF4 PLE rows: bad shapes, rows, sizes and aliases refuse before writing" {
            const width = 16;
            var bytes: [4 * nf4.rowBytes(width)]u8 = @splat(0);
            try std.testing.expectError(error.BadNf4Table, nf4.Table.init(&bytes, 0, width));
            try std.testing.expectError(error.BadNf4Table, nf4.Table.init(&bytes, 4, 7));
            try std.testing.expectError(error.BadNf4Table, nf4.Table.init(bytes[0 .. bytes.len - 1], 4, width));
            try std.testing.expectError(error.BadNf4Table, nf4.Table.init(&bytes, std.math.maxInt(usize), width));
            const table = try nf4.Table.init(&bytes, 4, width);
            var out: [width]u16 = undefined;
            try std.testing.expectError(error.BadNf4Rows, table.gather(&.{4}, &out));
            try std.testing.expectError(error.BadNf4Rows, table.gather(&.{0}, out[0 .. width - 1]));
            const aliased: []u16 = @ptrCast(@alignCast(bytes[0 .. width * 2]));
            try std.testing.expectError(error.AliasedNf4Rows, table.gather(&.{0}, aliased));
        }

        const scale_bits: u16 = 0xBE53;

        fn codeAt(id: usize, col: usize) u8 {
            const v = (id * 7 + col * 13) % 255;
            return @intCast(if (v == 0x7f) 0x7e else v); // the e4m3 NaN code stays out
        }

        fn fixture(dir: std.Io.Dir) !void {
            const config =
                \\{"text_config":{"num_hidden_layers":2,"hidden_size":32,"vocab_size":100,"ple_layer_ids":[2],
                \\ "ngram_size":2,"heads_per_ngram":2,"ngram_vocab_size_base":13,"make_ngram_vocab_size_divisible_by":2,
                \\ "split_ngram_parts":2,"ple_embed_dim":32,"eos_token_id":99}}
            ;
            try dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
            const h = try ple.Hash.init(.{ .vocab = 100, .ngram = 2, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 32, .ple_index = 0 });
            var index: std.Io.Writer.Allocating = .init(a);
            defer index.deinit();
            try index.writer.writeAll("{\"weight_map\":{");
            for (0..2) |shard| {
                var name_buf: [32]u8 = undefined;
                const name = try std.fmt.bufPrint(&name_buf, "table-{d}.safetensors", .{shard});
                var header: std.Io.Writer.Allocating = .init(a);
                defer header.deinit();
                var data: std.ArrayList(u8) = .empty;
                defer data.deinit(a);
                const rows: usize = @intCast(h.starts[shard + 1] - h.starts[shard]);
                for (0..rows) |row| {
                    const id: usize = @intCast(h.starts[shard] + @as(i64, @intCast(row)));
                    for (0..16) |col| try data.append(a, codeAt(id, col));
                }
                if (shard > 0) try index.writer.writeByte(',');
                try header.writer.print("{{\"{s}.shard_{d}.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},16],\"data_offsets\":[0,{d}]}}", .{ base, shard, rows, data.items.len });
                try index.writer.print("\"{s}.shard_{d}.weight\":\"{s}\"", .{ base, shard, name });
                if (shard == 0) {
                    const begin = data.items.len;
                    try data.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, scale_bits)));
                    try header.writer.print(",\"{s}.weight_scale\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}", .{ base, begin, data.items.len });
                    try index.writer.print(",\"{s}.weight_scale\":\"{s}\"", .{ base, name });
                }
                try header.writer.writeByte('}');
                var image: std.Io.Writer.Allocating = .init(a);
                defer image.deinit();
                try image.writer.writeAll(&std.mem.toBytes(std.mem.nativeToLittle(u64, header.written().len)));
                try image.writer.writeAll(header.written());
                try image.writer.writeAll(data.items);
                try dir.writeFile(io, .{ .sub_path = name, .data = image.written() });
            }
            try index.writer.writeAll("}}");
            try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
        }

        /// Row `id`'s expected NF4 decode of the fixture's FP8 codes under `scale_bits`.
        fn oracleId(id: usize, out: []u16) void {
            const scale: f32 = bf16f(scale_bits);
            var values: [16]f64 = undefined;
            for (0..16) |col| values[col] = sourceValue(codeAt(id, col), scale);
            oracleRow(&values, out);
        }

        test "NF4 PLE through Ngram: first load caches NF4 rows, closes shard files, mmap==pread" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try fixture(tmp.dir);
            const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(path);
            var cache_tmp = std.testing.tmpDir(.{});
            defer cache_tmp.cleanup();
            const cache_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{cache_tmp.sub_path});
            defer a.free(cache_root);

            var g = try nf4.initNgram(a, io, path, true, cache_root);
            defer g.deinit();
            try std.testing.expectEqual(ple.Format.nf4, g.format);
            try std.testing.expectEqual(@as(usize, 0), g.files.items.len);
            for (0..2) |shard| {
                const o = g.nf4[shard].?;
                try std.testing.expectEqual(o.table.rows * nf4.rowBytes(16), o.table.bytes.len);
                try std.testing.expectEqual(.nf4, std.meta.activeTag(g.readers[shard].table));
            }
            const scale: f32 = bf16f(scale_bits);
            try std.testing.expectEqual(scale, g.scale);
            const boundary = [_]i64{ g.hash.starts[1] - 1, g.hash.starts[1] };
            var want: [16]u16 = undefined;
            var first_rows: [2 * 16]u16 = undefined;
            for ([_]@TypeOf(g.read_mode){ .mmap, .pread }) |read_mode| {
                g.read_mode = read_mode;
                var rows: [2 * 16]u16 = undefined;
                try g.fill(&boundary, &rows, 0, boundary.len);
                for (boundary, 0..) |id, row| {
                    oracleId(@intCast(id), &want);
                    try std.testing.expectEqualSlices(u16, &want, rows[row * 16 ..][0..16]);
                }
                if (read_mode == .mmap) first_rows = rows;
            }
            const tokens = [_]u32{ 7, 7, 12, 7, 3, 9, 12, 7, 1, 44, 63, 98 };
            var mapped: [tokens.len * 32]u16 = undefined;
            var positional: [tokens.len * 32]u16 = undefined;
            var mapped_xs: [tokens.len]f32 = undefined;
            var positional_xs: [tokens.len]f32 = undefined;
            var first = [_]i64{99};
            var second = first;
            g.read_mode = .mmap;
            try g.rows(&first, &tokens, &mapped, &mapped_xs);
            g.read_mode = .pread;
            try g.rows(&second, tokens[0..5], positional[0 .. 5 * 32], positional_xs[0..5]);
            try g.rows(&second, tokens[5..], positional[5 * 32 ..], positional_xs[5..]);
            try std.testing.expectEqualSlices(u16, &mapped, &positional);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&mapped_xs), std.mem.sliceAsBytes(&positional_xs));
            try std.testing.expectEqualSlices(i64, &first, &second);
            var hist = [_]i64{99};
            for (tokens, 0..) |token, t| {
                var ids: [2]i64 = undefined;
                try ple.lastIds(g.hash, &hist, token, &ids);
                hist = .{token};
                for (ids, 0..) |id, head| {
                    oracleId(@intCast(id), &want);
                    try std.testing.expectEqualSlices(u16, &want, mapped[t * 32 + head * 16 ..][0..16]);
                }
            }
            // The cache's shard files exist and a second load uses them without opening the FP8 shards.
            const dir = try nf4.cacheDir(a, io, cache_root, path);
            defer a.free(dir.path);
            for (0..2) |shard| {
                var name_buf: [40]u8 = undefined;
                const file_path = try std.fs.path.join(a, &.{ dir.path, try std.fmt.bufPrint(&name_buf, "shard_{d}.nf4", .{shard}) });
                defer a.free(file_path);
                const file = try std.Io.Dir.cwd().openFile(io, file_path, .{});
                file.close(io);
            }
            var g2 = try nf4.initNgram(a, io, path, true, cache_root);
            defer g2.deinit();
            try std.testing.expectEqual(ple.Format.nf4, g2.format);
            var rows2: [2 * 16]u16 = undefined;
            g2.read_mode = .mmap;
            try g2.fill(&boundary, &rows2, 0, boundary.len);
            try std.testing.expectEqualSlices(u16, &first_rows, &rows2);
        }

        test "NF4 PLE cache: header validates magic, geometry, scale and source identity" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(root);
            const dir: nf4.Dir = .{ .path = root, .source = @splat(0x5a) };
            const rows = 8;
            const width = 16;
            const scale: f32 = 0.375;
            var payload: [rows * nf4.rowBytes(width)]u8 = undefined;
            for (&payload, 0..) |*p, i| p.* = @truncate(i * 31);
            try nf4.publish(a, io, dir, 1, 3, rows, width, scale, &payload);
            var o = (try nf4.openCached(io, dir, 1, 3, rows, width, scale)).?;
            defer o.close();
            try std.testing.expectEqualSlices(u8, &payload, o.table.bytes);
            // Wrong shard, row count, width, scale or source all miss; the file is left for repair.
            try std.testing.expectEqual(@as(?nf4.Open, null), try nf4.openCached(io, dir, 0, 3, rows, width, scale));
            try std.testing.expectEqual(@as(?nf4.Open, null), try nf4.openCached(io, dir, 1, 4, rows, width, scale));
            try std.testing.expectEqual(@as(?nf4.Open, null), try nf4.openCached(io, dir, 1, 3, rows + 1, width, scale));
            try std.testing.expectEqual(@as(?nf4.Open, null), try nf4.openCached(io, dir, 1, 3, rows, width + 2, scale));
            try std.testing.expectEqual(@as(?nf4.Open, null), try nf4.openCached(io, dir, 1, 3, rows, width, scale * 2));
            const other: nf4.Dir = .{ .path = root, .source = @splat(0xa5) };
            try std.testing.expectEqual(@as(?nf4.Open, null), try nf4.openCached(io, other, 1, 3, rows, width, scale));
        }

        test "NF4 PLE cache: a corrupted header or tail misses and a republish repairs" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(root);
            const dir: nf4.Dir = .{ .path = root, .source = @splat(7) };
            var payload: [4 * nf4.rowBytes(16)]u8 = @splat(0x42);
            try nf4.publish(a, io, dir, 0, 1, 4, 16, 1.0, &payload);
            var name: [64]u8 = undefined;
            const path = try std.fmt.bufPrint(&name, "{s}/shard_0.nf4", .{root});
            {
                const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write });
                defer file.close(io);
                try file.writePositionalAll(io, "BADMAGIC", 0);
            }
            try std.testing.expectEqual(@as(?nf4.Open, null), try nf4.openCached(io, dir, 0, 1, 4, 16, 1.0));
            // A valid header over a truncated payload misses through the length check.
            try nf4.publish(a, io, dir, 0, 1, 4, 16, 1.0, &payload);
            var short: [nf4.header_size + nf4.rowBytes(16)]u8 = undefined;
            {
                const file = try std.Io.Dir.cwd().openFile(io, path, .{});
                defer file.close(io);
                _ = try file.readPositionalAll(io, &short, 0);
            }
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = &short });
            try std.testing.expectEqual(@as(?nf4.Open, null), try nf4.openCached(io, dir, 0, 1, 4, 16, 1.0));
            var payload2: [4 * nf4.rowBytes(16)]u8 = @splat(9);
            try nf4.publish(a, io, dir, 0, 1, 4, 16, 1.0, &payload2);
            var o = (try nf4.openCached(io, dir, 0, 1, 4, 16, 1.0)).?;
            defer o.close();
            try std.testing.expectEqualSlices(u8, &payload2, o.table.bytes);
        }

        test "NF4 PLE flag off keeps the FP8 path bit-exact" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try fixture(tmp.dir);
            const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(path);
            var g = try nf4.initNgram(a, io, path, false, null);
            defer g.deinit();
            try std.testing.expectEqual(ple.Format.fp8, g.format);
            const boundary = [_]i64{g.hash.starts[1] - 1};
            var rows: [16]u16 = undefined;
            try g.fill(&boundary, &rows, 0, 1);
            const scale: f32 = bf16f(scale_bits);
            for (0..16) |col| {
                const want = quant.convert.bf16(@as(f32, @floatCast(e4m3(codeAt(@intCast(boundary[0]), col)))) * scale);
                try std.testing.expectEqual(want, rows[col]);
            }
        }
    };
}
