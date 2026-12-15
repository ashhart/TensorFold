const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Borrowed FP8 n-gram rows (E4M3 codes times one table scale), and a ModelOpt open.
        const std = @import("std");
        const core = @import("core");
        const ple = @import("cuda_ple.zig").NS(S);
        const ple_reader = @import("cuda_ple_reader.zig").NS(S);
        const quant = core.quant;
        const Tensor = core.safetensors.Tensor;

        pub const Error = error{ BadFp8Table, BadFp8Rows, AliasedFp8Rows };

        pub const Lut = struct {
            values: [256]u16,

            pub fn init(scale: f32) Error!Lut {
                if (!std.math.isFinite(scale)) return error.BadFp8Table;
                var lut: Lut = undefined;
                for (&lut.values, 0..) |*entry, i| {
                    const code: u8 = @intCast(i);
                    const value: f32 = @floatCast(quant.fp8.e4m3(code));
                    entry.* = quant.convert.bf16(value * scale);
                }
                return lut;
            }
        };

        pub fn decodeRow(lut: *const Lut, codes: []const u8, out: []u16) void {
            std.debug.assert(codes.len == out.len);
            for (codes, out) |code, *dst| {
                dst.* = lut.values[code];
            }
        }

        pub const Table = struct {
            codes: []const u8,
            rows: usize,
            width: usize,
            lut: *const Lut,

            /// The caller retains the row-major E4M3 codes and the immutable LUT for their scale.
            pub fn init(weight: Tensor, lut: *const Lut) Error!Table {
                if (weight.rank != 2 or weight.dtype != .f8_e4m3 or weight.dim(0) == 0 or weight.dim(1) == 0)
                    return error.BadFp8Table;
                const size = std.math.mul(usize, weight.dim(0), weight.dim(1)) catch return error.BadFp8Table;
                if (weight.bytes.len != size) return error.BadFp8Table;
                return .{ .codes = weight.bytes, .rows = weight.dim(0), .width = weight.dim(1), .lut = lut };
            }

            /// Token-major requested rows, with FP32 products rounded once to BF16; malformed requests write nothing.
            pub fn gather(t: Table, ids: []const usize, out: []u16) Error!void {
                const count = std.math.mul(usize, ids.len, t.width) catch return error.BadFp8Rows;
                if (out.len != count or count > std.math.maxInt(usize) / @sizeOf(u16)) return error.BadFp8Rows;
                for (ids) |id| if (id >= t.rows) return error.BadFp8Rows;
                const bytes = std.mem.sliceAsBytes(out);
                if (overlaps(bytes, t.codes) or overlaps(bytes, std.mem.sliceAsBytes(ids)) or
                    overlaps(bytes, std.mem.asBytes(t.lut))) return error.AliasedFp8Rows;
                for (ids, 0..) |id, row| {
                    decodeRow(t.lut, t.codes[id * t.width ..][0..t.width], out[row * t.width ..][0..t.width]);
                }
            }
        };

        fn overlaps(a: []const u8, b: []const u8) bool {
            if (a.len == 0 or b.len == 0) return false;
            const x = @intFromPtr(a.ptr);
            const y = @intFromPtr(b.ptr);
            return if (x <= y) y - x < a.len else x - y < b.len;
        }

        /// A ModelOpt table's row format, from shard 0's weight dtype (U8: NVFP4, F8_E4M3: FP8).
        pub fn format(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, wm: std.json.ObjectMap, name: []const u8) !ple.Format {
            const file = wm.get(name) orelse return error.MissingTensor;
            const path = try std.fs.path.join(gpa, &.{ dir, file.string });
            defer gpa.free(path);
            return formatAt(gpa, io, path, name);
        }

        /// `format` for a shard 0 whose file is already known.
        pub fn formatAt(gpa: std.mem.Allocator, io: std.Io, path: []const u8, name: []const u8) !ple.Format {
            var opened = try ple.Open.load(gpa, io, path);
            defer opened.close(gpa);
            const t = opened.file.get(name) orelse return error.MissingTensor;
            return switch (t.dtype) {
                .u8 => .nvfp4,
                .f8_e4m3 => .fp8,
                else => error.UnexpectedTensor,
            };
        }

        /// One shard's ModelOpt table (NVFP4 with E4M3 scales a 16 values, or FP8 rows) and its positional reader.
        pub fn openShard(g: *ple.Ngram, file: *ple.Open, shard: usize, nested: bool, w: Tensor) !void {
            if (g.format == .fp8) {
                // Shards open in order and share the scale. The first file owns the LUT through Ngram.deinit.
                const lut: *const Lut = if (shard == 0) blk: {
                    const values = try Lut.init(g.scale);
                    const owned = try file.file.arena.allocator().create(Lut);
                    owned.* = values;
                    break :blk owned;
                } else g.tables8[0].lut;
                const table = try Table.init(w, lut);
                if (table.width != g.hash.dh) return error.UnexpectedTensor;
                g.tables8[shard] = table;
                g.readers[shard] = ple_reader.Reader.initFp8(&file.file, file.io, table);
                return;
            }
            var key: [180]u8 = undefined;
            const sc = try file.tensor(try ple.partNameFor(&key, shard, nested, "weight_scale", true), .f8_e4m3);
            const table = try core.nvfp4_rows.Table.init(w, sc, g.scale);
            if (table.width != g.hash.dh) return error.UnexpectedTensor;
            g.tables[shard] = table;
            g.readers[shard] = ple_reader.Reader.init(&file.file, file.io, table);
        }

        test {
            _ = @import("cuda_ple_fp8_test.zig").NS(S);
        }
    };
}
