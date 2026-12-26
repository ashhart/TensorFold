const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Cached NF4 PLE rows: a per-row BF16 scale plus packed 4-bit codes, published atomically per shard.
        const std = @import("std");
        const core = @import("core");
        const ple = @import("cuda_ple.zig").NS(S);
        const ple_fp8 = @import("cuda_ple_fp8.zig").NS(S);
        const ple_reader = @import("cuda_ple_reader.zig").NS(S);
        const ple_split = @import("cuda_ple_split.zig").NS(S);
        const ple_scale = @import("cuda_ple_scale.zig").NS(S);
        const quant = core.quant;
        const Io = std.Io;

        pub const Error = error{ BadNf4Table, BadNf4Rows, AliasedNf4Rows };

        /// NormalFloat4's sixteen quantiles, ascending.
        pub const levels: [16]f32 = .{
            -1,                   -0.6961928009986877,  -0.5250730514526367,  -0.39491748809814453,
            -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0,
            0.07958029955625534,  0.16093020141124725,  0.24611230194568634,  0.33791524171829224,
            0.44070982933044434,  0.5626170039176941,   0.7229568362236023,   1,
        };
        /// The 16-entry BF16 LUT each nibble decodes through.
        pub const lut: [16]u16 = blk: {
            var l: [16]u16 = undefined;
            for (levels, 0..) |v, i| l[i] = quant.convert.bf16(v);
            break :blk l;
        };

        /// A row is a 2-byte scale plus two columns a byte.
        pub fn rowBytes(width: usize) usize {
            return 2 + width / 2;
        }
        pub const header_size = 64;
        const magic = "TFN4PLE1";

        fn level(i: usize) f32 {
            return @bitCast(@as(u32, lut[i]) << 16);
        }

        fn nearest(q: f32) u8 {
            var best: u8 = 0;
            var dist: f32 = std.math.inf(f32);
            for (0..16) |i| {
                const d = @abs(q - level(i));
                if (d < dist) {
                    dist = d;
                    best = @intCast(i);
                }
            }
            return best;
        }

        /// One packed row (scale, then two columns a byte) dequantized into `out`.
        pub fn decodeRow(row: []const u8, out: []u16) void {
            const scale: f32 = @bitCast(@as(u32, std.mem.readInt(u16, row[0..2], .little)) << 16);
            for (0..out.len) |col| {
                const byte = row[2 + col / 2];
                const nib = if (col % 2 == 0) byte & 15 else byte >> 4;
                out[col] = quant.convert.bf16(level(nib) * scale);
            }
        }

        /// FP8 codes decoded through the table's LUT, packed as bf16(amax) then NF4 nibbles.
        pub fn packRow(codes: []const u8, lut8: *const ple_fp8.Lut, out: []u8) void {
            std.debug.assert(out.len == rowBytes(codes.len));
            var amax: f32 = 0;
            for (codes) |c| {
                const v: f32 = @bitCast(@as(u32, lut8.values[c]) << 16);
                amax = @max(amax, @abs(v));
            }
            const scale_bits = quant.convert.bf16(amax);
            std.mem.writeInt(u16, out[0..2], scale_bits, .little);
            const scale: f32 = @bitCast(@as(u32, scale_bits) << 16);
            @memset(out[2..], 0);
            for (codes, 0..) |c, col| {
                const v: f32 = @bitCast(@as(u32, lut8.values[c]) << 16);
                const nib: u8 = if (scale == 0) 7 else nearest(v / scale);
                out[2 + col / 2] |= nib << @intCast(4 * (col & 1));
            }
        }

        /// Borrowed NF4 rows from a mapped cache file's payload.
        pub const Table = struct {
            bytes: []const u8,
            rows: usize,
            width: usize,

            pub fn init(bytes: []const u8, rows: usize, width: usize) Error!Table {
                const size = std.math.mul(usize, rows, rowBytes(width)) catch return error.BadNf4Table;
                if (rows == 0 or width == 0 or width % 2 != 0 or bytes.len != size) return error.BadNf4Table;
                return .{ .bytes = bytes, .rows = rows, .width = width };
            }

            /// Token-major requested rows, FP32 products of LUT times scale rounded once to BF16.
            pub fn gather(t: Table, ids: []const usize, out: []u16) Error!void {
                const count = std.math.mul(usize, ids.len, t.width) catch return error.BadNf4Rows;
                if (out.len != count) return error.BadNf4Rows;
                for (ids) |id| if (id >= t.rows) return error.BadNf4Rows;
                const dest = std.mem.sliceAsBytes(out);
                if (overlaps(dest, t.bytes) or overlaps(dest, std.mem.sliceAsBytes(ids)) or
                    overlaps(dest, std.mem.asBytes(&lut))) return error.AliasedNf4Rows;
                const rb = rowBytes(t.width);
                for (ids, 0..) |id, row| decodeRow(t.bytes[id * rb ..][0..rb], out[row * t.width ..][0..t.width]);
            }
        };

        fn overlaps(a: []const u8, b: []const u8) bool {
            if (a.len == 0 or b.len == 0) return false;
            const x = @intFromPtr(a.ptr);
            const y = @intFromPtr(b.ptr);
            return if (x <= y) y - x < a.len else x - y < b.len;
        }

        /// A model's NF4 cache directory and the source digest its headers carry.
        pub const Dir = struct {
            path: []const u8,
            source: [32]u8,
        };

        /// `$HOME/.cache/tensorfold/ple-nf4`, the pack cache's sibling namespace.
        pub fn defaultRoot(gpa: std.mem.Allocator, home: []const u8) ![]u8 {
            if (home.len == 0 or !std.fs.path.isAbsolute(home)) return error.CacheHomeMissing;
            return std.fs.path.join(gpa, &.{ home, ".cache", "tensorfold", "ple-nf4" });
        }

        /// The `root` directory for `model_dir`'s source identity, plus the digest headers carry.
        pub fn cacheDir(gpa: std.mem.Allocator, io: Io, root: []const u8, model_dir: []const u8) !Dir {
            const source = try sourceDigest(gpa, io, model_dir);
            const path = try std.fs.path.join(gpa, &.{ root, &std.fmt.bytesToHex(source, .lower) });
            return .{ .path = path, .source = source };
        }

        /// The checkpoint's binding digest: config/index bytes plus shard names, sizes and headers.
        fn sourceDigest(gpa: std.mem.Allocator, io: Io, model_dir: []const u8) ![32]u8 {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            const config_path = try std.fs.path.join(gpa, &.{ model_dir, "config.json" });
            defer gpa.free(config_path);
            if (Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(1 << 24)) catch |e| switch (e) {
                error.FileNotFound => null,
                else => return e,
            }) |config| {
                defer gpa.free(config);
                h.update(config);
            } else h.update("config absent");
            const index_path = try std.fs.path.join(gpa, &.{ model_dir, "model.safetensors.index.json" });
            defer gpa.free(index_path);
            const text = try Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(1 << 26));
            defer gpa.free(text);
            h.update(text);
            var parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
            defer parsed.deinit();
            const wm = try core.safetensors.index.weightMap(parsed.value);
            var names: std.ArrayList([]const u8) = .empty;
            defer names.deinit(gpa);
            outer: for (wm.values()) |v| {
                for (names.items) |n| if (std.mem.eql(u8, n, v.string)) continue :outer;
                try names.append(gpa, v.string);
            }
            for (names.items) |name| {
                const shard_path = try std.fs.path.join(gpa, &.{ model_dir, name });
                defer gpa.free(shard_path);
                const f = try Io.Dir.cwd().openFile(io, shard_path, .{});
                defer f.close(io);
                const size = try f.length(io);
                if (size < 8) return error.BadSafetensors;
                var len_buf: [8]u8 = undefined;
                if (try f.readPositionalAll(io, &len_buf, 0) != len_buf.len) return error.BadSafetensors;
                const hl: usize = @intCast(std.mem.readInt(u64, &len_buf, .little));
                if (hl > size - 8 or hl > (1 << 26)) return error.BadSafetensors;
                const header = try gpa.alloc(u8, hl);
                defer gpa.free(header);
                if (try f.readPositionalAll(io, header, 8) != header.len) return error.BadSafetensors;
                var size_buf: [8]u8 = undefined;
                std.mem.writeInt(u64, &size_buf, size, .little);
                h.update(name);
                h.update(&size_buf);
                h.update(header);
            }
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }

        fn shardName(buf: []u8, shard: usize) ![]const u8 {
            return std.fmt.bufPrint(buf, "shard_{d}.nf4", .{shard});
        }

        fn writeHeader(buf: *[header_size]u8, shard: usize, shard_count: usize, rows: usize, width: usize, scale: f32, source: [32]u8) void {
            @memset(buf, 0);
            @memcpy(buf[0..8], magic);
            std.mem.writeInt(u32, buf[8..12], 1, .little);
            std.mem.writeInt(u32, buf[12..16], @intCast(rows), .little);
            std.mem.writeInt(u32, buf[16..20], @intCast(width), .little);
            std.mem.writeInt(u32, buf[20..24], @intCast(shard), .little);
            std.mem.writeInt(u32, buf[24..28], @intCast(shard_count), .little);
            std.mem.writeInt(u32, buf[28..32], @bitCast(scale), .little);
            @memcpy(buf[32..64], &source);
        }

        /// One published shard file kept open and mapped while the engine lives.
        pub const Open = struct {
            file: Io.File,
            map: Io.File.MemoryMap,
            table: Table,
            io: Io,

            pub fn close(o: *Open) void {
                o.map.destroy(o.io);
                o.file.close(o.io);
            }

            /// Positional reads start after the validated header.
            pub fn reader(o: *const Open, io: Io) ple_reader.Reader {
                return ple_reader.Reader.initNf4(io, o.file, o.table, header_size);
            }
        };

        /// The mapped, validated shard file or null when absent or malformed; never creates anything.
        pub fn openCached(io: Io, dir: Dir, shard: usize, shard_count: usize, rows: usize, width: usize, scale: f32) !?Open {
            var name: [40]u8 = undefined;
            const path = try std.fs.path.join(std.heap.page_allocator, &.{ dir.path, try shardName(&name, shard) });
            defer std.heap.page_allocator.free(path);
            var file = Io.Dir.cwd().openFile(io, path, .{}) catch |err| switch (err) {
                error.FileNotFound => return null,
                else => return err,
            };
            var keep_file = false;
            defer if (!keep_file) file.close(io);
            const len = std.math.cast(usize, try file.length(io)) orelse return null;
            if (len != header_size + rows * rowBytes(width)) return null;
            var map = try Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
            var keep_map = false;
            defer if (!keep_map) map.destroy(io);
            const head = map.memory[0..header_size];
            if (!std.mem.eql(u8, head[0..8], magic) or
                std.mem.readInt(u32, head[8..12], .little) != 1 or
                std.mem.readInt(u32, head[12..16], .little) != rows or
                std.mem.readInt(u32, head[16..20], .little) != width or
                std.mem.readInt(u32, head[20..24], .little) != shard or
                std.mem.readInt(u32, head[24..28], .little) != shard_count or
                std.mem.readInt(u32, head[28..32], .little) != @as(u32, @bitCast(scale)) or
                !std.mem.eql(u8, head[32..64], &dir.source)) return null;
            keep_file = true;
            keep_map = true;
            return .{ .file = file, .map = map, .table = try Table.init(map.memory[header_size..], rows, width), .io = io };
        }

        /// `<dir>.lock`, exclusive: one writer at a time publishes or repairs shard files.
        pub fn lock(io: Io, dir: Dir, gpa: std.mem.Allocator) !Io.File {
            try Io.Dir.cwd().createDirPath(io, dir.path);
            const path = try std.fmt.allocPrint(gpa, "{s}.lock", .{dir.path});
            defer gpa.free(path);
            return Io.Dir.cwd().createFile(io, path, .{ .truncate = false, .lock = .exclusive });
        }

        /// A shard's header plus packed rows staged under a random name, then renamed into place.
        pub fn publish(gpa: std.mem.Allocator, io: Io, dir: Dir, shard: usize, shard_count: usize, rows: usize, width: usize, scale: f32, payload: []const u8) !void {
            var name: [40]u8 = undefined;
            const final = try shardName(&name, shard);
            try Io.Dir.cwd().createDirPath(io, dir.path);
            var d = try Io.Dir.cwd().openDir(io, dir.path, .{ .iterate = true });
            defer d.close(io);
            var random: [16]u8 = undefined;
            io.random(&random);
            const temp = try std.fmt.allocPrint(gpa, "{s}.part-{s}", .{ final, &std.fmt.bytesToHex(random, .lower) });
            defer gpa.free(temp);
            {
                const file = try d.createFile(io, temp, .{});
                defer file.close(io);
                var header: [header_size]u8 = undefined;
                writeHeader(&header, shard, shard_count, rows, width, scale, dir.source);
                try file.writeStreamingAll(io, &header);
                try file.writeStreamingAll(io, payload);
                try file.sync(io);
            }
            try d.rename(temp, d, final, io);
        }

        /// Leftover `.part-*` files are unfinished writes and go away.
        pub fn cleanStale(io: Io, dir: Dir) !void {
            var d = Io.Dir.cwd().openDir(io, dir.path, .{ .iterate = true }) catch |err| switch (err) {
                error.FileNotFound => return,
                else => return err,
            };
            defer d.close(io);
            var it = d.iterate();
            while (try it.next(io)) |entry| {
                if (entry.kind != .file or std.mem.indexOf(u8, entry.name, ".part-") == null) continue;
                d.deleteFile(io, entry.name) catch {};
            }
        }

        /// Pack one mapped FP8 shard to NF4, publish it and reopen it as the shard's table.
        pub fn convertShard(gpa: std.mem.Allocator, io: Io, dir: Dir, shard: usize, g: *ple.Ngram, w: core.safetensors.Tensor, lut8: *const ple_fp8.Lut) !void {
            const table8 = try ple_fp8.Table.init(w, lut8);
            if (table8.width != g.hash.dh) return error.UnexpectedTensor;
            const rows = table8.rows;
            const rb = rowBytes(table8.width);
            const payload = try gpa.alloc(u8, rows * rb);
            defer gpa.free(payload);
            const parts = @min(@import("cuda_ple_pool.zig").max_parts, @max(1, rows / 16384));
            const Pack = struct {
                t: ple_fp8.Table,
                l: *const ple_fp8.Lut,
                out: []u8,
                rb: usize,
                per: usize,
                fn part(ctx: *const anyopaque, i: usize) anyerror!void {
                    const s: *const @This() = @ptrCast(@alignCast(ctx));
                    const lo = @min(s.t.rows, i * s.per);
                    const hi = @min(s.t.rows, lo + s.per);
                    for (lo..hi) |r| packRow(s.t.codes[r * s.t.width ..][0..s.t.width], s.l, s.out[r * s.rb ..][0..s.rb]);
                }
            };
            const pack: Pack = .{ .t = table8, .l = lut8, .out = payload, .rb = rb, .per = (rows + parts - 1) / parts };
            if (g.pool) |p| try p.run(parts, .{ .ctx = &pack, .run = Pack.part }) else for (0..parts) |i| try Pack.part(&pack, i);
            try publish(gpa, io, dir, shard, g.hash.shards, rows, table8.width, g.scale, payload);
            if (try openCached(io, dir, shard, g.hash.shards, rows, table8.width, g.scale)) |o| {
                g.nf4[shard] = o;
                g.readers[shard] = o.reader(io);
            } else return error.UnexpectedTensor;
        }

        /// `Ngram.init` with the NF4 switch and cache root given, so tests drive them without the environment.
        pub fn initNgram(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, nf4_on: bool, cache_root: ?[]const u8) !ple.Ngram {
            const cfg = try ple.readSpec(gpa, io, model_dir);
            var g: ple.Ngram = .{ .gpa = gpa, .io = io, .hash = try ple.Hash.init(.{
                .vocab = cfg.vocab,
                .ngram = cfg.ngram,
                .per = cfg.per,
                .base = cfg.base,
                .divisor = cfg.divisor,
                .shards = cfg.shards,
                .seed = cfg.seed,
                .eos = cfg.eos,
                .ple_dim = cfg.ple_dim,
                .ple_index = cfg.ple_index,
            }), .scale = 1 };
            errdefer g.deinit();
            const index_path = try std.fs.path.join(gpa, &.{ model_dir, "model.safetensors.index.json" });
            defer gpa.free(index_path);
            const text = try std.Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(1 << 26));
            defer gpa.free(text);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
            defer parsed.deinit();
            const wm = try core.safetensors.index.weightMap(parsed.value);
            const first = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
            var loc = try ple_split.locate(gpa, io, model_dir, wm, g.hash.shards);
            defer loc.deinit();
            const modelopt = if (loc.source == .index) wm.contains(first) else loc.pathOf(first) != null;
            g.format = if (!modelopt) .mlx else if (loc.source == .index) try ple_fp8.format(gpa, io, model_dir, wm, first) else try ple_fp8.formatAt(gpa, io, loc.pathOf(first).?, first);
            var nf4_dir: ?Dir = null;
            defer if (nf4_dir) |d| gpa.free(d.path);
            var nf4_root: ?[]u8 = null;
            defer if (nf4_root) |r| gpa.free(r);
            var nf4_lock: ?Io.File = null;
            defer if (nf4_lock) |*f| f.close(io);
            var lut8: ?ple_fp8.Lut = null;
            if (nf4_on and g.format == .fp8 and loc.source == .index) {
                const root = cache_root orelse blk: {
                    const home = if (@import("sys").c.getenv("HOME")) |v| std.mem.span(v) else "";
                    nf4_root = try defaultRoot(gpa, home);
                    break :blk nf4_root.?;
                };
                nf4_dir = try cacheDir(gpa, io, root, model_dir);
                try cleanStale(io, nf4_dir.?);
                g.format = .nf4;
            } else if (nf4_on) {
                std.debug.print("TF_FLASHNEXT_PLE_NF4=1 leaves the {s} n-gram table unchanged; only FP8 E4M3 shards compress\n", .{@tagName(g.format)});
            }
            if (modelopt) {
                const k = try @import("sys").environment.read(?u32, "TF_FLASHNEXT_PLE_IO", null);
                g.read_mode = if (k) |i| switch (i) {
                    0 => .mmap,
                    1 => .pread,
                    else => unreachable,
                } else if (@import("builtin").os.tag == .linux) .pread else .mmap;
            }
            g.warm_ahead = try @import("sys").environment.read(bool, "TF_FLASHNEXT_WARM_AHEAD", false);
            g.warm_async = try @import("sys").environment.read(bool, "TF_FLASHNEXT_WARM_ASYNC", true);
            if (flashnext_geom.isQwen4Moe(S) and try @import("sys").environment.read(bool, "TF_FLASHNEXT_PROFILE", false)) g.profile_io = io;
            g.prepared_rows = if (comptime flashnext_geom.isQwen4Moe(S))
                try @import("sys").environment.read(bool, "TF_QWEN4_PLE_PREPARED_ROWS", false)
            else
                false;
            g.scale = switch (g.format) {
                .mlx => try ple_scale.from(gpa, io, model_dir, wm, &loc, "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", false),
                .nvfp4 => try ple_scale.from(gpa, io, model_dir, wm, &loc, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2", true),
                .fp8, .nf4 => try ple_scale.from(gpa, io, model_dir, wm, &loc, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", true),
            };
            const dh = g.hash.dh;
            var key: [180]u8 = undefined;
            g.pool = try @import("cuda_ple_pool.zig").Pool.create(gpa, io);
            for (0..g.hash.shards) |shard| {
                const expected_rows: usize = @intCast(g.hash.starts[shard + 1] - g.hash.starts[shard]);
                if (nf4_dir) |d| {
                    if (try openCached(io, d, shard, g.hash.shards, expected_rows, dh, g.scale)) |o| {
                        g.nf4[shard] = o;
                        g.readers[shard] = o.reader(io);
                        continue;
                    }
                }
                const found = try ple_split.shardPath(&loc, gpa, model_dir, wm, shard, modelopt);
                defer gpa.free(found.path);
                const nested = found.nested;
                const path = found.path;
                const file = ple.findOpen(g.files.items, path) orelse file: {
                    var o = try ple.Open.load(gpa, io, path);
                    errdefer o.close(gpa);
                    if (@import("builtin").os.tag != .windows) std.posix.madvise(o.file.map.memory.ptr, o.file.map.memory.len, std.posix.MADV.RANDOM) catch {};
                    try g.files.append(gpa, o);
                    break :file &g.files.items[g.files.items.len - 1];
                };
                const dtype: core.safetensors.DType = switch (g.format) {
                    .mlx => .u32,
                    .nvfp4 => .u8,
                    .fp8, .nf4 => .f8_e4m3,
                };
                const weight_name = try ple.partNameFor(&key, shard, nested, "weight", modelopt);
                if (loc.source == .split) {
                    const t = file.file.get(weight_name) orelse return error.MissingTensor;
                    try ple_split.admit(path, weight_name, t, dtype, expected_rows, if (g.format == .fp8) dh else null);
                }
                const w = try file.tensor(weight_name, dtype);
                if (w.rank != 2 or w.dim(0) != expected_rows) return error.UnexpectedTensor;
                if (modelopt) {
                    if (g.format == .nf4) {
                        if (lut8 == null) lut8 = try ple_fp8.Lut.init(g.scale);
                        if (nf4_lock == null) nf4_lock = try lock(io, nf4_dir.?, gpa);
                        try convertShard(gpa, io, nf4_dir.?, shard, &g, w, &lut8.?);
                    } else try ple_fp8.openShard(&g, file, shard, nested, w);
                } else {
                    const sc = try file.tensor(try ple.partNameFor(&key, shard, nested, "scales", false), .bf16);
                    const bias = try file.tensor(try ple.partNameFor(&key, shard, nested, "biases", false), .bf16);
                    const b: u8 = if (w.dim(1) == dh * 3 / 32) 3 else if (w.dim(1) == dh / 8) 4 else if (w.dim(1) == dh / 4) 8 else return error.UnexpectedTensor;
                    if (!sc.is(.bf16, &.{ expected_rows, dh / 32 }) or !bias.is(.bf16, &.{ expected_rows, dh / 32 })) return error.UnexpectedTensor;
                    g.w[shard] = w.bytes;
                    g.s[shard] = sc.bytes;
                    g.b[shard] = bias.bytes;
                    g.bits[shard] = b;
                }
            }
            if (g.format == .nf4) {
                for (g.files.items) |*o| o.close(gpa);
                g.files.clearRetainingCapacity();
            }
            return g;
        }

        test {
            _ = @import("cuda_ple_nf4_test.zig").NS(S);
        }
    };
}
