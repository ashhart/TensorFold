//! Kindling AI's EXLR8 Qwen3-ASR release (format and release by Kindling AI): checked, then decoded to BF16 slots.
const std = @import("std");
const cfg = @import("config.zig");
const plan = @import("exlr8_plan.zig");

/// Whether `root` is an EXLR8 Qwen3-ASR release: its vocabulary file is there (BF16 folders never have one).
pub fn probe(io: std.Io, root: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ root, plan.vocab_file }) catch return false;
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// The nearest BF16 to `x`, ties to even; a NaN stays a quiet NaN of its sign.
pub fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @intCast((bits >> 16) | 0x40);
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

/// `ex` is the core's EXLR8 module; `shared` is qwen_exlr8 (its Problem and the release hash check).
pub fn Release(comptime ex: type, comptime shared: type) type {
    return struct {
        const Self = @This();
        const st = ex.safetensors;
        pub const Problem = shared.plan.Problem;
        const Mapped = struct { name: []const u8, file: st.File, view: ex.metadata.View };

        gpa: std.mem.Allocator,
        arena: std.heap.ArenaAllocator,
        files: std.ArrayList(Mapped) = .empty,
        plan: plan.Plan = undefined,
        index: std.StringHashMapUnmanaged(usize) = .empty,
        matrices: []?ex.dense.Matrix = &.{},
        decoded: [][]u16 = &.{},
        used: []bool = &.{},
        /// Prepended to the names `expect` takes (the Qwen3 pass asks for `layers.N....` under `thinker.model.`).
        scope: []const u8 = "",

        pub fn deinit(self: *Self, io: std.Io) void {
            for (self.decoded) |d| self.gpa.free(d);
            for (self.files.items) |*f| f.file.close(io);
            self.files.deinit(self.gpa);
            self.arena.deinit();
            self.gpa.destroy(self);
        }

        /// `root` placed; digests, padding, records and block checksums checked before any upload, named in `why`.
        pub fn open(gpa: std.mem.Allocator, io: std.Io, root: []const u8, c: cfg.Config, why: *Problem) !*Self {
            const self = try gpa.create(Self);
            self.* = .{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa) };
            errdefer self.deinit(io);
            const a = self.arena.allocator();
            var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
            defer dir.close(io);
            var catalog: std.json.ObjectMap = .{};
            var entries = dir.iterate();
            while (try entries.next(io)) |item| {
                if (!std.mem.startsWith(u8, item.name, "exlr8-") or !std.mem.endsWith(u8, item.name, ".safetensors")) continue;
                const name = try a.dupe(u8, item.name);
                var file = try st.File.open(gpa, io, try std.fmt.allocPrint(a, "{s}/{s}", .{ root, name }));
                var held = false;
                errdefer if (!held) file.close(io);
                const view = ex.metadata.View.parse(a, file.map.memory) catch |err| {
                    why.set(name, "format", @errorName(err));
                    return err;
                };
                const length = std.mem.readInt(u64, file.map.memory[0..8], .little);
                try catalog.put(a, name, try std.json.parseFromSliceLeaky(std.json.Value, a, file.map.memory[8..][0..@intCast(length)], .{}));
                try self.files.append(gpa, .{ .name = name, .file = file, .view = view });
                held = true;
            }
            self.plan = try plan.inspect(a, catalog, c, why);
            for (self.files.items) |f| {
                const hash_path = try std.fmt.allocPrint(a, "{s}/hashes/{s}.sha256", .{ root, f.name });
                const line = std.Io.Dir.cwd().readFileAlloc(io, hash_path, a, .limited(4096)) catch |err| {
                    why.set(f.name, "sha256", @errorName(err));
                    return err;
                };
                shared.verifyHash(line, f.name, f.file.map.memory, why) catch |err| {
                    if (why.len == 0) why.set(f.name, "sha256", @errorName(err));
                    return err;
                };
                for (f.view.names.keys()) |key| if (std.mem.startsWith(u8, key, "__pad.")) {
                    for (f.view.get(key).?.bytes) |b| if (b != 0) {
                        why.set(f.name, key, "padding is not zeros");
                        return error.Qwen3AsrExlr8Padding;
                    };
                };
            }
            const n = self.plan.entries.len;
            self.matrices = try a.alloc(?ex.dense.Matrix, n);
            self.decoded = try a.alloc([]u16, n);
            self.used = try a.alloc(bool, n);
            @memset(self.decoded, &.{});
            @memset(self.used, false);
            for (self.plan.entries, 0..) |e, i| {
                try self.index.put(a, e.name, i);
                self.matrices[i] = if (e.matrix()) try self.matrix(e, why) else null;
            }
            return self;
        }

        pub fn mapped(self: *const Self, name: []const u8) !ex.metadata.View {
            for (self.files.items) |f| if (std.mem.eql(u8, f.name, name)) return f.view;
            return error.Qwen3AsrExlr8MissingFile;
        }

        /// The matrix's record against the slot and the stored shapes, then every block checksum.
        fn matrix(self: *Self, e: plan.Entry, why: *Problem) !ex.dense.Matrix {
            var m = ex.dense.Matrix.fromView(try self.mapped(e.file), self.arena.allocator(), e.stored) catch |err| {
                why.set(e.file, e.stored, @errorName(err));
                return err;
            };
            const r = m.record;
            const form_ok = switch (e.form) {
                .trellis => r.format == .trellis and r.halfWidth() == e.halves,
                .int4 => r.format == .int4,
                .fp8 => r.format == .fp8_row or r.format == .fp8_block,
                .other => r.format != .trellis and r.format != .int4,
                .plain => false,
            };
            const side_ok = switch (e.side) {
                .either => true,
                .output => r.side != .input,
                .input => r.side == .input,
            };
            if (!form_ok or !side_ok or r.out != e.shape[0] or r.in != e.shape[1]) {
                why.set(e.file, e.stored, "record disagrees with the stored shapes or the slot's BF16 shape");
                return error.Qwen3AsrExlr8Record;
            }
            if (!try m.verify()) {
                why.set(e.file, e.stored, "block checksum");
                return error.Exlr8ChecksumMismatch;
            }
            m.base_verified = true;
            return m;
        }

        /// Slot `name` (under `scope`) as BF16 at `shape`: plain tensors as stored, matrices decoded once and kept.
        pub fn expect(self: *Self, name: []const u8, dtype: st.DType, shape: []const usize) !st.Tensor {
            var buf: [320]u8 = undefined;
            const full = try std.fmt.bufPrint(&buf, "{s}{s}", .{ self.scope, name });
            const i = self.index.get(full) orelse {
                std.log.err("EXLR8 release has no slot {s}", .{full});
                return error.MissingTensor;
            };
            const e = self.plan.entries[i];
            if (dtype != .bf16 or !std.mem.eql(usize, e.shape, shape)) {
                std.log.err("{s}: bf16 {any}, expected {t} {any}", .{ full, e.shape, dtype, shape });
                return error.UnexpectedTensor;
            }
            self.used[i] = true;
            if (self.matrices[i]) |m| {
                if (self.decoded[i].len == 0) self.decoded[i] = try self.decode(m);
                var t: st.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = @splat(1), .bytes = std.mem.sliceAsBytes(self.decoded[i]) };
                t.shape[0] = e.shape[0];
                t.shape[1] = e.shape[1];
                return t;
            }
            return (try self.mapped(e.file)).get(e.stored) orelse error.MissingTensor;
        }

        /// The core's FP32 decode (checksums already checked), each value rounded once to BF16.
        fn decode(self: *Self, m: ex.dense.Matrix) ![]u16 {
            const count = try std.math.mul(usize, m.record.out, m.record.in);
            const wide = try self.gpa.alloc(f32, count);
            defer self.gpa.free(wide);
            try ex.dense.decode(m, self.gpa, wide);
            const out = try self.gpa.alloc(u16, count);
            for (wide, out) |x, *y| y.* = std.mem.nativeToLittle(u16, bf16(x));
            return out;
        }

        /// Slots no load asked for (each named in the log), as Checkpoint.unused counts them.
        pub fn unused(self: *const Self) usize {
            var n: usize = 0;
            for (self.used, self.plan.entries) |u, e| if (!u) {
                if (n < 5) std.log.err("unused EXLR8 slot {s}", .{e.name});
                n += 1;
            };
            return n;
        }

        /// The source tower.Weights.load reads: `expect(name, shape)` gives a BF16 slot's bytes.
        pub fn tower(self: *Self) Tower {
            return .{ .r = self };
        }
        pub const Tower = struct {
            r: *Self,
            pub fn expect(s: Tower, name: []const u8, shape: []const usize) ![]const u8 {
                const scope = s.r.scope;
                s.r.scope = "";
                defer s.r.scope = scope;
                return (try s.r.expect(name, .bf16, shape)).bytes;
            }
        };
    };
}
