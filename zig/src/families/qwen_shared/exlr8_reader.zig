//! Owned EXLR8 mappings (format and releases by Kindling AI); placement, record and checksum checks precede uploads.
const std = @import("std");
const qwen_schema = @import("exlr8_plan.zig");
pub const default_profile = "bit235";
/// With no --variant, a release without bit235 serves its K4 manifest.
pub const default_variant = "k4";
pub fn manifestFormat(text: []const u8) bool {
    return std.mem.eql(u8, text, "exlr8-v2-manifest") or std.mem.eql(u8, text, "exlr8-v4-manifest");
}
pub fn Reader(comptime ex: type) type {
    return ReaderFor(ex, qwen_schema);
}
pub fn ReaderFor(comptime ex: type, comptime schema: type) type {
    return struct {
        const preferred = if (@hasDecl(schema, "default_profile")) schema.default_profile else default_profile;
        fn supported(name: []const u8) bool {
            return if (@hasDecl(schema, "supports")) schema.supports(name) else @import("exlr8_shapes.zig").byProfile(name) != null;
        }
        const Self = @This();
        pub const Mapped = struct { relative: []const u8, file: ex.safetensors.File, view: ex.metadata.View };
        allocator: std.mem.Allocator,
        arena: std.heap.ArenaAllocator,
        profile: ?ex.manifest.File = null,
        files: std.ArrayList(Mapped) = .empty,
        plan: schema.Plan = undefined,
        root: []const u8 = "",
        fingerprint: u64 = 0,
        digest: [32]u8 = @splat(0),
        head_verified: bool = false,
        pub fn deinit(self: *Self, io: std.Io) void {
            for (self.files.items) |*file| file.file.close(io);
            self.files.deinit(self.allocator);
            if (self.profile) |*p| p.deinit(io);
            self.arena.deinit();
            self.allocator.destroy(self);
        }
        /// Legacy formats never enter the new refusal gates, even when their folders contain other manifests.
        pub fn probe(a: std.mem.Allocator, io: std.Io, root: []const u8) !bool {
            const name = try selected(a, io, root, null) orelse return false;
            a.free(name);
            return true;
        }
        /// The manifest name `open` reads: `wanted` when present, else bit235, else k4, else the first found.
        pub fn selected(a: std.mem.Allocator, io: std.Io, root: []const u8, wanted: ?[]const u8) !?[]u8 {
            const path = try std.fmt.allocPrint(a, "{s}/manifests", .{root});
            defer a.free(path);
            var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |err| switch (err) {
                error.FileNotFound => return null,
                else => return err,
            };
            defer dir.close(io);
            var fallback: ?[]u8 = null;
            errdefer if (fallback) |name| a.free(name);
            var entries = dir.iterate();
            while (try entries.next(io)) |item| {
                const json = std.mem.endsWith(u8, item.name, ".json");
                const tensors = std.mem.endsWith(u8, item.name, ".safetensors");
                if (!std.mem.startsWith(u8, item.name, "exlr8-manifest-") or (!json and !tensors)) continue;
                var arena = std.heap.ArenaAllocator.init(a);
                defer arena.deinit();
                const gpa = arena.allocator();
                const v: std.json.Value = if (json) blk: {
                    const text = try dir.readFileAlloc(io, item.name, gpa, .limited(4 << 20));
                    break :blk try std.json.parseFromSliceLeaky(std.json.Value, gpa, text, .{});
                } else blk: {
                    const full = try std.fs.path.join(gpa, &.{ path, item.name });
                    var file = try ex.safetensors.File.open(a, io, full);
                    defer file.close(io);
                    const view = try ex.metadata.View.parse(gpa, file.map.memory);
                    var tags: std.json.ObjectMap = .{};
                    for ([_][]const u8{ "format", "name" }) |key| if (view.meta.get(key)) |value| {
                        if (value == .string) try tags.put(gpa, key, .{ .string = try gpa.dupe(u8, value.string) });
                    };
                    break :blk .{ .object = tags };
                };
                if (v != .object) continue;
                const format = v.object.get("format") orelse continue;
                if (format != .string or !manifestFormat(format.string)) continue;
                const identity = v.object.get("name");
                const name = if (identity != null and identity.? == .string) identity.?.string else item.name;
                if (std.mem.eql(u8, name, wanted orelse preferred)) {
                    if (fallback) |old| a.free(old);
                    fallback = null;
                    return try a.dupe(u8, name);
                }
                const is_default_variant = wanted == null and std.mem.eql(u8, name, default_variant);
                if (fallback == null or is_default_variant) {
                    if (fallback) |old| a.free(old);
                    fallback = try a.dupe(u8, name);
                }
            }
            return fallback;
        }
        /// `variant` is --variant (null: bit235, else k4); a release without that manifest is refused by name.
        pub fn open(a: std.mem.Allocator, io: std.Io, root: []const u8, variant: ?[]const u8, why: *schema.Problem) !?*Self {
            const chosen = selected(a, io, root, variant) catch |err| {
                why.set("manifests", variant orelse preferred, @errorName(err));
                return err;
            } orelse return null;
            defer a.free(chosen);
            if (!supported(chosen)) {
                why.set("manifest", chosen, if (@hasDecl(schema, "profile_reason")) schema.profile_reason else "unknown Qwen EXLR8 profile");
                return error.QwenExlr8Profile;
            }
            if (variant) |name| {
                if (!supported(name)) {
                    why.set("manifest", name, if (@hasDecl(schema, "profile_reason")) schema.profile_reason else "unknown Qwen EXLR8 profile");
                    return error.QwenExlr8Profile;
                }
                if (!std.mem.eql(u8, chosen, name)) {
                    why.set("manifest", name, "this release has no manifest for the variant");
                    return error.QwenExlr8Profile;
                }
            }
            const self = try a.create(Self);
            self.* = .{ .allocator = a, .arena = std.heap.ArenaAllocator.init(a) };
            errdefer self.deinit(io);
            const gpa = self.arena.allocator();
            self.root = try gpa.dupe(u8, root);
            const profile: []const u8 = try gpa.dupe(u8, chosen);
            self.profile = ex.manifest.File.open(a, io, root, profile) catch |err| {
                why.set("manifest", profile, @errorName(err));
                return err;
            };
            if (self.profile.?.document.payload != null) {
                why.set("manifest", profile, "safetensors manifest payload has no Qwen27 placement");
                return error.QwenExlr8Overlay;
            }
            const dense_path = try std.fmt.allocPrint(gpa, "{s}/dense", .{root});
            var dir = try std.Io.Dir.cwd().openDir(io, dense_path, .{ .iterate = true });
            defer dir.close(io);
            var entries = dir.iterate();
            var catalog: std.json.ObjectMap = .{};
            while (try entries.next(io)) |item| {
                if (!std.mem.endsWith(u8, item.name, ".safetensors")) continue;
                const rel = try std.fmt.allocPrint(gpa, "dense/{s}", .{item.name});
                if (@hasDecl(schema, "openFile")) {
                    if (!schema.openFile(rel)) continue;
                }
                const path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ root, rel });
                var file = ex.safetensors.File.open(a, io, path) catch |err| {
                    why.set(rel, "file", @errorName(err));
                    return err;
                };
                var held = false;
                errdefer if (!held) file.close(io);
                if (comptime schema == qwen_schema) {
                    if (std.mem.eql(u8, profile, "bit215") and std.mem.eql(u8, rel, tessa_head.file)) {
                        try tessa_head.verify(file.map.memory, why);
                        self.head_verified = true;
                    }
                }
                const view = ex.metadata.View.parse(gpa, file.map.memory) catch |err| {
                    why.set(rel, "header", @errorName(err));
                    return err;
                };
                const length = std.mem.readInt(u64, file.map.memory[0..8], .little);
                const header = try std.json.parseFromSliceLeaky(std.json.Value, gpa, file.map.memory[8..][0..@intCast(length)], .{});
                try catalog.put(gpa, rel, header);
                try self.files.append(a, .{ .relative = rel, .file = file, .view = view });
                held = true;
            }
            self.plan = schema.inspect(gpa, .{ .object = catalog }, .{ .object = self.profile.?.document.root }, profile, why) catch |e| {
                if (why.len == 0) why.set("manifest", profile, @errorName(e));
                return e;
            };
            for (self.plan.entries) |ent| if (ent.matrix()) {
                _ = self.matrix(ent, why) catch |e| {
                    if (why.len == 0) why.set(ent.file, ent.stored, @errorName(e));
                    return e;
                };
            };
            std.mem.sort(Mapped, self.files.items, {}, struct {
                fn less(_: void, left: Mapped, right: Mapped) bool {
                    return std.mem.lessThan(u8, left.relative, right.relative);
                }
            }.less);
            var identity = std.hash.Wyhash.init(0x65786c7238);
            var digest = std.crypto.hash.sha2.Sha256.init(.{});
            identity.update(profile);
            digest.update(profile);
            for (self.files.items) |file| {
                const hash_text = try self.hash(io, file, why);
                identity.update(file.relative);
                identity.update(hash_text);
                digest.update(file.relative);
                digest.update(&.{0});
                digest.update(hash_text);
            }
            self.fingerprint = identity.final() | 1;
            self.digest = digest.finalResult();
            return self;
        }
        pub fn mapped(self: *const Self, relative: []const u8) !ex.metadata.View {
            for (self.files.items) |file| if (std.mem.eql(u8, file.relative, relative)) return file.view;
            return error.QwenExlr8MissingFile;
        }
        pub fn entry(self: *const Self, canonical: []const u8, why: *schema.Problem) !schema.Entry {
            return self.plan.find(canonical) orelse {
                why.set("family", canonical, "missing tensor");
                return error.QwenExlr8MissingTensor;
            };
        }
        pub fn tensor(self: *const Self, e: schema.Entry) !ex.safetensors.Tensor {
            return (try self.mapped(e.file)).get(e.stored) orelse error.QwenExlr8MissingTensor;
        }
        pub fn matrix(self: *Self, e: schema.Entry, why: *schema.Problem) !ex.dense.Matrix {
            var m = ex.dense.Matrix.fromView(try self.mapped(e.file), self.arena.allocator(), e.stored) catch |err| {
                why.set(e.file, e.stored, @errorName(err));
                return err;
            };
            if (comptime @hasField(schema.Entry, "packed_head")) {
                if (e.packed_head) {
                    // Kindling AI's Tessa head has no trellis checksum; require its pinned publisher file hash instead.
                    if (!self.head_verified or !std.mem.eql(u8, e.file, tessa_head.file)) return error.QwenExlr8Hash;
                    const r = m.record;
                    if (r.format != .int4 or r.side == .input or r.out != e.shape[0] or r.in != e.shape[1] or r.rotation != 0 or r.group != 32) {
                        why.set(e.file, e.stored, "int4 g32 head record disagrees with FORMAT.md");
                        return error.QwenExlr8Shape;
                    }
                    m.base_verified = true;
                    return m;
                }
            }
            if (@hasDecl(schema, "validateMatrix")) {
                try schema.validateMatrix(m, e, why);
            } else if (m.record.format != .trellis or m.book != .pmcgx or m.record.halfWidth() != 2 * e.width or m.record.out != e.shape[0] or m.record.in != e.shape[1]) {
                why.set(e.file, e.stored, "record disagrees with selected profile or family shape");
                return error.QwenExlr8Shape;
            }
            if (!@hasDecl(schema, "validateMatrix") or (m.record.format == .trellis and m.record.rotation != 0)) for (0..m.record.in / 128) |block| {
                const bytes = m.data[1].bytes;
                const first: f16 = @bitCast(std.mem.readInt(u16, bytes[block * 256 ..][0..2], .little));
                for (0..128) |i| {
                    const scale: f16 = @bitCast(std.mem.readInt(u16, bytes[(block * 128 + i) * 2 ..][0..2], .little));
                    if (@abs(scale) != @abs(first)) {
                        why.set(e.file, e.stored, "shared suh is not block constant");
                        return error.SuhNotBlockConstant;
                    }
                }
            };
            if (!try m.verify()) {
                why.set(e.file, e.stored, "original checksum");
                return error.Exlr8ChecksumMismatch;
            }
            return m;
        }
        fn hash(self: *Self, io: std.Io, file: Mapped, why: *schema.Problem) ![]const u8 {
            const a = self.arena.allocator();
            if (comptime @hasField(schema.Plan, "dims")) {
                if (self.plan.dims.text_only) {
                    // Tessa ships no hash sidecars; trellis records were verified and the vocabulary file is pinned.
                    if (std.mem.eql(u8, file.relative, tessa_head.file)) return tessa_head.sha256;
                    var sum: [32]u8 = undefined;
                    std.crypto.hash.sha2.Sha256.hash(file.file.map.memory, &sum, .{});
                    return a.dupe(u8, &std.fmt.bytesToHex(sum, .lower));
                }
            }
            const path = try std.fmt.allocPrint(a, "{s}/hashes/{s}.sha256", .{ self.root, file.relative });
            const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4096)) catch |err| {
                why.set(file.relative, "sha256", @errorName(err));
                return err;
            };
            verifyHash(text, file.relative, file.file.map.memory, why) catch |err| {
                if (why.len == 0) why.set(file.relative, "sha256", @errorName(err));
                return err;
            };
            return std.mem.trim(u8, text, " \t\r\n")[0..64];
        }
        pub fn roleBytes(self: *const Self, role: schema.Role) !usize {
            var bytes: usize = 0;
            for (self.plan.entries) |ent| if (ent.role == role) {
                const t = try self.tensor(ent);
                bytes = try std.math.add(usize, bytes, std.mem.alignForward(usize, t.bytes.len, 256));
            };
            return bytes;
        }
        pub fn arenaBound(self: *const Self) !usize {
            var bytes: usize = 0;
            for (self.plan.entries) |e| {
                if (e.role == .vision or e.role == .mtp) continue;
                var size: usize = 0;
                if (comptime @hasField(schema.Entry, "packed_head")) {
                    if (e.packed_head) {
                        size = e.shape[0] * e.shape[1] / 2 + e.shape[0] * (e.shape[1] / 32) * 2 + ((e.shape[0] + 31) / 32) * 8 + 1024;
                        bytes = try std.math.add(usize, bytes, size);
                        continue;
                    }
                }
                if (e.matrix()) {
                    const n = e.shape[0];
                    const k = e.shape[1];
                    size = n * k * e.width / 8 + 2 * (n + k) + k + (n / 128) * (k / 128) * 8 + (n / 128) * @sizeOf(ex.job.Job) + 6 * 256;
                } else {
                    size = 2;
                    for (e.shape) |dim| size = try std.math.mul(usize, size, dim);
                    size += 256;
                }
                bytes = try std.math.add(usize, bytes, size);
            }
            return std.mem.alignForward(usize, bytes, 256);
        }
    };
}
pub fn verifyHash(line: []const u8, relative: []const u8, bytes: []const u8, why: *qwen_schema.Problem) !void {
    var fields = std.mem.tokenizeAny(u8, line, " \t\r\n");
    const hex = fields.next() orelse return error.QwenExlr8Hash;
    const second = fields.next() orelse return error.QwenExlr8Hash;
    if (fields.next() != null or hex.len != 64) return error.QwenExlr8Hash;
    if (!std.mem.eql(u8, second, relative)) {
        const size = std.fmt.parseInt(usize, second, 10) catch {
            why.set(relative, "sha256", "hash filename");
            return error.QwenExlr8Hash;
        };
        if (size != bytes.len) {
            why.set(relative, "sha256", "hash size");
            return error.QwenExlr8Hash;
        }
    }
    var wanted: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&wanted, hex) catch return error.QwenExlr8Hash;
    var actual: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &actual, .{});
    if (!std.mem.eql(u8, &actual, &wanted)) {
        why.set(relative, "sha256", "file digest");
        return error.QwenExlr8Hash;
    }
}

/// The publisher's file identity at kindlingai/ornith-1.5-9b-exlr8-tessa revision e3d1ebe79b.
pub const tessa_head = struct {
    const identity = @import("exlr8_shapes.zig").tessa_vocab;
    pub const file = identity.file;
    pub const sha256 = identity.sha256;
    pub const bytes = identity.bytes;
    pub fn verify(data: []const u8, why: *qwen_schema.Problem) !void {
        if (data.len != bytes) {
            why.set(file, "sha256", "pinned publisher file size");
            return error.QwenExlr8Hash;
        }
        try verifyHash(sha256 ++ " 2606375888", file, data, why);
    }
};
