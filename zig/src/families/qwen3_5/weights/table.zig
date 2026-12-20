//! One tensor table over a checkpoint's safetensors files, with the Python loader's `_Shards` key stripping and widths.

const std = @import("std");
const Io = std.Io;
const st = @import("core").safetensors;
const formats = @import("core").quant;
const config = @import("config.zig");

const Shard = @import("shard.zig").Shard;
pub const Tensor = st.Tensor;
pub const DType = st.DType;
pub const Error = error{ MissingTensor, NoSafetensors } || config.Error || std.mem.Allocator.Error;

const Where = struct { file: usize, stored: []const u8, idx: usize };

pub const Table = struct {
    gpa: std.mem.Allocator,
    files: []Shard,
    where: std.StringHashMapUnmanaged(Where) = .empty,
    /// One flag a key, set when `get` hands its tensor out: what a full read leaves is a leftover.
    used: []bool = &.{},
    /// A key prefix the table drops (`language_model.`), as `_Shards(strip=)`.
    strip: []const u8,
    quant: formats.Config,
    /// A bf16 chat checkpoint's projections read as fp32 dense (row-invariant kernels), not as rocBLAS BF16.
    widen: bool = false,
    /// A ModelOpt checkpoint's own bf16 layers (an lm_head, a linear) read dense: row-invariant, not rocBLAS.
    modelopt: bool = false,

    /// Maps `paths` (later files win a repeated name, as the Python dict does).
    pub fn open(gpa: std.mem.Allocator, io: Io, paths: []const []const u8, strip: []const u8, quant: formats.Config) !Table {
        const files = try gpa.alloc(Shard, paths.len);
        var opened: usize = 0;
        errdefer {
            for (files[0..opened]) |*f| f.close(io);
            gpa.free(files);
        }
        for (paths) |p| {
            files[opened] = try Shard.open(gpa, io, p);
            opened += 1;
        }
        var t: Table = .{ .gpa = gpa, .files = files, .strip = strip, .quant = quant };
        errdefer t.where.deinit(gpa);
        var n: usize = 0;
        for (files, 0..) |*f, i| for (f.names.keys()) |key| {
            const short = if (strip.len > 0 and std.mem.startsWith(u8, key, strip)) key[strip.len..] else key;
            const gop = try t.where.getOrPut(gpa, short);
            if (!gop.found_existing) {
                gop.value_ptr.* = .{ .file = i, .stored = key, .idx = n };
                n += 1;
            } else gop.value_ptr.* = .{ .file = i, .stored = key, .idx = gop.value_ptr.idx };
        };
        t.used = try gpa.alloc(bool, n);
        errdefer gpa.free(t.used);
        @memset(t.used, false);
        return t;
    }

    pub fn close(t: *Table, io: Io) void {
        for (t.files) |*f| f.close(io);
        t.gpa.free(t.files);
        t.where.deinit(t.gpa);
        t.gpa.free(t.used);
        t.* = undefined;
    }

    /// Releases the mapped pages of every tensor whose key starts with `key_prefix` (`Shard.release`).
    pub fn release(t: *const Table, key_prefix: []const u8) void {
        var it = t.where.iterator();
        while (it.next()) |kv| {
            if (!std.mem.startsWith(u8, kv.key_ptr.*, key_prefix)) continue;
            const shard = &t.files[kv.value_ptr.file];
            const e = shard.names.get(kv.value_ptr.stored) orelse continue;
            shard.release(e.begin, e.end);
        }
    }

    pub fn has(t: *const Table, key: []const u8) bool {
        return t.where.contains(key);
    }

    /// Whether the table holds an MTP head: one of its first norms (`isMtpNorm`), as `Files.mtpSource` decides.
    pub fn hasMtpNorm(t: *const Table) bool {
        for (mtp_norms) |n| if (t.has(n)) return true;
        return false;
    }

    /// The tensor under `key`, marked as used; a missing one is `error.MissingTensor`, logged by name.
    pub fn get(t: *const Table, key: []const u8) Error!Tensor {
        const w = t.where.get(key) orelse {
            std.log.err("checkpoint has no tensor {s}", .{key});
            return error.MissingTensor;
        };
        t.used[w.idx] = true;
        return t.files[w.file].get(w.stored).?;
    }

    /// The tensor under `key` without marking it: `get`'s dtype peek for open-time checks.
    pub fn peek(t: *const Table, key: []const u8) ?Tensor {
        const w = t.where.get(key) orelse return null;
        return t.files[w.file].get(w.stored);
    }

    /// Marks every key starting `prefix` as used: a part another loader owns or the model leaves out on purpose.
    pub fn skip(t: *const Table, prefix: []const u8) void {
        var it = t.where.iterator();
        while (it.next()) |kv| {
            if (std.mem.startsWith(u8, kv.key_ptr.*, prefix)) t.used[kv.value_ptr.idx] = true;
        }
    }

    /// The count of tensors no `get` read, naming the first five (a full load refuses them).
    pub fn unused(t: *const Table) usize {
        var n: usize = 0;
        var it = t.where.iterator();
        while (it.next()) |kv| {
            if (t.used[kv.value_ptr.idx]) continue;
            n += 1;
            if (n <= 5 and !@import("builtin").is_test) std.log.err("unused checkpoint tensor {s}", .{kv.key_ptr.*});
        }
        return n;
    }

    /// Every key of the table (stripped names), in no order.
    pub fn keys(t: *const Table) std.StringHashMapUnmanaged(Where).KeyIterator {
        return t.where.keyIterator();
    }

    /// The tensor's own width when the config names it (`key`, then the stripped prefix back on), else the global one.
    pub fn width(t: *const Table, key: []const u8) config.Error!formats.mlx.Width {
        const q = switch (t.quant) {
            .mlx => |m| m,
            .dense, .bf16 => return error.UnsupportedQuantization,
        };
        if (q.overrides.get(key)) |w| return w orelse error.UnsupportedQuantization;
        if (t.strip.len > 0) {
            var buf: [512]u8 = undefined;
            const full = std.fmt.bufPrint(&buf, "{s}{s}", .{ t.strip, key }) catch return q.global;
            if (q.overrides.get(full)) |w| return w orelse error.UnsupportedQuantization;
        }
        return q.global;
    }
};

/// The checkpoint's safetensors paths, sorted: the model's own files, and the `mtp*.safetensors` side files.
pub const Files = struct {
    arena: std.heap.ArenaAllocator,
    model: []const []const u8,
    side: []const []const u8,

    pub fn deinit(f: *Files) void {
        f.arena.deinit();
        f.* = undefined;
    }

    /// `root.glob("*.safetensors")`: a file whose name holds "mtp" is not the model's; `mtp*` ones are the side files.
    pub fn list(gpa: std.mem.Allocator, io: Io, dir: []const u8) !Files {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var model: std.ArrayList([]const u8) = .empty;
        var side: std.ArrayList([]const u8) = .empty;
        var d = try Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (e.kind != .file and e.kind != .sym_link) continue;
            if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
            const path = try std.fs.path.join(a, &.{ dir, e.name });
            if (isMtpName(e.name)) try side.append(a, path) else try model.append(a, path);
        }
        std.mem.sort([]const u8, model.items, {}, lessPath);
        std.mem.sort([]const u8, side.items, {}, lessPath);
        return .{ .arena = arena, .model = model.items, .side = side.items };
    }

    /// The shards of `model.safetensors.index.json` (else `model.safetensors`) holding a text-tower or head tensor.
    pub fn indexed(gpa: std.mem.Allocator, io: Io, dir: []const u8, mtp: bool) !Files {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var side: std.ArrayList([]const u8) = .empty;
        if (mtp) try mtpSide(a, io, dir, &side);
        const index = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        const text = Io.Dir.cwd().readFileAlloc(io, index, a, .limited(1 << 26)) catch |e| switch (e) {
            error.FileNotFound => {
                const one = try a.alloc([]const u8, 1);
                one[0] = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
                return .{ .arena = arena, .model = one, .side = try side.toOwnedSlice(a) };
            },
            else => return e,
        };
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
        const map = st.index.plainWeightMap(doc) catch return error.NoSafetensors;
        var names: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (map.keys(), map.values()) |k, v| {
            // one classification rule for the side set and the index: an MTP-named file belongs to the head
            if (mtp and isMtpName(v.string)) continue;
            // a shard of only vision tensors is not the backbone's: it need not exist or parse
            const tower = std.mem.startsWith(u8, k, "model.language_model.") or std.mem.startsWith(u8, k, "lm_head.");
            const head = mtp and std.mem.startsWith(u8, k, "mtp.");
            if (tower or head) try names.put(a, v.string, {});
        }
        const model = try a.alloc([]const u8, names.count());
        for (model, names.keys()) |*m, n| m.* = try std.fs.path.join(a, &.{ dir, n });
        std.mem.sort([]const u8, model, {}, lessPath);
        return .{ .arena = arena, .model = model, .side = try side.toOwnedSlice(a) };
    }

    /// The one MTP source: side files, then model shards, holding a first norm (`isMtpNorm`); bare `mtp.` refused.
    pub fn mtpSource(f: *const Files, gpa: std.mem.Allocator, io: Io) !?MtpSource {
        if (f.side.len > 0) {
            const side = try scanMtp(gpa, io, f.side);
            if (side.own_norm or side.stripped_norm) return .{ .paths = f.side, .side = true, .main = false };
            if (side.stray) |path| return refuseMtp(path);
        }
        const model = try scanMtp(gpa, io, f.model);
        // an unprefixed head is the main table's own; a `language_model.` one needs that strip
        if (model.own_norm) return .{ .paths = f.model, .side = false, .main = true };
        if (model.stripped_norm) return .{ .paths = f.model, .side = false, .main = false };
        if (model.stray) |path| return refuseMtp(path);
        return null;
    }
};

/// The names a head's first norm takes, flash and gated: `readMtp` reads one of them for every head it accepts.
pub const mtp_norms = [_][]const u8{ "mtp.norm_e.weight", "mtp.pre_fc_norm_embedding.weight" };

/// Whether `key`, as the loader reads it (after any `language_model.` strip), is a head's first norm.
pub fn isMtpNorm(key: []const u8) bool {
    for (mtp_norms) |n| if (std.mem.eql(u8, key, n)) return true;
    return false;
}

/// What a shard set holds of an MTP head: a first norm unprefixed or under the strip, and a file with any `mtp.` key.
const MtpScan = struct { own_norm: bool = false, stripped_norm: bool = false, stray: ?[]const u8 = null };

fn scanMtp(gpa: std.mem.Allocator, io: Io, paths: []const []const u8) !MtpScan {
    var out: MtpScan = .{};
    for (paths) |path| {
        var shard = try Shard.open(gpa, io, path);
        defer shard.close(io);
        var it = shard.names.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (isMtpNorm(key)) out.own_norm = true;
            if (isMtpNorm(stripPrefix(key))) out.stripped_norm = true;
            if (out.stray == null and isMtpKey(stripPrefix(key))) out.stray = path;
        }
    }
    return out;
}

/// `mtp.` tensors with neither first norm: not a head the loader reads, so neither the loader nor preflight takes it.
fn refuseMtp(path: []const u8) error{MtpHeadWithoutNorm} {
    std.log.warn("{s} holds mtp. tensors but neither {s} nor {s}: not a whole MTP head, so the checkpoint is refused", .{ path, mtp_norms[0], mtp_norms[1] });
    return error.MtpHeadWithoutNorm;
}

/// Drops the side file's `language_model.` strip prefix, as `Table.open(.., "language_model.", ..)` does.
fn stripPrefix(key: []const u8) []const u8 {
    return if (std.mem.startsWith(u8, key, "language_model.")) key["language_model.".len..] else key;
}

/// Head names as the loader reads them: the MTP projection prefix, under either checkpoint's naming.
fn isMtpKey(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "mtp.");
}

/// Which set of shards the MTP head is read from: the side files, the model shards, or the main table.
pub const MtpSource = struct {
    paths: []const []const u8,
    /// Whether the head came from a side file (its keys are `language_model.`-prefixed).
    side: bool,
    /// Whether the already-open main table is itself the source.
    main: bool,
};

/// The bytes of a bf16 checkpoint's text tower and head as stored; a declared `mtp_layers` means the loader refuses it.
pub fn textBytes(gpa: std.mem.Allocator, io: Io, dir: []const u8, mtp_layers: usize) !u64 {
    var files = try Files.indexed(gpa, io, dir, false);
    defer files.deinit();
    const source = if (mtp_layers == 0) try files.mtpSource(gpa, io) else null;
    const own = if (source) |s| s.main else false;
    var total: u64 = 0;
    for (files.model) |path| {
        var shard = try Shard.open(gpa, io, path);
        defer shard.close(io);
        var it = shard.names.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            const text = std.mem.startsWith(u8, key, "model.language_model.");
            const head = std.mem.startsWith(u8, key, "lm_head.");
            if (!text and !head) {
                // a head these shards hold counts only when the main table is its source, and once
                if (!own or !isMtpKey(key)) continue;
            }
            total += kv.value_ptr.end - kv.value_ptr.begin;
        }
    }
    if (source) |s| {
        if (!s.main) total += try headBytes(gpa, io, s.paths, false);
    }
    return total;
}

/// Selects the MTP source once, as `Checkpoint.open` does, then counts the device bytes.
pub fn deviceBytesAt(gpa: std.mem.Allocator, io: Io, dir: []const u8) !u64 {
    var files = try Files.indexed(gpa, io, dir, true);
    defer files.deinit();
    return deviceBytes(gpa, io, dir, try files.mtpSource(gpa, io));
}

/// The bytes a ModelOpt checkpoint takes on the device: codes as stored, a widened tensor at F32, a table at BF16.
pub fn deviceBytes(gpa: std.mem.Allocator, io: Io, dir: []const u8, source: ?MtpSource) !u64 {
    var files = try Files.indexed(gpa, io, dir, true);
    defer files.deinit();
    const own = if (source) |s| s.main else false;
    var total: u64 = 0;
    for (files.model) |path| {
        var shard = try Shard.open(gpa, io, path);
        defer shard.close(io);
        var it = shard.names.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (!loaded(key)) continue;
            // the head is counted from its own source below, never from these shards as well
            if (!own and (isMtpKey(key) or isMtpKey(stripPrefix(key)))) continue;
            total += deviceSize(key, kv.value_ptr.*);
        }
    }
    if (source) |s| {
        if (!s.main) total += try headBytes(gpa, io, s.paths, true);
    }
    return total;
}

/// The selected head's bytes, one entry per name as `Table.open` maps repeats; `device` counts the device copy.
fn headBytes(gpa: std.mem.Allocator, io: Io, paths: []const []const u8, comptime device: bool) !u64 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var bytes: std.StringHashMapUnmanaged(u64) = .empty;
    defer bytes.deinit(a);
    for (paths) |path| {
        var shard = try Shard.open(gpa, io, path);
        defer shard.close(io);
        var it = shard.names.iterator();
        while (it.next()) |kv| {
            const name = stripPrefix(kv.key_ptr.*);
            if (!isMtpKey(name)) continue;
            const stored: u64 = @intCast(kv.value_ptr.end - kv.value_ptr.begin);
            const gop = try bytes.getOrPut(a, try a.dupe(u8, name));
            gop.value_ptr.* = if (device) deviceSize(name, kv.value_ptr.*) else stored;
        }
    }
    var total: u64 = 0;
    var bit = bytes.valueIterator();
    while (bit.next()) |v| total += v.*;
    return total;
}

/// Whether a ModelOpt checkpoint's loader reads this tensor: its text tower, its head, or the MTP head.
fn loaded(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "model.language_model.") or
        std.mem.startsWith(u8, key, "lm_head.") or
        isMtpKey(key) or isMtpKey(stripPrefix(key));
}

/// The bytes one tensor takes on the device: a norm, an `A_log`, a `dt_bias` or a conv widens to F32.
fn deviceSize(key: []const u8, e: st.Entry) u64 {
    const stored: u64 = @intCast(e.end - e.begin);
    const values = stored / @as(u64, @intCast(e.dtype.size()));
    // an E4M3 group table is widened to BF16 at read, and a code's own byte stays
    if (std.mem.endsWith(u8, key, ".weight_scale")) return if (e.dtype == .f8_e4m3) 2 * values else stored;
    return if (widened(key)) 4 * values else stored;
}

/// Whether the loader reads this tensor through `projection.float`, `centred` or `conv`: an fp32 tensor on the device.
fn widened(key: []const u8) bool {
    if (std.mem.endsWith(u8, key, "conv1d.weight")) return true;
    if (std.mem.endsWith(u8, key, ".A_log") or std.mem.endsWith(u8, key, ".dt_bias")) return true;
    // every RMS weight, including `pre_fc_norm_embedding` and `norm_e`, reads through float or centred
    return std.mem.endsWith(u8, key, ".weight") and std.mem.indexOf(u8, key, "norm") != null;
}

/// The `mtp*.safetensors` files in `dir`, sorted: a head shipped beside the model's own shards.
fn mtpSide(a: std.mem.Allocator, io: Io, dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    var d = Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch |e| switch (e) {
        error.FileNotFound => return,
        else => return e,
    };
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!isMtpName(e.name)) continue;
        try out.append(a, try std.fs.path.join(a, &.{ dir, e.name }));
    }
    std.mem.sort([]const u8, out.items, {}, lessPath);
}

fn containsLower(name: []const u8, needle: []const u8) bool {
    var i: usize = 0;
    while (i + needle.len <= name.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(name[i..][0..needle.len], needle)) return true;
    }
    return false;
}

/// One classification for the side collector, the directory listing and the index's weight map.
fn isMtpName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".safetensors") and containsLower(name, "mtp");
}

fn lessPath(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

test "mtp in a file name keeps it out of the model's files" {
    try std.testing.expect(containsLower("Model-MTP-4bit.safetensors", "mtp"));
    try std.testing.expect(!containsLower("model-00001-of-00004.safetensors", "mtp"));
}

test "Qwen shard integrity: Files.indexed refuses traversal and non-portable shard names" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const bad = [_][]const u8{
        "{\"weight_map\":{\"model.language_model.w\":\"..\"}}",
        "{\"weight_map\":{\"model.language_model.w\":\"..\\\\victim.safetensors\"}}",
        "{\"weight_map\":{\"model.language_model.w\":\"C:victim.safetensors\"}}",
    };
    for (bad) |idx| {
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });
        try std.testing.expectError(error.NoSafetensors, Files.indexed(a, io, dir, false));
    }
}
