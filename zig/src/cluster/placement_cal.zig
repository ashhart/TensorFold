//! Empirical 1-vs-4 layer step-time min-keep calibration persisted atomically in layer-ms.json.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const node = @import("node.zig");

const Allocator = std.mem.Allocator;

pub const schema_version: u32 = 1;
pub const weight_scale: f64 = 1_000_000.0;
pub const max_stage_weight: u64 = 1 << 50;

pub const Error = error{
    InvalidTiming,
    NonMonotonicTiming,
    MissingHome,
    InvalidPath,
    CorruptCalibration,
    SyncFailed,
    OutOfMemory,
};

/// Environment key invalidating cached per-layer step times when driver, binary, chip, or model changes.
pub const EnvFingerprint = struct {
    driver_version: []const u8,
    binary_build_id: []const u8,
    chip: []const u8 = "",
    model_id: []const u8 = "",

    pub fn matchesRuntime(a: EnvFingerprint, b: EnvFingerprint) bool {
        return std.mem.eql(u8, a.driver_version, b.driver_version) and
            std.mem.eql(u8, a.binary_build_id, b.binary_build_id) and
            std.mem.eql(u8, a.chip, b.chip) and
            std.mem.eql(u8, a.model_id, b.model_id);
    }
};

pub const Record = struct {
    node_id: node.NodeId,
    node_name: []u8,
    ms_per_layer: f64,
    t1_ms: f64,
    t4_ms: f64,
    samples: u32,
    driver_version: []u8,
    binary_build_id: []u8,
    chip: []u8,
    model_id: []u8,

    fn deinit(r: *Record, a: Allocator) void {
        a.free(r.node_name);
        a.free(r.driver_version);
        a.free(r.binary_build_id);
        a.free(r.chip);
        a.free(r.model_id);
    }

    pub fn fingerprint(r: *const Record) EnvFingerprint {
        return .{
            .driver_version = r.driver_version,
            .binary_build_id = r.binary_build_id,
            .chip = r.chip,
            .model_id = r.model_id,
        };
    }
};

pub const UpdateOutcome = enum {
    inserted,
    improved_min,
    kept_faster_existing,
    invalidated_and_replaced,
};

var tmp_serial: std.atomic.Value(u64) = .init(0);

/// Compute per-layer step time `(t4 - t1) / 3` cancelling fixed launch, embedding, and head overhead.
pub fn stepMsPerLayer(t1_ms: f64, t4_ms: f64) Error!f64 {
    if (!std.math.isFinite(t1_ms) or !std.math.isFinite(t4_ms)) return error.InvalidTiming;
    if (t1_ms <= 0.0 or t4_ms <= 0.0) return error.InvalidTiming;
    if (t4_ms <= t1_ms) return error.NonMonotonicTiming;
    const ms = (t4_ms - t1_ms) / 3.0;
    if (!std.math.isFinite(ms) or ms <= 0.0) return error.InvalidTiming;
    return ms;
}

/// Resolve `~/.local/state/tensorfold/layer-ms.json` under `home_dir`.
pub fn pathUnder(a: Allocator, home_dir: []const u8) Error![]u8 {
    if (home_dir.len == 0) return error.MissingHome;
    return std.fs.path.join(a, &.{ home_dir, ".local", "state", "tensorfold", "layer-ms.json" });
}

/// Resolve the default calibration state file from `HOME` (falling back to `USERPROFILE` on Windows).
pub fn defaultPath(a: Allocator) Error![]u8 {
    const home = platform.getenv("HOME") orelse return error.MissingHome;
    if (home.len == 0) return error.MissingHome;
    return pathUnder(a, home);
}

/// Min-keep empirical calibration table: slower measurements never overwrite a faster matching entry.
pub const Store = struct {
    gpa: Allocator,
    entries: std.ArrayList(Record) = .empty,

    pub fn init(gpa: Allocator) Store {
        return .{ .gpa = gpa };
    }

    pub fn deinit(s: *Store) void {
        for (s.entries.items) |*r| r.deinit(s.gpa);
        s.entries.deinit(s.gpa);
    }

    /// Record a 1-vs-4 layer timing sample; preserves fastest matching ms/layer, invalidates on drift.
    pub fn record(
        s: *Store,
        node_id: node.NodeId,
        node_name: []const u8,
        fp: EnvFingerprint,
        t1_ms: f64,
        t4_ms: f64,
    ) Error!UpdateOutcome {
        const ms = try stepMsPerLayer(t1_ms, t4_ms);
        for (s.entries.items) |*existing| {
            if (existing.node_id != node_id) continue;
            if (!std.mem.eql(u8, existing.model_id, fp.model_id)) continue;
            if (!existing.fingerprint().matchesRuntime(fp)) {
                var fresh = try makeRecord(s.gpa, node_id, node_name, fp, ms, t1_ms, t4_ms, 1);
                errdefer fresh.deinit(s.gpa);
                existing.deinit(s.gpa);
                existing.* = fresh;
                return .invalidated_and_replaced;
            }
            existing.samples +|= 1;
            if (ms < existing.ms_per_layer) {
                existing.ms_per_layer = ms;
                existing.t1_ms = t1_ms;
                existing.t4_ms = t4_ms;
                return .improved_min;
            }
            return .kept_faster_existing;
        }
        var rec = try makeRecord(s.gpa, node_id, node_name, fp, ms, t1_ms, t4_ms, 1);
        errdefer rec.deinit(s.gpa);
        try s.entries.append(s.gpa, rec);
        return .inserted;
    }

    /// Look up calibrated ms/layer for `node_id` only if driver, binary, chip, and model all match.
    pub fn lookup(s: *const Store, node_id: node.NodeId, fp: EnvFingerprint) ?f64 {
        for (s.entries.items) |*r| {
            if (r.node_id == node_id and r.fingerprint().matchesRuntime(fp)) return r.ms_per_layer;
        }
        return null;
    }

    /// Convert calibrated ms/layer into uniform inverse-latency weights; falls back uniformly if any stage lacks cal.
    pub fn stageWeights(
        s: *const Store,
        a: Allocator,
        nodes: []const node.Inventory,
        pipeline: u32,
        tensor: u32,
        fp: EnvFingerprint,
    ) Error![]u64 {
        const out = try a.alloc(u64, pipeline);
        const max_w_f: f64 = @floatFromInt(max_stage_weight);
        var all_calibrated = true;
        for (out, 0..) |*w, stage| {
            var stage_speed: f64 = 0.0;
            for (nodes[stage * tensor ..][0..tensor]) |inv| {
                const node_fp: EnvFingerprint = .{
                    .driver_version = fp.driver_version,
                    .binary_build_id = fp.binary_build_id,
                    .chip = if (fp.chip.len > 0) fp.chip else inv.chip.str(),
                    .model_id = fp.model_id,
                };
                if (s.lookup(inv.id, node_fp)) |ms| {
                    const inv_ms = weight_scale / ms;
                    if (!std.math.isFinite(inv_ms) or inv_ms >= max_w_f) {
                        stage_speed = max_w_f;
                    } else if (inv_ms > 0.0) {
                        stage_speed = @min(stage_speed + inv_ms, max_w_f);
                    }
                } else {
                    all_calibrated = false;
                    break;
                }
            }
            if (!all_calibrated or !std.math.isFinite(stage_speed) or stage_speed <= 0.0) {
                all_calibrated = false;
                break;
            }
            const clamped = std.math.clamp(@round(stage_speed), 1.0, max_w_f);
            w.* = @intFromFloat(clamped);
        }
        if (all_calibrated) return out;

        // Fall back uniformly across every stage so empirical and static units are never mixed.
        for (out, 0..) |*w, stage| {
            var fallback: u64 = 0;
            for (nodes[stage * tensor ..][0..tensor]) |inv| {
                fallback += @max(inv.gpu_limit, 1) / node.gib;
            }
            w.* = @max(fallback, 1);
        }
        return out;
    }

    /// Serialize to canonical JSON and persist atomically via exclusive process-unique temp file + sync + rename.
    pub fn saveAtomic(s: *const Store, io: std.Io, path: []const u8) !void {
        const parent = std.fs.path.dirname(path) orelse return error.InvalidPath;
        const base = std.fs.path.basename(path);
        if (base.len == 0) return error.InvalidPath;

        const cwd = std.Io.Dir.cwd();
        try cwd.createDirPath(io, parent);
        var dir = try cwd.openDir(io, parent, .{ .iterate = true });
        defer dir.close(io);

        var out: std.Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        try s.writeJson(&out.writer);

        const perms: std.Io.File.Permissions = if (comptime builtin.os.tag == .windows)
            .default_file
        else
            .fromMode(0o600);
        var tmp = try createExclusiveTemp(s.gpa, io, dir, base, perms);
        defer s.gpa.free(tmp.name);
        var renamed = false;
        errdefer if (!renamed) dir.deleteFile(io, tmp.name) catch {};
        {
            defer tmp.file.close(io);
            try tmp.file.writeStreamingAll(io, out.written());
            try tmp.file.sync(io);
        }
        try std.Io.Dir.rename(dir, tmp.name, dir, base, io);
        renamed = true;
        try syncDir(dir);
    }

    /// Load calibration table from `path`; missing file returns an empty store without failing.
    pub fn load(gpa: Allocator, io: std.Io, path: []const u8) !Store {
        const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 << 20)) catch |err| switch (err) {
            error.FileNotFound => return Store.init(gpa),
            else => return err,
        };
        defer gpa.free(text);
        return parseJson(gpa, text);
    }

    fn writeJson(s: *const Store, w: *std.Io.Writer) !void {
        try w.print("{{\"version\":{d},\"entries\":[", .{schema_version});
        for (s.entries.items, 0..) |r, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeAll("{\"node_id\":");
            try w.print("{d}", .{r.node_id});
            try w.writeAll(",\"node_name\":");
            try writeJsonStr(w, r.node_name);
            try w.print(",\"ms_per_layer\":{e},\"t1_ms\":{e},\"t4_ms\":{e},\"samples\":{d}", .{
                r.ms_per_layer,
                r.t1_ms,
                r.t4_ms,
                r.samples,
            });
            try w.writeAll(",\"driver_version\":");
            try writeJsonStr(w, r.driver_version);
            try w.writeAll(",\"binary_build_id\":");
            try writeJsonStr(w, r.binary_build_id);
            try w.writeAll(",\"chip\":");
            try writeJsonStr(w, r.chip);
            try w.writeAll(",\"model_id\":");
            try writeJsonStr(w, r.model_id);
            try w.writeByte('}');
        }
        try w.writeAll("]}\n");
    }
};

pub fn parseJson(gpa: Allocator, text: []const u8) Error!Store {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), text, .{}) catch |err| {
        return if (err == error.OutOfMemory) error.OutOfMemory else error.CorruptCalibration;
    };
    if (parsed != .object) return error.CorruptCalibration;
    const ver = parsed.object.get("version") orelse return error.CorruptCalibration;
    if (ver != .integer or ver.integer != schema_version) return error.CorruptCalibration;
    const entries_val = parsed.object.get("entries") orelse return error.CorruptCalibration;
    if (entries_val != .array) return error.CorruptCalibration;

    var store = Store.init(gpa);
    errdefer store.deinit();
    for (entries_val.array.items) |item| {
        if (item != .object) return error.CorruptCalibration;
        const o = item.object;
        const node_id = jsonU64(o.get("node_id")) orelse return error.CorruptCalibration;
        const ms = jsonFloat(o.get("ms_per_layer")) orelse return error.CorruptCalibration;
        const t1 = jsonFloat(o.get("t1_ms")) orelse return error.CorruptCalibration;
        const t4 = jsonFloat(o.get("t4_ms")) orelse return error.CorruptCalibration;
        if (!std.math.isFinite(ms) or ms <= 0.0) return error.CorruptCalibration;
        if (!std.math.isFinite(t1) or t1 <= 0.0) return error.CorruptCalibration;
        if (!std.math.isFinite(t4) or t4 <= t1) return error.CorruptCalibration;
        const samples_u64 = jsonU64(o.get("samples")) orelse return error.CorruptCalibration;
        if (samples_u64 < 1 or samples_u64 > std.math.maxInt(u32)) return error.CorruptCalibration;
        var rec = try makeRecord(
            gpa,
            node_id,
            jsonStr(o.get("node_name")) orelse return error.CorruptCalibration,
            .{
                .driver_version = jsonStr(o.get("driver_version")) orelse return error.CorruptCalibration,
                .binary_build_id = jsonStr(o.get("binary_build_id")) orelse return error.CorruptCalibration,
                .chip = jsonStr(o.get("chip")) orelse "",
                .model_id = jsonStr(o.get("model_id")) orelse "",
            },
            ms,
            t1,
            t4,
            @intCast(samples_u64),
        );
        errdefer rec.deinit(gpa);
        try store.entries.append(gpa, rec);
    }
    return store;
}

fn makeRecord(
    a: Allocator,
    node_id: node.NodeId,
    node_name: []const u8,
    fp: EnvFingerprint,
    ms: f64,
    t1_ms: f64,
    t4_ms: f64,
    samples: u32,
) Error!Record {
    const n_name = try a.dupe(u8, node_name);
    errdefer a.free(n_name);
    const drv = try a.dupe(u8, fp.driver_version);
    errdefer a.free(drv);
    const bin = try a.dupe(u8, fp.binary_build_id);
    errdefer a.free(bin);
    const chip = try a.dupe(u8, fp.chip);
    errdefer a.free(chip);
    const mid = try a.dupe(u8, fp.model_id);
    errdefer a.free(mid);
    return .{
        .node_id = node_id,
        .node_name = n_name,
        .ms_per_layer = ms,
        .t1_ms = t1_ms,
        .t4_ms = t4_ms,
        .samples = samples,
        .driver_version = drv,
        .binary_build_id = bin,
        .chip = chip,
        .model_id = mid,
    };
}

fn jsonU64(v: ?std.json.Value) ?u64 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| if (i < 0) null else @intCast(i),
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

fn jsonFloat(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    return switch (x) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

fn jsonStr(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn writeJsonStr(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u{x:0>4}", .{ch}) else try w.writeByte(ch),
    };
    try w.writeByte('"');
}

fn syncDir(dir: std.Io.Dir) Error!void {
    if (comptime builtin.os.tag == .windows) return;
    const rc = std.c.fsync(dir.handle);
    if (rc == 0) return;
    const e = std.c.errno(rc);
    if (e == .INVAL or e == .ROFS) return;
    return error.SyncFailed;
}

const OwnedTemp = struct {
    file: std.Io.File,
    name: []u8,
};

fn createExclusiveTemp(
    a: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    base: []const u8,
    perms: std.Io.File.Permissions,
) !OwnedTemp {
    const pid: u64 = if (comptime builtin.os.tag == .windows) 0 else @intCast(platform.c.getpid());
    for (0..16) |_| {
        const serial = tmp_serial.fetchAdd(1, .monotonic);
        var rnd: [8]u8 = undefined;
        io.random(&rnd);
        const hex = std.fmt.bytesToHex(rnd, .lower);
        const name = try std.fmt.allocPrint(a, "{s}.tmp.{d}.{d}.{s}", .{ base, pid, serial, &hex });
        const file = dir.createFile(io, name, .{
            .exclusive = true,
            .truncate = false,
            .permissions = perms,
        }) catch |err| {
            a.free(name);
            if (err == error.PathAlreadyExists) continue;
            return err;
        };
        return .{ .file = file, .name = name };
    }
    return error.PathAlreadyExists;
}

test {
    _ = @import("placement_cal_test.zig");
}
