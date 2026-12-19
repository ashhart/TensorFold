//! `tfq-profiles-v1` JSON manifest parser and canonical 16 KiB-aligned `TFP5` v5 shard writer.
const std = @import("std");
const Allocator = std.mem.Allocator;
const hub = @import("hub.zig");

pub const schema_version = "tfq-profiles-v1";
pub const magic_tfp5: u32 = 0x3550_4654;
pub const tfq5_version: u32 = 5;
pub const align_16k: u64 = 16384;
pub const block_align: u32 = 128;
pub const flag_has_su: u32 = 1 << 0;
pub const flag_has_sv: u32 = 1 << 1;
pub const flag_per_rowblk_rate: u32 = 1 << 2;
pub const no_vec: u32 = 0xFFFF_FFFF;

pub const TpDim = enum {
    none,
    col,
    row,

    pub fn parse(s: []const u8) TpDim {
        if (std.ascii.eqlIgnoreCase(s, "col")) return .col;
        if (std.ascii.eqlIgnoreCase(s, "row")) return .row;
        return .none;
    }
};

pub const FileEntry = struct {
    filename: []const u8,
    bytes: u64,
    xxh64: ?u64,
};

pub const RateEntry = struct {
    rate_x2: u8,
    bpw: f64,
    snr_db: f64,
    flags: u32,
    per_rowblk_rate: bool,
    shard: []const u8,
    scales_byte_off: u64,
    scales_bytes: u64,
    scales_xxh64: ?u64,
    su_byte_off: ?u64,
    su_bytes: u64,
    su_xxh64: ?u64,
    sv_byte_off: ?u64,
    sv_bytes: u64,
    sv_xxh64: ?u64,
    words_byte_off: u64,
    words_bytes: u64,
    weight_xxh64: ?u64,
    rowblk_xxh64: []const u64,
    block_xxh64: []const u64,
    rowblk_rates: []const u8,
    rowblk_word_offs: []const u64,
};

pub const TensorEntry = struct {
    name: []const u8,
    layer_idx: ?u32,
    role: []const u8,
    tp_dim: TpDim,
    r: u32,
    c: u32,
    orig_r: u32,
    orig_c: u32,
    rates: []const RateEntry,

    pub fn findRate(t: TensorEntry, rate_x2: u8) ?RateEntry {
        for (t.rates) |re| if (re.rate_x2 == rate_x2) return re;
        return null;
    }
};

pub const PresetEntry = struct {
    name: []const u8,
    default_rate_x2: u8,
    boundary_boost_x2: u8,
    prefer_mixed: bool,
    role_rates: []const RoleRate,
    tensor_rates: []const TensorRate,

    pub const RoleRate = struct { role: []const u8, rate_x2: u8 };
    pub const TensorRate = struct { name: []const u8, rate_x2: u8 };
};

pub const Manifest = struct {
    model_name: []const u8,
    num_layers: u32,
    tables: ?FileEntry,
    residuals: []const FileEntry,
    profiles: []const PresetEntry,
    tensors: []const TensorEntry,

    /// Parses a `tfq-profiles-v1` JSON manifest using arena `a`.
    pub fn parse(a: Allocator, json_bytes: []const u8) !Manifest {
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, json_bytes, .{});
        if (root != .object) return error.InvalidTfq5Manifest;
        const obj = root.object;
        const sch = getStr(obj, "schema") orelse return error.InvalidTfq5Manifest;
        if (!std.mem.eql(u8, sch, schema_version)) return error.UnsupportedTfq5Schema;
        const model_name = getStr(obj, "model_name") orelse "";
        const num_layers: u32 = std.math.cast(u32, getU64(obj, "num_layers") orelse 0) orelse return error.InvalidTfq5Manifest;
        const tables: ?FileEntry = if (obj.get("tables")) |tv| switch (tv) {
            .null => null,
            .object => |to| try parseFileEntry(to),
            else => return error.InvalidTfq5Manifest,
        } else null;

        var residuals: std.ArrayList(FileEntry) = .empty;
        if (obj.get("residuals")) |rv| {
            if (rv != .array) return error.InvalidTfq5Manifest;
            for (rv.array.items) |it| {
                if (it != .object) return error.InvalidTfq5Manifest;
                try residuals.append(a, try parseFileEntry(it.object));
            }
        }

        var profiles: std.ArrayList(PresetEntry) = .empty;
        if (obj.get("profiles")) |pv| {
            if (pv != .object) return error.InvalidTfq5Manifest;
            var pit = pv.object.iterator();
            while (pit.next()) |kv| {
                if (kv.value_ptr.* != .object) return error.InvalidTfq5Manifest;
                try profiles.append(a, try parsePreset(a, kv.key_ptr.*, kv.value_ptr.object));
            }
        }

        const t_val = obj.get("tensors") orelse return error.InvalidTfq5Manifest;
        if (t_val != .object) return error.InvalidTfq5Manifest;
        var tensors: std.ArrayList(TensorEntry) = .empty;
        var tit = t_val.object.iterator();
        while (tit.next()) |kv| {
            if (kv.value_ptr.* != .object) return error.InvalidTfq5Manifest;
            try tensors.append(a, try parseTensor(a, kv.key_ptr.*, kv.value_ptr.object));
        }
        std.mem.sort(TensorEntry, tensors.items, {}, struct {
            fn lt(_: void, x: TensorEntry, y: TensorEntry) bool {
                return std.mem.order(u8, x.name, y.name) == .lt;
            }
        }.lt);
        return .{
            .model_name = model_name,
            .num_layers = num_layers,
            .tables = tables,
            .residuals = residuals.items,
            .profiles = profiles.items,
            .tensors = tensors.items,
        };
    }
};

fn parseFileEntry(o: std.json.ObjectMap) !FileEntry {
    const fnm = getStr(o, "filename") orelse return error.InvalidTfq5Manifest;
    const sz = getU64(o, "bytes") orelse return error.InvalidTfq5Manifest;
    return .{ .filename = fnm, .bytes = sz, .xxh64 = try parseOptHex64(o.get("xxh64")) };
}

fn parsePreset(a: Allocator, name: []const u8, o: std.json.ObjectMap) !PresetEntry {
    var role_rates: std.ArrayList(PresetEntry.RoleRate) = .empty;
    if (o.get("role_rates_x2")) |rv| if (rv == .object) {
        var it = rv.object.iterator();
        while (it.next()) |kv| {
            const r = asU64(kv.value_ptr.*) orelse return error.InvalidTfq5Manifest;
            try role_rates.append(a, .{ .role = kv.key_ptr.*, .rate_x2 = std.math.cast(u8, r) orelse return error.InvalidTfq5Manifest });
        }
    };
    var tensor_rates: std.ArrayList(PresetEntry.TensorRate) = .empty;
    if (o.get("tensor_rates_x2")) |tv| if (tv == .object) {
        var it = tv.object.iterator();
        while (it.next()) |kv| {
            const r = asU64(kv.value_ptr.*) orelse return error.InvalidTfq5Manifest;
            try tensor_rates.append(a, .{ .name = kv.key_ptr.*, .rate_x2 = std.math.cast(u8, r) orelse return error.InvalidTfq5Manifest });
        }
    };
    const default_rate = std.math.cast(u8, getU64(o, "default_rate_x2") orelse 6) orelse return error.InvalidTfq5Manifest;
    const boost = std.math.cast(u8, getU64(o, "boundary_boost_x2") orelse 0) orelse return error.InvalidTfq5Manifest;
    return .{
        .name = name,
        .default_rate_x2 = default_rate,
        .boundary_boost_x2 = boost,
        .prefer_mixed = getBool(o, "prefer_mixed") orelse false,
        .role_rates = role_rates.items,
        .tensor_rates = tensor_rates.items,
    };
}

fn parseTensor(a: Allocator, name: []const u8, o: std.json.ObjectMap) !TensorEntry {
    const r: u32 = std.math.cast(u32, getU64(o, "R") orelse return error.InvalidTfq5Manifest) orelse return error.InvalidTfq5Manifest;
    const c: u32 = std.math.cast(u32, getU64(o, "C") orelse return error.InvalidTfq5Manifest) orelse return error.InvalidTfq5Manifest;
    if (r == 0 or c == 0 or (r % block_align) != 0 or (c % block_align) != 0) return error.InvalidTfq5Geometry;
    const orig_r: u32 = std.math.cast(u32, getU64(o, "orig_R") orelse r) orelse return error.InvalidTfq5Manifest;
    const orig_c: u32 = std.math.cast(u32, getU64(o, "orig_C") orelse c) orelse return error.InvalidTfq5Manifest;
    const lidx: ?u32 = if (o.get("layer_idx")) |lv| switch (lv) {
        .null => null,
        else => std.math.cast(u32, asU64(lv) orelse return error.InvalidTfq5Manifest) orelse return error.InvalidTfq5Manifest,
    } else null;
    const rv = o.get("rates") orelse return error.InvalidTfq5Manifest;
    if (rv != .object) return error.InvalidTfq5Manifest;
    var rates: std.ArrayList(RateEntry) = .empty;
    var it = rv.object.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .object) return error.InvalidTfq5Manifest;
        const r2 = std.fmt.parseInt(u8, kv.key_ptr.*, 10) catch return error.InvalidTfq5Manifest;
        try rates.append(a, try parseRate(a, r2, r, c, kv.value_ptr.object));
    }
    if (rates.items.len == 0) return error.InvalidTfq5Manifest;
    std.mem.sort(RateEntry, rates.items, {}, struct {
        fn lt(_: void, x: RateEntry, y: RateEntry) bool {
            return if (x.bpw != y.bpw) x.bpw < y.bpw else x.rate_x2 < y.rate_x2;
        }
    }.lt);
    return .{
        .name = name,
        .layer_idx = lidx,
        .role = getStr(o, "role") orelse "other",
        .tp_dim = TpDim.parse(getStr(o, "tp_dim") orelse "none"),
        .r = r,
        .c = c,
        .orig_r = orig_r,
        .orig_c = orig_c,
        .rates = rates.items,
    };
}

fn parseRate(a: Allocator, rate_x2: u8, r: u32, c: u32, o: std.json.ObjectMap) !RateEntry {
    const per_rb = getBool(o, "per_rowblk_rate") orelse (rate_x2 == 0);
    if (!per_rb and (rate_x2 < 3 or rate_x2 > 10)) return error.InvalidTfq5Manifest;
    const nbr: usize = r / block_align;
    const nbc: usize = c / block_align;
    var rb_rates: []u8 = &.{};
    var rb_offs: []u64 = &.{};
    if (per_rb) {
        const rr_v = o.get("rowblk_rates") orelse return error.InvalidTfq5Manifest;
        const ro_v = o.get("rowblk_word_offs") orelse return error.InvalidTfq5Manifest;
        if (rr_v != .array or ro_v != .array or rr_v.array.items.len != nbr or ro_v.array.items.len != nbr + 1) return error.InvalidTfq5Manifest;
        rb_rates = try a.alloc(u8, nbr);
        rb_offs = try a.alloc(u64, nbr + 1);
        var acc: u64 = 0;
        rb_offs[0] = asU64(ro_v.array.items[0]) orelse return error.InvalidTfq5Manifest;
        if (rb_offs[0] != 0) return error.InvalidTfq5Manifest;
        for (0..nbr) |br| {
            const rv = std.math.cast(u8, asU64(rr_v.array.items[br]) orelse return error.InvalidTfq5Manifest) orelse return error.InvalidTfq5Manifest;
            if (rv < 3 or rv > 10) return error.InvalidTfq5Manifest;
            rb_rates[br] = rv;
            const row_words = std.math.mul(u64, @as(u64, nbc) * 256, rv) catch return error.InvalidTfq5Manifest;
            acc = std.math.add(u64, acc, row_words) catch return error.InvalidTfq5Manifest;
            _ = std.math.mul(u64, acc, 4) catch return error.InvalidTfq5Manifest;
            rb_offs[br + 1] = asU64(ro_v.array.items[br + 1]) orelse return error.InvalidTfq5Manifest;
            if (rb_offs[br + 1] != acc) return error.InvalidTfq5Manifest;
        }
    }
    return .{
        .rate_x2 = rate_x2,
        .bpw = getF64(o, "bpw") orelse (@as(f64, @floatFromInt(rate_x2)) * 0.5),
        .snr_db = getF64(o, "snr_db") orelse 0.0,
        .flags = std.math.cast(u32, getU64(o, "flags") orelse 0) orelse return error.InvalidTfq5Manifest,
        .per_rowblk_rate = per_rb,
        .shard = getStr(o, "shard") orelse return error.InvalidTfq5Manifest,
        .scales_byte_off = getU64(o, "scales_byte_off") orelse return error.InvalidTfq5Manifest,
        .scales_bytes = getU64(o, "scales_bytes") orelse return error.InvalidTfq5Manifest,
        .scales_xxh64 = try parseOptHex64(o.get("scales_xxh64")),
        .su_byte_off = if (o.get("su_byte_off")) |v| (if (v == .null) null else (asU64(v) orelse return error.InvalidTfq5Manifest)) else null,
        .su_bytes = getU64(o, "su_bytes") orelse 0,
        .su_xxh64 = try parseOptHex64(o.get("su_xxh64")),
        .sv_byte_off = if (o.get("sv_byte_off")) |v| (if (v == .null) null else (asU64(v) orelse return error.InvalidTfq5Manifest)) else null,
        .sv_bytes = getU64(o, "sv_bytes") orelse 0,
        .sv_xxh64 = try parseOptHex64(o.get("sv_xxh64")),
        .words_byte_off = getU64(o, "words_byte_off") orelse return error.InvalidTfq5Manifest,
        .words_bytes = getU64(o, "words_bytes") orelse return error.InvalidTfq5Manifest,
        .weight_xxh64 = try parseOptHex64(o.get("weight_xxh64")),
        .rowblk_xxh64 = try parseHexArray(a, o.get("rowblk_xxh64")),
        .block_xxh64 = try parseHexArray(a, o.get("block_xxh64")),
        .rowblk_rates = rb_rates,
        .rowblk_word_offs = rb_offs,
    };
}

pub const ShardTensorInput = struct {
    name: []const u8,
    r: u32,
    c: u32,
    orig_r: u32,
    orig_c: u32,
    rate_x2: u8,
    snr_db: f32,
    scales_bytes: []const u8,
    words_bytes: []const u8,
    su_bytes: []const u8 = &.{},
    sv_bytes: []const u8 = &.{},
    rowblk_rates: ?[]const u8 = null,
};

/// Writes a canonical 16 KiB-aligned `.tffp5` (`TFP5` v5) shard atomically (uniform & mixed-rowblk).
pub fn writeTfp5Shard(a: Allocator, io: std.Io, out_path: []const u8, items: []const ShardTensorInput) !u64 {
    var sc_all: std.ArrayList(u8) = .empty;
    var susv_all: std.ArrayList(u8) = .empty;
    var bm_all: std.ArrayList(u8) = .empty;
    var w_all: std.ArrayList(u8) = .empty;
    const Prep = struct { tflags: u32, rate_x2: u32, sc_off: u32, su_off: u32, sv_off: u32, w_off: u64, w_cnt: u64, w_hash: u64, rel_bm: ?u64 };
    const preps = try a.alloc(Prep, items.len);

    for (items, 0..) |it, idx| {
        const sc_off: u32 = @intCast(sc_all.items.len / 2);
        const w_off: u64 = w_all.items.len / 4;
        const w_cnt: u64 = it.words_bytes.len / 4;
        var tflags: u32 = 0;
        var su_off: u32 = no_vec;
        if (it.su_bytes.len > 0) {
            tflags |= flag_has_su;
            su_off = @intCast(susv_all.items.len / 2);
            try susv_all.appendSlice(a, it.su_bytes);
        }
        var sv_off: u32 = no_vec;
        if (it.sv_bytes.len > 0) {
            tflags |= flag_has_sv;
            sv_off = @intCast(susv_all.items.len / 2);
            try susv_all.appendSlice(a, it.sv_bytes);
        }
        var rel_bm: ?u64 = null;
        var r2: u32 = it.rate_x2;
        if (it.rowblk_rates) |rb| {
            const nbr: usize = it.r / block_align;
            const nbc: u64 = it.c / block_align;
            if (rb.len != nbr) return error.InvalidTfq5Geometry;
            rel_bm = bm_all.items.len;
            try bm_all.appendSlice(a, rb);
            try bm_all.appendNTimes(a, 0, (8 - (nbr & 7)) & 7);
            var acc: u64 = 0;
            var le8: [8]u8 = undefined;
            std.mem.writeInt(u64, &le8, 0, .little);
            try bm_all.appendSlice(a, &le8);
            for (rb) |rr| {
                acc += nbc * 256 * rr;
                std.mem.writeInt(u64, &le8, acc, .little);
                try bm_all.appendSlice(a, &le8);
            }
            if (acc != w_cnt) return error.InvalidTfq5Geometry;
            tflags |= flag_per_rowblk_rate;
            r2 = 0;
        }
        try sc_all.appendSlice(a, it.scales_bytes);
        try w_all.appendSlice(a, it.words_bytes);
        preps[idx] = .{ .tflags = tflags, .rate_x2 = r2, .sc_off = sc_off, .su_off = su_off, .sv_off = sv_off, .w_off = w_off, .w_cnt = w_cnt, .w_hash = std.hash.XxHash64.hash(0, it.words_bytes), .rel_bm = rel_bm };
    }

    const off_meta: u64 = 64;
    const off_scales = align16k(off_meta + @as(u64, items.len) * 128);
    const off_su_sv = align16k(off_scales + sc_all.items.len);
    const bm_sec = align8(off_su_sv + susv_all.items.len);
    const off_weights = align16k(bm_sec + bm_all.items.len);
    const total_size = align16k(off_weights + w_all.items.len);

    const buf = try a.alloc(u8, @intCast(total_size));
    @memset(buf, 0);
    writeU32(buf[0..4], magic_tfp5);
    writeU32(buf[4..8], tfq5_version);
    writeU32(buf[8..12], @intCast(items.len));
    writeU64(buf[16..24], off_meta);
    writeU64(buf[24..32], off_scales);
    writeU64(buf[32..40], off_su_sv);
    writeU64(buf[40..48], off_weights);
    writeU64(buf[48..56], sc_all.items.len / 2);
    writeU64(buf[56..64], w_all.items.len / 4);

    for (items, preps, 0..) |it, p, idx| {
        const rec = buf[@intCast(off_meta + idx * 128)..][0..128];
        const nlen = @min(it.name.len, 55);
        @memcpy(rec[0..nlen], it.name[0..nlen]);
        writeU32(rec[56..60], it.r);
        writeU32(rec[60..64], it.c);
        writeU32(rec[64..68], it.orig_r);
        writeU32(rec[68..72], it.orig_c);
        writeU32(rec[72..76], p.rate_x2);
        writeU32(rec[76..80], p.tflags);
        writeU32(rec[80..84], p.sc_off);
        writeU32(rec[84..88], p.su_off);
        writeU32(rec[88..92], p.sv_off);
        writeU32(rec[92..96], @bitCast(it.snr_db));
        writeU64(rec[96..104], p.w_off);
        writeU64(rec[104..112], p.w_cnt);
        writeU64(rec[112..120], p.w_hash);
        writeU64(rec[120..128], if (p.rel_bm) |rb| bm_sec + rb else 0);
    }
    @memcpy(buf[@intCast(off_scales)..][0..sc_all.items.len], sc_all.items);
    @memcpy(buf[@intCast(off_su_sv)..][0..susv_all.items.len], susv_all.items);
    if (bm_all.items.len > 0) @memcpy(buf[@intCast(bm_sec)..][0..bm_all.items.len], bm_all.items);
    @memcpy(buf[@intCast(off_weights)..][0..w_all.items.len], w_all.items);

    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(out_path)) |par| try hub.ensureDirPath(io, par);
    const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{out_path});
    const f = try cwd.createFile(io, tmp, .{ .truncate = true });
    errdefer {
        f.close(io);
        cwd.deleteFile(io, tmp) catch {};
    }
    try f.writePositionalAll(io, buf, 0);
    f.close(io);
    try cwd.rename(tmp, cwd, out_path, io);
    return total_size;
}

pub fn align8(n: u64) u64 {
    return (n + 7) & ~@as(u64, 7);
}
pub fn align16k(n: u64) u64 {
    return (n + align_16k - 1) & ~(align_16k - 1);
}
fn writeU32(dst: *[4]u8, v: u32) void {
    std.mem.writeInt(u32, dst, v, .little);
}
fn writeU64(dst: *[8]u8, v: u64) void {
    std.mem.writeInt(u64, dst, v, .little);
}
fn getStr(o: std.json.ObjectMap, k: []const u8) ?[]const u8 {
    const v = o.get(k) orelse return null;
    return if (v == .string) v.string else null;
}
fn getBool(o: std.json.ObjectMap, k: []const u8) ?bool {
    const v = o.get(k) orelse return null;
    return if (v == .bool) v.bool else null;
}
fn getU64(o: std.json.ObjectMap, k: []const u8) ?u64 {
    return asU64(o.get(k) orelse return null);
}
fn asU64(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}
fn getF64(o: std.json.ObjectMap, k: []const u8) ?f64 {
    const v = o.get(k) orelse return null;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}
fn parseHex64(s: []const u8) !u64 {
    const clean = if (std.mem.startsWith(u8, s, "0x") or std.mem.startsWith(u8, s, "0X")) s[2..] else s;
    return std.fmt.parseInt(u64, clean, 16) catch return error.InvalidTfq5Manifest;
}
fn parseOptHex64(v: ?std.json.Value) !?u64 {
    const val = v orelse return null;
    return switch (val) {
        .null => null,
        .string => |s| try parseHex64(s),
        .integer => |i| if (i >= 0) @intCast(i) else return error.InvalidTfq5Manifest,
        else => return error.InvalidTfq5Manifest,
    };
}
fn parseHexArray(a: Allocator, v: ?std.json.Value) ![]u64 {
    const val = v orelse return &.{};
    if (val == .null) return &.{};
    if (val != .array) return error.InvalidTfq5Manifest;
    const out = try a.alloc(u64, val.array.items.len);
    for (val.array.items, 0..) |it, i| out[i] = (try parseOptHex64(it)) orelse return error.InvalidTfq5Manifest;
    return out;
}
