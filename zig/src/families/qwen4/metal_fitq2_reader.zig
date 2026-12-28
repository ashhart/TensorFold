//! FITQ 2.0 Qwen4 folder reader, record validator, and Metal buffer sizing.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const st = core.safetensors;
const fq = core.checkpoint.fitq_model.format;
const schema = @import("weights.zig");
const reader_mod = @import("reader.zig");
const Reader = reader_mod.Reader;

pub const align_b: usize = 256;
pub const desc_size: usize = 64;

pub fn alignUp(v: usize) !usize {
    const rem = v % align_b;
    if (rem == 0) return v;
    return std.math.add(usize, v, align_b - rem);
}

pub fn isCoded(r: *const fq.Record) bool {
    return r.kind == .@"packed" or r.kind == .plain8;
}

pub fn isExpertName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mlp.experts.") != null;
}

pub fn isUnreadName(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "mtp.") or std.mem.startsWith(u8, name, "model.visual.");
}

pub fn rawPayload(r: *const fq.Record) []const u8 {
    return if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
}

pub fn sameOptStr(a: ?[]const u8, b: ?[]const u8) bool {
    if (a) |x| return if (b) |y| std.mem.eql(u8, x, y) else false;
    return b == null;
}

pub fn codeIndex(r: *const fq.Record) !u32 {
    if (r.kind == .plain8) return 15;
    if (r.kind == .@"packed") {
        const c = r.code2 orelse return error.UnsupportedFitqCode;
        return @backingInt(c);
    }
    return error.UnsupportedFitqKind;
}

fn supportedRot(rot: usize) bool {
    return rot == 1 or rot == 128 or rot == 256 or rot == 512;
}

fn validRotation(rot: usize, dim: usize) bool {
    return supportedRot(rot) and dim != 0 and dim % rot == 0;
}

pub fn validateRecordV2(index: fq.Index, r: *const fq.Record, expect_n: ?usize, expect_k: ?usize) !void {
    if (!isCoded(r) or !r.isFitq2() or !r.s_row_f32) return error.UnsupportedFitqKind;
    if (r.code != null) return error.UnsupportedFitqCode;
    if (r.kind == .@"packed" and (r.code2 == null or !r.input_major)) return error.UnsupportedFitqCode;
    if (r.kind == .plain8 and r.code2 != null) return error.UnsupportedFitqCode;
    if (r.rank != 2) return error.FitqShape;
    const n = r.shape[0];
    const k = r.shape[1];
    if (expect_n) |en| if (n != en) return error.FitqShape;
    if (expect_k) |ek| if (k != ek) return error.FitqShape;
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.FitqShape;
    if (n > std.math.maxInt(u32) or k > std.math.maxInt(u32)) return error.FitqShape;
    if (!validRotation(r.rot_in, k) or !validRotation(r.rot_out, n)) return error.FitqShape;
    if (r.parts.s_row.len != try std.math.mul(usize, n, 4)) return error.FitqMissingPart;
    const expect_pay: usize = if (r.kind == .plain8)
        try std.math.mul(usize, n, k)
    else
        try std.math.mul(usize, try std.math.mul(usize, n / 16, k / 16), @as(usize, r.code2.?.spec().W) * 4);
    if (rawPayload(r).len != expect_pay) return error.FitqMissingPart;
    if (r.rot_out > 1) {
        if (r.parts.out_signs.len != ((n + 31) / 32) * 4) return error.FitqMissingPart;
    } else if (r.parts.out_signs.len != 0) return error.FitqShape;
    if (r.rot_in > 1) {
        const sname = r.sign_in orelse return error.FitqMissingPart;
        const sr = index.find(sname) orelse return error.FitqMissingPart;
        if (sr.kind != .signs or sr.n != k or sr.block != r.rot_in or sr.parts.bits.len != ((k + 31) / 32) * 4)
            return error.FitqMissingPart;
    } else if (r.sign_in != null) return error.FitqShape;
}

pub fn findExpert(index: fq.Index, pre: []const u8, layer: usize, id: usize, part: []const u8, alias: []const u8) !*const fq.Record {
    var b1: [320]u8 = undefined;
    var b2: [320]u8 = undefined;
    const full = try std.fmt.bufPrint(&b1, "{s}layers.{d}.mlp.experts.{d}.{s}.weight", .{ pre, layer, id, part });
    const short = try std.fmt.bufPrint(&b2, "{s}layers.{d}.mlp.experts.{d}.{s}.weight", .{ pre, layer, id, alias });
    const a = index.find(full);
    const b = index.find(short);
    if (a != null and b != null) return error.FitqAmbiguousExpert;
    return a orelse b orelse error.MissingTensor;
}

pub fn addRecordBytes(index: fq.Index, a: std.mem.Allocator, seen: *std.StringHashMapUnmanaged(void), pos: *usize, r: *const fq.Record) !void {
    pos.* = try std.math.add(usize, try alignUp(pos.*), rawPayload(r).len);
    pos.* = try std.math.add(usize, try alignUp(pos.*), r.parts.s_row.len);
    if (r.rot_out > 1) pos.* = try std.math.add(usize, try alignUp(pos.*), r.parts.out_signs.len);
    if (r.rot_in > 1) {
        const sname = r.sign_in.?;
        if (!(try seen.getOrPut(a, sname)).found_existing) {
            const sr = index.find(sname) orelse return error.FitqMissingPart;
            pos.* = try std.math.add(usize, try alignUp(pos.*), sr.parts.bits.len);
        }
    }
}

pub const Sizing = struct {
    total: usize,
    dense_buf: usize,
    dense_descs: usize,
    dense_count: usize,
    max_k: usize,
    any_unfused: bool,
    x_rot_off: usize,
    x_rot_bytes: usize,
    acts_off: usize,
    down_off: usize,
    gate_off: usize,
    up_off: usize,
    scratch_bytes: usize,
};

pub fn measureSizing(a: std.mem.Allocator, r: *const Reader, c: *const cfg.Config, rows: usize) !Sizing {
    const index = r.checkpoint.fitq orelse return error.MissingFitq;
    var dense_signs: std.StringHashMapUnmanaged(void) = .empty;
    defer dense_signs.deinit(a);
    var dense_pos: usize = 0;
    var dense_count: usize = 0;
    var max_k: usize = @max(c.hidden, 16);
    for (index.records) |*rec| {
        if (!isCoded(rec) or isExpertName(rec.name) or isUnreadName(rec.name)) continue;
        try validateRecordV2(index, rec, null, null);
        max_k = @max(max_k, rec.shape[1]);
        try addRecordBytes(index, a, &dense_signs, &dense_pos, rec);
        dense_count += 1;
    }
    const dense_buf = @max(align_b, try alignUp(dense_pos));
    const dense_descs = @max(align_b, try alignUp(try std.math.mul(usize, try std.math.mul(usize, dense_count, 2), desc_size)));
    var total = try std.math.add(usize, dense_buf, dense_descs);
    var any_unfused = false;
    if (c.experts > 0) {
        if (c.top_k == 0 or c.top_k > c.experts) return error.Qwen4RouterGeometry;
        const pre = r.namespace.prefix();
        const desc_bytes = try std.math.mul(usize, try std.math.mul(usize, 3, c.experts), desc_size);
        for (0..c.layers) |layer| {
            var lsigns: std.StringHashMapUnmanaged(void) = .empty;
            defer lsigns.deinit(a);
            var pos = try alignUp(desc_bytes);
            var gu_rot_in: usize = 0;
            var gu_rot_out: usize = 0;
            var gu_sign: ?[]const u8 = null;
            var fused = true;
            for (0..c.experts) |id| {
                const g = try findExpert(index, pre, layer, id, "gate_proj", "gate");
                const u = try findExpert(index, pre, layer, id, "up_proj", "up");
                const d = try findExpert(index, pre, layer, id, "down_proj", "down");
                try validateRecordV2(index, g, c.intermediate, c.hidden);
                try validateRecordV2(index, u, c.intermediate, c.hidden);
                try validateRecordV2(index, d, c.hidden, c.intermediate);
                if (id == 0) {
                    gu_rot_in = g.rot_in;
                    gu_rot_out = g.rot_out;
                    gu_sign = g.sign_in;
                }
                if (g.rot_in != gu_rot_in or u.rot_in != gu_rot_in or
                    g.rot_out != gu_rot_out or u.rot_out != gu_rot_out or
                    !sameOptStr(g.sign_in, gu_sign) or !sameOptStr(u.sign_in, gu_sign))
                {
                    fused = false;
                }
                try addRecordBytes(index, a, &lsigns, &pos, g);
                try addRecordBytes(index, a, &lsigns, &pos, u);
                try addRecordBytes(index, a, &lsigns, &pos, d);
            }
            if (!fused) any_unfused = true;
            total = try std.math.add(usize, total, try alignUp(pos));
        }
    }
    const use_rows = @max(rows, 1);
    const x_rot_bytes = @max(align_b, try alignUp(try std.math.mul(usize, try std.math.mul(usize, use_rows, max_k), @sizeOf(f32))));
    var sc = x_rot_bytes;
    var acts_off: usize = sc;
    var down_off: usize = sc;
    var gate_off: usize = sc;
    var up_off: usize = sc;
    if (c.experts > 0) {
        const slots = try std.math.mul(usize, use_rows, c.top_k);
        const acts_bytes = try alignUp(try std.math.mul(usize, try std.math.mul(usize, slots, c.intermediate), @sizeOf(u16)));
        const down_bytes = try alignUp(try std.math.mul(usize, try std.math.mul(usize, slots, c.hidden), @sizeOf(u16)));
        acts_off = sc;
        sc = try std.math.add(usize, sc, acts_bytes);
        down_off = sc;
        sc = try std.math.add(usize, sc, down_bytes);
        if (any_unfused) {
            gate_off = sc;
            sc = try std.math.add(usize, sc, acts_bytes);
            up_off = sc;
            sc = try std.math.add(usize, sc, acts_bytes);
        }
    }
    total = try std.math.add(usize, total, sc);
    return .{
        .total = total,
        .dense_buf = dense_buf,
        .dense_descs = dense_descs,
        .dense_count = dense_count,
        .max_k = max_k,
        .any_unfused = any_unfused,
        .x_rot_off = 0,
        .x_rot_bytes = x_rot_bytes,
        .acts_off = acts_off,
        .down_off = down_off,
        .gate_off = gate_off,
        .up_off = up_off,
        .scratch_bytes = sc,
    };
}

/// Reports whether `dir` is a FITQ 2.0 folder and rejects competing packed checkpoint markers.
pub fn marked(io: std.Io, dir: []const u8) !bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    };
    defer d.close(io);
    const mst = d.statFile(io, fq.v2.manifest_filename, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    if (mst.kind != .file) return error.NotRegularFile;
    try rejectCompeting(io, d);
    return true;
}

/// Refuses hybrid folders mixing FITQ 2.0 with FITQ 1.0, TFQ/TFP, EXL3/EXLR8, GGUF, or MLX markers.
pub fn rejectCompeting(io: std.Io, dir: std.Io.Dir) !void {
    for ([_][]const u8{ "dense/exlr8-vocab.safetensors", "dense/exl3-vocab.safetensors" }) |rel| {
        if (dir.statFile(io, rel, .{})) |_| {
            return error.AmbiguousFolder;
        } else |err| switch (err) {
            error.FileNotFound, error.NotDir => {},
            else => return err,
        }
    }
    var scan = try dir.openDir(io, ".", .{ .iterate = true });
    defer scan.close(io);
    var it = scan.iterate();
    while (try it.next(io)) |entry| {
        if (isCompetingName(entry.name)) return error.AmbiguousFolder;
    }
}

fn isCompetingName(name: []const u8) bool {
    if (std.mem.endsWith(u8, name, fq.file_extension) and !std.mem.eql(u8, name, fq.folder.drafter_filename))
        return true;
    if (std.mem.endsWith(u8, name, ".tffp5") or std.mem.endsWith(u8, name, ".tffp6") or
        std.mem.endsWith(u8, name, ".tffpw") or std.ascii.endsWithIgnoreCase(name, ".gguf") or
        std.mem.endsWith(u8, name, ".exl3") or std.mem.endsWith(u8, name, ".mlx"))
        return true;
    if (std.mem.startsWith(u8, name, "exl3-vocab") or std.mem.startsWith(u8, name, "exlr8-vocab") or
        std.mem.startsWith(u8, name, "mlx_") or std.mem.startsWith(u8, name, "mlx-"))
        return true;
    for ([_][]const u8{
        "pw_v3_tables.bin",
        "pw_v4_e8p_tables.bin",
        "pw_v5_tables.bin",
        "exl3_config.json",
        "ngram_embedding.safetensors",
        "weights.npz",
        "mlx_config.json",
        "mlx",
    }) |marker| {
        if (std.mem.eql(u8, name, marker)) return true;
    }
    return false;
}

fn add64(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

fn mul64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch error.Overflow;
}

fn alignUp64(v: u64) !u64 {
    const mask: u64 = align_b - 1;
    return (try add64(v, mask)) & ~mask;
}

/// Checked-u64 unified-memory residency budget counting weights, KV, scratch, and overhead once.
pub const Budget = struct {
    weights: u64,
    kv: u64 = 0,
    activations: u64 = 0,
    runtime: u64 = 0,
    reserve: u64 = 0,

    pub fn total(b: Budget) !u64 {
        return add64(try add64(try add64(try add64(b.weights, b.kv), b.activations), b.runtime), b.reserve);
    }

    pub fn admit(b: Budget, physical: u64, recommended: u64) !u64 {
        const used = try b.total();
        if (physical == 0 or recommended == 0 or used > @min(physical, recommended))
            return error.ResidencyBudget;
        return used;
    }
};

/// Builds a unified-memory `Budget` from measured FITQ 2.0 `Sizing` and exact tensor bytes.
pub fn budget(s: Sizing, exact_bytes: u64, kv: u64, runtime: u64, reserve: u64) !Budget {
    const coded = std.math.sub(u64, @as(u64, s.total), @as(u64, s.scratch_bytes)) catch return error.Overflow;
    return .{
        .weights = try add64(coded, exact_bytes),
        .kv = kv,
        .activations = @as(u64, s.scratch_bytes),
        .runtime = runtime,
        .reserve = reserve,
    };
}

/// Checked unified-memory FITQ 2.0 activation and MoE routing scratch bytes for `rows` tokens.
pub fn scratchBytes(c: *const cfg.Config, max_k: usize, rows: usize, any_unfused: bool) !u64 {
    if (rows == 0) return error.BadDispatch;
    const x_rot = @max(@as(u64, align_b), try alignUp64(try mul64(try mul64(rows, @max(max_k, 16)), @sizeOf(f32))));
    if (c.experts == 0) return x_rot;
    if (c.top_k == 0 or c.top_k > c.experts) return error.Qwen4RouterGeometry;
    const slots = try mul64(rows, c.top_k);
    const acts = try alignUp64(try mul64(try mul64(slots, c.intermediate), @sizeOf(u16)));
    const down = try alignUp64(try mul64(try mul64(slots, c.hidden), @sizeOf(u16)));
    var sc = try add64(try add64(x_rot, acts), down);
    if (any_unfused) sc = try add64(sc, try mul64(acts, 2));
    return sc;
}

/// Checked 256-byte-aligned FITQ 2.0 storage footprint for one `[n, k]` coded matrix record.
pub fn recordStorageBytes(n: usize, k: usize, code: ?fq.Code2, rot_in: usize, rot_out: usize, include_sign_in: bool) !u64 {
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.FitqShape;
    if (!validRotation(rot_in, k) or !validRotation(rot_out, n)) return error.FitqShape;
    const pay = if (code) |cd|
        try mul64(try mul64(n / 16, k / 16), @as(u64, cd.spec().W) * 4)
    else
        try mul64(n, k);
    var pos: u64 = try alignUp64(pay);
    pos = try alignUp64(try add64(pos, try mul64(n, 4)));
    if (rot_out > 1) pos = try alignUp64(try add64(pos, ((@as(u64, n) + 31) / 32) * 4));
    if (include_sign_in and rot_in > 1) pos = try alignUp64(try add64(pos, ((@as(u64, k) + 31) / 32) * 4));
    return pos;
}

pub const ProfileRates = struct {
    dense_code: ?fq.Code2 = null,
    head_code: ?fq.Code2 = null,
    moe_gu_codes: []const ?fq.Code2 = &.{.fq3},
    moe_down_codes: []const ?fq.Code2 = &.{.fq3},
    rot_in: usize = 128,
    rot_out: usize = 1,
    moe_gu_rot_in: usize = 512,
    moe_gu_rot_out: usize = 1,
    moe_down_rot_in: usize = 512,
    moe_down_rot_out: usize = 1,
    embed_plain8: bool = false,
};

pub const ProfileEstimate = struct {
    coded_weights: u64 = 0,
    exact_weights: u64 = 0,
    ple_table_bytes: u64 = 0,
    total_weights: u64 = 0,
    dense_count: usize = 0,
    moe_layers: usize = 0,
    max_k: usize = 16,

    pub fn withPleTables(e: ProfileEstimate) !u64 {
        return add64(e.total_weights, e.ple_table_bytes);
    }

    pub fn budget(e: ProfileEstimate, kv: u64, activations: u64, runtime: u64, reserve: u64) Budget {
        return .{ .weights = e.total_weights, .kv = kv, .activations = activations, .runtime = runtime, .reserve = reserve };
    }
};

/// Estimates Qwen4 FITQ 2.0 unified-memory residency from config geometry without mapping files.
pub fn estimateProfile(c: *const cfg.Config, rates: ProfileRates) !ProfileEstimate {
    if (!supportedRot(rates.rot_in) or !supportedRot(rates.rot_out) or
        !supportedRot(rates.moe_gu_rot_in) or !supportedRot(rates.moe_gu_rot_out) or
        !supportedRot(rates.moe_down_rot_in) or !supportedRot(rates.moe_down_rot_out))
        return error.FitqShape;
    var sink: EstimateSink = .{ .c = c, .rates = rates, .est = .{ .max_k = @max(c.hidden, 16) } };
    var p: cfg.Problem = .{};
    try schema.walkPacked(c, .causal, .bf16, &sink, &p);
    var est = sink.est;
    const dense_descs = @max(@as(u64, align_b), try alignUp64(try mul64(try mul64(est.dense_count, 2), desc_size)));
    est.coded_weights = try add64(@max(@as(u64, align_b), try alignUp64(est.coded_weights)), dense_descs);
    if (c.experts > 0) {
        if (c.top_k == 0 or c.top_k > c.experts) return error.Qwen4RouterGeometry;
        if (rates.moe_gu_codes.len == 0 or rates.moe_down_codes.len == 0) return error.UnsupportedFitqCode;
        var layer_bytes = try alignUp64(try mul64(try mul64(3, c.experts), desc_size));
        for (0..c.experts) |id| {
            const gc = rates.moe_gu_codes[id % rates.moe_gu_codes.len];
            const dc = rates.moe_down_codes[id % rates.moe_down_codes.len];
            layer_bytes = try add64(layer_bytes, try recordStorageBytes(c.intermediate, c.hidden, gc, rates.moe_gu_rot_in, rates.moe_gu_rot_out, id == 0));
            layer_bytes = try add64(layer_bytes, try recordStorageBytes(c.intermediate, c.hidden, gc, rates.moe_gu_rot_in, rates.moe_gu_rot_out, false));
            layer_bytes = try add64(layer_bytes, try recordStorageBytes(c.hidden, c.intermediate, dc, rates.moe_down_rot_in, rates.moe_down_rot_out, id == 0));
        }
        est.coded_weights = try add64(est.coded_weights, try mul64(try alignUp64(layer_bytes), c.layers));
        est.moe_layers = c.layers;
    }
    est.total_weights = try add64(est.coded_weights, est.exact_weights);
    return est;
}

const EstimateSink = struct {
    c: *const cfg.Config,
    rates: ProfileRates,
    est: ProfileEstimate = .{},

    pub fn take(s: *EstimateSink, name: []const u8, want: schema.Want) !void {
        if (want.role == .matrix) {
            const n = want.shape.dims[0];
            const k = want.shape.dims[1];
            if (n % 16 == 0 and k % 16 == 0) {
                const ri = if (validRotation(s.rates.rot_in, k)) s.rates.rot_in else 1;
                const ro = if (validRotation(s.rates.rot_out, n)) s.rates.rot_out else 1;
                const code = if (std.mem.endsWith(u8, name, "lm_head")) s.rates.head_code else s.rates.dense_code;
                s.est.coded_weights = try add64(s.est.coded_weights, try recordStorageBytes(n, k, code, ri, ro, true));
                s.est.dense_count += 1;
                s.est.max_k = @max(s.est.max_k, k);
                return;
            }
            const bytes = try alignUp64(try mul64(try mul64(n, k), 2));
            s.est.exact_weights = try add64(s.est.exact_weights, bytes);
            return;
        }
        if (want.role == .embedding and std.mem.endsWith(u8, name, "embed_tokens")) {
            const n = want.shape.dims[0];
            const k = want.shape.dims[1];
            const elem_bytes: u64 = if (s.rates.embed_plain8 and !s.c.tie_embeddings) 1 else 2;
            const raw = try mul64(try mul64(n, k), elem_bytes);
            const scales: u64 = if (elem_bytes == 1) try mul64(n, 4) else 0;
            s.est.exact_weights = try add64(s.est.exact_weights, try alignUp64(try add64(raw, scales)));
            return;
        }
        var elems: u64 = 1;
        for (want.shape.dims[0..want.shape.rank]) |d| elems = try mul64(elems, d);
        const elem_size: u64 = switch (want.role) {
            .integer_vector => 8,
            .fp8_table => 1,
            else => 2,
        };
        const bytes = try alignUp64(try mul64(elems, elem_size));
        if (want.role == .bf16_table or want.role == .fp8_table or want.role == .embedding) {
            s.est.ple_table_bytes = try add64(s.est.ple_table_bytes, bytes);
        } else {
            s.est.exact_weights = try add64(s.est.exact_weights, bytes);
        }
    }
};

/// Opens a FITQ 2.0 folder as a Qwen4 `Reader`, verifying manifest, shards, and logical headers.
pub fn openReader(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !Reader {
    if (!try marked(io, dir)) return error.MissingFitq;
    var why: fq.Why = .{};
    var info = (try fq.folder.detectModel(a, io, dir, .{ .why = &why })) orelse return error.MissingFitq;
    defer info.deinit();
    if (!info.isFitq2()) return p.reject("FITQ 2.0 manifest required");
    if (!std.mem.eql(u8, info.model_type, "qwen4") and !std.mem.eql(u8, info.model_type, "qwen4_text") and
        !std.mem.eql(u8, info.model_type, "qwen4_moe") and !std.mem.eql(u8, info.model_type, "qwen4_moe_text"))
        return p.reject("FITQ 2.0 model_type");
    var ck = try core.checkpoint.fitq_model.open(a, io, dir);
    var transferred = false;
    errdefer if (!transferred) ck.close();
    var header: st.Header = .empty;
    errdefer if (!transferred) header.deinit(a);
    for (ck.fitq.?.records) |*rec| {
        if (rec.kind == .signs) continue;
        const dtype = if (rec.kind == .exact) rec.dtype.? else st.DType.bf16;
        var nbytes: usize = dtype.size();
        for (rec.shape[0..rec.rank]) |n| nbytes = try std.math.mul(usize, nbytes, n);
        try header.put(a, rec.name, .{ .dtype = dtype, .rank = rec.rank, .shape = rec.shape, .begin = 0, .end = nbytes });
    }
    const ns = try reader_mod.namespace(header, p);
    try reader_mod.normPolicy(ns, c, p);
    if (c.experts > 0) try @import("moe_quant.zig").geometry(c);
    var ple: schema.PackedPle = .bf16;
    for (header.keys(), header.values()) |name, e| {
        if (std.mem.indexOf(u8, name, ".ngram_embedding.shard_") != null and e.dtype == .f8_e4m3) ple = .scaled_fp8;
    }
    var out: Reader = .{
        .a = a,
        .checkpoint = ck,
        .header = header,
        .namespace = ns,
        .stats = .{ .packed_ple = ple, .shared_expert = .safetensors, .routed = .none },
    };
    transferred = true;
    errdefer out.close();
    try out.constants(c, p);
    return out;
}
