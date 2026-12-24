//! FITQ 1.0 dense Qwen3.5 CUDA loader: packed and plain8 projections on cuda.fitq's dense kit, one call a matrix.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const engine = @import("cuda_engine.zig");
const b16 = @import("cuda_bf16_rows.zig");
const t5 = @import("cuda_tfq5_weights.zig");
const contract = @import("cuda_fitq_contract.zig");

const fq = cuda.fitq;
const fdense = fq.dense;
const Record = core.fitq.Record;
const Engine = engine.Engine;
const Proj = engine.Proj;

/// One planned FITQ matrix: its table in the kit and its shape (bf16 [rows][k] in, [rows][n] out).
pub const Weight = struct { t: *const fdense.Table, n: usize, k: usize };

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

const storage = @import("cuda_fitq_storage.zig");
const recordCode = storage.recordCode;
const rawBytes = storage.rawBytes;
const served = storage.served;

/// The FITQ kernels, the repacked matrices in one buffer, their planned calls, and BF16 row kernels for residuals.
pub const Kit = struct {
    kernels: fq.Kernels,
    dense: fdense.Kit,
    buf: cuda.DeviceBuffer,
    b16: b16.Kernels,
    /// Record name (full) to its table index in `dense`.
    names: std.StringHashMapUnmanaged(usize) = .empty,
    cap: u32,

    /// Every served projection of `ck`'s FITQ records repacked on the card and planned for passes of `rows` rows.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, ck: *core.Checkpoint, rows: usize) !*Kit {
        const index = ck.fitq orelse return error.MissingFitq;
        if (index.isFitq2()) return error.UnsupportedFitqVersion;
        const k = try gpa.create(Kit);
        errdefer gpa.destroy(k);
        k.* = .{ .kernels = undefined, .dense = undefined, .buf = undefined, .b16 = undefined, .cap = storage.cap(rows) };
        k.kernels = try fq.Kernels.load(d);
        errdefer k.kernels.unload();
        k.b16 = try b16.Kernels.load(d);
        errdefer k.b16.unload();

        // the same plan startup admission charged (cuda_host_embed.measureFitq)
        const plan = try storage.Plan.of(index, rows, k.kernels.sms);
        const count = plan.count;
        k.buf = try cuda.DeviceBuffer.alloc(d, plan.buf);
        errdefer k.buf.free();

        var staging = try cuda.DeviceBuffer.alloc(d, plan.staging);
        defer staging.free();
        var ones = try cuda.DeviceBuffer.alloc(d, plan.ones);
        defer ones.free();
        try ones.fill8(1, s.handle);

        var signs: std.StringHashMapUnmanaged(u64) = .empty;
        defer signs.deinit(gpa);
        const calls = try gpa.alloc(fdense.Call, count);
        defer gpa.free(calls);
        errdefer k.names.deinit(gpa);
        try k.names.ensureTotalCapacity(gpa, @intCast(count));

        var at: usize = 0;
        var i: usize = 0;
        for (index.records) |*r| {
            if (!served(r)) continue;
            var m = try pack(&k.kernels, s, r, &k.buf, &at, &staging);
            if (m.code.hasVsum()) {
                const v_at = alignUp(at, 16);
                at = v_at + @as(usize, fq.host.rows128(m.n)) * 4;
                const v = try k.buf.at(v_at);
                try fdense.rowSumsInto(s, &k.kernels, ones.ptr, m, v);
                m.vsum = v;
            }
            var isign: u64 = 0;
            if (r.sign_in) |sn| {
                if (signs.get(sn)) |ptr| {
                    isign = ptr;
                } else {
                    const sr = index.find(sn) orelse return error.FitqMissingPart;
                    const bits = sr.parts.bits;
                    if (bits.len == 0) return error.FitqMissingPart;
                    const s_at = alignUp(at, 16);
                    at = s_at + bits.len;
                    try k.buf.upload(s_at, bits);
                    isign = try k.buf.at(s_at);
                    try signs.put(gpa, sn, isign);
                }
            }
            // each matrix its own call; `run` gives the output and its pitch at every launch
            calls[i] = try fdense.Call.of(.{ .m = m, .isign = isign }, 16, m.n);
            k.names.putAssumeCapacity(r.name, i);
            i += 1;
            try s.synchronize(); // the staging buffer is reused by the next matrix
        }
        k.dense = try fdense.Kit.init(gpa, d, &k.kernels, k.cap, calls);
        errdefer k.dense.deinit();
        if (workBytes(&k.dense) > plan.work) return error.FitqStoragePlanShort;
        return k;
    }

    fn workBytes(dense: *const fdense.Kit) usize {
        return (if (dense.work) |w| w.len else 0) + (if (dense.once) |w| w.len else 0);
    }

    pub fn deinit(k: *Kit, gpa: std.mem.Allocator) void {
        k.dense.deinit();
        k.names.deinit(gpa);
        k.buf.free();
        k.b16.unload();
        k.kernels.unload();
        gpa.destroy(k);
    }

    /// out (rows, n) bf16 = x (rows, k) bf16 through `w`, in passes of at most the kit's planned rows.
    pub fn run(k: *Kit, s: cuda.Stream, w: Weight, x: u64, out: u64, rows: usize) !void {
        var done: usize = 0;
        while (done < rows) {
            const n: usize = @min(rows - done, k.cap);
            try k.dense.runInto(s, &k.kernels, w.t, x + done * w.k * 2, &.{out + done * w.n * 2}, &.{@intCast(w.n)}, @intCast(n));
            done += n;
        }
    }
};

/// One record's raw rows repacked into `dst` at `at` (with its row scales and output signs), staged through `staging`.
fn pack(k: *const fq.Kernels, s: cuda.Stream, r: *const Record, dst: *cuda.DeviceBuffer, at: *usize, staging: *cuda.DeviceBuffer) !fq.Matrix {
    if (r.isFitq2()) return error.UnsupportedFitqVersion;
    const code = try recordCode(r);
    const n: u32 = @intCast(r.shape[0]);
    const kk: u32 = @intCast(r.shape[1]);
    const raw = try rawBytes(r);
    const srow = r.parts.s_row;
    if (srow.len != @as(usize, n) * 2) return error.FitqMissingPart;
    const w_at = alignUp(at.*, 256);
    at.* = w_at + try fq.layout(code, n, kk);
    const s_at = alignUp(at.*, 16);
    at.* = s_at + srow.len;
    try dst.upload(s_at, srow);
    var osign: u64 = 0;
    if (r.rot_out > 1) {
        const os = r.parts.out_signs;
        if (os.len == 0) return error.FitqMissingPart;
        const o_at = alignUp(at.*, 16);
        at.* = o_at + os.len;
        try dst.upload(o_at, os);
        osign = try dst.at(o_at);
    }
    try staging.upload(0, raw);
    const w = try dst.at(w_at);
    try k.repack(s, code, staging.ptr, n, kk, w);
    return .{
        .code = code,
        .w = w,
        .n = n,
        .k = kk,
        .srow = try dst.at(s_at),
        .osign = osign,
        .rot_in = @intCast(r.rot_in),
        .rot_out = @intCast(r.rot_out),
        .unit = if (r.kind == .plain8) 1.0 else r.unit,
        .vsum = 0,
    };
}

/// Planned FITQ projection `name` (prefix `m`, or "lm_head"), shape checked; a dry run checks only its record.
pub fn proj(s: *t5.Sink, m: []const u8, name: []const u8, n: usize, k: usize) !Proj {
    var buf: [200]u8 = undefined;
    const full = if (std.mem.eql(u8, name, "lm_head"))
        "lm_head.weight"
    else
        try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ m, name });
    if (s.measure) {
        if (s.fitq) |index| try contract.projection(index, full, n, k);
        return .{ .fq = .{ .t = undefined, .n = n, .k = k } };
    }
    const kit = s.e.fitq.?;
    const i = kit.names.get(full) orelse {
        std.log.err("FITQ: no packed projection {s}", .{full});
        return error.MissingTensor;
    };
    const t = kit.dense.at(i);
    const mat = t.call.ms[0].m;
    if (mat.n != n or mat.k != k) {
        std.log.err("FITQ {s}: [{d}, {d}], expected [{d}, {d}]", .{ full, mat.n, mat.k, n, k });
        return error.UnexpectedTensor;
    }
    return .{ .fq = .{ .t = t, .n = n, .k = k } };
}

/// The int8row embedding as bf16 rows (s * (q - 128) per row, SPEC §5): on the card, or in mapped host memory.
pub fn embed(s: *t5.Sink, ck: *core.Checkpoint, m: []const u8) !void {
    const e = s.e;
    const g = e.g;
    const index = ck.fitq orelse return error.MissingFitq;
    var buf: [200]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{m});
    const r = index.find(name) orelse return error.MissingTensor;
    try contract.embedding(r, g.vocab, g.hidden);
    const bytes = g.vocab * g.hidden * 2;
    if (s.measure) {
        if (e.host_embed == null) _ = try s.alloc(bytes);
        return;
    }
    const rows = try e.gpa.alloc(u16, bytes / 2);
    defer e.gpa.free(rows);
    try decodeRows(e.gpa, r, rows);
    const out = std.mem.sliceAsBytes(rows);
    e.embed_w = if (e.host_embed) |h| try @import("cuda_host_embed.zig").rows(h, out) else try s.put(out);
    e.embed_s = 0;
    e.embed_b = 0;
    e.embed_bits = 16;
}

/// Every row of an int8row or plain8 record as bf16 (round to nearest even), through the reference decoder.
fn decodeRows(gpa: std.mem.Allocator, r: *const Record, out: []u16) !void {
    const d = r.shape[1];
    const step = core.fitq.decode.rowStep(r);
    const q = try gpa.alloc(u8, step * d);
    defer gpa.free(q);
    const w = try gpa.alloc(f32, step * d);
    defer gpa.free(w);
    var lo: usize = 0;
    while (lo < r.shape[0]) : (lo += step) {
        const hi = @min(lo + step, r.shape[0]);
        core.fitq.decode.rows(r, lo, hi, q, w);
        for (w[0 .. (hi - lo) * d], out[lo * d ..][0 .. (hi - lo) * d]) |v, *o| o.* = core.bf16_round.bits(v);
    }
}
