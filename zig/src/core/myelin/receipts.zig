//! SHA-256 hash-chained immutable receipt ledger for TensorFold Myelin kernel mutations and proofs.
const std = @import("std");
const pol = @import("policy.zig");
const Allocator = std.mem.Allocator;

pub const max_receipts = 64;
pub const genesis_hash = "0000000000000000000000000000000000000000000000000000000000000000";

pub const Action = enum(u8) {
    promote = 0,
    install = 1,
    uninstall = 2,
    reject = 3,
    compile_fail = 4,
    open_install = 5,
    open_undo = 6,
    reset = 7,
};

pub const TargetKind = enum(u8) {
    matmul = 0,
    open = 1,
    runtime = 2,
};

pub const Receipt = struct {
    tx_id: u64 = 0,
    ts_ms: i64 = 0,
    action: Action = .promote,
    target_kind: TargetKind = .matmul,
    target_id: u32 = 0,
    target_buf: [48]u8 = @splat(0),
    target_len: u8 = 0,
    origin_buf: [24]u8 = @splat(0),
    origin_len: u8 = 0,
    dna_buf: [48]u8 = @splat(0),
    dna_len: u8 = 0,
    code_sha256: [64]u8 = @splat('0'),
    prev_hash: [64]u8 = genesis_hash.*,
    hash: [64]u8 = genesis_hash.*,
    compile_ms: f64 = 0,
    baseline_us: f64 = 0,
    candidate_us: f64 = 0,
    gain_pct: f64 = 0,
    bit_exact: bool = true,
    max_abs_err: f32 = 0,
    witness_calls: u64 = 0,
    tgem_bytes: u32 = 0,
    occ: u32 = 0,
    log_buf: [320]u8 = @splat(0),
    log_len: u16 = 0,
    note_buf: [160]u8 = @splat(0),
    note_len: u8 = 0,

    pub fn target(r: *const Receipt) []const u8 {
        return r.target_buf[0..r.target_len];
    }
    pub fn origin(r: *const Receipt) []const u8 {
        return r.origin_buf[0..r.origin_len];
    }
    pub fn dna(r: *const Receipt) []const u8 {
        return r.dna_buf[0..r.dna_len];
    }
    pub fn compilerLog(r: *const Receipt) []const u8 {
        return r.log_buf[0..r.log_len];
    }
    pub fn note(r: *const Receipt) []const u8 {
        return r.note_buf[0..r.note_len];
    }
};

pub const EntryInput = struct {
    ts_ms: i64,
    action: Action,
    target_kind: TargetKind,
    target_id: u32,
    target_name: []const u8,
    origin: []const u8,
    dna: []const u8,
    code_sha256: [64]u8,
    compile_ms: f64 = 0,
    baseline_us: f64 = 0,
    candidate_us: f64 = 0,
    gain_pct: f64 = 0,
    bit_exact: bool = true,
    max_abs_err: f32 = 0,
    witness_calls: u64 = 0,
    tgem_bytes: u32 = 0,
    occ: u32 = 0,
    compiler_log: []const u8 = "",
    note: []const u8 = "",
};

/// Computes lowercase hex SHA-256 over arbitrary source bytes for process-invariant kernel identity.
pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// Computes the cryptographic chain hash linking `r` to `r.prev_hash`.
pub fn computeChainHash(r: *const Receipt) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(&r.prev_hash);
    var buf: [256]u8 = undefined;
    const head = std.fmt.bufPrint(&buf, "|{d}|{d}|{s}|{s}|{d}|", .{
        r.tx_id,
        r.ts_ms,
        @tagName(r.action),
        @tagName(r.target_kind),
        r.target_id,
    }) catch "";
    h.update(head);
    h.update(r.target());
    h.update("|");
    h.update(r.dna());
    h.update("|");
    h.update(&r.code_sha256);
    const tail = std.fmt.bufPrint(&buf, "|{d:.3}|{d:.3}|{d:.3}|{}|{d}|{d}", .{
        r.baseline_us,
        r.candidate_us,
        r.gain_pct,
        r.bit_exact,
        r.tgem_bytes,
        r.occ,
    }) catch "";
    h.update(tail);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

pub const Ledger = struct {
    items: [max_receipts]Receipt = @splat(.{}),
    head: usize = 0,
    count: usize = 0,
    next_tx_id: u64 = 1,
    head_hash: [64]u8 = genesis_hash.*,
    jsonl_path: ?[]u8 = null,

    pub fn deinit(l: *Ledger, gpa: Allocator) void {
        if (l.jsonl_path) |p| gpa.free(p);
        l.jsonl_path = null;
    }

    pub fn setPathFromCache(l: *Ledger, gpa: Allocator, cache_path: ?[]const u8) void {
        const cp = cache_path orelse return;
        const dir = std.fs.path.dirname(cp) orelse return;
        l.jsonl_path = std.fmt.allocPrint(gpa, "{s}/receipts.jsonl", .{dir}) catch null;
    }

    /// Appends a new hash-chained receipt to memory and best-effort to disk JSONL, returning its `tx_id`.
    pub fn append(l: *Ledger, gpa: Allocator, io: std.Io, inp: EntryInput) u64 {
        var rec: Receipt = .{
            .tx_id = l.next_tx_id,
            .ts_ms = inp.ts_ms,
            .action = inp.action,
            .target_kind = inp.target_kind,
            .target_id = inp.target_id,
            .code_sha256 = inp.code_sha256,
            .prev_hash = l.head_hash,
            .compile_ms = inp.compile_ms,
            .baseline_us = inp.baseline_us,
            .candidate_us = inp.candidate_us,
            .gain_pct = inp.gain_pct,
            .bit_exact = inp.bit_exact,
            .max_abs_err = inp.max_abs_err,
            .witness_calls = inp.witness_calls,
            .tgem_bytes = inp.tgem_bytes,
            .occ = inp.occ,
        };
        l.next_tx_id += 1;
        pol.copyTrunc(&rec.target_buf, &rec.target_len, inp.target_name);
        pol.copyTrunc(&rec.origin_buf, &rec.origin_len, inp.origin);
        pol.copyTrunc(&rec.dna_buf, &rec.dna_len, inp.dna);
        pol.copyTrunc(&rec.note_buf, &rec.note_len, inp.note);
        copyTruncU16(&rec.log_buf, &rec.log_len, inp.compiler_log);
        rec.hash = computeChainHash(&rec);
        l.head_hash = rec.hash;
        l.items[l.head] = rec;
        l.head = (l.head + 1) % max_receipts;
        if (l.count < max_receipts) l.count += 1;
        l.appendDisk(gpa, io, &rec);
        return rec.tx_id;
    }

    /// Verifies cryptographic link integrity across every retained receipt in the ring.
    pub fn verifyChain(l: *const Ledger) bool {
        if (l.count == 0) return std.mem.eql(u8, &l.head_hash, genesis_hash);
        const start = if (l.count < max_receipts) 0 else l.head;
        var prev: ?[64]u8 = null;
        for (0..l.count) |i| {
            const rec = &l.items[(start + i) % max_receipts];
            if (prev) |p| {
                if (!std.mem.eql(u8, &rec.prev_hash, &p)) return false;
            } else if (l.count < max_receipts) {
                if (!std.mem.eql(u8, &rec.prev_hash, genesis_hash)) return false;
            }
            const expect = computeChainHash(rec);
            if (!std.mem.eql(u8, &rec.hash, &expect)) return false;
            prev = rec.hash;
        }
        return if (prev) |p| std.mem.eql(u8, &p, &l.head_hash) else true;
    }

    pub fn renderJson(l: *const Ledger, a: Allocator) ![]u8 {
        var w: std.Io.Writer.Allocating = .init(a);
        errdefer w.deinit();
        const o = &w.writer;
        try o.print("{{\"verified\":{},\"total_tx\":{d},\"retained\":{d},\"head_hash\":\"{s}\",\"receipts\":[", .{
            l.verifyChain(),
            l.next_tx_id - 1,
            l.count,
            l.head_hash,
        });
        const start = if (l.count < max_receipts) 0 else l.head;
        for (0..l.count) |i| {
            if (i > 0) try o.writeByte(',');
            const rec = &l.items[(start + i) % max_receipts];
            try writeReceiptJson(o, rec);
        }
        try o.writeAll("]}");
        return w.toOwnedSlice();
    }

    fn appendDisk(l: *const Ledger, gpa: Allocator, io: std.Io, rec: *const Receipt) void {
        const path = l.jsonl_path orelse return;
        if (std.fs.path.dirname(path)) |dir| {
            std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        }
        var line: std.Io.Writer.Allocating = .init(gpa);
        defer line.deinit();
        writeReceiptJson(&line.writer, rec) catch return;
        line.writer.writeByte('\n') catch return;
        const file = std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false }) catch return;
        defer file.close(io);
        const end = file.length(io) catch 0;
        file.writePositionalAll(io, line.written(), end) catch {};
    }
};

pub fn writeReceiptJson(o: anytype, r: *const Receipt) !void {
    try o.print("{{\"tx_id\":{d},\"ts\":{d},\"action\":\"{s}\",\"target_kind\":\"{s}\",\"target_id\":{d},\"target\":", .{
        r.tx_id,
        r.ts_ms,
        @tagName(r.action),
        @tagName(r.target_kind),
        r.target_id,
    });
    try pol.writeJsonString(o, r.target());
    try o.writeAll(",\"origin\":");
    try pol.writeJsonString(o, r.origin());
    try o.writeAll(",\"dna\":");
    try pol.writeJsonString(o, r.dna());
    try o.print(",\"code_sha256\":\"{s}\",\"prev_hash\":\"{s}\",\"hash\":\"{s}\",\"compile_ms\":{d:.1},\"baseline_us\":{d:.2},\"candidate_us\":{d:.2},\"gain_pct\":{d:.2},\"bit_exact\":{},\"max_abs_err\":{d:.5},\"witness_calls\":{d},\"tgem\":{d},\"occ\":{d},\"compiler_log\":", .{
        r.code_sha256,
        r.prev_hash,
        r.hash,
        r.compile_ms,
        r.baseline_us,
        r.candidate_us,
        r.gain_pct,
        r.bit_exact,
        r.max_abs_err,
        r.witness_calls,
        r.tgem_bytes,
        r.occ,
    });
    try pol.writeJsonString(o, r.compilerLog());
    try o.writeAll(",\"note\":");
    try pol.writeJsonString(o, r.note());
    try o.writeByte('}');
}

fn copyTruncU16(dst: []u8, len_out: *u16, src: []const u8) void {
    const n = @min(dst.len, src.len);
    @memcpy(dst[0..n], src[0..n]);
    len_out.* = @intCast(n);
}

test "receipt ledger maintains SHA-256 chain integrity and detects tampering" {
    var l: Ledger = .{};
    const h1 = sha256Hex("kernel void tf_lane_reg() {}");
    const h2 = sha256Hex("kernel void tf_lane_reg() { int v = 2; }");
    const tx1 = l.append(std.testing.allocator, std.testing.io, .{
        .ts_ms = 1000,
        .action = .install,
        .target_kind = .matmul,
        .target_id = 1,
        .target_name = "mlp_gate_up",
        .origin = "custom",
        .dna = "CUSTOM",
        .code_sha256 = h1,
        .baseline_us = 100.0,
        .candidate_us = 91.0,
        .gain_pct = 9.0,
        .bit_exact = true,
    });
    const tx2 = l.append(std.testing.allocator, std.testing.io, .{
        .ts_ms = 2000,
        .action = .uninstall,
        .target_kind = .matmul,
        .target_id = 1,
        .target_name = "mlp_gate_up",
        .origin = "journal",
        .dna = "BASELINE",
        .code_sha256 = h2,
    });
    try std.testing.expectEqual(@as(u64, 1), tx1);
    try std.testing.expectEqual(@as(u64, 2), tx2);
    try std.testing.expect(l.verifyChain());
    const rendered = try l.renderJson(std.testing.allocator);
    defer std.testing.allocator.free(rendered);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "\"verified\":true") != null);
    l.items[0].gain_pct = 99.9;
    try std.testing.expect(!l.verifyChain());
}
