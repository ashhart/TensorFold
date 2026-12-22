//! Defense-in-depth PCKG v1 candidate verifier, target matcher, kernel pre-screen and ranker.
const std = @import("std");
const screen = @import("hive_pckg_screen.zig");
const Allocator = std.mem.Allocator;

pub const schema = "myelin.pckg.v1";
pub const max_pckg_bytes = 96 * 1024;
pub const max_source_bytes = screen.max_source_bytes;
pub const max_quarantine = 256;
pub const max_json_depth = 16;
const min_timing_us: f64 = 0.01;
const max_timing_us: f64 = 1e12;
const max_gain_tolerance: f64 = 1.0;

pub const Backend = enum { metal4, cuda, hip, vulkan };
pub const Kind = enum { matmul, open };

pub const ScreenError = screen.ScreenError;
pub const screenKernelSource = screen.screenKernelSource;

pub const ParseError = Allocator.Error || ScreenError || error{
    EmptyInput,
    InputTooLarge,
    InvalidJson,
    SchemaMismatch,
    InvalidGenomeId,
    InvalidHardware,
    UnsupportedBackend,
    InvalidTarget,
    InvalidEntry,
    InvalidPayload,
    InvalidProof,
    BitExactRequired,
    InconsistentProof,
    DelimiterSmuggling,
    CodeHashMismatch,
    BundleHashMismatch,
};
pub const Hardware = struct { chip_norm: []const u8, backend: Backend };
pub const Target = struct {
    kind: Kind,
    arch: []const u8,
    role: []const u8,
    k: u32,
    n: u32,
    xs: bool,
    entry: []const u8,
};
pub const Proof = struct {
    bit_exact: bool,
    baseline_us: f64,
    active_us: f64,
    gain_pct: f64,
    receipt_hash: [64]u8,
    bundle_sha256: [64]u8,
};
pub const Pckg = struct {
    allocator: Allocator,
    backing: []u8,
    genome_id: []const u8,
    hardware: Hardware,
    target: Target,
    dna: []const u8,
    code_sha256: [64]u8,
    source: []const u8,
    proof: Proof,

    pub fn deinit(self: *Pckg) void {
        self.allocator.free(self.backing);
        self.backing = &.{};
    }
};
pub const TargetSpec = struct {
    chip_norm: []const u8,
    backend: Backend,
    arch: []const u8,
    kind: Kind,
    role: []const u8,
    k: u32,
    n: u32,
    xs: bool,
    entry: []const u8,
};
const RawHardware = struct { chip_norm: []const u8, backend: []const u8 };
const RawTarget = struct {
    kind: []const u8,
    arch: []const u8,
    role: []const u8,
    k: u32,
    n: u32,
    xs: ?bool = null,
    entry: []const u8,
};
const RawPayload = struct { dna: []const u8, code_sha256: []const u8, source: []const u8 };
const RawProof = struct {
    bit_exact: bool,
    baseline_us: f64,
    active_us: f64,
    gain_pct: f64,
    receipt_hash: []const u8,
    bundle_sha256: []const u8,
};
const RawPckg = struct {
    schema: []const u8,
    genome_id: []const u8,
    hardware: RawHardware,
    target: RawTarget,
    payload: RawPayload,
    proof: RawProof,
};

/// Parses, screens and cryptographically verifies one `myelin.pckg.v1` candidate fail-closed.
pub fn parseAndVerifyPckg(a: Allocator, input: []const u8) ParseError!Pckg {
    if (input.len == 0) return error.EmptyInput;
    if (input.len > max_pckg_bytes) return error.InputTooLarge;
    try validateJsonStructure(a, input);
    const parsed = std.json.parseFromSlice(RawPckg, a, input, .{
        .ignore_unknown_fields = true,
        .allocate = .alloc_always,
        .max_value_len = max_pckg_bytes,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    defer parsed.deinit();
    const raw = parsed.value;

    if (!std.mem.eql(u8, raw.schema, schema)) return error.SchemaMismatch;
    if (!validGenomeId(raw.genome_id)) return error.InvalidGenomeId;
    const backend = std.meta.stringToEnum(Backend, raw.hardware.backend) orelse return error.UnsupportedBackend;
    if (hasPipe(raw.hardware.chip_norm) or hasPipe(raw.target.arch) or hasPipe(raw.target.kind) or
        hasPipe(raw.target.role) or hasPipe(raw.payload.dna) or hasPipe(raw.payload.code_sha256) or
        hasPipe(raw.proof.receipt_hash)) return error.DelimiterSmuggling;
    if (!validChipNorm(raw.hardware.chip_norm)) return error.InvalidHardware;
    const kind = std.meta.stringToEnum(Kind, raw.target.kind) orelse return error.InvalidTarget;
    if (kind == .open and raw.target.xs == null) return error.InvalidTarget;
    const xs = raw.target.xs orelse false;
    if (!validToken(raw.target.arch, 128) or !validToken(raw.target.role, 64)) return error.InvalidTarget;
    if (raw.target.k == 0 or raw.target.n == 0) return error.InvalidTarget;
    if (!screen.validIdentifier(raw.target.entry, 128)) return error.InvalidEntry;
    if (!validToken(raw.payload.dna, 128)) return error.InvalidPayload;
    if (!validLowerHex64(raw.payload.code_sha256)) return error.InvalidPayload;
    if (raw.payload.source.len == 0) return error.EmptySource;
    if (raw.payload.source.len > max_source_bytes) return error.SourceTooLarge;

    if (!raw.proof.bit_exact) return error.BitExactRequired;
    if (!validTiming(raw.proof.baseline_us) or !validTiming(raw.proof.active_us)) return error.InvalidProof;
    if (!std.math.isFinite(raw.proof.gain_pct) or raw.proof.gain_pct < -100.0 or
        raw.proof.gain_pct > 10000.0) return error.InvalidProof;
    if (!proofConsistent(raw.proof.baseline_us, raw.proof.active_us, raw.proof.gain_pct)) {
        return error.InconsistentProof;
    }
    if (!validLowerHex64(raw.proof.receipt_hash)) return error.InvalidProof;
    if (!validLowerHex64(raw.proof.bundle_sha256)) return error.InvalidProof;

    try screenKernelSource(raw.payload.source, raw.target.entry);

    const code_sha = sha256Hex(raw.payload.source);
    if (!constantTimeEql(code_sha[0..], raw.payload.code_sha256)) return error.CodeHashMismatch;
    var receipt_copy: [64]u8 = undefined;
    @memcpy(&receipt_copy, raw.proof.receipt_hash[0..64]);
    var bundle_copy: [64]u8 = undefined;
    @memcpy(&bundle_copy, raw.proof.bundle_sha256[0..64]);
    const bundle_sha = computeBundleSha(
        raw.hardware.chip_norm,
        raw.target.arch,
        raw.target.kind,
        raw.target.role,
        raw.payload.dna,
        code_sha,
        receipt_copy,
        raw.proof.gain_pct,
        raw.proof.bit_exact,
    );
    if (!constantTimeEql(bundle_sha[0..], raw.proof.bundle_sha256)) return error.BundleHashMismatch;

    var total: usize = 0;
    const parts = [_][]const u8{
        raw.genome_id,   raw.hardware.chip_norm, raw.target.arch,    raw.target.role,
        raw.payload.dna, raw.target.entry,       raw.payload.source,
    };
    for (parts) |part| total += part.len;
    const backing = try a.alloc(u8, total);
    var at: usize = 0;
    const genome_id = place(backing, &at, raw.genome_id);
    const chip_norm = place(backing, &at, raw.hardware.chip_norm);
    const arch = place(backing, &at, raw.target.arch);
    const role = place(backing, &at, raw.target.role);
    const dna = place(backing, &at, raw.payload.dna);
    const entry = place(backing, &at, raw.target.entry);
    const source = place(backing, &at, raw.payload.source);
    return .{
        .allocator = a,
        .backing = backing,
        .genome_id = genome_id,
        .hardware = .{ .chip_norm = chip_norm, .backend = backend },
        .target = .{ .kind = kind, .arch = arch, .role = role, .k = raw.target.k, .n = raw.target.n, .xs = xs, .entry = entry },
        .dna = dna,
        .code_sha256 = code_sha,
        .source = source,
        .proof = .{
            .bit_exact = raw.proof.bit_exact,
            .baseline_us = raw.proof.baseline_us,
            .active_us = raw.proof.active_us,
            .gain_pct = raw.proof.gain_pct,
            .receipt_hash = receipt_copy,
            .bundle_sha256 = bundle_copy,
        },
    };
}

/// Rejects excessive JSON nesting depth and duplicate object keys (even inside unknown fields).
fn validateJsonStructure(a: Allocator, input: []const u8) (Allocator.Error || error{InvalidJson})!void {
    var scanner = std.json.Scanner.initCompleteInput(a, input);
    defer scanner.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var frames: [max_json_depth]std.StringHashMapUnmanaged(void) = @splat(.empty);
    var in_obj: [max_json_depth]bool = @splat(false);
    var expect_key: [max_json_depth]bool = @splat(false);
    var depth: usize = 0;

    while (true) {
        const tok = scanner.nextAllocMax(aa, .alloc_if_needed, max_pckg_bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidJson,
        };
        switch (tok) {
            .end_of_document => return,
            .object_begin => {
                if (depth > 0 and in_obj[depth - 1]) expect_key[depth - 1] = true;
                if (depth >= max_json_depth) return error.InvalidJson;
                frames[depth] = .empty;
                in_obj[depth] = true;
                expect_key[depth] = true;
                depth += 1;
            },
            .array_begin => {
                if (depth > 0 and in_obj[depth - 1]) expect_key[depth - 1] = true;
                if (depth >= max_json_depth) return error.InvalidJson;
                in_obj[depth] = false;
                expect_key[depth] = false;
                depth += 1;
            },
            .object_end, .array_end => {
                if (depth == 0) return error.InvalidJson;
                depth -= 1;
            },
            .string, .allocated_string => |s| {
                if (depth > 0 and in_obj[depth - 1]) {
                    if (expect_key[depth - 1]) {
                        const gop = try frames[depth - 1].getOrPut(aa, s);
                        if (gop.found_existing) return error.InvalidJson;
                        expect_key[depth - 1] = false;
                    } else {
                        expect_key[depth - 1] = true;
                    }
                }
            },
            else => {
                if (depth > 0 and in_obj[depth - 1]) expect_key[depth - 1] = true;
            },
        }
    }
}

/// Strictly matches every hardware and shape dimension before any local compiler runs.
pub fn matchesTarget(p: *const Pckg, want: TargetSpec) bool {
    return std.mem.eql(u8, p.hardware.chip_norm, want.chip_norm) and
        p.hardware.backend == want.backend and
        std.mem.eql(u8, p.target.arch, want.arch) and
        p.target.kind == want.kind and
        std.mem.eql(u8, p.target.role, want.role) and
        p.target.k == want.k and p.target.n == want.n and p.target.xs == want.xs and
        std.mem.eql(u8, p.target.entry, want.entry);
}

pub const Candidate = struct { pckg: *const Pckg, votes_up: u32 = 0, votes_down: u32 = 0 };
pub const RankOptions = struct { target: TargetSpec, min_quorum: i64 = 1, quarantine: ?*const QuarantineSet = null };
pub const RankedCandidate = struct { pckg: *const Pckg, quorum_votes: i64, gain_pct: f64 };

/// Filters incompatible, under-quorum and quarantined candidates, then sorts deterministically.
pub fn rankCandidates(a: Allocator, candidates: []const Candidate, opts: RankOptions) Allocator.Error![]RankedCandidate {
    var list: std.ArrayList(RankedCandidate) = .empty;
    errdefer list.deinit(a);
    for (candidates) |candidate| {
        if (!matchesTarget(candidate.pckg, opts.target)) continue;
        if (opts.quarantine) |q| if (q.contains(&candidate.pckg.code_sha256)) continue;
        const quorum = @as(i64, @intCast(candidate.votes_up)) - @as(i64, @intCast(candidate.votes_down));
        if (quorum < opts.min_quorum) continue;
        try list.append(a, .{ .pckg = candidate.pckg, .quorum_votes = quorum, .gain_pct = candidate.pckg.proof.gain_pct });
    }
    std.mem.sort(RankedCandidate, list.items, {}, rankBefore);
    return try list.toOwnedSlice(a);
}

fn rankBefore(_: void, x: RankedCandidate, y: RankedCandidate) bool {
    if (x.quorum_votes != y.quorum_votes) return x.quorum_votes > y.quorum_votes;
    const x_nan = std.math.isNan(x.gain_pct);
    const y_nan = std.math.isNan(y.gain_pct);
    if (x_nan != y_nan) return !x_nan;
    if (!x_nan and x.gain_pct != y.gain_pct) return x.gain_pct > y.gain_pct;
    const id_order = std.mem.order(u8, x.pckg.genome_id, y.pckg.genome_id);
    if (id_order != .eq) return id_order == .lt;
    return std.mem.order(u8, &x.pckg.code_sha256, &y.pckg.code_sha256) == .lt;
}

/// Fixed-capacity FIFO quarantine of failed candidate digests.
pub const QuarantineSet = struct {
    entries: [max_quarantine][64]u8 = undefined,
    count: usize = 0,
    head: usize = 0,

    pub fn init() QuarantineSet {
        return .{};
    }

    pub fn contains(self: *const QuarantineSet, code_sha256: *const [64]u8) bool {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            if (constantTimeEql(&self.entries[(self.head + i) % max_quarantine], code_sha256)) return true;
        }
        return false;
    }

    pub fn add(self: *QuarantineSet, code_sha256: *const [64]u8) bool {
        if (self.contains(code_sha256)) return false;
        if (self.count < max_quarantine) {
            self.entries[(self.head + self.count) % max_quarantine] = code_sha256.*;
            self.count += 1;
        } else {
            self.entries[self.head] = code_sha256.*;
            self.head = (self.head + 1) % max_quarantine;
        }
        return true;
    }

    pub fn addHex(self: *QuarantineSet, hex: []const u8) error{InvalidDigest}!bool {
        if (!validLowerHex64(hex)) return error.InvalidDigest;
        var digest: [64]u8 = undefined;
        @memcpy(&digest, hex);
        return self.add(&digest);
    }
};

fn hasPipe(s: []const u8) bool {
    return std.mem.indexOfScalar(u8, s, '|') != null;
}

fn validGenomeId(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    return true;
}

fn validChipNorm(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    var prev_dash = false;
    for (s, 0..) |c, i| {
        if ((c >= 'a' and c <= 'z') or (c >= '0' and c <= '9')) {
            prev_dash = false;
            continue;
        }
        if (c != '-' or i == 0 or i + 1 == s.len or prev_dash) return false;
        prev_dash = true;
    }
    return true;
}

fn validToken(s: []const u8, max: usize) bool {
    if (s.len == 0 or s.len > max) return false;
    for (s) |c| if (c < 0x20 or c >= 0x7f or c == '|') return false;
    return true;
}

fn validLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    return true;
}

fn validTiming(us: f64) bool {
    return std.math.isFinite(us) and us >= min_timing_us and us <= max_timing_us;
}

fn proofConsistent(baseline_us: f64, active_us: f64, gain_pct: f64) bool {
    const expected = (baseline_us - active_us) / baseline_us * 100.0;
    if (!std.math.isFinite(expected)) return false;
    const round = 0.005;
    const raw_allowed = round + 100.0 * (round / baseline_us + round * active_us / (baseline_us * baseline_us)) + 1e-9;
    if (!std.math.isFinite(raw_allowed)) return false;
    return @abs(expected - gain_pct) <= @min(raw_allowed, max_gain_tolerance);
}

fn constantTimeEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| diff |= x ^ y;
    return diff == 0;
}

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn computeBundleSha(
    chip_norm: []const u8,
    arch: []const u8,
    kind: []const u8,
    role: []const u8,
    dna: []const u8,
    code_sha: [64]u8,
    receipt_hash: [64]u8,
    gain_pct: f64,
    bit_exact: bool,
) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for ([_][]const u8{ schema, "|", chip_norm, "|", arch, "|", kind, "|", role, "|", dna, "|" }) |part| h.update(part);
    h.update(&code_sha);
    h.update("|");
    h.update(&receipt_hash);
    var tail_buf: [64]u8 = undefined;
    const tail = std.fmt.bufPrint(&tail_buf, "|{d:.2}|{}", .{ gain_pct, bit_exact }) catch "";
    h.update(tail);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn place(backing: []u8, at: *usize, value: []const u8) []const u8 {
    const dst = backing[at.*..][0..value.len];
    @memcpy(dst, value);
    at.* += value.len;
    return dst;
}
