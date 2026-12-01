//! Open-Kernel Metal 4 Sandbox: validation, logged compilation, zero-recompile journal, and JSON APIs.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../lane_projection.zig");
const fg = @import("genome.zig");
const bench = @import("bench.zig");
const pol = @import("policy.zig");
const rc = @import("receipts.zig");
const Allocator = std.mem.Allocator;

pub const max_journal_depth = 8;
pub const max_custom_source_bytes = 256 * 1024;
pub const compiler_log_cap = 1024;

pub const JournalEntry = struct {
    projection: ?lane.Projection = null,
    genome: fg.Genome = .{},
    source: ?[]u8 = null,
    code_sha256: [64]u8 = @splat('0'),
    tx_id: u64 = 0,
    us: f64 = 0,
    gain_pct: f64 = 0,
    tgem_bytes: u32 = 0,
    max_threads: u32 = 0,
    bit_exact: bool = true,
    custom: bool = false,
    dna_buf: [48]u8 = @splat(0),
    dna_len: u8 = 0,

    pub fn dna(e: *const JournalEntry) []const u8 {
        return e.dna_buf[0..e.dna_len];
    }

    pub fn deinit(e: *JournalEntry, gpa: Allocator, residency: ?mtl.ResidencySet.Follow) void {
        if (e.projection) |*p| {
            if (residency) |r| mtl.resident.fields.apply(p, r, false);
            p.deinit();
            e.projection = null;
        }
        if (e.source) |s| {
            gpa.free(s);
            e.source = null;
        }
    }
};

/// Per-shape zero-recompile rollback stack keeping prior compiled Metal 4 pipelines resident for <1ms undo.
pub const JournalStack = struct {
    items: [max_journal_depth]JournalEntry = @splat(.{}),
    len: usize = 0,

    pub fn push(s: *JournalStack, gpa: Allocator, residency: ?mtl.ResidencySet.Follow, entry: JournalEntry) void {
        if (s.len == max_journal_depth) {
            s.items[0].deinit(gpa, residency);
            for (0..max_journal_depth - 1) |i| s.items[i] = s.items[i + 1];
            s.len = max_journal_depth - 1;
        }
        s.items[s.len] = entry;
        s.len += 1;
    }

    pub fn pop(s: *JournalStack) ?JournalEntry {
        if (s.len == 0) return null;
        s.len -= 1;
        const out = s.items[s.len];
        s.items[s.len] = .{};
        return out;
    }

    pub fn clear(s: *JournalStack, gpa: Allocator, residency: ?mtl.ResidencySet.Follow) void {
        for (s.items[0..s.len]) |*e| e.deinit(gpa, residency);
        s.len = 0;
    }
};

pub const CustomSpec = struct {
    shape_id: u32 = 0,
    open_id: u32 = 0,
    source: []const u8 = "",
    label: []const u8 = "CUSTOM",
    row_mult: u8 = 1,
    tile_mult: u8 = 1,
    sg_m: u8 = 1,
    compact_m1: bool = false,
    inline_sums: bool = false,
    sk_override: u8 = 0,
    force_if_exact: bool = false,
    allow_sk: bool = false,
};

pub const InstallOutcome = enum(u8) {
    installed = 0,
    slower_than_incumbent = 1,
    exactness_failed = 2,
    compile_error = 3,
    validation_error = 4,
    gpu_error = 5,
    not_found = 6,
    timeout = 7,
};

pub const InstallResult = struct {
    ok: bool = false,
    installed: bool = false,
    outcome: InstallOutcome = .validation_error,
    tx_id: u64 = 0,
    target_id: u32 = 0,
    target_kind: rc.TargetKind = .matmul,
    target_buf: [48]u8 = @splat(0),
    target_len: u8 = 0,
    label_buf: [48]u8 = @splat(0),
    label_len: u8 = 0,
    code_sha256: [64]u8 = @splat('0'),
    compile_ms: f64 = 0,
    total_ms: f64 = 0,
    baseline_us: f64 = 0,
    candidate_us: f64 = 0,
    gain_pct: f64 = 0,
    bit_exact: bool = false,
    passed_exact: bool = false,
    max_abs_err: f32 = 0,
    base_tgem: u32 = 0,
    cand_tgem: u32 = 0,
    base_occ: u32 = 0,
    cand_occ: u32 = 0,
    journal_depth: u32 = 0,
    log_buf: [compiler_log_cap]u8 = @splat(0),
    log_len: usize = 0,

    pub fn setTarget(r: *InstallResult, s: []const u8) void {
        pol.copyTrunc(&r.target_buf, &r.target_len, s);
    }
    pub fn setLabel(r: *InstallResult, s: []const u8) void {
        pol.copyTrunc(&r.label_buf, &r.label_len, s);
    }
    pub fn setLog(r: *InstallResult, s: []const u8) void {
        const n = @min(r.log_buf.len, s.len);
        @memcpy(r.log_buf[0..n], s[0..n]);
        r.log_len = n;
    }
};

pub const UninstallResult = struct {
    ok: bool = false,
    target_id: u32 = 0,
    target_kind: rc.TargetKind = .matmul,
    tx_id: u64 = 0,
    restored_tx_id: u64 = 0,
    restored_sha256: [64]u8 = @splat('0'),
    restored_dna_buf: [48]u8 = @splat(0),
    restored_dna_len: u8 = 0,
    undo_ms: f64 = 0,
    journal_depth: u32 = 0,
    msg_buf: [160]u8 = @splat(0),
    msg_len: u8 = 0,
};

pub const CheckResult = struct {
    found: bool = false,
    target_id: u32 = 0,
    target_kind: rc.TargetKind = .matmul,
    target_buf: [48]u8 = @splat(0),
    target_len: u8 = 0,
    dna_buf: [48]u8 = @splat(0),
    dna_len: u8 = 0,
    code_sha256: [64]u8 = @splat('0'),
    custom: bool = false,
    evolved: bool = false,
    bit_exact: bool = true,
    witness_calls: u64 = 0,
    journal_depth: u32 = 0,
    baseline_us: f64 = 0,
    active_us: f64 = 0,
    gain_pct: f64 = 0,
    active_tgem: u32 = 0,
    active_occ: u32 = 0,
};

pub const CompileResult = struct {
    projection: lane.Projection,
    source_owned: []u8,
    genome: fg.Genome,
    code_sha256: [64]u8,
    compile_ms: f64,
};

/// Fail-closed pre-compile ABI and tiling check for custom matmul Metal 4 source.
pub fn validateMatmulSource(src: []const u8, row_mult: u8, tile_mult: u8, sg_m: u8) ?[]const u8 {
    if (src.len == 0) return "Metal source cannot be empty";
    if (src.len > max_custom_source_bytes) return "Metal source exceeds 256 KiB safety cap";
    if (std.mem.indexOf(u8, src, "tf_lane_reg") == null) return "Custom matmul source must define entry point kernel void tf_lane_reg";
    if (row_mult != 1 and row_mult != 2 and row_mult != 4) return "row_mult must be 1, 2, or 4";
    if (tile_mult != 1 and tile_mult != 2 and tile_mult != 4) return "tile_mult must be 1, 2, or 4";
    if (sg_m != 1 and sg_m != 2 and sg_m != 4) return "sg_m must be 1, 2, or 4";
    return null;
}

/// Fail-closed pre-compile check for custom non-matmul open kernel Metal 4 source.
pub fn validateOpenSource(src: []const u8, entry_name: []const u8) ?[]const u8 {
    if (src.len == 0) return "Metal source cannot be empty";
    if (src.len > max_custom_source_bytes) return "Metal source exceeds 256 KiB safety cap";
    if (std.mem.indexOf(u8, src, entry_name) == null) return "Custom kernel source is missing required entry point symbol";
    return null;
}

/// Compiles arbitrary custom Metal 4 source off-engine-thread, returning exact Apple Metal diagnostics on failure.
pub fn compileCustomMatmul(
    gpa: Allocator,
    io: std.Io,
    device: mtl.Device,
    key: fg.ShapeKey,
    base_genome: fg.Genome,
    spec: CustomSpec,
    err_buf: []u8,
    err_len: *usize,
    compile_ms_out: *f64,
) !CompileResult {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g: fg.Genome = .{
        .rm = if (spec.row_mult == 4) 2 else if (spec.row_mult == 2) 1 else 0,
        .sg_m = spec.sg_m,
        .tn = spec.tile_mult,
        .pf = base_genome.pf,
        .unroll = base_genome.unroll,
        .swizzle = base_genome.swizzle,
        .inline_sums = spec.inline_sums,
        .max_tg = base_genome.max_tg,
        .long_dispatch = base_genome.long_dispatch,
        .compact_m1 = spec.compact_m1,
        .sk_override = if (spec.allow_sk) spec.sk_override else 0,
    };
    var ranges: [2][2]usize = undefined;
    const layout = bench.layoutFor(key, g, &ranges);
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    var proj = @import("../lane_projection_myelin.zig").init(gpa, device, layout, spec.source, .{ .row_mult = spec.row_mult, .tile_mult = spec.tile_mult, .sg_m = spec.sg_m }, .{ .buf = err_buf, .len = err_len }) catch |err| {
        compile_ms_out.* = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
        return err;
    };
    errdefer proj.deinit();
    if (spec.compact_m1) proj.max_rows = 1;
    const ms = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
    compile_ms_out.* = ms;
    const owned = try gpa.dupe(u8, spec.source);
    return .{
        .projection = proj,
        .source_owned = owned,
        .genome = g,
        .code_sha256 = rc.sha256Hex(spec.source),
        .compile_ms = ms,
    };
}

/// Persists an accepted custom `.metal` source beside the Myelin cache for inspection and auditability.
pub fn persistCustomKernel(gpa: Allocator, io: std.Io, cache_path: ?[]const u8, sha: [64]u8, src: []const u8) void {
    const cp = cache_path orelse return;
    const dir = std.fs.path.dirname(cp) orelse return;
    const sub = std.fmt.allocPrint(gpa, "{s}/custom", .{dir}) catch return;
    defer gpa.free(sub);
    std.Io.Dir.cwd().createDirPath(io, sub) catch {};
    const path = std.fmt.allocPrint(gpa, "{s}/{s}.metal", .{ sub, sha[0..16] }) catch return;
    defer gpa.free(path);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = src }) catch {};
}

pub fn renderInstallJson(a: Allocator, r: *const InstallResult) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"ok\":{},\"installed\":{},\"outcome\":\"{s}\",\"tx_id\":{d},\"target_kind\":\"{s}\",\"target_id\":{d},\"target\":", .{
        r.ok,
        r.installed,
        @tagName(r.outcome),
        r.tx_id,
        @tagName(r.target_kind),
        r.target_id,
    });
    try pol.writeJsonString(o, r.target_buf[0..r.target_len]);
    try o.writeAll(",\"label\":");
    try pol.writeJsonString(o, r.label_buf[0..r.label_len]);
    try o.print(",\"code_sha256\":\"{s}\",\"compile_ms\":{d:.1},\"total_ms\":{d:.1},\"passed_exact\":{},\"bit_exact\":{},\"max_abs_err\":{d:.5},\"baseline_us\":{d:.2},\"candidate_us\":{d:.2},\"gain_pct\":{d:.2},\"base_tgem\":{d},\"cand_tgem\":{d},\"base_occ\":{d},\"cand_occ\":{d},\"journal_depth\":{d},\"compiler_log\":", .{
        r.code_sha256,
        r.compile_ms,
        r.total_ms,
        r.passed_exact,
        r.bit_exact,
        r.max_abs_err,
        r.baseline_us,
        r.candidate_us,
        r.gain_pct,
        r.base_tgem,
        r.cand_tgem,
        r.base_occ,
        r.cand_occ,
        r.journal_depth,
    });
    try pol.writeJsonString(o, r.log_buf[0..r.log_len]);
    try o.writeByte('}');
    return w.toOwnedSlice();
}

pub fn renderUninstallJson(a: Allocator, r: *const UninstallResult) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"ok\":{},\"target_kind\":\"{s}\",\"target_id\":{d},\"tx_id\":{d},\"restored_tx_id\":{d},\"restored_sha256\":\"{s}\",\"undo_ms\":{d:.3},\"journal_depth\":{d},\"restored_dna\":", .{
        r.ok,
        @tagName(r.target_kind),
        r.target_id,
        r.tx_id,
        r.restored_tx_id,
        r.restored_sha256,
        r.undo_ms,
        r.journal_depth,
    });
    try pol.writeJsonString(o, r.restored_dna_buf[0..r.restored_dna_len]);
    try o.writeAll(",\"message\":");
    try pol.writeJsonString(o, r.msg_buf[0..r.msg_len]);
    try o.writeByte('}');
    return w.toOwnedSlice();
}

pub fn renderCheckJson(a: Allocator, r: *const CheckResult) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    const status = if (!r.evolved) "baseline" else if (r.witness_calls > 0) "proven" else "zero_witness";
    try o.print("{{\"ok\":{},\"target_kind\":\"{s}\",\"target_id\":{d},\"target\":", .{
        r.found,
        @tagName(r.target_kind),
        r.target_id,
    });
    try pol.writeJsonString(o, r.target_buf[0..r.target_len]);
    try o.writeAll(",\"active_dna\":");
    try pol.writeJsonString(o, r.dna_buf[0..r.dna_len]);
    try o.print(",\"code_sha256\":\"{s}\",\"custom\":{},\"evolved\":{},\"bit_exact\":{},\"witness_calls\":{d},\"witness_status\":\"{s}\",\"proven\":{},\"journal_depth\":{d},\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"gain_pct\":{d:.2},\"active_tgem\":{d},\"active_occ\":{d}}}", .{
        r.code_sha256,
        r.custom,
        r.evolved,
        r.bit_exact,
        r.witness_calls,
        status,
        r.evolved and r.witness_calls > 0,
        r.journal_depth,
        r.baseline_us,
        r.active_us,
        r.gain_pct,
        r.active_tgem,
        r.active_occ,
    });
    return w.toOwnedSlice();
}

test "sandbox fail-closed validation and journal LIFO eviction" {
    try std.testing.expect(validateMatmulSource("", 1, 1, 1) != null);
    try std.testing.expect(validateMatmulSource("kernel void bad() {}", 1, 1, 1) != null);
    try std.testing.expect(validateMatmulSource("kernel void tf_lane_reg() {}", 3, 1, 1) != null);
    try std.testing.expect(validateMatmulSource("kernel void tf_lane_reg() {}", 1, 2, 1) == null);
    var stack: JournalStack = .{};
    for (1..11) |i| {
        stack.push(std.testing.allocator, null, .{ .tx_id = i, .gain_pct = @floatFromInt(i) });
    }
    try std.testing.expectEqual(@as(usize, max_journal_depth), stack.len);
    const top = stack.pop().?;
    try std.testing.expectEqual(@as(u64, 10), top.tx_id);
    stack.clear(std.testing.allocator, null);
    try std.testing.expectEqual(@as(usize, 0), stack.len);
}
