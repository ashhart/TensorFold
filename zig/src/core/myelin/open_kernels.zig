//! Full-model GPU profile, declarative LaunchSpec directives, and Open Non-Matmul Metal 4 kernel sandbox.
const std = @import("std");
const mtl = @import("metal");
const profile = @import("../gpu_profile.zig");
const pol = @import("policy.zig");
const rc = @import("receipts.zig");
const verify = @import("open_verify.zig");
const Allocator = std.mem.Allocator;

pub const max_open_kernels = 32;
pub const max_open_journal = 8;

/// Declarative GPU launch override parsed from `// MYELIN_TG: X[,Y[,Z]]` and `// MYELIN_TGEM: BYTES` directives.
pub const LaunchSpec = struct {
    has_tg: bool = false,
    tg_x: u32 = 0,
    tg_y: u32 = 1,
    tg_z: u32 = 1,
    tgem_bytes: u32 = 0,
    /// Output columns processed per simdgroup (for multi-column GEMV/QMV schedules).
    cols_per_sg: u32 = 1,
    /// True when `// MYELIN_TILE: M,N` explicitly overrode `tile_m` / `tile_n`.
    has_tile: bool = false,
    /// Tile dimensions for batched GEMM/QMM schedules.
    tile_m: u32 = 32,
    tile_n: u32 = 64,

    pub fn resolveTg(s: LaunchSpec, def_x: u32, def_y: u32, def_z: u32) mtl.Size {
        if (!s.has_tg or s.tg_x == 0) return mtl.Size.of(def_x, def_y, def_z);
        return mtl.Size.of(s.tg_x, @max(s.tg_y, 1), @max(s.tg_z, 1));
    }

    pub fn resolveTileM(s: LaunchSpec, def_m: u32) u32 {
        return if (s.has_tile and s.tile_m > 0) s.tile_m else def_m;
    }

    pub fn resolveTileN(s: LaunchSpec, def_n: u32) u32 {
        return if (s.has_tile and s.tile_n > 0) s.tile_n else def_n;
    }

    pub fn totalThreads(s: LaunchSpec) ?u64 {
        if (!s.has_tg) return 0;
        const xy = std.math.mul(u64, s.tg_x, @max(s.tg_y, 1)) catch return null;
        return std.math.mul(u64, xy, @max(s.tg_z, 1)) catch return null;
    }
};

/// Exact bitmask of row counts verified 0-ULP bit-exact for an open kernel (bits 0..127 cover rows 1..128).
pub const VerifiedRows = struct {
    mask: u128 = 0,

    pub fn of(rows: []const u32) VerifiedRows {
        var out: VerifiedRows = .{};
        for (rows) |r| out.add(r);
        return out;
    }

    pub fn add(self: *VerifiedRows, rows: u32) void {
        if (rows == 0 or rows > 128) return;
        self.mask |= @as(u128, 1) << @intCast(rows - 1);
    }

    pub fn contains(self: VerifiedRows, rows: u32) bool {
        if (rows == 0 or rows > 128) return false;
        return (self.mask & (@as(u128, 1) << @intCast(rows - 1))) != 0;
    }
};

/// Active Open-Kernel pipeline plus its validated declarative LaunchSpec for hot-path GPU dispatch.
pub const OpenDispatch = struct {
    pipe: mtl.Pipeline,
    launch: LaunchSpec = .{},
};

pub const OpenKind = enum(u8) {
    norm_xs = 0,
    norm_input = 1,
    mlp_xs = 2,
    xsum = 3,
    gdn_post = 4,
    attn_norm = 5,
    attn_rope = 6,
    attn_gate = 7,
    moe_glu = 8,
    day0_add_norm = 9,
    day0_silu_mul = 10,
    day0_gemv = 11,
    day0_gate_up = 12,
    day0_gemm = 13,
    day0_qmv = 14,
    day0_qmm = 15,
    day0_qmv_gate_up = 16,

    pub fn isDay0(k: OpenKind) bool {
        return switch (k) {
            .day0_add_norm, .day0_silu_mul, .day0_gemv, .day0_gate_up, .day0_gemm, .day0_qmv, .day0_qmm, .day0_qmv_gate_up => true,
            else => false,
        };
    }

    pub fn name(k: OpenKind) []const u8 {
        return @tagName(k);
    }

    pub fn entryName(k: OpenKind) []const u8 {
        return switch (k) {
            .norm_xs => "custom_kernel_q27_norm_xs_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float",
            .norm_input => "custom_kernel_q27_norm_input_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float",
            .mlp_xs => "custom_kernel_q27_mlp_xs_bfloat16_t_bfloat16_t_int32_t_bfloat16_t_float",
            .xsum => "custom_kernel_q27_xsum_bfloat16_t_int32_t_float",
            .gdn_post => "tf_delta_gdn_post",
            .attn_norm => "q27_head_norm",
            .attn_rope => "q27_rope",
            .attn_gate => "q27_gate",
            .moe_glu => "q27_expert_glu",
            .day0_add_norm => "day0_fused_add_norm",
            .day0_silu_mul => "day0_silu_mul",
            .day0_gemv => "day0_gemv_bf16",
            .day0_gate_up => "day0_fused_gate_up_silu",
            .day0_gemm => "day0_gemm_bf16",
            .day0_qmv => "day0_qmv_affine",
            .day0_qmm => "day0_qmm_affine",
            .day0_qmv_gate_up => "day0_qmv_gate_up_silu",
        };
    }
};

pub const OpenKey = struct {
    kind: OpenKind,
    k: u32,
    n: u32,
    xs: bool,
    bits: u8 = 0,
    group: u16 = 0,
};

pub const OpenJournalEntry = struct {
    pipe: ?mtl.Pipeline = null,
    source: ?[]u8 = null,
    launch: LaunchSpec = .{},
    verified_rows: VerifiedRows = .{},
    code_sha256: [64]u8 = @splat('0'),
    tx_id: u64 = 0,
    us: f64 = 0,
    gain_pct: f64 = 0,
    tgem: u32 = 0,
    occ: u32 = 0,
    custom: bool = false,
    label_buf: [48]u8 = @splat(0),
    label_len: u8 = 0,

    pub fn deinit(e: *OpenJournalEntry, gpa: Allocator) void {
        if (e.pipe) |p| {
            p.deinit();
            e.pipe = null;
        }
        if (e.source) |s| {
            gpa.free(s);
            e.source = null;
        }
    }
};

pub const OpenTarget = struct {
    id: u32 = 0,
    key: OpenKey = .{ .kind = .norm_xs, .k = 0, .n = 0, .xs = true },
    baseline_pipe: mtl.Pipeline = undefined,
    has_baseline: bool = false,
    active_pipe: ?mtl.Pipeline = null,
    active_launch: LaunchSpec = .{},
    active_verified_rows: VerifiedRows = .{},
    journal: [max_open_journal]OpenJournalEntry = @splat(.{}),
    journal_len: usize = 0,
    baseline_source: ?[]u8 = null,
    active_source: ?[]u8 = null,
    base_sha256: [64]u8 = @splat('0'),
    active_sha256: [64]u8 = @splat('0'),
    label_buf: [48]u8 = @splat(0),
    label_len: u8 = 0,
    calls: std.atomic.Value(u64) = .init(0),
    witness_calls: std.atomic.Value(u64) = .init(0),
    tx_id: u64 = 0,
    baseline_us: f64 = 0,
    active_us: f64 = 0,
    gain_pct: f64 = 0,
    base_tgem: u32 = 0,
    active_tgem: u32 = 0,
    base_occ: u32 = 0,
    active_occ: u32 = 0,
    bit_exact: bool = true,
    custom: bool = false,

    pub fn label(t: *const OpenTarget) []const u8 {
        return if (t.label_len > 0) t.label_buf[0..t.label_len] else "BASELINE";
    }

    pub fn pushJournal(t: *OpenTarget, gpa: Allocator, entry: OpenJournalEntry) void {
        if (t.journal_len == max_open_journal) {
            t.journal[0].deinit(gpa);
            for (0..max_open_journal - 1) |i| t.journal[i] = t.journal[i + 1];
            t.journal_len = max_open_journal - 1;
        }
        t.journal[t.journal_len] = entry;
        t.journal_len += 1;
    }

    pub fn popJournal(t: *OpenTarget) ?OpenJournalEntry {
        if (t.journal_len == 0) return null;
        t.journal_len -= 1;
        const out = t.journal[t.journal_len];
        t.journal[t.journal_len] = .{};
        return out;
    }

    pub fn deinit(t: *OpenTarget, gpa: Allocator) void {
        if (t.active_pipe) |p| p.deinit();
        t.active_pipe = null;
        for (t.journal[0..t.journal_len]) |*j| j.deinit(gpa);
        t.journal_len = 0;
        if (t.baseline_source) |s| gpa.free(s);
        t.baseline_source = null;
        if (t.active_source) |s| gpa.free(s);
        t.active_source = null;
    }
};

/// Real full-model GPU timing breakdown captured from a single profiled decode round via `core.gpu_profile.Trace`.
pub const ModelProfile = struct {
    const class_count = @typeInfo(profile.Class).@"enum".field_names.len;
    sampled_rounds: u64 = 0,
    ts_ms: i64 = 0,
    total_us: f64 = 0,
    class_us: [class_count]f64 = @splat(0),
    class_calls: [class_count]u64 = @splat(0),

    pub fn captureFromTrace(self: *ModelProfile, tr: *const profile.Trace, ts_ms: i64) void {
        if (tr.rounds == 0) return;
        const r: f64 = @floatFromInt(tr.rounds);
        var tot: f64 = 0;
        for (0..class_count) |i| {
            self.class_calls[i] = tr.calls[i] / tr.rounds;
            self.class_us[i] = (tr.seconds[i] * 1e6) / r;
            tot += self.class_us[i];
        }
        self.total_us = tot;
        self.sampled_rounds += tr.rounds;
        self.ts_ms = ts_ms;
    }

    pub fn writeJson(self: *const ModelProfile, o: anytype) !void {
        const dense = self.class_us[@backingInt(profile.Class.dense)] + self.class_us[@backingInt(profile.Class.experts)];
        const gdn = self.class_us[@backingInt(profile.Class.gdn_prepare)] +
            self.class_us[@backingInt(profile.Class.gdn_scan)] +
            self.class_us[@backingInt(profile.Class.gdn_gate)] +
            self.class_us[@backingInt(profile.Class.state_publish)];
        const attn = self.class_us[@backingInt(profile.Class.attention_prepare)] +
            self.class_us[@backingInt(profile.Class.attention)];
        const norm_mlp = self.class_us[@backingInt(profile.Class.norm)] +
            self.class_us[@backingInt(profile.Class.xsum)] +
            self.class_us[@backingInt(profile.Class.activation)];
        const glue = self.class_us[@backingInt(profile.Class.embedding)] +
            self.class_us[@backingInt(profile.Class.copy)] +
            self.class_us[@backingInt(profile.Class.route)];
        const inv = if (self.total_us > 0) 100.0 / self.total_us else 0;
        try o.print("{{\"sampled\":{},\"rounds\":{d},\"ts\":{d},\"total_us\":{d:.1},\"buckets\":{{\"matmuls_us\":{d:.1},\"matmuls_pct\":{d:.1},\"deltanet_us\":{d:.1},\"deltanet_pct\":{d:.1},\"attention_us\":{d:.1},\"attention_pct\":{d:.1},\"norm_mlp_us\":{d:.1},\"norm_mlp_pct\":{d:.1},\"glue_us\":{d:.1},\"glue_pct\":{d:.1}}},\"classes\":[", .{
            self.sampled_rounds > 0, self.sampled_rounds, self.ts_ms, self.total_us,
            dense,                   dense * inv,         gdn,        gdn * inv,
            attn,                    attn * inv,          norm_mlp,   norm_mlp * inv,
            glue,                    glue * inv,
        });
        var first = true;
        for (std.enums.values(profile.Class), 0..) |cls, i| {
            if (self.class_calls[i] == 0 and self.class_us[i] == 0) continue;
            if (!first) try o.writeByte(',');
            first = false;
            try o.print("{{\"name\":\"{s}\",\"calls\":{d},\"us\":{d:.1},\"pct\":{d:.1}}}", .{
                @tagName(cls), self.class_calls[i], self.class_us[i], self.class_us[i] * inv,
            });
        }
        try o.writeAll("]}");
    }
};

pub const OpenCompileResult = struct {
    pipe: mtl.Pipeline,
    launch: LaunchSpec,
    source_owned: []u8,
    code_sha256: [64]u8,
    compile_ms: f64,
};

pub const OpenEvalOutcome = struct {
    passed_exact: bool = false,
    bit_exact: bool = false,
    verified_rows: VerifiedRows = .{},
    max_abs_err: f32 = 0,
    baseline_us: f64 = 0,
    candidate_us: f64 = 0,
    gain_pct: f64 = 0,
    base_tgem: u32 = 0,
    cand_tgem: u32 = 0,
    base_occ: u32 = 0,
    cand_occ: u32 = 0,
};

/// Parses declarative `// MYELIN_TG: X[, Y[, Z]]` and `// MYELIN_TGEM: BYTES` directives from Metal 4 source.
pub fn parseLaunchSpec(src: []const u8) LaunchSpec {
    var out: LaunchSpec = .{};
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.indexOf(u8, line, "MYELIN_TG:")) |pos| {
            const rest = std.mem.trim(u8, line[pos + "MYELIN_TG:".len ..], " \t");
            var parts = std.mem.splitScalar(u8, rest, ',');
            var dims = [3]u32{ 0, 1, 1 };
            var i: usize = 0;
            while (parts.next()) |p| : (i += 1) {
                if (i >= 3) break;
                const tok = std.mem.trim(u8, p, " \t;");
                dims[i] = std.fmt.parseInt(u32, tok, 10) catch 0;
            }
            if (dims[0] > 0) {
                out.has_tg = true;
                out.tg_x = dims[0];
                out.tg_y = @max(dims[1], 1);
                out.tg_z = @max(dims[2], 1);
            }
        }
        if (std.mem.indexOf(u8, line, "MYELIN_TGEM:")) |pos| {
            const rest = std.mem.trim(u8, line[pos + "MYELIN_TGEM:".len ..], " \t;");
            const end = std.mem.indexOfAny(u8, rest, " \t;") orelse rest.len;
            if (std.fmt.parseInt(u32, rest[0..end], 10)) |v| {
                out.tgem_bytes = v;
            } else |_| {}
        }
        if (std.mem.indexOf(u8, line, "MYELIN_COLS:")) |pos| {
            const rest = std.mem.trim(u8, line[pos + "MYELIN_COLS:".len ..], " \t;");
            const end = std.mem.indexOfAny(u8, rest, " \t;") orelse rest.len;
            if (std.fmt.parseInt(u32, rest[0..end], 10)) |v| {
                if (v >= 1 and v <= 8) out.cols_per_sg = v;
            } else |_| {}
        }
        if (std.mem.indexOf(u8, line, "MYELIN_TILE:")) |pos| {
            const rest = std.mem.trim(u8, line[pos + "MYELIN_TILE:".len ..], " \t");
            var parts = std.mem.splitScalar(u8, rest, ',');
            const m_s = std.mem.trim(u8, parts.next() orelse "", " \t;");
            const n_s = std.mem.trim(u8, parts.next() orelse "", " \t;");
            const tm = std.fmt.parseInt(u32, m_s, 10) catch 0;
            const tn = std.fmt.parseInt(u32, n_s, 10) catch 0;
            if (tm >= 1 and tm <= 128 and tn >= 1 and tn <= 256) {
                out.has_tile = true;
                out.tile_m = tm;
                out.tile_n = tn;
            }
        }
    }
    return out;
}

/// Validates declarative launch geometry fail-closed against pipeline occupancy and Apple Silicon 32 KB TGEM cap.
pub fn validateLaunchSpec(spec: LaunchSpec, max_threads: usize) ?[]const u8 {
    if (spec.has_tg) {
        const cap: u64 = @min(@as(u64, max_threads), 1024);
        const y: u64 = @max(spec.tg_y, 1);
        const z: u64 = @max(spec.tg_z, 1);
        if (spec.tg_x == 0) return "MYELIN_TG must specify positive threadgroup dimensions";
        if (spec.tg_x > cap or y > cap or z > cap) return "MYELIN_TG exceeds pipeline maxTotalThreadsPerThreadgroup";
        const tot = spec.totalThreads() orelse return "MYELIN_TG exceeds pipeline maxTotalThreadsPerThreadgroup";
        if (tot == 0) return "MYELIN_TG must specify positive threadgroup dimensions";
        if (tot > cap) return "MYELIN_TG exceeds pipeline maxTotalThreadsPerThreadgroup";
    }
    if (spec.tgem_bytes > 32768) return "MYELIN_TGEM exceeds 32768-byte Apple Silicon threadgroup memory limit";
    if (spec.tgem_bytes % 16 != 0) return "MYELIN_TGEM must be a multiple of 16 bytes";
    if (spec.cols_per_sg == 0 or spec.cols_per_sg > 8) return "MYELIN_COLS must be between 1 and 8";
    if (spec.has_tile and (spec.tile_m == 0 or spec.tile_m > 128 or spec.tile_n == 0 or spec.tile_n > 256)) return "MYELIN_TILE dimensions out of range";
    return null;
}

/// Compiles custom Metal 4 source for an Open Kernel off-engine-thread, capturing exact compiler & launch errors.
pub fn compileOpenKernel(
    gpa: Allocator,
    io: std.Io,
    device: mtl.Device,
    kind: OpenKind,
    src: []const u8,
    err_buf: []u8,
    err_len: *usize,
    compile_ms_out: *f64,
) !OpenCompileResult {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const lib = mtl.Library.fromSourceWithLog(device, src, mtl.CompileOptions.mlx(), err_buf, err_len) catch |e| {
        compile_ms_out.* = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
        return e;
    };
    defer lib.deinit();
    const pipe = mtl.Pipeline.initWithLog(device, lib, kind.entryName(), false, err_buf, err_len) catch |e| {
        compile_ms_out.* = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
        return e;
    };
    errdefer pipe.deinit();
    const launch = parseLaunchSpec(src);
    if (validateLaunchSpec(launch, pipe.maxThreads())) |why| {
        const n = @min(err_buf.len, why.len);
        @memcpy(err_buf[0..n], why[0..n]);
        err_len.* = n;
        compile_ms_out.* = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
        return error.InvalidLaunchSpec;
    }
    const ms = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
    compile_ms_out.* = ms;
    const owned = try gpa.dupe(u8, src);
    return .{
        .pipe = pipe,
        .launch = launch,
        .source_owned = owned,
        .code_sha256 = rc.sha256Hex(src),
        .compile_ms = ms,
    };
}

pub const verifyAndBenchOpen = verify.verifyAndBenchOpen;

pub fn writeOpenTargetsJson(o: anytype, targets: []const OpenTarget) !void {
    try o.writeByte('[');
    for (targets, 0..) |*t, i| {
        if (i > 0) try o.writeByte(',');
        const calls = t.calls.load(.monotonic);
        const wcalls = t.witness_calls.load(.monotonic);
        const evolved = t.active_pipe != null;
        try o.print("{{\"id\":{d},\"kind\":\"{s}\",\"entry\":\"{s}\",\"k\":{d},\"n\":{d},\"xs\":{},\"bits\":{d},\"group\":{d},\"calls\":{d},\"evolved\":{},\"custom\":{},\"witness_calls\":{d},\"witness_proven\":{},\"journal_depth\":{d},\"tx_id\":{d},\"code_sha256\":\"{s}\",\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"gain_pct\":{d:.2},\"base_tgem\":{d},\"active_tgem\":{d},\"base_occ\":{d},\"active_occ\":{d},\"launch_tg\":[{d},{d},{d}],\"launch_tgem\":{d},\"launch_cols\":{d},\"launch_tile\":[{d},{d}],\"bit_exact\":{},\"label\":", .{
            t.id,                        t.key.kind.name(),      t.key.kind.entryName(), t.key.k,                t.key.n,       t.key.xs,             t.key.bits,           t.key.group,          calls,
            evolved,                     t.custom,               wcalls,                 evolved and wcalls > 0, t.journal_len, t.tx_id,              t.active_sha256,      t.baseline_us,        t.active_us,
            t.gain_pct,                  t.base_tgem,            t.active_tgem,          t.base_occ,             t.active_occ,  t.active_launch.tg_x, t.active_launch.tg_y, t.active_launch.tg_z, t.active_launch.tgem_bytes,
            t.active_launch.cols_per_sg, t.active_launch.tile_m, t.active_launch.tile_n, t.bit_exact,
        });
        try pol.writeJsonString(o, t.label());
        try o.writeByte('}');
    }
    try o.writeByte(']');
}

test "declarative launch spec parser and fail-closed validator" {
    const s = parseLaunchSpec("// MYELIN_TG: 128, 2, 1\n// MYELIN_TGEM: 4096\n// MYELIN_COLS: 4\n// MYELIN_TILE: 64, 128\nkernel void k() {}");
    try std.testing.expect(s.has_tg);
    try std.testing.expectEqual(@as(u32, 128), s.tg_x);
    try std.testing.expectEqual(@as(u32, 2), s.tg_y);
    try std.testing.expectEqual(@as(u32, 4096), s.tgem_bytes);
    try std.testing.expectEqual(@as(u32, 4), s.cols_per_sg);
    try std.testing.expect(s.has_tile);
    try std.testing.expectEqual(@as(u32, 64), s.tile_m);
    try std.testing.expectEqual(@as(u32, 128), s.tile_n);
    try std.testing.expectEqual(@as(?[]const u8, null), validateLaunchSpec(s, 1024));
    try std.testing.expect(validateLaunchSpec(s, 128) != null);
    const qmm_s = parseLaunchSpec("// MYELIN_TG: 128, 1, 1\n// MYELIN_COLS: 2\n// MYELIN_TILE: 8,1\nkernel void k() {}");
    try std.testing.expect(qmm_s.has_tile);
    try std.testing.expectEqual(@as(u32, 8), qmm_s.resolveTileM(4));
    try std.testing.expectEqual(@as(u32, 1), qmm_s.resolveTileN(1));
    const def_s: LaunchSpec = .{};
    try std.testing.expectEqual(@as(u32, 4), def_s.resolveTileM(4));
    const bad = parseLaunchSpec("// MYELIN_TGEM: 65536\nkernel void k() {}");
    try std.testing.expect(validateLaunchSpec(bad, 1024) != null);
}

test "model profile aggregates GPU classes cleanly into buckets" {
    var tr: profile.Trace = .{ .queue = undefined, .enabled = true, .report_every = 0 };
    tr.record(.dense, 0.020);
    tr.record(.gdn_scan, 0.006);
    tr.record(.attention, 0.002);
    tr.record(.norm, 0.0015);
    tr.record(.activation, 0.0005);
    tr.round();
    var mp: ModelProfile = .{};
    mp.captureFromTrace(&tr, 1234);
    try std.testing.expectEqual(@as(u64, 1), mp.sampled_rounds);
    var w: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer w.deinit();
    try mp.writeJson(&w.writer);
    try std.testing.expect(std.mem.indexOf(u8, w.written(), "\"sampled\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, w.written(), "\"matmuls_pct\":66.7") != null);
}
