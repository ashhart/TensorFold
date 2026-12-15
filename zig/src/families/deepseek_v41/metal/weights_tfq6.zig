//! Zero-copy loader for DeepSeek-V4.1 TFQ (`moe_L{ll}.tffp6`) routed expert shards.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const host = @import("dsv41");

const tfq6 = core.tfq6_format;
pub const format = tfq6;
const layout = core.tfq6_moe_layout;
const Config = host.config.Config;

/// Per-expert GPU descriptor table entry (64 bytes, 100% aligned with `Tfq6ExpertDesc` in tfq6_dsv41.metal).
pub const ExpertDesc = extern struct {
    g_w_off: u64,
    u_w_off: u64,
    d_w_off: u64,
    g_sc_off: u32,
    u_sc_off: u32,
    d_sc_off: u32,
    g_su_off: u32,
    u_su_off: u32,
    d_su_off: u32,
    g_sv_off: u32,
    u_sv_off: u32,
    d_sv_off: u32,
    g_r2: u8,
    u_r2: u8,
    d_r2: u8,
    flags: u8, // bit0: shared gate/up su, bit1: a8_hadamard
};

comptime {
    if (@sizeOf(ExpertDesc) != 64) @compileError("ExpertDesc must be 64 bytes");
}

pub const Layer = struct {
    file: mtl.MappedFile,
    shard_buf: mtl.Buffer,
    desc_buf: mtl.Buffer,
    off_scales: u64,
    off_su_sv: u64,
    off_weights: u64,
    shard_bytes: u64,
    activation: layout.Activation = .a16,

    pub fn deinit(self: *Layer) void {
        self.desc_buf.deinit();
        self.shard_buf.deinit();
        self.file.deinit();
    }
};

/// Only A8-Hadamard shards may take the INT8 NAX prompt path; A16 shards keep A16 across prompt and decode.
pub fn useInt8Prefill(activation: layout.Activation, rows: u32, has_nax: bool) bool {
    return activation == .a8_hadamard and rows > 64 and has_nax;
}

/// Validates expert geometry and activation metadata and builds GPU descriptors; refuses mixed or A8 shards.
pub fn validateAndBuildDescs(routed: []const layout.Expert, c: *const Config, descs: []ExpertDesc) !layout.Activation {
    if (routed.len == 0 or routed.len != descs.len) return error.InvalidTfq6Geometry;
    const first_a8 = routed[0].gate.hasA8();
    for (routed, descs) |exp, *out| {
        if (exp.gate.isMixed() or exp.up.isMixed() or exp.down.isMixed()) return error.UnsupportedMixedRowblk;
        if (exp.gate.r != c.expert_width or exp.gate.c != c.hidden) return error.InvalidTfq6Geometry;
        if (exp.up.r != c.expert_width or exp.up.c != c.hidden) return error.InvalidTfq6Geometry;
        if (exp.down.r != c.hidden or exp.down.c != c.expert_width) return error.InvalidTfq6Geometry;
        if (exp.gate.hasA8() != first_a8 or exp.up.hasA8() != first_a8 or exp.down.hasA8() != first_a8) {
            return error.Tfq6MixedA8Group;
        }
        const g_su = if (exp.gate.hasSu()) exp.gate.su_off else tfq6.no_vec;
        const u_su = if (exp.up.hasSu()) exp.up.su_off else tfq6.no_vec;
        const d_su = if (exp.down.hasSu()) exp.down.su_off else tfq6.no_vec;
        const g_sv = if (exp.gate.hasSv()) exp.gate.sv_off else tfq6.no_vec;
        const u_sv = if (exp.up.hasSv()) exp.up.sv_off else tfq6.no_vec;
        const d_sv = if (exp.down.hasSv()) exp.down.sv_off else tfq6.no_vec;
        var fl: u8 = 0;
        if (g_su == u_su) fl |= 1;
        if (first_a8) fl |= 2;
        out.* = .{
            .g_w_off = exp.gate.word_off,
            .u_w_off = exp.up.word_off,
            .d_w_off = exp.down.word_off,
            .g_sc_off = exp.gate.sc_off,
            .u_sc_off = exp.up.sc_off,
            .d_sc_off = exp.down.sc_off,
            .g_su_off = g_su,
            .u_su_off = u_su,
            .d_su_off = d_su,
            .g_sv_off = g_sv,
            .u_sv_off = u_sv,
            .d_sv_off = d_sv,
            .g_r2 = @intCast(exp.gate.rate_x2),
            .u_r2 = @intCast(exp.up.rate_x2),
            .d_r2 = @intCast(exp.down.rate_x2),
            .flags = fl,
        };
    }
    if (first_a8) return error.Tfq6A8MoeUnsupported;
    return .a16;
}

/// Returns true when `{dir}/moe_L{layer:0>2}.tffp6` exists on disk.
pub fn shardExists(io: std.Io, dir: []const u8, layer: u32) bool {
    if (dir.len == 0) return false;
    var buf: [4096]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/moe_L{d:0>2}.tffp6", .{ dir, layer }) catch return false;
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// Zero-copy maps `{dir}/moe_L{layer:0>2}.tffp6`, validates header/metas/geometry, and builds `ExpertDesc[E]`.
pub fn load(a: std.mem.Allocator, device: mtl.Device, dir: []const u8, c: *const Config, layer: u32) !Layer {
    var path_buf: [4096]u8 = undefined;
    const raw_path = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/moe_L{d:0>2}.tffp6", .{ dir, layer });
    path_buf[raw_path.len] = 0;
    const path: [:0]const u8 = path_buf[0..raw_path.len :0];

    const file = try mtl.MappedFile.open(path.ptr);
    errdefer file.deinit();

    const parsed = try layout.read(a, file.bytes, .{
        .experts = c.experts,
        .hidden = c.hidden,
        .intermediate = c.expert_width,
        .shared_intermediate = null,
    });
    defer parsed.deinit(a);

    const hdr = parsed.shard.header;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const shard_buf = try device.bufferNoCopy(file.bytes.ptr, file.bytes.len, opts);
    errdefer shard_buf.deinit();

    const desc_buf = try device.buffer(@as(usize, c.experts) * @sizeOf(ExpertDesc), mtl.ResourceOptions.shared);
    errdefer desc_buf.deinit();

    const descs = desc_buf.slice(ExpertDesc, c.experts);
    const activation = try validateAndBuildDescs(parsed.routed, c, descs);

    return .{
        .file = file,
        .shard_buf = shard_buf,
        .desc_buf = desc_buf,
        .off_scales = hdr.off_scales,
        .off_su_sv = hdr.off_su_sv,
        .off_weights = hdr.off_weights,
        .shard_bytes = file.bytes.len,
        .activation = activation,
    };
}

test "weights_tfq6: validates per-projection activation metadata and keeps A16 prompt/decode consistent" {
    var cfg = std.mem.zeroes(Config);
    cfg.experts = 2;
    cfg.hidden = 256;
    cfg.expert_width = 128;
    const mk = struct {
        fn meta(r: u32, col: u32, flags: u32) tfq6.Tfp6TensorMeta {
            var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
            m.r = r;
            m.c = col;
            m.rate_x2 = 8;
            m.flags = flags;
            return m;
        }
    }.meta;
    var gm = [_]tfq6.Tfp6TensorMeta{ mk(128, 256, 0), mk(128, 256, 0) };
    var um = [_]tfq6.Tfp6TensorMeta{ mk(128, 256, 0), mk(128, 256, 0) };
    var dm = [_]tfq6.Tfp6TensorMeta{ mk(256, 128, 0), mk(256, 128, 0) };
    const routed = [_]layout.Expert{
        .{ .gate = &gm[0], .up = &um[0], .down = &dm[0] },
        .{ .gate = &gm[1], .up = &um[1], .down = &dm[1] },
    };
    var descs: [2]ExpertDesc = undefined;
    try std.testing.expectEqual(layout.Activation.a16, try validateAndBuildDescs(&routed, &cfg, &descs));
    try std.testing.expect(!useInt8Prefill(.a16, 1, true));
    try std.testing.expect(!useInt8Prefill(.a16, 65, true));
    try std.testing.expect(!useInt8Prefill(.a16, 512, true));
    try std.testing.expect(useInt8Prefill(.a8_hadamard, 65, true));
    try std.testing.expect(!useInt8Prefill(.a8_hadamard, 64, true));

    um[0].flags = tfq6.flag_a8_hadamard;
    try std.testing.expectError(error.Tfq6MixedA8Group, validateAndBuildDescs(&routed, &cfg, &descs));
    um[0].flags = 0;
    dm[1].flags = tfq6.flag_a8_hadamard;
    try std.testing.expectError(error.Tfq6MixedA8Group, validateAndBuildDescs(&routed, &cfg, &descs));
    for (&gm, &um, &dm) |*g, *u, *d| {
        g.flags = tfq6.flag_a8_hadamard;
        u.flags = tfq6.flag_a8_hadamard;
        d.flags = tfq6.flag_a8_hadamard;
    }
    try std.testing.expectError(error.Tfq6A8MoeUnsupported, validateAndBuildDescs(&routed, &cfg, &descs));
}

test "weights_tfq6: half-FMA order matches across single and multi-token kernels" {
    const h: f16 = 2048.0;
    const p0: f16 = -2048.0;
    const p1: f16 = 1.0;
    const seq = @mulAdd(f16, 1.0, p1, @mulAdd(f16, 1.0, p0, h));
    const rev = @mulAdd(f16, 1.0, p0, @mulAdd(f16, 1.0, p1, h));
    try std.testing.expectEqual(@as(f16, 1.0), seq);
    try std.testing.expectEqual(@as(f16, 0.0), rev);
    const src = @import("kernel_sources").dsv41.tfq6;
    try std.testing.expect(std.mem.indexOf(u8, src, "fma(w0, as_type<half4>(xv0.x), fma(w1,") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "fma(w0, p0[0], fma(w1,") == null);
}

test "weights_tfq6: optional gate and up calibration keeps identity, sharing and distinct vectors" {
    const src = @import("kernel_sources").dsv41.tfq6;
    try std.testing.expect(std.mem.indexOf(u8, src, "float4 su = shared_su ? sg : float4(1.0f);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "if (!shared_su && d.u_su_off != TFQ6_NO_VEC)") != null);
    var cfg = std.mem.zeroes(Config);
    cfg.hidden = 128;
    cfg.expert_width = 128;
    var vectors: [256]f16 = undefined;
    @memset(vectors[0..128], 2);
    @memset(vectors[128..], 3);
    const cases = [_][2]?u32{ .{ null, null }, .{ 0, null }, .{ null, 128 }, .{ 0, 128 }, .{ 0, 0 } };
    for (cases) |offsets| {
        var meta: [3]tfq6.Tfp6TensorMeta = @splat(std.mem.zeroes(tfq6.Tfp6TensorMeta));
        for (&meta) |*m| {
            m.r = 128;
            m.c = 128;
            m.rate_x2 = 8;
        }
        for (offsets, meta[0..2]) |off, *m| if (off) |o| {
            m.flags = tfq6.flag_has_su;
            m.su_off = o;
        };
        const routed = [_]layout.Expert{.{ .gate = &meta[0], .up = &meta[1], .down = &meta[2] }};
        var descs: [1]ExpertDesc = undefined;
        try std.testing.expectEqual(layout.Activation.a16, try validateAndBuildDescs(&routed, &cfg, &descs));
        const desc = descs[0];
        try std.testing.expectEqual(offsets[0] orelse tfq6.no_vec, desc.g_su_off);
        try std.testing.expectEqual(offsets[1] orelse tfq6.no_vec, desc.u_su_off);
        const shared = desc.flags & 1 != 0;
        try std.testing.expectEqual(offsets[0] == offsets[1], shared);
        for ([_]usize{ 1, 2, 4, 8, 16, 65 }) |rows| for ([_]usize{ 1, 6, 8 }) |topk| {
            for (0..rows * topk) |pair| for (0..2) |projection| {
                var got: [128]f64 = undefined;
                var want: [128]f64 = undefined;
                for (0..128) |col| {
                    const x: f64 = @as(f64, @floatFromInt((pair + col) % 17)) - 8;
                    const gate: f64 = if (desc.g_su_off != tfq6.no_vec) @floatCast(vectors[desc.g_su_off + col]) else 1;
                    const up: f64 = if (shared) gate else if (desc.u_su_off != tfq6.no_vec) @floatCast(vectors[desc.u_su_off + col]) else 1;
                    got[col] = x * (if (projection == 0) gate else up);
                    want[col] = x * (if (offsets[projection]) |off| @as(f64, @floatCast(vectors[off + col])) else 1);
                }
                tfq6.fwht128(&got);
                tfq6.fwht128(&want);
                try std.testing.expectEqualSlices(f64, &want, &got);
            };
        };
    }
}
