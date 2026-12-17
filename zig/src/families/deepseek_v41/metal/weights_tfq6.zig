//! Zero-copy loader for DeepSeek-V4.1 TFQ (`moe_L{ll}.tffp6`) routed expert shards.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const host = @import("dsv41");

const tfq6 = core.tfq6_format;
pub const format = tfq6;
const layout = core.tfq6_moe_layout;
const Config = host.config.Config;

/// Per-expert GPU descriptor table entry (64 bytes, matching `Tfq6ExpertDesc` in tfq6_common.metal).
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
    flags: u8, // bit0: shared gate/up prep, bit1: gate A8, bit2: up A8, bit3: down A8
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
    all_a8: bool = false,

    pub fn deinit(self: *Layer) void {
        self.desc_buf.deinit();
        self.shard_buf.deinit();
        self.file.deinit();
    }
};

/// Encodes shared gate/up input-prep flag and independent gate/up/down A8 activation bits.
pub fn descFlags(exp: layout.Expert) u8 {
    const g_su = if (exp.gate.hasSu()) exp.gate.su_off else tfq6.no_vec;
    const u_su = if (exp.up.hasSu()) exp.up.su_off else tfq6.no_vec;
    const g_a8 = exp.gate.hasA8();
    const u_a8 = exp.up.hasA8();
    const d_a8 = exp.down.hasA8();
    var fl: u8 = 0;
    if (g_su == u_su and g_a8 == u_a8) fl |= 1;
    if (g_a8) fl |= 2;
    if (u_a8) fl |= 4;
    if (d_a8) fl |= 8;
    return fl;
}

/// Validates one routed expert's geometry and activation mode, building its GPU descriptor.
pub fn buildExpertDesc(exp: layout.Expert, c: *const Config) !ExpertDesc {
    if (exp.gate.isMixed() or exp.up.isMixed() or exp.down.isMixed()) return error.UnsupportedMixedRowblk;
    if (exp.gate.r != c.expert_width or exp.gate.c != c.hidden) return error.InvalidTfq6Geometry;
    if (exp.up.r != c.expert_width or exp.up.c != c.hidden) return error.InvalidTfq6Geometry;
    if (exp.down.r != c.hidden or exp.down.c != c.expert_width) return error.InvalidTfq6Geometry;
    if (!tfq6.validRateX2(exp.gate.rate_x2) or !tfq6.validRateX2(exp.up.rate_x2) or
        !tfq6.validRateX2(exp.down.rate_x2)) return error.InvalidTfq6Rate;
    const g_su = if (exp.gate.hasSu()) exp.gate.su_off else tfq6.no_vec;
    const u_su = if (exp.up.hasSu()) exp.up.su_off else tfq6.no_vec;
    const d_su = if (exp.down.hasSu()) exp.down.su_off else tfq6.no_vec;
    const g_sv = if (exp.gate.hasSv()) exp.gate.sv_off else tfq6.no_vec;
    const u_sv = if (exp.up.hasSv()) exp.up.sv_off else tfq6.no_vec;
    const d_sv = if (exp.down.hasSv()) exp.down.sv_off else tfq6.no_vec;
    return .{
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
        .flags = descFlags(exp),
    };
}

/// Returns whether `{dir}/moe_L{layer:0>2}.tffp6` exists, propagating non-FileNotFound I/O and path errors.
pub fn shardExists(io: std.Io, dir: []const u8, layer: u32) !bool {
    if (dir.len == 0) return false;
    var buf: [4096]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/moe_L{d:0>2}.tffp6", .{ dir, layer }) catch return error.NameTooLong;
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}

/// Validates TFQ sidecar availability consistently across layers `first_layer..c.layers`.
pub fn detectActive(io: std.Io, dir: []const u8, c: *const Config, first_layer: u32, is_bound: bool) !bool {
    if (c.format != .release_fp8) return false;
    if (first_layer >= c.layers) return error.LayerOrder;
    var found: u32 = 0;
    for (first_layer..c.layers) |layer| {
        if (try shardExists(io, dir, @intCast(layer))) found += 1;
    }
    if (found == 0) return false;
    if (found != c.layers - first_layer) return error.IncompleteTfq6Shards;
    // Unbound sidecar pathnames are not yet covered by checkpoint_identity.Bound; refuse until bound.
    if (is_bound) return error.BoundTfq6Unsupported;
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
    var all_a8 = parsed.routed.len > 0;
    for (parsed.routed, descs) |exp, *out| {
        out.* = try buildExpertDesc(exp, c);
        if ((out.flags & 0x0e) != 0x0e) all_a8 = false;
    }

    return .{
        .file = file,
        .shard_buf = shard_buf,
        .desc_buf = desc_buf,
        .off_scales = hdr.off_scales,
        .off_su_sv = hdr.off_su_sv,
        .off_weights = hdr.off_weights,
        .shard_bytes = file.bytes.len,
        .all_a8 = all_a8,
    };
}

fn makeTestMeta(r: u32, col: u32, flags: u32, su_off: u32) tfq6.Tfp6TensorMeta {
    var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
    m.r = r;
    m.c = col;
    m.rate_x2 = 8;
    m.flags = flags;
    m.su_off = su_off;
    return m;
}

test "dsv41 tfq weights: ExpertDesc ABI, independent A8 acceptance, and unshared up scale" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(ExpertDesc));
    const c: Config = .{};
    var mg = makeTestMeta(c.expert_width, c.hidden, tfq6.flag_has_su, 128);
    var mu = makeTestMeta(c.expert_width, c.hidden, 0, 0);
    var md = makeTestMeta(c.hidden, c.expert_width, 0, 0);
    const exp_unshared: layout.Expert = .{ .gate = &mg, .up = &mu, .down = &md };
    const d = try buildExpertDesc(exp_unshared, &c);
    try std.testing.expectEqual(@as(u8, 0), d.flags & 1);
    try std.testing.expectEqual(@as(u32, 128), d.g_su_off);
    try std.testing.expectEqual(tfq6.no_vec, d.u_su_off);

    // Each projection selects its own activation precision; prep sharing also requires matching precision.
    var mg_a8 = makeTestMeta(c.expert_width, c.hidden, tfq6.flag_a8_hadamard, 0);
    var mu_a8 = makeTestMeta(c.expert_width, c.hidden, tfq6.flag_a8_hadamard, 0);
    var md_a8 = makeTestMeta(c.hidden, c.expert_width, tfq6.flag_a8_hadamard, 0);
    try std.testing.expectEqual(@as(u8, 2), descFlags(.{ .gate = &mg_a8, .up = &mu, .down = &md }));
    try std.testing.expectEqual(@as(u8, 4), descFlags(.{ .gate = &mg, .up = &mu_a8, .down = &md }));
    try std.testing.expectEqual(@as(u8, 8), descFlags(.{ .gate = &mg, .up = &mu, .down = &md_a8 }));
    try std.testing.expectEqual(@as(u8, 15), descFlags(.{ .gate = &mg_a8, .up = &mu_a8, .down = &md_a8 }));
    for (0..8) |bits| {
        const fl: u32 = tfq6.flag_a8_hadamard;
        mg_a8.flags = if (bits & 1 != 0) fl else 0;
        mu_a8.flags = if (bits & 2 != 0) fl else 0;
        md_a8.flags = if (bits & 4 != 0) fl else 0;
        const desc = try buildExpertDesc(.{ .gate = &mg_a8, .up = &mu_a8, .down = &md_a8 }, &c);
        const shared: u8 = if ((bits & 1 != 0) == (bits & 2 != 0)) 1 else 0;
        try std.testing.expectEqual(@as(u8, @intCast(bits << 1)) | shared, desc.flags);
    }
}

test "dsv41 tfq weights: all rates accepted and malformed rates, geometry, and mixed rowblocks refused" {
    const c: Config = .{};
    var metas = [_]tfq6.Tfp6TensorMeta{
        makeTestMeta(c.expert_width, c.hidden, 0, 0),
        makeTestMeta(c.expert_width, c.hidden, 0, 0),
        makeTestMeta(c.hidden, c.expert_width, 0, 0),
    };
    const exp: layout.Expert = .{ .gate = &metas[0], .up = &metas[1], .down = &metas[2] };
    for (&metas) |*m| {
        for (1..13) |r2| {
            m.rate_x2 = @intCast(r2);
            const desc = try buildExpertDesc(exp, &c);
            try std.testing.expectEqual(@as(u8, @intCast(metas[0].rate_x2)), desc.g_r2);
            try std.testing.expectEqual(@as(u8, @intCast(metas[1].rate_x2)), desc.u_r2);
            try std.testing.expectEqual(@as(u8, @intCast(metas[2].rate_x2)), desc.d_r2);
        }
        for ([_]u32{ 0, 13, 256 }) |r2| {
            m.rate_x2 = r2;
            try std.testing.expectError(error.InvalidTfq6Rate, buildExpertDesc(exp, &c));
        }
        m.rate_x2 = 8;
        m.flags = tfq6.flag_per_rowblk_rate;
        try std.testing.expectError(error.UnsupportedMixedRowblk, buildExpertDesc(exp, &c));
        m.flags = 0;
        m.r += 1;
        try std.testing.expectError(error.InvalidTfq6Geometry, buildExpertDesc(exp, &c));
        m.r -= 1;
        m.c += 1;
        try std.testing.expectError(error.InvalidTfq6Geometry, buildExpertDesc(exp, &c));
        m.c -= 1;
    }
}

test "dsv41 tfq weights: unified detection rejects partial sidecars, bound mode, and non-FP8 checkpoints" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir = path_buf[0..dir_len];

    var c: Config = .{};
    c.layers = 2;
    c.format = .release_fp8;
    try std.testing.expectEqual(false, try detectActive(io, dir, &c, 0, false));
    try std.testing.expectEqual(false, try detectActive(io, dir, &c, 0, true));

    // Only layer 1 present -> partial sidecar set must fail closed at startup.
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp6", .data = "" });
    try std.testing.expectError(error.IncompleteTfq6Shards, detectActive(io, dir, &c, 0, false));
    try std.testing.expectEqual(true, try detectActive(io, dir, &c, 1, false));

    // Both layers present: release_fp8 unbound active, bound refused, EXL3 ignores sidecars.
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = "" });
    try std.testing.expectEqual(true, try detectActive(io, dir, &c, 0, false));
    try std.testing.expectError(error.BoundTfq6Unsupported, detectActive(io, dir, &c, 0, true));
    c.format = .exl3;
    try std.testing.expectEqual(false, try detectActive(io, dir, &c, 0, false));

    // Non-FileNotFound error propagation: overlong directory name fails explicitly.
    const huge: [4100]u8 = @splat('a');
    try std.testing.expectError(error.NameTooLong, shardExists(io, &huge, 0));
}
