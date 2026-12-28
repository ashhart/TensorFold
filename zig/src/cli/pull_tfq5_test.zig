//! Host tests for `tensorfold pull --tfq5`: profiles, GiB budgets, TP ranges, mixed-rowblk, and XXH64 checks.
const std = @import("std");
const tfq5_fmt = @import("tfq3_format").tfq5;
const pull_tfq5 = @import("pull_tfq5.zig");
const plan = pull_tfq5.plan;

fn makeFilled(a: std.mem.Allocator, len: usize, seed: u8) ![]u8 {
    const buf = try a.alloc(u8, len);
    for (buf, 0..) |*b, i| b.* = @truncate((i * 131 + @as(usize, seed) * 17 + 7) & 0xFF);
    return buf;
}

pub const FixtureRepo = struct {
    tmp: std.testing.TmpDir,
    root: []u8,
    q_r6_words: []u8,
    d_r6_words: []u8,
    m_words: []u8,

    pub fn deinit(self: *FixtureRepo) void {
        self.tmp.cleanup();
    }
};

/// Builds a synthetic multi-tier TFQ5 repo (rates 4/6/8 + FLAG_PER_ROWBLK_RATE mixed [4,8]) with `tfq_profiles.json`.
pub fn buildFixtureRepo(a: std.mem.Allocator, io: std.Io) !FixtureRepo {
    var tmp = std.testing.tmpDir(.{});
    errdefer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    const tables_bytes = try makeFilled(a, 512, 1);
    const tbl_path = try std.fs.path.join(a, &.{ root, "pw_v5_tables.bin" });
    const tf = try std.Io.Dir.cwd().createFile(io, tbl_path, .{ .truncate = true });
    try tf.writePositionalAll(io, tables_bytes, 0);
    tf.close(io);

    const cfg_bytes = "{\"model_type\":\"llama\",\"hidden_size\":256}\n";
    const cfg_path = try std.fs.path.join(a, &.{ root, "config.json" });
    const cf = try std.Io.Dir.cwd().createFile(io, cfg_path, .{ .truncate = true });
    try cf.writePositionalAll(io, cfg_bytes, 0);
    cf.close(io);

    const r: u32 = 256;
    const c: u32 = 256;
    const n_sc: usize = (r / 128) * (c / 128);
    const sc_q = try makeFilled(a, n_sc * 2, 11);
    const sc_d = try makeFilled(a, n_sc * 2, 12);
    const sc_g = try makeFilled(a, n_sc * 2, 13);
    const sc_m = try makeFilled(a, n_sc * 2, 14);
    const su_v = try makeFilled(a, c * 2, 21);
    const sv_v = try makeFilled(a, r * 2, 22);

    const q_r4 = try makeFilled(a, n_sc * 256 * 4 * 4, 31);
    const q_r6 = try makeFilled(a, n_sc * 256 * 6 * 4, 32);
    const q_r8 = try makeFilled(a, n_sc * 256 * 8 * 4, 33);
    const d_r4 = try makeFilled(a, n_sc * 256 * 4 * 4, 41);
    const d_r6 = try makeFilled(a, n_sc * 256 * 6 * 4, 42);
    const d_r8 = try makeFilled(a, n_sc * 256 * 8 * 4, 43);
    const g_r4 = try makeFilled(a, n_sc * 256 * 4 * 4, 51);
    const g_r6 = try makeFilled(a, n_sc * 256 * 6 * 4, 52);
    const g_r8 = try makeFilled(a, n_sc * 256 * 8 * 4, 53);
    const rb_rates = [_]u8{ 4, 8 };
    const m_words = try makeFilled(a, 2 * 256 * 4 * 4 + 2 * 256 * 8 * 4, 61);

    const s4_path = try std.fs.path.join(a, &.{ root, "tier_2.0b.tffp5" });
    _ = try plan.writeTfp5Shard(a, io, s4_path, &.{
        .{ .name = "layers.0.self_attn.q_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 4, .snr_db = 14.0, .scales_bytes = sc_q, .words_bytes = q_r4, .su_bytes = su_v, .sv_bytes = sv_v },
        .{ .name = "layers.1.mlp.down_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 4, .snr_db = 14.0, .scales_bytes = sc_d, .words_bytes = d_r4, .su_bytes = su_v, .sv_bytes = sv_v },
        .{ .name = "layers.1.mlp.gate_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 4, .snr_db = 14.0, .scales_bytes = sc_g, .words_bytes = g_r4 },
    });
    const s6_path = try std.fs.path.join(a, &.{ root, "tier_3.0b.tffp5" });
    _ = try plan.writeTfp5Shard(a, io, s6_path, &.{
        .{ .name = "layers.0.self_attn.q_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 6, .snr_db = 20.0, .scales_bytes = sc_q, .words_bytes = q_r6, .su_bytes = su_v, .sv_bytes = sv_v },
        .{ .name = "layers.1.mlp.down_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 6, .snr_db = 20.0, .scales_bytes = sc_d, .words_bytes = d_r6, .su_bytes = su_v, .sv_bytes = sv_v },
        .{ .name = "layers.1.mlp.gate_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 6, .snr_db = 20.0, .scales_bytes = sc_g, .words_bytes = g_r6 },
    });
    const s8_path = try std.fs.path.join(a, &.{ root, "tier_4.0b.tffp5" });
    _ = try plan.writeTfp5Shard(a, io, s8_path, &.{
        .{ .name = "layers.0.self_attn.q_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 8, .snr_db = 26.0, .scales_bytes = sc_q, .words_bytes = q_r8, .su_bytes = su_v, .sv_bytes = sv_v },
        .{ .name = "layers.1.mlp.down_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 8, .snr_db = 26.0, .scales_bytes = sc_d, .words_bytes = d_r8, .su_bytes = su_v, .sv_bytes = sv_v },
        .{ .name = "layers.1.mlp.gate_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 8, .snr_db = 26.0, .scales_bytes = sc_g, .words_bytes = g_r8 },
    });
    const sm_path = try std.fs.path.join(a, &.{ root, "tier_mixed.tffp5" });
    _ = try plan.writeTfp5Shard(a, io, sm_path, &.{
        .{ .name = "layers.0.self_attn.q_proj", .r = r, .c = c, .orig_r = r, .orig_c = c, .rate_x2 = 0, .snr_db = 21.0, .scales_bytes = sc_m, .words_bytes = m_words, .su_bytes = su_v, .sv_bytes = sv_v, .rowblk_rates = &rb_rates },
    });

    const json = try buildManifestJson(a, io, root, tables_bytes, cfg_bytes);
    const mp = try std.fs.path.join(a, &.{ root, "tfq_profiles.json" });
    const mf = try std.Io.Dir.cwd().createFile(io, mp, .{ .truncate = true });
    try mf.writePositionalAll(io, json, 0);
    mf.close(io);

    return .{ .tmp = tmp, .root = root, .q_r6_words = q_r6, .d_r6_words = d_r6, .m_words = m_words };
}

fn appendRateJson(a: std.mem.Allocator, out: *std.ArrayList(u8), io: std.Io, root: []const u8, rel: []const u8, idx: usize) !void {
    const p = try std.fs.path.join(a, &.{ root, rel });
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(16 << 20));
    const parsed = try tfq5_fmt.validateTfp5Shard(raw);
    const h = parsed.header;
    const m = &parsed.metas[idx];
    const nbr: usize = m.r / 128;
    const nbc: usize = m.c / 128;
    const sc_off = h.off_scales + @as(u64, m.sc_off) * 2;
    const sc_len: u64 = @as(u64, nbr) * nbc * 2;
    const w_off = h.off_weights + m.word_off * 4;
    const w_len = m.word_count * 4;
    const sc_h = plan.xxh64(raw[@intCast(sc_off)..][0..@intCast(sc_len)]);
    const w_h = plan.xxh64(raw[@intCast(w_off)..][0..@intCast(w_len)]);
    const is_mixed = m.isMixed();
    const bpw: f64 = if (is_mixed) 3.0 else @as(f64, @floatFromInt(m.rate_x2)) * 0.5;

    try out.print(a, "\"{d}\":{{\"format\":\"tfq5\",\"shard\":\"{s}\",\"rate_x2\":{d},\"bpw\":{d:.2},\"flags\":{d},\"per_rowblk_rate\":{s},\"snr_db\":{d:.2},\"scales_byte_off\":{d},\"scales_bytes\":{d},\"scales_xxh64\":\"0x{x:0>16}\",", .{
        m.rate_x2, rel, m.rate_x2, bpw, m.flags, if (is_mixed) "true" else "false", m.snr_db, sc_off, sc_len, sc_h,
    });
    if (m.hasSu()) {
        const off = h.off_su_sv + @as(u64, m.su_off) * 2;
        const ln: u64 = @as(u64, m.c) * 2;
        try out.print(a, "\"su_byte_off\":{d},\"su_bytes\":{d},\"su_xxh64\":\"0x{x:0>16}\",", .{ off, ln, plan.xxh64(raw[@intCast(off)..][0..@intCast(ln)]) });
    } else {
        try out.appendSlice(a, "\"su_byte_off\":null,\"su_bytes\":0,\"su_xxh64\":null,");
    }
    if (m.hasSv()) {
        const off = h.off_su_sv + @as(u64, m.sv_off) * 2;
        const ln: u64 = @as(u64, m.r) * 2;
        try out.print(a, "\"sv_byte_off\":{d},\"sv_bytes\":{d},\"sv_xxh64\":\"0x{x:0>16}\",", .{ off, ln, plan.xxh64(raw[@intCast(off)..][0..@intCast(ln)]) });
    } else {
        try out.appendSlice(a, "\"sv_byte_off\":null,\"sv_bytes\":0,\"sv_xxh64\":null,");
    }
    try out.print(a, "\"words_byte_off\":{d},\"words_bytes\":{d},\"weight_xxh64\":\"0x{x:0>16}\",\"block_xxh64\":[", .{ w_off, w_len, w_h });
    const rm_opt = parsed.rowblkMeta(m);
    for (0..nbr) |br| {
        const r2: u64 = if (rm_opt) |rm| rm.rates[br] else m.rate_x2;
        const blk_b: usize = @intCast(256 * r2 * 4);
        const base: usize = @intCast(w_off + (if (rm_opt) |rm| rm.word_offs[br] * 4 else @as(u64, br) * nbc * blk_b));
        for (0..nbc) |bc| {
            if (br > 0 or bc > 0) try out.append(a, ',');
            try out.print(a, "\"0x{x:0>16}\"", .{plan.xxh64(raw[base + bc * blk_b ..][0..blk_b])});
        }
    }
    try out.append(a, ']');
    if (rm_opt) |rm| {
        try out.appendSlice(a, ",\"rowblk_rates\":[");
        for (rm.rates, 0..) |rr, j| {
            if (j > 0) try out.append(a, ',');
            try out.print(a, "{d}", .{rr});
        }
        try out.appendSlice(a, "],\"rowblk_word_offs\":[");
        for (rm.word_offs, 0..) |wo, j| {
            if (j > 0) try out.append(a, ',');
            try out.print(a, "{d}", .{wo});
        }
        try out.append(a, ']');
    }
    try out.append(a, '}');
}

fn buildManifestJson(a: std.mem.Allocator, io: std.Io, root: []const u8, tables: []const u8, cfg: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "{{\"schema\":\"tfq-profiles-v1\",\"model_name\":\"test-tfq5\",\"num_layers\":2,\"tables\":{{\"filename\":\"pw_v5_tables.bin\",\"bytes\":{d},\"xxh64\":\"0x{x:0>16}\"}},\"residuals\":[{{\"filename\":\"config.json\",\"bytes\":{d},\"xxh64\":\"0x{x:0>16}\"}}],", .{
        tables.len, plan.xxh64(tables), cfg.len, plan.xxh64(cfg),
    });
    try out.appendSlice(a, "\"profiles\":{\"ultra\":{\"default_rate_x2\":8,\"role_rates_x2\":{},\"boundary_boost_x2\":0},\"balanced\":{\"default_rate_x2\":6,\"role_rates_x2\":{\"attn\":8,\"down\":6,\"gate\":4},\"boundary_boost_x2\":0},\"home\":{\"default_rate_x2\":6,\"role_rates_x2\":{\"attn\":8,\"down\":6,\"gate\":4},\"boundary_boost_x2\":0},\"compact\":{\"default_rate_x2\":4,\"role_rates_x2\":{\"attn\":6},\"boundary_boost_x2\":0},\"mixed\":{\"default_rate_x2\":6,\"prefer_mixed\":true,\"role_rates_x2\":{},\"boundary_boost_x2\":0}},\"tensors\":{");

    try out.appendSlice(a, "\"layers.0.self_attn.q_proj\":{\"layer_idx\":0,\"role\":\"attn\",\"tp_dim\":\"col\",\"R\":256,\"C\":256,\"orig_R\":256,\"orig_C\":256,\"rates\":{");
    try appendRateJson(a, &out, io, root, "tier_2.0b.tffp5", 0);
    try out.append(a, ',');
    try appendRateJson(a, &out, io, root, "tier_3.0b.tffp5", 0);
    try out.append(a, ',');
    try appendRateJson(a, &out, io, root, "tier_4.0b.tffp5", 0);
    try out.append(a, ',');
    try appendRateJson(a, &out, io, root, "tier_mixed.tffp5", 0);

    try out.appendSlice(a, "}},\"layers.1.mlp.down_proj\":{\"layer_idx\":1,\"role\":\"down\",\"tp_dim\":\"row\",\"R\":256,\"C\":256,\"orig_R\":256,\"orig_C\":256,\"rates\":{");
    try appendRateJson(a, &out, io, root, "tier_2.0b.tffp5", 1);
    try out.append(a, ',');
    try appendRateJson(a, &out, io, root, "tier_3.0b.tffp5", 1);
    try out.append(a, ',');
    try appendRateJson(a, &out, io, root, "tier_4.0b.tffp5", 1);

    try out.appendSlice(a, "}},\"layers.1.mlp.gate_proj\":{\"layer_idx\":1,\"role\":\"gate\",\"tp_dim\":\"col\",\"R\":256,\"C\":256,\"orig_R\":256,\"orig_C\":256,\"rates\":{");
    try appendRateJson(a, &out, io, root, "tier_2.0b.tffp5", 2);
    try out.append(a, ',');
    try appendRateJson(a, &out, io, root, "tier_3.0b.tffp5", 2);
    try out.append(a, ',');
    try appendRateJson(a, &out, io, root, "tier_4.0b.tffp5", 2);
    try out.appendSlice(a, "}}}}");
    return out.items;
}

test "pull tfq5: flag, profile, node, and XXH64 vectors" {
    try std.testing.expectEqual(@as(u64, 0xef46db3751d8e999), plan.xxh64(""));
    try std.testing.expectEqual(@as(u64, 0x44bc2cf5ad770999), plan.xxh64("abc"));
    try std.testing.expect((try pull_tfq5.parseFlags(&.{})) == null);
    try std.testing.expect((try pull_tfq5.parseFlags(&.{ "--exlr8", "home", "--dir", "/tmp/a" })) == null);
    const o = (try pull_tfq5.parseFlags(&.{ "--tfq5", "96g", "--node", "1/2", "--dir", "/tmp/out" })).?;
    try std.testing.expectEqualStrings("96g", o.profile);
    try std.testing.expectEqual(@as(u32, 1), o.node.rank);
    try std.testing.expectEqual(@as(u32, 2), o.node.world);
    const o_tfq = (try pull_tfq5.parseFlags(&.{ "--tfq", "ultra", "--dir", "/tmp/out2" })).?;
    try std.testing.expectEqualStrings("ultra", o_tfq.profile);
    const p1 = try plan.parseProfileSpec("2.5b");
    try std.testing.expectEqual(@as(u8, 5), p1.uniform_rate_x2);
    const p_g45 = try plan.parseProfileSpec("tfq-45");
    try std.testing.expectEqual(@as(u8, 9), p_g45.uniform_rate_x2);
    const p_g40 = try plan.parseProfileSpec("40");
    try std.testing.expectEqual(@as(u8, 8), p_g40.uniform_rate_x2);
    const p_tier = try plan.parseProfileSpec("TFQ-Ultra");
    try std.testing.expectEqualStrings("Ultra", p_tier.preset);
    const p2 = try plan.parseProfileSpec("96g");
    try std.testing.expectApproxEqAbs(@as(f64, 96.0), p2.budget_gib, 1e-6);
    try std.testing.expectError(error.BadFlags, pull_tfq5.parseFlags(&.{ "--tfq5", "home" }));
    try std.testing.expectError(error.BadFlags, pull_tfq5.parseFlags(&.{ "--tfq", "ultra" }));
    try std.testing.expectError(error.BadFlags, pull_tfq5.parseFlags(&.{ "--tfq5", "home", "--node", "2/2", "--dir", "/tmp/x" }));
    try std.testing.expectError(error.BadTfq5Profile, plan.parseProfileSpec("0g"));
    try std.testing.expectError(error.BadTfq5Profile, plan.parseProfileSpec("6.0b"));
    try std.testing.expectError(error.BadTfq5Profile, plan.parseProfileSpec("16"));
    try std.testing.expectError(error.BadTfq5Profile, plan.parseProfileSpec("tfq-23"));
    try std.testing.expectError(error.BadTfq5Profile, plan.parseProfileSpec("55"));
    try std.testing.expectError(error.BadFlags, pull_tfq5.parseFlags(&.{ "--tfq", "23", "--dir", "/tmp/x" }));
}

test "pull tfq5: named profiles, GiB budget planning, and sensitivity ordering" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fx = try buildFixtureRepo(a, std.testing.io);
    defer fx.deinit();

    const mp = try std.fs.path.join(a, &.{ fx.root, "tfq_profiles.json" });
    const raw = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, mp, a, .limited(4 << 20));
    const m = try plan.Manifest.parse(a, raw);

    const home = try plan.resolveAllocation(a, m, "home", .{});
    try std.testing.expectEqual(@as(u8, 8), home.rates[0]); // q_proj (attn)
    try std.testing.expectEqual(@as(u8, 6), home.rates[1]); // down_proj (down)
    try std.testing.expectEqual(@as(u8, 4), home.rates[2]); // gate_proj (gate)

    // Tier aliases (`balanced` -> legacy `home`) and codec grade (`30` -> `3.0b`).
    const bal = try plan.resolveAllocation(a, m, "tfq-balanced", .{});
    try std.testing.expectEqualSlices(u8, home.rates, bal.rates);
    const g30 = try plan.resolveAllocation(a, m, "30", .{});
    for (g30.rates) |r| try std.testing.expectEqual(@as(u8, 6), r);

    // Higher quality tiers must fail closed instead of silently downgrading to a lower tier.
    try std.testing.expectError(error.UnknownTfq5Profile, plan.resolveAllocation(a, m, "max", .{}));
    try std.testing.expectError(error.UnknownTfq5Profile, plan.resolveAllocation(a, m, "tfq-max", .{}));
    var low_only = m;
    const low_profiles = [_]plan.PresetEntry{
        .{ .name = "high", .default_rate_x2 = 8, .boundary_boost_x2 = 0, .prefer_mixed = false, .role_rates = &.{}, .tensor_rates = &.{} },
        .{ .name = "tiny", .default_rate_x2 = 4, .boundary_boost_x2 = 0, .prefer_mixed = false, .role_rates = &.{}, .tensor_rates = &.{} },
        .{ .name = "home", .default_rate_x2 = 6, .boundary_boost_x2 = 0, .prefer_mixed = false, .role_rates = &.{}, .tensor_rates = &.{} },
    };
    low_only.profiles = &low_profiles;
    try std.testing.expectError(error.UnknownTfq5Profile, plan.resolveAllocation(a, low_only, "ultra", .{}));
    try std.testing.expectError(error.UnknownTfq5Profile, plan.resolveAllocation(a, low_only, "tfq-ultra", .{}));
    try std.testing.expectError(error.UnknownTfq5Profile, plan.resolveAllocation(a, low_only, "compact", .{}));
    try std.testing.expectError(error.UnknownTfq5Profile, plan.resolveAllocation(a, low_only, "tfq-compact", .{}));
    const pro = try plan.resolveAllocation(a, low_only, "pro", .{});
    for (pro.rates) |r| try std.testing.expectEqual(@as(u8, 8), r);
    const mic = try plan.resolveAllocation(a, low_only, "micro", .{});
    for (mic.rates) |r| try std.testing.expectEqual(@as(u8, 4), r);

    const uni = try plan.resolveAllocation(a, m, "3.0b", .{});
    for (uni.rates) |r| try std.testing.expectEqual(@as(u8, 6), r);

    const mixed = try plan.resolveAllocation(a, m, "mixed", .{});
    try std.testing.expectEqual(@as(u8, 0), mixed.rates[0]);

    const min_bytes = (try plan.resolveAllocation(a, m, "2.0b", .{})).estimated_bytes;
    const step_bytes = 4 * 256 * 2 * 4; // +1.0 bpw on one 256x256 tensor
    const tight_gib = @as(f64, @floatFromInt(min_bytes + step_bytes + 128)) / @as(f64, @floatFromInt(@as(u64, 1) << 30));
    const solved = try plan.resolveAllocation(a, m, try std.fmt.allocPrint(a, "{d:.8}g", .{tight_gib}), .{});
    try std.testing.expect(!solved.budget_exceeded);
    try std.testing.expectEqual(@as(u8, 6), solved.rates[0]); // attn wins first upgrade
    try std.testing.expectEqual(@as(u8, 4), solved.rates[2]); // gate stays at 4
}

test "pull tfq5: --node 0/2 and 1/2 byte-range partitioning and exact shard reconstruction" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var fx = try buildFixtureRepo(a, io);
    defer fx.deinit();

    const dir0 = try std.fs.path.join(a, &.{ fx.root, "out_n0" });
    const dir1 = try std.fs.path.join(a, &.{ fx.root, "out_n1" });
    const st0 = try pull_tfq5.executePull(a, io, null, .{ .local = fx.root }, .{ .profile = "3.0b", .node = .{ .rank = 0, .world = 2 }, .dir = dir0 });
    const st1 = try pull_tfq5.executePull(a, io, null, .{ .local = fx.root }, .{ .profile = "3.0b", .node = .{ .rank = 1, .world = 2 }, .dir = dir1 });
    try std.testing.expectEqual(@as(usize, 3), st0.tensor_count);
    try std.testing.expectEqual(@as(usize, 3), st1.tensor_count);
    try std.testing.expect(st0.range_requests > 0 and st1.range_requests > 0);

    const b0 = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir0, "weights.tffp5" }), a, .limited(16 << 20));
    const b1 = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir1, "weights.tffp5" }), a, .limited(16 << 20));
    const p0 = try tfq5_fmt.validateTfp5Shard(b0);
    const p1 = try tfq5_fmt.validateTfp5Shard(b1);

    // Col-TP q_proj (meta 0): [128x256] + [128x256] concatenates bit-for-bit to original [256x256]
    try std.testing.expectEqual(@as(u32, 128), p0.metas[0].r);
    try std.testing.expectEqual(@as(u32, 256), p0.metas[0].c);
    const w0_q = std.mem.sliceAsBytes(p0.tensorWords(&p0.metas[0]));
    const w1_q = std.mem.sliceAsBytes(p1.tensorWords(&p1.metas[0]));
    try std.testing.expectEqualSlices(u8, fx.q_r6_words[0..w0_q.len], w0_q);
    try std.testing.expectEqualSlices(u8, fx.q_r6_words[w0_q.len..], w1_q);

    // Row-TP down_proj (meta 1): [256x128] + [256x128] interleaves per row-block bit-for-bit
    try std.testing.expectEqual(@as(u32, 256), p0.metas[1].r);
    try std.testing.expectEqual(@as(u32, 128), p0.metas[1].c);
    const blk_b: usize = 256 * 6 * 4;
    const w0_d = std.mem.sliceAsBytes(p0.tensorWords(&p0.metas[1]));
    const w1_d = std.mem.sliceAsBytes(p1.tensorWords(&p1.metas[1]));
    try std.testing.expectEqualSlices(u8, fx.d_r6_words[0..blk_b], w0_d[0..blk_b]);
    try std.testing.expectEqualSlices(u8, fx.d_r6_words[blk_b .. 2 * blk_b], w1_d[0..blk_b]);
    try std.testing.expectEqualSlices(u8, fx.d_r6_words[2 * blk_b .. 3 * blk_b], w0_d[blk_b .. 2 * blk_b]);
    try std.testing.expectEqualSlices(u8, fx.d_r6_words[3 * blk_b .. 4 * blk_b], w1_d[blk_b .. 2 * blk_b]);

    // Mixed-rowblk pull + Col-TP split: br0 gets rate 4, br1 gets rate 8
    const dm0 = try std.fs.path.join(a, &.{ fx.root, "out_m0" });
    const dm1 = try std.fs.path.join(a, &.{ fx.root, "out_m1" });
    _ = try pull_tfq5.executePull(a, io, null, .{ .local = fx.root }, .{ .profile = "mixed", .node = .{ .rank = 0, .world = 2 }, .dir = dm0 });
    _ = try pull_tfq5.executePull(a, io, null, .{ .local = fx.root }, .{ .profile = "mixed", .node = .{ .rank = 1, .world = 2 }, .dir = dm1 });
    const pm0 = try tfq5_fmt.validateTfp5Shard(try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dm0, "weights.tffp5" }), a, .limited(16 << 20)));
    const pm1 = try tfq5_fmt.validateTfp5Shard(try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dm1, "weights.tffp5" }), a, .limited(16 << 20)));
    try std.testing.expect(pm0.metas[0].isMixed() and pm1.metas[0].isMixed());
    try std.testing.expectEqualSlices(u8, &[_]u8{4}, pm0.rowblkMeta(&pm0.metas[0]).?.rates);
    try std.testing.expectEqualSlices(u8, &[_]u8{8}, pm1.rowblkMeta(&pm1.metas[0]).?.rates);
}

test "pull tfq5: XXH64 corruption rejection on weights and tables" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var fx = try buildFixtureRepo(a, io);
    defer fx.deinit();

    // Flip 1 byte in tier_3.0b.tffp5 weight payload -> must reject with ChecksumMismatch
    const s6_path = try std.fs.path.join(a, &.{ fx.root, "tier_3.0b.tffp5" });
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, s6_path, a, .limited(16 << 20));
    const parsed = try tfq5_fmt.validateTfp5Shard(raw);
    const w_off: usize = @intCast(parsed.header.off_weights);
    raw[w_off + 7] ^= 0x01;
    const wf = try std.Io.Dir.cwd().createFile(io, s6_path, .{ .truncate = true });
    try wf.writePositionalAll(io, raw, 0);
    wf.close(io);

    const out_bad = try std.fs.path.join(a, &.{ fx.root, "out_bad" });
    try std.testing.expectError(error.ChecksumMismatch, pull_tfq5.executePull(a, io, null, .{ .local = fx.root }, .{ .profile = "3.0b", .node = .{ .rank = 0, .world = 2 }, .dir = out_bad }));

    // Flip 1 byte in pw_v5_tables.bin -> must reject on a fresh target dir even on untouched 2.0b tier
    const tp = try std.fs.path.join(a, &.{ fx.root, "pw_v5_tables.bin" });
    const traw = try std.Io.Dir.cwd().readFileAlloc(io, tp, a, .limited(1 << 20));
    traw[3] ^= 0x80;
    const tf = try std.Io.Dir.cwd().createFile(io, tp, .{ .truncate = true });
    try tf.writePositionalAll(io, traw, 0);
    tf.close(io);
    const out_bad2 = try std.fs.path.join(a, &.{ fx.root, "out_bad2" });
    try std.testing.expectError(error.ChecksumMismatch, pull_tfq5.executePull(a, io, null, .{ .local = fx.root }, .{ .profile = "2.0b", .node = .{}, .dir = out_bad2 }));
}

test "pull tfq5: extreme profile specs and malformed manifest integers return errors without panic" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    for ([_][]const u8{ "1e20b", "-1e20b", "1e308b", "1e308bpw" }) |bad_rate| {
        try std.testing.expectError(error.BadTfq5Profile, plan.parseProfileSpec(bad_rate));
    }

    const base_rate = "\"6\":{\"shard\":\"s.tffp5\",\"scales_byte_off\":0,\"scales_bytes\":2,\"words_byte_off\":0,\"words_bytes\":6144}";
    const bad_manifests = [_][]const u8{
        "{\"schema\":\"tfq-profiles-v1\",\"num_layers\":5000000000,\"tensors\":{\"t\":{\"R\":128,\"C\":128,\"rates\":{" ++ base_rate ++ "}}}}",
        "{\"schema\":\"tfq-profiles-v1\",\"profiles\":{\"p\":{\"default_rate_x2\":300}},\"tensors\":{\"t\":{\"R\":128,\"C\":128,\"rates\":{" ++ base_rate ++ "}}}}",
        "{\"schema\":\"tfq-profiles-v1\",\"profiles\":{\"p\":{\"boundary_boost_x2\":300}},\"tensors\":{\"t\":{\"R\":128,\"C\":128,\"rates\":{" ++ base_rate ++ "}}}}",
        "{\"schema\":\"tfq-profiles-v1\",\"tensors\":{\"t\":{\"R\":128,\"C\":128,\"rates\":{\"6\":{\"flags\":5000000000,\"shard\":\"s.tffp5\",\"scales_byte_off\":0,\"scales_bytes\":2,\"words_byte_off\":0,\"words_bytes\":6144}}}}}",
    };
    for (bad_manifests) |bad_json| {
        try std.testing.expectError(error.InvalidTfq5Manifest, plan.Manifest.parse(a, bad_json));
    }

    const edge_json =
        "{\"schema\":\"tfq-profiles-v1\",\"num_layers\":4,\"profiles\":{\"boost\":{\"default_rate_x2\":200,\"boundary_boost_x2\":100}}," ++
        "\"tensors\":{\"t\":{\"R\":128,\"C\":128,\"layer_idx\":4294967295,\"rates\":{" ++ base_rate ++ "}}}}";
    const edge_m = try plan.Manifest.parse(a, edge_json);
    const huge_budget = try plan.resolveAllocation(a, edge_m, "1e20g", .{});
    try std.testing.expect(!huge_budget.budget_exceeded);
    try std.testing.expectEqual(@as(u8, 6), huge_budget.rates[0]);
    const boosted = try plan.resolveAllocation(a, edge_m, "boost", .{});
    try std.testing.expectEqual(@as(u8, 6), boosted.rates[0]);

    const boundary_boost_json =
        "{\"schema\":\"tfq-profiles-v1\",\"num_layers\":4,\"profiles\":{\"boost\":{\"default_rate_x2\":200,\"boundary_boost_x2\":100}}," ++
        "\"tensors\":{\"t\":{\"R\":128,\"C\":128,\"layer_idx\":0,\"rates\":{" ++ base_rate ++ "}}}}";
    const bb_m = try plan.Manifest.parse(a, boundary_boost_json);
    const bb_alloc = try plan.resolveAllocation(a, bb_m, "boost", .{});
    try std.testing.expectEqual(@as(u8, 6), bb_alloc.rates[0]);

    const huge_fixed_json =
        "{\"schema\":\"tfq-profiles-v1\",\"tables\":{\"filename\":\"t.bin\",\"bytes\":9223372036854775807}," ++
        "\"residuals\":[{\"filename\":\"r.bin\",\"bytes\":9223372036854775807}]," ++
        "\"tensors\":{\"t\":{\"R\":128,\"C\":128,\"rates\":{" ++ base_rate ++ "}}}}";
    const hf_m = try plan.Manifest.parse(a, huge_fixed_json);
    try std.testing.expectError(error.InvalidTfq5Manifest, plan.resolveAllocation(a, hf_m, "3.0b", .{}));

    var overflow_rate = edge_m.tensors[0].rates[0];
    overflow_rate.words_byte_off = std.math.maxInt(u64) - 16;
    try std.testing.expectError(error.InvalidTfq5Manifest, plan.planTensorRanges(a, edge_m.tensors[0], overflow_rate, .{}));
}

test "security: TFQ pull refuses malformed repo IDs before any Hub request" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", "http://127.0.0.1:1");
    for ([_][]const u8{ "org/model/../../other", "no-slash", "org/model?x=1" }) |bad_repo| {
        var out: std.Io.Writer.Allocating = .init(a);
        var err_out: std.Io.Writer.Allocating = .init(a);
        const code = try pull_tfq5.run(a, io, &out.writer, &err_out.writer, &env, bad_repo, .{ .profile = "2.0b", .node = .{}, .dir = ".tf-tfq-bad-repo" });
        try std.testing.expectEqual(@as(u8, 2), code);
        try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "not a Hugging Face repo id") != null);
    }
}

test "security: TFQ5 validates Content-Range start on 206 and checks tfq_profiles.json against Hub tree digest" {
    try std.testing.expectEqual(@as(?u64, 0), pull_tfq5.parseContentRangeStart("bytes 0-15/100"));
    try std.testing.expectEqual(@as(?u64, 4096), pull_tfq5.parseContentRangeStart("bytes 4096-8191/16384"));
    try std.testing.expectEqual(@as(?u64, null), pull_tfq5.parseContentRangeStart("bytes */100"));
    try std.testing.expectEqual(@as(?u64, null), pull_tfq5.parseContentRangeStart("bytes 20-10/100"));
    try std.testing.expectEqual(@as(?u64, null), pull_tfq5.parseContentRangeStart("items 0-10/100"));

    const sample = "{\"schema\":\"tfq-profiles-v1\"}";
    var sha256: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sample, &sha256, .{});
    try pull_tfq5.verifyManifestDigest(sample, .{ .path = "tfq_profiles.json", .size = sample.len, .sha256 = sha256 });
    try std.testing.expectError(error.SizeMismatch, pull_tfq5.verifyManifestDigest(sample, .{ .path = "tfq_profiles.json", .size = sample.len + 1, .sha256 = sha256 }));
    var bad_sha = sha256;
    bad_sha[0] ^= 0xff;
    try std.testing.expectError(error.ChecksumMismatch, pull_tfq5.verifyManifestDigest(sample, .{ .path = "tfq_profiles.json", .size = sample.len, .sha256 = bad_sha }));
    try std.testing.expectError(error.HubMissingDigest, pull_tfq5.verifyManifestDigest(sample, .{ .path = "tfq_profiles.json", .size = sample.len }));

    const FakeHub = @import("pull_fake_hub.zig").FakeHub;
    const TestClient = @import("pull_test_client.zig").Client;
    const pull_route = @import("pull_route.zig");
    const TfqHub = struct {
        fake: FakeHub,
        root: []const u8,
        manifest_raw: []const u8,
        manifest_git_hex: [40]u8,
        bad_range: std.atomic.Value(bool) = .init(false),
        tamper_manifest: std.atomic.Value(bool) = .init(false),
        const sha = "6666666666666666666666666666666666666666";

        fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
            const self: *@This() = @fieldParentPtr("fake", fake);
            const line_end = std.mem.indexOf(u8, head, "\r\n") orelse return false;
            var parts = std.mem.tokenizeScalar(u8, head[0..line_end], ' ');
            const method = parts.next() orelse return false;
            const raw = parts.next() orelse return false;
            if (std.mem.eql(u8, raw, "/api/models/Org/Tfq/revision/main")) {
                fake.respond(conn, "{\"sha\":\"" ++ sha ++ "\"}");
                return true;
            }
            if (std.mem.startsWith(u8, raw, "/api/models/Org/Tfq/tree/" ++ sha)) {
                const body = std.fmt.allocPrint(fake.allocator, "[{{\"type\":\"file\",\"path\":\"tfq_profiles.json\",\"size\":{d},\"oid\":\"{s}\"}}]", .{ self.manifest_raw.len, &self.manifest_git_hex }) catch return false;
                defer fake.allocator.free(body);
                fake.respond(conn, body);
                return true;
            }
            const prefix = "/Org/Tfq/resolve/" ++ sha ++ "/";
            if (!std.mem.startsWith(u8, raw, prefix)) return null;
            const rel = raw[prefix.len..];
            if (std.mem.eql(u8, method, "HEAD")) {
                fake.sendAll(conn, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n");
                return true;
            }
            const full_path = std.fs.path.join(fake.allocator, &.{ self.root, rel }) catch return false;
            defer fake.allocator.free(full_path);
            const data = std.Io.Dir.cwd().readFileAlloc(std.testing.io, full_path, fake.allocator, .limited(16 << 20)) catch return false;
            defer fake.allocator.free(data);
            if (std.mem.eql(u8, rel, "tfq_profiles.json") and self.tamper_manifest.load(.acquire)) {
                const copy = fake.allocator.dupe(u8, data) catch return false;
                defer fake.allocator.free(copy);
                copy[copy.len - 1] = ' ';
                fake.respond(conn, copy);
                return true;
            }
            var from: ?u64 = null;
            var last: ?u64 = null;
            var it = std.mem.splitSequence(u8, head[line_end + 2 ..], "\r\n");
            while (it.next()) |h| {
                const colon = std.mem.indexOfScalar(u8, h, ':') orelse continue;
                if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, h[0..colon], " "), "range")) continue;
                const val = std.mem.trim(u8, h[colon + 1 ..], " ");
                if (!std.mem.startsWith(u8, val, "bytes=")) continue;
                const spec = val[6..];
                const dash = std.mem.indexOfScalar(u8, spec, '-') orelse spec.len;
                from = std.fmt.parseInt(u64, spec[0..dash], 10) catch null;
                if (dash + 1 < spec.len) last = std.fmt.parseInt(u64, spec[dash + 1 ..], 10) catch null;
            }
            if (from) |start| {
                const stop = if (last) |e| @min(e + 1, data.len) else data.len;
                const chunk = data[start..stop];
                const reported_start: u64 = if (self.bad_range.load(.acquire) and start > 0) 0 else start;
                const reported_end: u64 = reported_start + chunk.len - 1;
                var hbuf: [256]u8 = undefined;
                const htxt = std.fmt.bufPrint(&hbuf, "HTTP/1.1 206 Partial Content\r\nContent-Length: {d}\r\nContent-Range: bytes {d}-{d}/{d}\r\nConnection: keep-alive\r\n\r\n", .{ chunk.len, reported_start, reported_end, data.len }) catch return false;
                fake.sendAll(conn, htxt);
                fake.sendAll(conn, chunk);
                return true;
            }
            fake.respond(conn, data);
            return true;
        }
    };

    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();
    var fx = try buildFixtureRepo(a, io);
    defer fx.deinit();
    const manifest_raw = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ fx.root, "tfq_profiles.json" }), a, .limited(4 << 20));
    var git = std.crypto.hash.Sha1.init(.{});
    var ghdr: [32]u8 = undefined;
    git.update(try std.fmt.bufPrint(&ghdr, "blob {d}\x00", .{manifest_raw.len}));
    git.update(manifest_raw);

    var srv: TfqHub = .{ .fake = FakeHub.open() catch return error.SkipZigTest, .root = fx.root, .manifest_raw = manifest_raw, .manifest_git_hex = std.fmt.bytesToHex(git.finalResult(), .lower) };
    srv.fake.route = TfqHub.route;
    srv.fake.start();
    defer srv.fake.stopServer();
    pull_route.reset(io);
    try pull_route.configure(a, null);
    const ep = try srv.fake.endpoint(a);
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", ep);

    // 1. Mismatched Content-Range start on HTTP 206 must fail with RangeUnsupported.
    srv.bad_range.store(true, .release);
    var out1: std.Io.Writer.Allocating = .init(a);
    var err1: std.Io.Writer.Allocating = .init(a);
    const c1 = try pull_tfq5.run(a, io, &out1.writer, &err1.writer, &env, "Org/Tfq", .{ .profile = "2.0b", .dir = try std.fs.path.join(a, &.{ fx.root, "out_range_bad" }) });
    try std.testing.expectEqual(@as(u8, 1), c1);
    try std.testing.expect(std.mem.indexOf(u8, err1.written(), "RangeUnsupported") != null);

    // 2. Tampered tfq_profiles.json against Hub tree git_sha1 must fail with ChecksumMismatch.
    srv.bad_range.store(false, .release);
    srv.tamper_manifest.store(true, .release);
    var out2: std.Io.Writer.Allocating = .init(a);
    var err2: std.Io.Writer.Allocating = .init(a);
    const c2 = try pull_tfq5.run(a, io, &out2.writer, &err2.writer, &env, "Org/Tfq", .{ .profile = "2.0b", .dir = try std.fs.path.join(a, &.{ fx.root, "out_digest_bad" }) });
    try std.testing.expectEqual(@as(u8, 1), c2);
    try std.testing.expect(std.mem.indexOf(u8, err2.written(), "ChecksumMismatch") != null);

    // 3. Matching manifest digest and Content-Range succeed cleanly.
    srv.tamper_manifest.store(false, .release);
    var out3: std.Io.Writer.Allocating = .init(a);
    var err3: std.Io.Writer.Allocating = .init(a);
    const c3 = try pull_tfq5.run(a, io, &out3.writer, &err3.writer, &env, "Org/Tfq", .{ .profile = "2.0b", .dir = try std.fs.path.join(a, &.{ fx.root, "out_http_ok" }) });
    try std.testing.expectEqual(@as(u8, 0), c3);
}

test {
    _ = @import("pull_tfq5_hash_test.zig");
}
