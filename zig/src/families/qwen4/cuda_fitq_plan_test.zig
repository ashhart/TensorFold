//! Host verification for Qwen4 CUDA FITQ 1.0 planner, SM 8.0-12.1 bounds, residency budgets, and oracle parity.
const std = @import("std");
const C = @import("cuda");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const ngram = @import("hybrid_ngram");
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const contract = @import("cuda_fitq_contract.zig");
const storage = @import("cuda_fitq_storage.zig");
const loader = @import("cuda_fitq_reader.zig");
const fixture = @import("cuda_fitq_fixture.zig");
const plan_mod = @import("cuda_fitq_plan.zig");
const oracle_mod = @import("cuda_fitq_oracle.zig");

const t = std.testing;
const P = plan_mod.Planner(C);
const O = oracle_mod.Oracle(C);
const DeviceProfile = plan_mod.DeviceProfile;

fn rndWord(seed: u64, i: u64) u32 {
    var x = seed *% 0x9E3779B97F4A7C15 +% i *% 0xBF58476D1CE4E5B9 +% 1;
    x ^= x >> 31;
    x *%= 0x94D049BB133111EB;
    x ^= x >> 29;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 32;
    return @truncate(x);
}

fn nativeConfig(a: std.mem.Allocator, moe: bool) !cfg.Config {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/native-dense.json"), &p);
    c.hidden = 512;
    c.vocab = 64;
    c.intermediate = 128;
    c.lowrank = 32;
    c.ple_dim = 16;
    if (moe) {
        c.experts = 256;
        c.top_k = 8;
    }
    return c;
}

fn richScales(a: std.mem.Allocator, n: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, n * 2);
    for (0..n) |i| {
        const u = rndWord(seed, i);
        const sign: u16 = @truncate((u & 1) << 15);
        const exp: u16 = @intCast(11 + ((u >> 1) % 5));
        const mant: u16 = @truncate((u >> 8) & 0x3FF);
        std.mem.writeInt(u16, out[2 * i ..][0..2], sign | (exp << 10) | mant, .little);
    }
    return out;
}

fn richFill(a: std.mem.Allocator, len: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, len);
    var i: usize = 0;
    while (i < len) : (i += 1) out[i] = @truncate(rndWord(seed, i >> 2) >> @intCast(8 * (i & 3)));
    return out;
}

fn addRichSigns(f: *fq.fixture.Fixture, name: []const u8, n: usize, block: usize, seed: u64) !void {
    const words = (n + 31) / 32;
    const bits = try f.a.alloc(u8, words * 4);
    for (0..words) |w| {
        var val = rndWord(seed, w);
        if (w + 1 == words and n % 32 != 0) val &= (@as(u32, 1) << @intCast(n % 32)) - 1;
        std.mem.writeInt(u32, bits[4 * w ..][0..4], val, .little);
    }
    try f.add(name, "signs", &.{n}, &.{
        .{ .key = "n", .text = try std.fmt.allocPrint(f.a, "{d}", .{n}) },
        .{ .key = "block", .text = try std.fmt.allocPrint(f.a, "{d}", .{block}) },
    }, &.{.{ .name = "bits", .bytes = bits }});
}

fn addRichMatrix(f: *fq.fixture.Fixture, name: []const u8, cd: ?fq.Code, n: usize, k: usize, rot_in: usize, rot_out: usize, sign_in: ?[]const u8, seed: u64) !void {
    const a = f.a;
    const ri = try std.fmt.allocPrint(a, "{d}", .{rot_in});
    const ro = try std.fmt.allocPrint(a, "{d}", .{rot_out});
    const sn = if (sign_in) |s| try std.fmt.allocPrint(a, "\"{s}\"", .{s}) else "null";
    const srow = try richScales(a, n, seed + 17);
    var fields: std.ArrayList(fq.fixture.Field) = .empty;
    try fields.appendSlice(a, &.{ .{ .key = "rot_in", .text = ri }, .{ .key = "rot_out", .text = ro }, .{ .key = "sign_in", .text = sn } });
    var parts: std.ArrayList(fq.fixture.Part) = .empty;
    if (rot_out > 1) {
        const ow = (n + 31) / 32;
        const ob = try a.alloc(u8, ow * 4);
        for (0..ow) |w| {
            var val = rndWord(seed + 31, w);
            if (w + 1 == ow and n % 32 != 0) val &= (@as(u32, 1) << @intCast(n % 32)) - 1;
            std.mem.writeInt(u32, ob[4 * w ..][0..4], val, .little);
        }
        try parts.append(a, .{ .name = "out_signs", .bytes = ob });
    }
    try parts.append(a, .{ .name = "s_row", .bytes = srow });
    if (cd) |code| {
        const spec = code.spec();
        const centre = if (@mod(spec.centre256, 256) == 0)
            try std.fmt.allocPrint(a, "{d}.0", .{@divExact(spec.centre256, 256)})
        else
            try std.fmt.allocPrint(a, "{d}", .{@as(f64, @floatFromInt(spec.centre256)) / 256});
        try fields.appendSlice(a, &.{
            .{ .key = "code", .text = try std.fmt.allocPrint(a, "\"{s}\"", .{code.name()}) },
            .{ .key = "effort", .text = "\"1x\"" },
            .{ .key = "unit", .text = "0.125" },
            .{ .key = "centre", .text = centre },
            .{ .key = "L", .text = try std.fmt.allocPrint(a, "{d}", .{spec.L}) },
            .{ .key = "kS", .text = try std.fmt.allocPrint(a, "{d}", .{spec.kS}) },
            .{ .key = "V", .text = "4" },
        });
        try parts.append(a, .{ .name = "streams", .bytes = try richFill(a, n / 16 * (k / 16) * spec.W * 4, seed) });
        try f.add(name, "packed", &.{ n, k }, fields.items, parts.items);
    } else {
        try parts.append(a, .{ .name = "u8", .bytes = try richFill(a, n * k, seed) });
        try f.add(name, "plain8", &.{ n, k }, fields.items, parts.items);
    }
}

fn buildFullModel(a: std.mem.Allocator, c: *const cfg.Config, split: bool, mixed: bool) !fq.fixture.Fixture {
    var f: fq.fixture.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "activation_route", .text = "\"a8\"" });
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"model.embed_tokens.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"}" });
    const FullSink = struct {
        f: *fq.fixture.Fixture,
        c: *const cfg.Config,
        idx: usize = 0,
        pub fn take(s: *@This(), stem: []const u8, w: schema.Want) !void {
            const alloc = s.f.a;
            const is_mat = w.role == .matrix or w.role == .embedding;
            const name = if (is_mat) try std.fmt.allocPrint(alloc, "{s}.weight", .{stem}) else try alloc.dupe(u8, stem);
            if (w.role == .matrix and w.shape.dims[0] % 16 == 0 and w.shape.dims[1] % 16 == 0) {
                const codes = [_]?fq.Code{ .t3p5, .t4, .t5, null };
                const cd = codes[s.idx % codes.len];
                s.idx += 1;
                return addRichMatrix(s.f, name, cd, w.shape.dims[0], w.shape.dims[1], 1, 1, null, 100 + s.idx);
            }
            var count: usize = 1;
            for (w.shape.dims[0..w.shape.rank]) |d| count *= d;
            if (w.role == .integer_vector) {
                const bytes = try alloc.alloc(u8, count * 8);
                var prime: u64 = s.c.ngram_vocab - 1;
                var offset: i64 = 0;
                for (0..count) |i| {
                    prime = try ngram.nextPrime(prime);
                    const val: i64 = if (std.mem.endsWith(u8, stem, "layer_multipliers"))
                        try ngram.multiplier(s.c.seed, 0, i, s.c.vocab)
                    else if (std.mem.endsWith(u8, stem, "ngram_heads_offsets")) offset else @intCast(prime);
                    std.mem.writeInt(i64, bytes[8 * i ..][0..8], val, .little);
                    offset += @as(i64, @intCast(prime));
                }
                return s.f.add(name, "exact", w.shape.dims[0..w.shape.rank], &.{.{ .key = "dtype", .text = "\"I64\"" }}, &.{.{ .name = "data", .bytes = bytes }});
            }
            if (w.role == .fp8_table) {
                const bytes = try alloc.alloc(u8, count);
                @memset(bytes, 0x38);
                return s.f.add(name, "exact", w.shape.dims[0..w.shape.rank], &.{.{ .key = "dtype", .text = "\"F8_E4M3\"" }}, &.{.{ .name = "data", .bytes = bytes }});
            }
            const bytes = try alloc.alloc(u8, count * 2);
            @memset(bytes, 0);
            if (w.role == .table_scale) std.mem.writeInt(u16, bytes[0..2], 0x3F00, .little);
            try s.f.add(name, "exact", w.shape.dims[0..w.shape.rank], &.{.{ .key = "dtype", .text = "\"BF16\"" }}, &.{.{ .name = "data", .bytes = bytes }});
        }
    };
    var sink: FullSink = .{ .f = &f, .c = c };
    var p: cfg.Problem = .{};
    try schema.walkPacked(c, .causal, .scaled_fp8, &sink, &p);
    if (c.experts > 0) {
        try addRichSigns(&f, "s.gu", c.hidden, 512, 701);
        try addRichSigns(&f, "s.down", c.intermediate, 128, 709);
        for (0..c.layers) |layer| for (0..c.experts) |id| {
            const gu: ?fq.Code = if (!mixed) .t3p5 else switch (id % 3) {
                0 => .t3p5,
                1 => .t4,
                else => null,
            };
            const dn: ?fq.Code = if (!mixed) .t4 else switch (id % 3) {
                0 => null,
                1 => .t3p5,
                else => .t4,
            };
            const pre = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{d}", .{ layer, id });
            const sd = 1000 + layer * 1024 + id * 4;
            if (split) {
                try addRichMatrix(&f, try std.fmt.allocPrint(a, "{s}.gate_proj.weight", .{pre}), gu, c.intermediate, c.hidden, 512, 1, "s.gu", sd);
                try addRichMatrix(&f, try std.fmt.allocPrint(a, "{s}.up_proj.weight", .{pre}), gu, c.intermediate, c.hidden, 512, 1, "s.gu", sd + 1);
            } else try addRichMatrix(&f, try std.fmt.allocPrint(a, "{s}.gate_up_proj.weight", .{pre}), gu, 2 * c.intermediate, c.hidden, 512, 1, "s.gu", sd);
            try addRichMatrix(&f, try std.fmt.allocPrint(a, "{s}.down_proj.weight", .{pre}), dn, c.hidden, c.intermediate, 128, 1, "s.down", sd + 2);
        };
    }
    return f;
}

test "Qwen4 CUDA FITQ: plan validates full dense GDN QSA shared-expert PLE and routed MoE descriptors" {
    var budgets: [2]plan_mod.ResidencyBudget = undefined;
    var sp_plans: [2]storage.Plan = undefined;
    for ([_]bool{ false, true }, 0..) |split, si| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var c = try nativeConfig(a, true);
        defer c.deinit();
        var f = try buildFullModel(a, &c, split, true);
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try fixture.write(tmp, &f, .{});
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        var p: cfg.Problem = .{};
        var r = try loader.open(t.allocator, t.io, dir, &c, &p);
        defer r.close();
        const inv = try contract.inventory(t.allocator, r.checkpoint.fitq.?, &c, r.namespace, r.header, &p);
        defer contract.freeInventory(t.allocator, inv);
        const dev = DeviceProfile.sm120_32gib();
        var mp = try P.build(t.allocator, r.checkpoint.fitq.?, inv, &c, dev, .{ .context = 32 });
        defer mp.deinit();
        try mp.budget.admit(dev);
        try t.expectEqual(plan_mod.PrefillRoute.compact_66k, mp.prefill_route);
        try t.expectEqual(@as(usize, 2), mp.moe_layers.len);
        try t.expect(mp.dense.len >= 12);
        var saw_gdn = false;
        var saw_qsa = false;
        var saw_shared = false;
        var saw_ple = false;
        for (mp.dense) |d| {
            try t.expectEqual(@as(usize, 0), d.layout.weight % 256);
            try t.expectEqual(@as(usize, 144), @sizeOf(@TypeOf(d.seg)));
            try t.expectEqual(d.code.hasVsum(), d.has_vsum);
            try t.expectEqual(C.fitq.host.scale(d.matrix.unit, d.matrix.rot_in, d.matrix.rot_out), d.seg.g);
            if (std.mem.indexOf(u8, d.name, ".linear_attn.") != null) saw_gdn = true;
            if (std.mem.indexOf(u8, d.name, ".self_attn.indexer.") != null) saw_qsa = true;
            if (std.mem.indexOf(u8, d.name, ".mlp.shared_expert.") != null) saw_shared = true;
            if (std.mem.indexOf(u8, d.name, ".ple.") != null) saw_ple = true;
        }
        try t.expect(saw_gdn and saw_qsa and saw_shared and saw_ple);
        for (mp.moe_layers, 0..) |ml, li| {
            try t.expectEqual(li, ml.layer);
            try t.expectEqual(@as(u32, 256), ml.experts);
            try t.expectEqual(@as(u8, 3), ml.gu_groups);
            try t.expectEqual(@as(u8, 3), ml.dn_groups);
            try t.expect(ml.mixed);
            try t.expectEqual(split, ml.split_gate_up);
            try t.expectEqual(@as(usize, 16), ml.decode_tile);
            try t.expectEqual(@as(u32, 512), ml.gu_rot_in);
            try t.expectEqual(@as(u32, 128), ml.dn_rot_in);
        }
        try t.expect(mp.budget.vram_peak >= mp.budget.vram_steady);
        try t.expect(mp.budget.host_lookup_tables > 0);
        budgets[si] = mp.budget;
        sp_plans[si] = mp.storage_plan;
    }
    try t.expectEqualDeep(sp_plans[0], sp_plans[1]);
    try t.expectEqual(budgets[0].vram_peak, budgets[1].vram_peak);
}

test "Qwen4 CUDA FITQ: SM 8.0 to 12.1 capability, shared-memory routes, and tile caps" {
    var bad = DeviceProfile.sm89_24gib();
    bad.sm_major = 7;
    bad.sm_minor = 5;
    try t.expectError(error.FitqPromptNeedsSm80, P.validateDevice(bad));
    bad = DeviceProfile.sm121_128gib();
    bad.sm_minor = 2;
    try t.expectError(error.FitqShape, P.validateDevice(bad));
    bad = DeviceProfile.sm89_24gib();
    bad.sms = 0;
    try t.expectError(error.FitqShape, P.validateDevice(bad));
    bad = DeviceProfile.sm89_24gib();
    bad.smem_optin = C.fitq.host.prompt_quarter_shared - 1;
    try t.expectError(error.FitqShape, P.validateDevice(bad));
    bad = DeviceProfile.sm89_24gib();
    bad.vram_bytes = 0;
    try t.expectError(error.FitqShape, P.validateDevice(bad));

    try t.expectEqual(plan_mod.PrefillRoute.prompt_144k, try P.selectPrefillRoute(DeviceProfile.sm80_80gib()));
    try t.expectEqual(plan_mod.PrefillRoute.prompt_144k, try P.selectPrefillRoute(DeviceProfile.sm90_80gib()));
    try t.expectEqual(plan_mod.PrefillRoute.compact_66k, try P.selectPrefillRoute(DeviceProfile.sm89_24gib()));
    try t.expectEqual(plan_mod.PrefillRoute.compact_66k, try P.selectPrefillRoute(DeviceProfile.sm120_32gib()));
    try t.expectEqual(plan_mod.PrefillRoute.compact_66k, try P.selectPrefillRoute(DeviceProfile.sm121_128gib()));
    var tight = DeviceProfile.sm89_24gib();
    tight.smem_optin = C.fitq.host.prompt_quarter_shared;
    try t.expectEqual(plan_mod.PrefillRoute.quarter_48k, try P.selectPrefillRoute(tight));

    try t.expectEqual(@as(usize, C.fitq.moe.item_tile), C.fitq.moe.capTileForSmem(C.fitq.moe.item_tile, DeviceProfile.sm80_80gib().smem_optin));
    try t.expectEqual(@as(usize, C.fitq.moe.prompt_tile), C.fitq.moe.capTileForSmem(C.fitq.moe.item_tile, DeviceProfile.sm120_32gib().smem_optin));
    try t.expectEqual(@as(usize, C.fitq.moe.quarter_tile), C.fitq.moe.capTileForSmem(C.fitq.moe.prompt_tile, tight.smem_optin));

    for ([_]struct { rot: u32, k: u32 }{
        .{ .rot = 1, .k = 512 },
        .{ .rot = 128, .k = 512 },
        .{ .rot = 256, .k = 2048 },
        .{ .rot = 512, .k = 2048 },
        .{ .rot = 2048, .k = 2048 },
        .{ .rot = 4096, .k = 4096 },
        .{ .rot = 8192, .k = 8192 },
    }) |cs| {
        const route = try P.checkProducerSmem(DeviceProfile.sm120_32gib(), cs.rot, cs.k, 1);
        try t.expect(route.threads > 0);
    }
    const sp_route = try P.checkProducerSmem(DeviceProfile.sm120_32gib(), 2048, 6144, 4);
    try t.expect(sp_route.spread);
    try t.expectEqual(@as(u32, 8), sp_route.per_thread);
    try t.expectEqual(@as(u32, 256), sp_route.threads);
    try t.expectEqual(@as(u32, 8192), sp_route.dynamic_smem);
    const moe_no_spread = try P.checkProducerSmemOpts(DeviceProfile.sm120_32gib(), 2048, 6144, 4, false);
    try t.expect(!moe_no_spread.spread);
    try t.expectEqual(@as(u32, 768), moe_no_spread.threads);
    const pre_no_spread = try P.checkProducerSmem(DeviceProfile.sm120_32gib(), 2048, 6144, 17);
    try t.expect(!pre_no_spread.spread);
    try t.expectEqual(@as(u32, 768), pre_no_spread.threads);
    var smem48 = DeviceProfile.sm89_24gib();
    smem48.smem_optin = C.fitq.host.prompt_quarter_shared;
    smem48.rot_static_max = 4096;
    try t.expectError(error.FitqShape, P.checkProducerSmem(smem48, 2048, 16384, 1));
    var tiny_smem = DeviceProfile.sm89_24gib();
    tiny_smem.smem_optin = C.fitq.host.prompt_quarter_shared;
    tiny_smem.rot_static_max = C.fitq.host.prompt_quarter_shared - 1024;
    try t.expectError(error.FitqShape, P.checkProducerSmem(tiny_smem, 8192, 8192, 1));
}

test "Qwen4 CUDA FITQ: Qwen4-35B-A3B mixed t3p5/plain8 fits 24, 32, and 128 GiB VRAM and refuses under 16 GiB" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(arena.allocator(), @embedFile("fixtures/tfq-ultra-config.json"), &p);
    defer c.deinit();

    const spec: P.ProfileSpec = .{
        .ns = .conditional,
        .packed_ple = .scaled_fp8,
        .dense_code = .plain8,
        .head_code = .plain8,
        .expert_gu_code = .t3p5,
        .expert_down_code = .t3p5,
        .dense_rot_in = 1,
        .expert_gu_rot_in = 512,
        .expert_down_rot_in = 128,
        .embed_int8row = true,
    };
    const opts: plan_mod.BudgetOptions = .{ .context = 4096, .window = 16, .streams = 1 };

    const dev16 = DeviceProfile.sm86_16gib();
    const b16 = try P.estimateProfile(&c, spec, dev16, opts);
    try t.expect(b16.fitq_weights_buf > (@as(u64, 14) << 30) and b16.fitq_weights_buf < (@as(u64, 17) << 30));
    try t.expect(b16.vram_peak > (@as(u64, 16) << 30) and b16.vram_peak < (@as(u64, 21) << 30));
    try t.expect(b16.host_lookup_tables > (@as(u64, 1) << 30));
    try t.expectError(error.Qwen4PathDoesNotFit, b16.admit(dev16));
    var dev12 = dev16;
    dev12.vram_bytes = 12 << 30;
    try t.expectError(error.Qwen4PathDoesNotFit, b16.admit(dev12));

    const dev24 = DeviceProfile.sm89_24gib();
    const b24 = try P.estimateProfile(&c, spec, dev24, opts);
    try b24.admit(dev24);

    const dev32 = DeviceProfile.sm120_32gib();
    const b32 = try P.estimateProfile(&c, spec, dev32, opts);
    try b32.admit(dev32);

    const dev128 = DeviceProfile.sm121_128gib();
    const b128 = try P.estimateProfile(&c, spec, dev128, opts);
    try t.expect(b128.unified_memory);
    try t.expectEqual(b128.vram_peak + b128.host_lookup_tables, b128.unified_peak);
    try b128.admit(dev128);

    var low_host = dev32;
    low_host.host_ram_bytes = 1 << 30;
    try t.expectError(error.Qwen4PathDoesNotFit, b32.admit(low_host));
}

test "Qwen4 CUDA FITQ: oracle bit-exact parity across all eight codes, rotations, and fused vs split MoE" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: fq.fixture.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"w\",\"experts\":\"e\",\"head\":\"w\",\"layers\":\"model.layers.\"}" });
    try addRichSigns(&f, "s.in128", 128, 128, 41);
    try addRichSigns(&f, "s.in256", 256, 256, 43);
    for (std.enums.values(C.fitq.Code), 0..) |code, ci| {
        if (!code.isV1()) continue;
        const name = try std.fmt.allocPrint(a, "u.{s}", .{@tagName(code)});
        const cd = if (code == .plain8) null else fq.Code.parse(@tagName(code)).?;
        try addRichMatrix(&f, name, cd, 32, 128, 1, 1, null, 200 + ci);
    }
    try addRichMatrix(&f, "rot.t3p5", .t3p5, 128, 256, 256, 128, "s.in256", 301);
    try addRichMatrix(&f, "rot.plain8", null, 128, 128, 128, 128, "s.in128", 302);
    const gate_streams = try richFill(a, (128 / 16) * (256 / 16) * @as(usize, fq.Code.t3p5.spec().W) * 4, 501);
    const up_streams = try richFill(a, (128 / 16) * (256 / 16) * @as(usize, fq.Code.t3p5.spec().W) * 4, 502);
    const gate_scales = try richScales(a, 128, 503);
    const up_scales = try richScales(a, 128, 504);
    const fused_streams = try std.mem.concat(a, u8, &.{ gate_streams, up_streams });
    const fused_scales = try std.mem.concat(a, u8, &.{ gate_scales, up_scales });
    const gu_fields = [_]fq.fixture.Field{
        .{ .key = "rot_in", .text = "256" },    .{ .key = "rot_out", .text = "1" },     .{ .key = "sign_in", .text = "\"s.in256\"" },
        .{ .key = "code", .text = "\"t3p5\"" }, .{ .key = "effort", .text = "\"1x\"" }, .{ .key = "unit", .text = "0.125" },
        .{ .key = "centre", .text = "21.0" },   .{ .key = "L", .text = "24" },          .{ .key = "kS", .text = "14" },
        .{ .key = "V", .text = "4" },
    };
    try f.add("e.gate", "packed", &.{ 128, 256 }, &gu_fields, &.{ .{ .name = "s_row", .bytes = gate_scales }, .{ .name = "streams", .bytes = gate_streams } });
    try f.add("e.up", "packed", &.{ 128, 256 }, &gu_fields, &.{ .{ .name = "s_row", .bytes = up_scales }, .{ .name = "streams", .bytes = up_streams } });
    try f.add("e.gu", "packed", &.{ 256, 256 }, &gu_fields, &.{ .{ .name = "s_row", .bytes = fused_scales }, .{ .name = "streams", .bytes = fused_streams } });
    try addRichMatrix(&f, "e.down", .t4, 256, 128, 128, 1, "s.in128", 505);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp, &f, .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var ck = try core.checkpoint.fitq_model.open(t.allocator, t.io, dir);
    defer ck.close();
    const index = ck.fitq.?;

    var x128: [128]u16 = undefined;
    for (&x128, 0..) |*v, i| v.* = oracle_mod.f2bf(@as(f32, @floatFromInt(@as(i32, @intCast(rndWord(901, i) % 129)) - 64)) * 0.03125);
    var out32: [32]u16 = undefined;
    var ref32: [32]f64 = undefined;
    for (std.enums.values(C.fitq.Code)) |code| {
        if (!code.isV1()) continue;
        const name = try std.fmt.allocPrint(a, "u.{s}", .{@tagName(code)});
        const rec = index.find(name).?;
        try O.evalRecord(t.allocator, index, rec, &x128, 1, &out32);
        try O.evalDirectFp32(t.allocator, rec, &x128, &ref32);
        for (out32, ref32) |got, want| {
            try t.expectEqual(oracle_mod.f2bf(@floatCast(want)), got);
        }
    }

    var x256: [2 * 256]u16 = undefined;
    for (&x256, 0..) |*v, i| v.* = oracle_mod.f2bf(@as(f32, @floatFromInt(@as(i32, @intCast(rndWord(907, i) % 129)) - 64)) * 0.03125);
    const fused_exp: contract.Expert = .{ .gu = .{ .first = index.find("e.gu").? }, .down = .{ .first = index.find("e.down").? } };
    const split_exp: contract.Expert = .{ .gu = .{ .first = index.find("e.gate").?, .second = index.find("e.up").? }, .down = .{ .first = index.find("e.down").? } };
    var y_fused: [2 * 256]u16 = undefined;
    var y_split: [2 * 256]u16 = undefined;
    try O.evalMoeExpert(t.allocator, index, fused_exp, &x256, 2, &y_fused);
    try O.evalMoeExpert(t.allocator, index, split_exp, &x256, 2, &y_split);
    try t.expectEqualSlices(u16, &y_fused, &y_split);

    var nan_in: [256]u16 = x256[0..256].*;
    nan_in[5] = 0x7FC0;
    var rot_out: [128]u16 = undefined;
    try O.evalRecord(t.allocator, index, index.find("rot.t3p5").?, &nan_in, 1, &rot_out);
    for (rot_out) |bits| try t.expect(std.math.isNan(oracle_mod.bf2f(bits)));
}

test "Qwen4 CUDA FITQ: fail-closed validation rejects bad scales, units, pad bits, rotations, and u64 overflow" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: fq.fixture.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"w\",\"experts\":\"e\",\"head\":\"w\",\"layers\":\"model.layers.\"}" });
    try addRichSigns(&f, "s.48", 48, 16, 11);
    try addRichMatrix(&f, "m", .t4, 48, 48, 16, 16, "s.48", 13);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp, &f, .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var ck = try core.checkpoint.fitq_model.open(t.allocator, t.io, dir);
    defer ck.close();
    const index = ck.fitq.?;
    const base = index.find("m").?;
    const dev = DeviceProfile.sm120_32gib();
    _ = try P.validateRecord(index, base, 48, 48, dev);

    for ([_]u16{ 0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00 }) |bad_s| {
        const sc = try a.dupe(u8, base.parts.s_row);
        std.mem.writeInt(u16, sc[0..2], bad_s, .little);
        var bad = base.*;
        bad.parts.s_row = sc;
        try t.expectError(error.BadRowScale, P.validateRecord(index, &bad, 48, 48, dev));
    }
    for ([_]f64{ 0.0, -0.125, std.math.nan(f64), std.math.inf(f64), 0.1 }) |bad_u| {
        var bad = base.*;
        bad.unit = bad_u;
        try t.expectError(error.BadUnit, P.validateRecord(index, &bad, 48, 48, dev));
    }
    {
        const ob = try a.dupe(u8, base.parts.out_signs);
        std.mem.writeInt(u32, ob[4..8], 0x0001_0000, .little);
        var bad = base.*;
        bad.parts.out_signs = ob;
        try t.expectError(error.BadSignBits, P.validateRecord(index, &bad, 48, 48, dev));
    }
    {
        var bad = base.*;
        bad.rot_out = 1;
        try t.expectError(error.FitqShape, P.validateRecord(index, &bad, 48, 48, dev));
    }
    for ([_]usize{ 0, 3, 32, 16384 }) |bad_rot| {
        var bad = base.*;
        bad.rot_in = bad_rot;
        try t.expectError(error.FitqShape, P.validateRecord(index, &bad, 48, 48, dev));
    }
    {
        var bad = base.*;
        bad.parts.streams = base.parts.streams[0 .. base.parts.streams.len - 4];
        try t.expectError(error.FitqMissingPart, P.validateRecord(index, &bad, 48, 48, dev));
    }
    {
        const max64 = std.math.maxInt(u64);
        try t.expectError(error.Overflow, plan_mod.add64(max64, 1));
        try t.expectError(error.Overflow, plan_mod.mul64(max64, 2));
        try t.expectError(error.Overflow, plan_mod.alignUp64(max64 - 10, 256));
        try t.expectError(error.FitqShape, plan_mod.alignUp64(16, 3));
        var ov: plan_mod.ResidencyBudget = .{ .fitq_weights_buf = max64, .dense_work = 1 };
        try t.expectError(error.Overflow, ov.finalize(false));
    }
}

test "Qwen4 CUDA FITQ: checkAllAllocationFailures leaves zero leaks across inventory, planner, and oracle" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try nativeConfig(a, false);
    defer c.deinit();
    var f = try buildFullModel(a, &c, false, false);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp, &f, .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    var r = try loader.open(t.allocator, t.io, dir, &c, &p);
    defer r.close();
    const dev = DeviceProfile.sm120_32gib();

    const inv = try contract.inventory(t.allocator, r.checkpoint.fitq.?, &c, r.namespace, r.header, &p);
    defer contract.freeInventory(t.allocator, inv);

    const PlanCtx = struct {
        index: fq.Index,
        inv: contract.Inventory,
        c: *const cfg.Config,
        dev: DeviceProfile,
        fn run(alloc: std.mem.Allocator, ctx: @This()) !void {
            var mp = try P.build(alloc, ctx.index, ctx.inv, ctx.c, ctx.dev, .{ .context = 32 });
            defer mp.deinit();
            try mp.budget.admit(ctx.dev);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, PlanCtx.run, .{PlanCtx{ .index = r.checkpoint.fitq.?, .inv = inv, .c = &c, .dev = dev }});

    const lm_head = r.checkpoint.fitq.?.find("lm_head.weight").?;
    var x_in: [512]u16 = @splat(0x3C00);
    var y_out: [64]u16 = undefined;
    const OracleCtx = struct {
        index: fq.Index,
        rec: *const contract.Record,
        in_buf: []const u16,
        out_buf: []u16,
        fn run(alloc: std.mem.Allocator, ctx: @This()) !void {
            try O.evalRecord(alloc, ctx.index, ctx.rec, ctx.in_buf, 1, ctx.out_buf);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, OracleCtx.run, .{OracleCtx{ .index = r.checkpoint.fitq.?, .rec = lm_head, .in_buf = &x_in, .out_buf = &y_out }});
}

test "Qwen4 CUDA FITQ: MoE verify_upto and tok16_eligible match fitq_moe_rules" {
    try t.expectEqual(@as(u32, 448), P.verifyRowsForCode(.t3p5, 2048));
    try t.expectEqual(@as(u32, 512), P.verifyRowsForCode(.t2, 2048));
    try t.expectEqual(@as(u32, 256), P.verifyRowsForCode(.t6, 2048));
    try t.expectEqual(@as(u32, 128), P.verifyRowsForCode(.plain8, 2048));
    try t.expectEqual(@as(u32, 128), P.verifyRowsForCode(.t3p5, 4096));
    try t.expect(!P.tok16Eligible(4, 8, 256, false, 512, 128));
    try t.expect(P.tok16Eligible(5, 8, 256, false, 512, 128));
    try t.expect(P.tok16Eligible(4, 8, 256, false, 256, 128));
    try t.expect(P.tok16Eligible(320, 8, 256, false, 512, 128));
    try t.expect(!P.tok16Eligible(321, 8, 256, false, 512, 128));
    try t.expect(!P.tok16Eligible(8, 8, 256, true, 512, 128));

    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try nativeConfig(a, true);
    defer c.deinit();
    var f = try buildFullModel(a, &c, false, false);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp, &f, .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    var r = try loader.open(t.allocator, t.io, dir, &c, &p);
    defer r.close();
    const inv = try contract.inventory(t.allocator, r.checkpoint.fitq.?, &c, r.namespace, r.header, &p);
    defer contract.freeInventory(t.allocator, inv);
    const dev = DeviceProfile.sm120_32gib();

    var mp4 = try P.build(t.allocator, r.checkpoint.fitq.?, inv, &c, dev, .{ .context = 32, .window = 4 });
    defer mp4.deinit();
    try t.expectEqual(@as(u32, 448), mp4.moe_layers[0].verify_upto);
    try t.expect(!mp4.moe_layers[0].tok16_eligible);
    try t.expect(!mp4.moe_layers[0].gu_producer.spread and !mp4.moe_layers[0].dn_producer.spread);

    var mp8 = try P.build(t.allocator, r.checkpoint.fitq.?, inv, &c, dev, .{ .context = 32, .window = 8 });
    defer mp8.deinit();
    try t.expectEqual(@as(u32, 448), mp8.moe_layers[0].verify_upto);
    try t.expect(mp8.moe_layers[0].tok16_eligible);
}
