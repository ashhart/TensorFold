//! Synthetic Qwen4 FITQ 1.0 dense, GDN, indexed-attention, MoE, shared-expert and PLE fixtures.
const std = @import("std");
const core = @import("core");
const fitq_plan = @import("fitq_plan");
const fq = core.checkpoint.fitq_model.format;
const fixture = fq.fixture;
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const ngram = @import("hybrid_ngram");

pub const Options = struct {
    dense_code: ?fq.Code = .t4,
    head_code: ?fq.Code = null,
    gu_code: ?fq.Code = .t3p5,
    down_code: ?fq.Code = .t4,
    dense_rot_in: usize = 128,
    dense_rot_out: usize = 1,
    moe_gu_rot_in: usize = 512,
    moe_gu_rot_out: usize = 1,
    moe_down_rot_in: usize = 128,
    moe_down_rot_out: usize = 1,
    split_experts: bool = false,
    short_aliases: bool = false,
    int8_embed: bool = false,
    int8_ple: bool = false,
};

pub fn denseConfig(a: std.mem.Allocator) !cfg.Config {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    c.layers = 2;
    c.hidden = 256;
    c.vocab = 128;
    c.intermediate = 256;
    c.streams = 4;
    c.lowrank = 128;
    c.heads = 4;
    c.kv_heads = 2;
    c.head_dim = 64;
    c.rotary = 32;
    c.key_heads = 2;
    c.value_heads = 16;
    c.key_dim = 32;
    c.value_dim = 32;
    c.index_heads = 3;
    c.index_dim = 32;
    c.kinds[0] = .linear_attention;
    c.kinds[1] = .indexed_attention;
    c.ple = @splat(false);
    c.ple[0] = true;
    c.ple_count = 1;
    c.ple_dim = 128;
    c.ngram = 3;
    c.ngram_heads = 2;
    c.ngram_vocab = 17;
    c.ngram_parts = 2;
    c.ngram_divisor = 8;
    return c;
}

pub fn moeConfig(a: std.mem.Allocator, experts: usize, top_k: usize) !cfg.Config {
    var c = try denseConfig(a);
    c.hidden = 512;
    c.intermediate = 128;
    c.experts = experts;
    c.top_k = top_k;
    return c;
}

pub fn fillBytes(a: std.mem.Allocator, n: usize, seed: u32) ![]u8 {
    const out = try a.alloc(u8, n);
    var s = seed;
    for (out) |*b| {
        s = s *% 1664525 +% 1013904223;
        b.* = @truncate(s >> 16);
    }
    return out;
}

pub fn signBits(a: std.mem.Allocator, n: usize, seed: u32) ![]u8 {
    const bytes = try fillBytes(a, @intCast(fitq_plan.signBytes(n)), seed);
    if (n % 32 != 0) {
        const tail = bytes[bytes.len - 4 ..][0..4];
        const mask = (@as(u32, 1) << @as(u5, @intCast(n % 32))) - 1;
        std.mem.writeInt(u32, tail, std.mem.readInt(u32, tail, .little) & mask, .little);
    }
    return bytes;
}

pub fn rowScales(a: std.mem.Allocator, n: usize, seed: usize) ![]u8 {
    const out = try a.alloc(u8, n * 2);
    const table = [_]u16{ 0x3C00, 0x3800, 0xC000, 0x0001, 0x03FF, 0x3555, 0x4100 };
    for (0..n) |i| std.mem.writeInt(u16, out[2 * i ..][0..2], table[(i + seed) % table.len], .little);
    return out;
}

pub fn addSigns(f: *fixture.Fixture, name: []const u8, n: usize, block: usize, seed: u32) !void {
    try f.add(name, "signs", &.{n}, &.{
        .{ .key = "n", .text = try std.fmt.allocPrint(f.a, "{d}", .{n}) },
        .{ .key = "block", .text = try std.fmt.allocPrint(f.a, "{d}", .{block}) },
    }, &.{.{ .name = "bits", .bytes = try signBits(f.a, n, seed) }});
}

pub fn addMatrix(
    f: *fixture.Fixture,
    name: []const u8,
    cd: ?fq.Code,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    sign_in: ?[]const u8,
    seed: u32,
) !void {
    const a = f.a;
    const srow = try rowScales(a, n, seed);
    var fields: std.ArrayList(fixture.Field) = .empty;
    try fields.appendSlice(a, &.{
        .{ .key = "rot_in", .text = try std.fmt.allocPrint(a, "{d}", .{rot_in}) },
        .{ .key = "rot_out", .text = try std.fmt.allocPrint(a, "{d}", .{rot_out}) },
        .{ .key = "sign_in", .text = if (sign_in) |s| try std.fmt.allocPrint(a, "\"{s}\"", .{s}) else "null" },
    });
    var parts: std.ArrayList(fixture.Part) = .empty;
    if (cd) |code| {
        const spec = code.spec();
        const centre = if (@mod(spec.centre256, 256) == 0)
            try std.fmt.allocPrint(a, "{d}.0", .{@divExact(spec.centre256, 256)})
        else
            try std.fmt.allocPrint(a, "{d}", .{@as(f64, @floatFromInt(spec.centre256)) / 256});
        try fields.appendSlice(a, &.{
            .{ .key = "code", .text = try std.fmt.allocPrint(a, "\"{s}\"", .{code.name()}) },
            .{ .key = "effort", .text = "\"1x\"" },
            .{ .key = "unit", .text = "0.0625" },
            .{ .key = "centre", .text = centre },
            .{ .key = "L", .text = try std.fmt.allocPrint(a, "{d}", .{spec.L}) },
            .{ .key = "kS", .text = try std.fmt.allocPrint(a, "{d}", .{spec.kS}) },
            .{ .key = "V", .text = "4" },
        });
        try parts.append(a, .{ .name = "streams", .bytes = try fillBytes(a, n / 16 * (k / 16) * spec.W * 4, seed +% 11) });
    } else {
        try parts.append(a, .{ .name = "u8", .bytes = try fillBytes(a, n * k, seed +% 29) });
    }
    try parts.append(a, .{ .name = "s_row", .bytes = srow });
    if (rot_out > 1) try parts.append(a, .{ .name = "out_signs", .bytes = try signBits(a, n, seed +% 53) });
    try f.add(name, if (cd == null) "plain8" else "packed", &.{ n, k }, fields.items, parts.items);
}

fn addInt8Row(f: *fixture.Fixture, name: []const u8, n: usize, k: usize, seed: u32) !void {
    const a = f.a;
    const u8_bytes = try a.alloc(u8, n * k);
    for (u8_bytes, 0..) |*b, i| b.* = ([_]u8{ 0, 128, 129, 255 })[(i + seed) % 4];
    const scales = try a.alloc(u8, n * 2);
    for (0..n) |i| std.mem.writeInt(u16, scales[2 * i ..][0..2], 0x3800, .little);
    try f.add(name, "int8row", &.{ n, k }, &.{}, &.{
        .{ .name = "u8", .bytes = u8_bytes },
        .{ .name = "scale", .bytes = scales },
    });
}

fn addI64(f: *fixture.Fixture, name: []const u8, vals: []const i64) !void {
    const bytes = try f.a.alloc(u8, vals.len * 8);
    for (vals, 0..) |v, i| std.mem.writeInt(i64, bytes[i * 8 ..][0..8], v, .little);
    try f.add(name, "exact", &.{vals.len}, &.{.{ .key = "dtype", .text = "\"I64\"" }}, &.{.{ .name = "data", .bytes = bytes }});
}

const Sink = struct {
    f: *fixture.Fixture,
    c: *const cfg.Config,
    opt: Options,
    seed: u32 = 100,
    ple_ordinal: usize = 0,
    signs_seen: std.AutoHashMapUnmanaged(u64, []const u8) = .empty,

    fn ensureSign(s: *Sink, k: usize, rot: usize) !?[]const u8 {
        if (rot == 1) return null;
        const key = (@as(u64, k) << 32) | @as(u64, rot);
        if (s.signs_seen.get(key)) |name| return name;
        const name = try std.fmt.allocPrint(s.f.a, "s.dense.{d}.{d}", .{ k, rot });
        try addSigns(s.f, name, k, rot, s.seed +% 7);
        s.seed +%= 17;
        try s.signs_seen.put(s.f.a, key, name);
        return name;
    }

    pub fn take(s: *Sink, stem: []const u8, w: schema.Want) !void {
        const a = s.f.a;
        const is_mat = w.role == .matrix or w.role == .embedding;
        const name = if (is_mat) try std.fmt.allocPrint(a, "{s}.weight", .{stem}) else try a.dupe(u8, stem);
        if (w.role == .integer_vector) {
            try s.takeIntegerVector(name, w.shape.dims[0]);
            return;
        }
        if (w.role == .embedding and std.mem.endsWith(u8, stem, "embed_tokens") and s.opt.int8_embed) {
            try addInt8Row(s.f, name, w.shape.dims[0], w.shape.dims[1], s.seed);
            s.seed +%= 3;
            return;
        }
        if ((w.role == .bf16_table or (w.role == .embedding and !std.mem.endsWith(u8, stem, "embed_tokens"))) and s.opt.int8_ple) {
            try addInt8Row(s.f, name, w.shape.dims[0], w.shape.dims[1], s.seed);
            s.seed +%= 3;
            return;
        }
        if (w.role == .matrix and w.shape.dims[0] % 16 == 0 and w.shape.dims[1] % 16 == 0) {
            const n = w.shape.dims[0];
            const k = w.shape.dims[1];
            const ri = if (fitq_plan.rotation(s.opt.dense_rot_in, k)) s.opt.dense_rot_in else 1;
            const ro = if (fitq_plan.rotation(s.opt.dense_rot_out, n)) s.opt.dense_rot_out else 1;
            const si = try s.ensureSign(k, ri);
            const cd = if (std.mem.endsWith(u8, stem, "lm_head")) s.opt.head_code else s.opt.dense_code;
            try addMatrix(s.f, name, cd, n, k, ri, ro, si, s.seed);
            s.seed +%= 31;
            return;
        }
        var elems: usize = 1;
        for (w.shape.dims[0..w.shape.rank]) |d| elems *= d;
        const bytes = try a.alloc(u8, elems * 2);
        @memset(bytes, 0);
        try s.f.add(name, "exact", w.shape.dims[0..w.shape.rank], &.{.{ .key = "dtype", .text = "\"BF16\"" }}, &.{.{ .name = "data", .bytes = bytes }});
    }

    fn takeIntegerVector(s: *Sink, name: []const u8, len: usize) !void {
        const a = s.f.a;
        const vals = try a.alloc(i64, len);
        if (std.mem.endsWith(u8, name, "layer_multipliers")) {
            for (0..len) |i| vals[i] = try ngram.multiplier(s.c.seed, s.ple_ordinal, i, s.c.vocab);
        } else {
            const heads = (s.c.ngram - 1) * s.c.ngram_heads;
            var prime: u64 = s.c.ngram_vocab - 1;
            for (0..s.ple_ordinal * heads) |_| prime = try ngram.nextPrime(prime);
            var offset: i64 = 0;
            for (0..len) |i| {
                prime = try ngram.nextPrime(prime);
                vals[i] = if (std.mem.endsWith(u8, name, "vocab_sizes")) @intCast(prime) else offset;
                offset += @intCast(prime);
            }
            if (std.mem.endsWith(u8, name, "offsets")) s.ple_ordinal += 1;
        }
        try addI64(s.f, name, vals);
    }
};

pub fn model(a: std.mem.Allocator, c: *const cfg.Config, opt: Options) !fixture.Fixture {
    var f: fixture.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "activation_route", .text = "\"a8\"" });
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"model.embed_tokens.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"}" });
    var sink: Sink = .{ .f = &f, .c = c, .opt = opt };
    var p: cfg.Problem = .{};
    try schema.walkPacked(c, .causal, .bf16, &sink, &p);
    if (c.experts > 0) {
        const gu_sign: ?[]const u8 = if (opt.moe_gu_rot_in > 1) "s.moe.gu" else null;
        const dn_sign: ?[]const u8 = if (opt.moe_down_rot_in > 1) "s.moe.down" else null;
        if (gu_sign) |s| try addSigns(&f, s, c.hidden, opt.moe_gu_rot_in, 701);
        if (dn_sign) |s| try addSigns(&f, s, c.intermediate, opt.moe_down_rot_in, 907);
        const gu_tail = if (opt.short_aliases) "gate_up" else "gate_up_proj";
        const g_tail = if (opt.short_aliases) "gate" else "gate_proj";
        const u_tail = if (opt.short_aliases) "up" else "up_proj";
        const d_tail = if (opt.short_aliases) "down" else "down_proj";
        for (0..c.layers) |layer| for (0..c.experts) |id| {
            const pre = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{d}", .{ layer, id });
            const seed: u32 = @intCast(1000 + layer * 4096 + id * 19);
            if (opt.split_experts) {
                try addMatrix(&f, try std.fmt.allocPrint(a, "{s}.{s}.weight", .{ pre, g_tail }), opt.gu_code, c.intermediate, c.hidden, opt.moe_gu_rot_in, opt.moe_gu_rot_out, gu_sign, seed);
                try addMatrix(&f, try std.fmt.allocPrint(a, "{s}.{s}.weight", .{ pre, u_tail }), opt.gu_code, c.intermediate, c.hidden, opt.moe_gu_rot_in, opt.moe_gu_rot_out, gu_sign, seed +% 5);
            } else {
                try addMatrix(&f, try std.fmt.allocPrint(a, "{s}.{s}.weight", .{ pre, gu_tail }), opt.gu_code, 2 * c.intermediate, c.hidden, opt.moe_gu_rot_in, opt.moe_gu_rot_out, gu_sign, seed);
            }
            try addMatrix(&f, try std.fmt.allocPrint(a, "{s}.{s}.weight", .{ pre, d_tail }), opt.down_code, c.hidden, c.intermediate, opt.moe_down_rot_in, opt.moe_down_rot_out, dn_sign, seed +% 13);
        };
    }
    return f;
}

pub fn writeFolder(tmp: std.testing.TmpDir, f: *fixture.Fixture, model_type: []const u8, tamper: fixture.Tamper) !void {
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = try f.image(tamper) });
    const cfg_json = try std.fmt.allocPrint(f.a, "{{\"model_type\":\"{s}\"}}", .{model_type});
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
}
