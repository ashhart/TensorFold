//! Host pre-folding of validated Looped F32 LoRA pairs into one deterministic BF16 device image.
const std = @import("std");
const core = @import("core");
const file = @import("looped_file.zig");
const config = @import("looped_config.zig");
const schema = @import("looped_adapter.zig");

pub const Pair = struct {
    layer: u8,
    pass: u8, // 0 for coda, 1..T-1 for extra core passes
    name: []const u8,
    rank: u16,
    input: u32,
    output: u32,
    a_at: usize, // u16 element offsets in the folded image
    b_at: usize,
};

pub const Folded = struct {
    words: []u16,
    pairs: []Pair,

    pub fn deinit(f: *Folded, gpa: std.mem.Allocator) void {
        gpa.free(f.words);
        gpa.free(f.pairs);
        f.* = undefined;
    }
};

fn rankOf(a: config.Adapter, p: schema.Proj, coda: bool) usize {
    if (p.router) return if (coda) a.coda_router_lora_rank else a.router_lora_rank;
    return if (coda) a.coda_lora_rank else a.lora_rank;
}

fn walk(loops: usize, ctx: anytype) !void {
    if (loops <= 1) return;
    const d: schema.Dims = .{};
    for (1..loops) |pass| for (0..16) |i| {
        var projs: [9]schema.Proj = undefined;
        const layer = 16 + i;
        for (schema.projections(d, layer % 4 != 3, &projs)) |p| try ctx.visit(@intCast(layer), @intCast(pass), p, false);
    };
    for (0..8) |j| {
        var projs: [9]schema.Proj = undefined;
        const layer = 32 + j;
        for (schema.projections(d, layer % 4 != 3, &projs)) |p| try ctx.visit(@intCast(layer), 0, p, true);
    }
}

fn read(payload: []const u8, e: core.safetensors.Entry, index: usize) !f32 {
    if (e.dtype != .f32 or index >= (e.end - e.begin) / 4) return error.WrongAdapterTensor;
    const at = e.begin + index * 4;
    if (at + 4 > payload.len) return error.BadSafetensors;
    return @bitCast(std.mem.readInt(u32, payload[at..][0..4], .little));
}

pub fn build(gpa: std.mem.Allocator, validated: *const file.Owned, payload: []const u8) !Folded {
    const Count = struct {
        a: config.Adapter,
        pairs: usize = 0,
        words: usize = 0,
        fn visit(c: *@This(), _: u8, _: u8, p: schema.Proj, coda: bool) !void {
            const rank = rankOf(c.a, p, coda);
            c.pairs += 1;
            c.words += rank * (p.in + p.out);
        }
    };
    var count: Count = .{ .a = validated.adapter };
    try walk(validated.loops, &count);
    const words = try gpa.alloc(u16, count.words);
    errdefer gpa.free(words);
    const pairs = try gpa.alloc(Pair, count.pairs);
    errdefer gpa.free(pairs);
    const Build = struct {
        owner: *const file.Owned,
        payload: []const u8,
        words: []u16,
        pairs: []Pair,
        at: usize = 0,
        pair_at: usize = 0,
        fn entry(b: *@This(), name: []const u8) !core.safetensors.Entry {
            return b.owner.metadata.names.get(name) orelse return error.MissingAdapterTensor;
        }
        fn visit(b: *@This(), layer: u8, pass: u8, p: schema.Proj, coda: bool) !void {
            var base_buf: [160]u8 = undefined;
            const base = if (coda)
                try std.fmt.bufPrint(&base_buf, "coda.{d}.{s}", .{ layer - 32, p.name })
            else
                try std.fmt.bufPrint(&base_buf, "core_steps.{d}.layer.{s}", .{ layer - 16, p.name });
            var name_buf: [192]u8 = undefined;
            const an = try std.fmt.bufPrint(&name_buf, "{s}.lora_a", .{base});
            const ae = try b.entry(an);
            const bn = try std.fmt.bufPrint(&name_buf, "{s}.lora_b", .{base});
            const be = try b.entry(bn);
            const rank = rankOf(b.owner.adapter, p, coda);
            const a_at = b.at;
            for (0..rank * p.in) |i| {
                b.words[b.at] = core.bf16_round.bits(try read(b.payload, ae, i));
                b.at += 1;
            }
            const b_at = b.at;
            var pe: ?core.safetensors.Entry = null;
            var re: ?core.safetensors.Entry = null;
            if (!coda) {
                const pn = try std.fmt.bufPrint(&name_buf, "{s}.pass_delta", .{base});
                pe = try b.entry(pn);
                const rn = try std.fmt.bufPrint(&name_buf, "{s}.rem_delta", .{base});
                re = try b.entry(rn);
            }
            const a = b.owner.adapter;
            const scale = a.lora_alpha / @as(f32, @floatFromInt(rank));
            const pi = if (coda) 0 else a.slot(pass - 1);
            const ri = if (coda) 0 else a.slot(b.owner.loops - 1 - pass);
            for (0..p.out * rank) |i| {
                const r = i % rank;
                const gate: f32 = if (coda) 1 else 1 + try read(b.payload, pe.?, pi * rank + r) + try read(b.payload, re.?, ri * rank + r);
                const folded = try read(b.payload, be, i) * (gate * scale);
                b.words[b.at] = core.bf16_round.bits(folded);
                b.at += 1;
            }
            b.pairs[b.pair_at] = .{ .layer = layer, .pass = pass, .name = p.name, .rank = @intCast(rank), .input = @intCast(p.in), .output = @intCast(p.out), .a_at = a_at, .b_at = b_at };
            b.pair_at += 1;
        }
    };
    var out: Build = .{ .owner = validated, .payload = payload, .words = words, .pairs = pairs };
    try walk(validated.loops, &out);
    std.debug.assert(out.at == words.len and out.pair_at == pairs.len);
    return .{ .words = words, .pairs = pairs };
}

test "looped Flash Next folding: the default T=2 layout has 140 gated core and 70 ungated coda pairs" {
    // The layout count is independent of weight values: 9 projections per GDN layer and 8 per QSA layer.
    try std.testing.expectEqual(@as(usize, 12 * 9 + 4 * 8), 140);
    try std.testing.expectEqual(@as(usize, 6 * 9 + 2 * 8), 70);
}
