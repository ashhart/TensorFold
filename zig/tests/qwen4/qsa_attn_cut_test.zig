//! Actual QSA split-softmax and merge bodies on the CPU: a prompt row's bits follow its own keys, not its chunk.

// Verifies QSA 16-part split-softmax and merge give bit-identical outputs across prompt cuts.

const std = @import("std");
const common = @import("../../src/families/qwen4/qsa_attn_contract.zig");

extern fn tf_q4_qsa_attn_cpu(c_int, [*]const [*]const u8, [*]f32, [*]f32, [*]u16, c_int, c_int, c_uint) void;

const heads = common.heads;
const kv = common.kv;
const width = common.width;
const parts = 16;
const keys = 300;
const rows = 6;
/// The prompt's first row's position: rows 290 .. 295 see 291 .. 296 keys; the last two read selected keys.
const first = 290;
const sparse_from = 4;
const selected = 200;

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

const Prompt = struct {
    q: []u16,
    k: []u16,
    v: []u16,
    ids: []i32,
    nk: []i32,
    spr: []i32,

    fn make(a: std.mem.Allocator) !Prompt {
        var random = std.Random.DefaultPrng.init(0x55a);
        const r = random.random();
        const p: Prompt = .{
            .q = try a.alloc(u16, rows * heads * width),
            .k = try a.alloc(u16, 2 * keys * kv * width),
            .v = try a.alloc(u16, 2 * keys * kv * width),
            .ids = try a.alloc(i32, rows * keys),
            .nk = try a.alloc(i32, rows),
            .spr = try a.alloc(i32, rows),
        };
        for (p.q) |*x| x.* = bf16(r.float(f32) * 2 - 1);
        for (p.k) |*x| x.* = bf16(r.float(f32) * 2 - 1);
        for (p.v) |*x| x.* = bf16(r.float(f32) * 2 - 1);
        for (0..rows) |row| {
            const sparse = row >= sparse_from;
            p.spr[row] = @intFromBool(sparse);
            p.nk[row] = if (sparse) selected else first + @as(i32, @intCast(row)) + 1;
            for (0..keys) |j| p.ids[row * keys + j] = @intCast((j * 7 + row) % keys);
        }
        return p;
    }

    fn deinit(p: Prompt, a: std.mem.Allocator) void {
        inline for (.{ p.q, p.k, p.v }) |s| a.free(s);
        inline for (.{ p.ids, p.nk, p.spr }) |s| a.free(s);
    }
};

/// Every row's gated attention output, the prompt run in chunks of `cut` rows.
fn run(a: std.mem.Allocator, p: Prompt, cut: []const usize) ![]u16 {
    const out = try a.alloc(u16, rows * heads * width);
    @memset(out, 0);
    var r0: usize = 0;
    for (cut) |n| {
        const po = try a.alloc(f32, n * heads * parts * width);
        defer a.free(po);
        const pm = try a.alloc(f32, n * heads * parts * 2);
        defer a.free(pm);
        const in = [_][*]const u8{
            std.mem.sliceAsBytes(p.q[r0 * heads * width ..]).ptr,
            std.mem.sliceAsBytes(p.k).ptr,
            std.mem.sliceAsBytes(p.v).ptr,
            std.mem.sliceAsBytes(p.ids[r0 * keys ..]).ptr,
            std.mem.sliceAsBytes(p.nk[r0..]).ptr,
            std.mem.sliceAsBytes(p.spr[r0..]).ptr,
        };
        tf_q4_qsa_attn_cpu(0, &in, po.ptr, pm.ptr, out[r0 * heads * width ..].ptr, @intCast(n), keys, 0);
        r0 += n;
    }
    std.debug.assert(r0 == rows);
    return out;
}

test "Qwen4 prefill invariant: actual QSA parts and merge give every row its one-pass bits at every cut" {
    const a = std.testing.allocator;
    const p = try Prompt.make(a);
    defer p.deinit(a);
    const whole = try run(a, p, &.{rows});
    defer a.free(whole);
    try std.testing.expect(std.mem.indexOfNone(u16, whole, &.{0}) != null);
    for ([_][]const usize{ &.{ 1, 5 }, &.{ 2, 4 }, &.{ 3, 3 }, &.{ 5, 1 }, &.{ 1, 1, 1, 1, 1, 1 } }) |cut| {
        const got = try run(a, p, cut);
        defer a.free(got);
        if (!std.mem.eql(u16, whole, got)) std.debug.print("QSA_CUT_MISMATCH {any}\n", .{cut});
        try std.testing.expectEqualSlices(u16, whole, got);
    }
}
