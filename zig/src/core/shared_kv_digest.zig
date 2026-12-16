//! A seeded shared-KV schedule whose every observable byte goes into one SHA-256, for exact before/after pins.
const std = @import("std");
const kv = @import("shared_kv.zig");
const reads = @import("kv_reads.zig");

/// Lanes for one round from `bits` (lane i active when bit i is set), as the cache's `begin` takes them.
pub const Begin = fn (c: *kv.Cache, gpa: std.mem.Allocator, bits: []const bool) anyerror!kv.Round;

const Sha = std.crypto.hash.sha2.Sha256;

fn feed(h: *Sha, bytes: []const u8) void {
    h.update(std.mem.asBytes(&@as(u64, bytes.len)));
    h.update(bytes);
}

/// The digest of `lanes` lanes over `rounds` rounds from `seed`: storage, masks, positions and attention output bits.
pub fn digest(gpa: std.mem.Allocator, comptime begin: Begin, lanes: usize, rounds: usize, seed: u64) ![32]u8 {
    const prompt = 5 + lanes % 3;
    var c = try kv.Cache.init(gpa, .{ .lanes = lanes, .prompt_capacity = prompt, .round_capacity = rounds, .kv_heads = 2, .head_dim = 4 });
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const g = prng.random();
    var h = Sha.init(.{});
    const row = c.shape.rowElements();
    const ids = try gpa.alloc(u32, prompt);
    defer gpa.free(ids);
    const pk = try gpa.alloc(u16, prompt * row);
    defer gpa.free(pk);
    const pv = try gpa.alloc(u16, prompt * row);
    defer gpa.free(pv);
    for (ids, 0..) |*x, i| x.* = @intCast(1000 + i);
    for (pk, pv) |*k, *v| {
        k.* = g.intRangeAtMost(u16, 0x3c00, 0x40ff);
        v.* = g.intRangeAtMost(u16, 0x3c00, 0x40ff);
    }
    const cut = prompt / 2;
    try c.appendPrompt(ids[0..cut], pk[0 .. cut * row], pv[0 .. cut * row]);
    try c.appendPrompt(ids[cut..], pk[cut * row ..], pv[cut * row ..]);
    const bits = try gpa.alloc(bool, lanes);
    defer gpa.free(bits);
    const order = try gpa.alloc(usize, lanes);
    defer gpa.free(order);
    const k = try gpa.alloc(u16, row);
    defer gpa.free(k);
    const v = try gpa.alloc(u16, row);
    defer gpa.free(v);
    var done: usize = 0;
    while (done < rounds) {
        var any = false;
        for (bits) |*b| {
            b.* = g.uintLessThan(u8, 4) != 0;
            any = any or b.*;
        }
        if (!any) bits[g.uintLessThan(usize, lanes)] = true;
        const r = try begin(&c, gpa, bits);
        feed(&h, std.mem.asBytes(&r.generation));
        feed(&h, std.mem.asBytes(&r.base));
        feed(&h, std.mem.sliceAsBytes(r.positions[0..lanes]));
        for (order, 0..) |*o, i| o.* = i;
        g.shuffle(usize, order);
        for (order) |lane| {
            if (!bits[lane]) {
                feed(&h, @errorName(if (c.slot(r, lane)) |_| error.Unexpected else |e| e));
                continue;
            }
            for (k, v) |*x, *y| {
                x.* = g.intRangeAtMost(u16, 0x3c00, 0x40ff);
                y.* = g.intRangeAtMost(u16, 0x3c00, 0x40ff);
            }
            try c.put(r, lane, @intCast(2000 + done * lanes + lane), k, v);
        }
        const view = try c.current(r);
        const mask = try gpa.alloc(u8, lanes * view.keys);
        defer gpa.free(mask);
        try c.visibility(view, lanes, mask);
        feed(&h, mask);
        try attendEach(gpa, &c, view, bits, g, &h);
        if (g.uintLessThan(u8, 5) == 0) {
            try c.abort(r);
            feed(&h, "abort");
            continue;
        }
        try c.commit(r);
        done += 1;
    }
    feed(&h, std.mem.sliceAsBytes(c.k));
    feed(&h, std.mem.sliceAsBytes(c.v));
    feed(&h, std.mem.sliceAsBytes(c.tokens));
    feed(&h, std.mem.sliceAsBytes(c.positions));
    feed(&h, c.valid);
    for (0..lanes) |lane| feed(&h, std.mem.asBytes(&try c.position(lane)));
    return h.finalResult();
}

/// Each active lane's sparse read of the prompt and its own slots, in passes of `reads.cap` queries, output bits fed.
fn attendEach(gpa: std.mem.Allocator, c: *const kv.Cache, view: kv.View, bits: []const bool, g: std.Random, h: *Sha) !void {
    const dim = c.shape.head_dim;
    var entries: std.ArrayList(reads.Selection) = .empty;
    defer entries.deinit(gpa);
    var slots: std.ArrayList([]u32) = .empty;
    defer {
        for (slots.items) |s| gpa.free(s);
        slots.deinit(gpa);
    }
    for (bits, 0..) |on, lane| {
        if (!on) continue;
        var own: std.ArrayList(u32) = .empty;
        errdefer own.deinit(gpa);
        for (0..view.keys) |slot| {
            const mine = slot < c.prompt_len or (slot - c.prompt_len) % c.shape.lanes == lane;
            if (mine and c.valid[slot] != 0 and (slot + 1 == view.keys or g.uintLessThan(u8, 3) != 0)) try own.append(gpa, @intCast(slot));
        }
        if (own.items.len == 0) {
            own.deinit(gpa);
            continue;
        }
        const s = try own.toOwnedSlice(gpa);
        try slots.append(gpa, s);
        try entries.append(gpa, .{ .lane = @intCast(lane), .slots = s });
    }
    var at: usize = 0;
    while (at < entries.items.len) {
        const pass = entries.items[at..@min(entries.items.len, at + reads.cap)];
        const q = try gpa.alloc(f32, pass.len * dim);
        defer gpa.free(q);
        for (q) |*x| x.* = g.float(f32) * 2 - 1;
        const result = try kv.attendShared(gpa, c, view, 1, q, pass, 0.5);
        defer gpa.free(result.output);
        feed(h, std.mem.sliceAsBytes(result.output));
        feed(h, std.mem.asBytes(&result.traffic));
        at += pass.len;
    }
}
