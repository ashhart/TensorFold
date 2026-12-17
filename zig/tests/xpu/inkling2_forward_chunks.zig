//! Prompt chunk invariance on a card: one prompt prefilled in chunks of several widths leaves the same bytes.
const std = @import("std");
const r = @import("inkling2_run");

const Sha = std.crypto.hash.sha2.Sha256;

/// What one prefill leaves: digests of the slot's rings, conv states, log, and the last row's logits and top pick.
const Left = struct { rings: [32]u8, kept: [32]u8, conv: [32]u8, log: [32]u8, logits: [32]u8, top: [32]u8 };

fn digest(h: *Sha) [32]u8 {
    var o: [32]u8 = undefined;
    h.final(&o);
    return o;
}

fn hashDevice(rg: anytype, h: *Sha, addr: u64, len: u64) !void {
    const buf = try rg.gpa.alloc(u8, @intCast(@min(len, 64 << 20)));
    defer rg.gpa.free(buf);
    var done: u64 = 0;
    while (done < len) {
        const n: usize = @intCast(@min(len - done, buf.len));
        try rg.stream.copy(buf.ptr, @ptrFromInt(addr + done), n);
        try rg.stream.synchronize();
        h.update(buf[0..n]);
        done += n;
    }
}

/// Prefills `ids` in chunks of `size` rows on slot 0 and digests what it left.
fn prefill(rg: anytype, vocab: u32, ids: []const u32, size: u32) !Left {
    const F = r.forward.Forward(r.dev);
    try rg.pool.reset(0);
    var off: usize = 0;
    while (off < ids.len) {
        const n: u32 = @intCast(@min(@as(usize, size), ids.len - off));
        const last = off + n == ids.len;
        const chain = [_]r.forward.Chain{.{ .slot = 0, .p0 = @intCast(off), .tokens = ids[off..][0..n] }};
        try F.run(rg.k, rg.stream, rg.loaded, rg.state, rg.x, rg.ex, &chain, if (last) .{ .head0 = n - 1, .heads = 1 } else .{});
        try rg.stream.synchronize();
        off += n;
    }
    const sh = rg.pool.shape;
    var out: Left = undefined;
    var h: Sha = Sha.init(.{});
    for (0..sh.n) |v| for (0..2) |side| try hashDevice(rg, &h, rg.pool.ring(@intCast(v), @intCast(side), 0), sh.ringBytes(@intCast(v)));
    out.rings = digest(&h);
    h = Sha.init(.{});
    const Walker = struct {
        rg: @TypeOf(rg),
        h: *Sha,
        pub fn piece(w: *@This(), p: anytype) !void {
            try hashDevice(w.rg, w.h, w.rg.pool.ring(p.visit, p.side, 0) + p.offset, p.len);
        }
    };
    var w: Walker = .{ .rg = rg, .h = &h };
    _ = try r.state.walk(&sh, ids.len, &w);
    out.kept = digest(&h);
    h = Sha.init(.{});
    for (0..r.state.convs) |kind| for (0..sh.n) |v| {
        try hashDevice(rg, &h, rg.pool.conv(@intCast(kind), @intCast(v), 0), @as(u64, r.state.conv_inputs) * sh.convWidth(@intCast(kind)) * 2);
    };
    out.conv = digest(&h);
    h = Sha.init(.{});
    try hashDevice(rg, &h, rg.pool.log(), sh.logBytes());
    out.log = digest(&h);
    h = Sha.init(.{});
    try hashDevice(rg, &h, @intFromPtr(rg.x.logits), @as(u64, vocab) * 2);
    out.logits = digest(&h);
    h = Sha.init(.{});
    try hashDevice(rg, &h, @intFromPtr(rg.x.top_id), 4);
    try hashDevice(rg, &h, @intFromPtr(rg.x.top_v), 4);
    out.top = digest(&h);
    return out;
}

fn show(name: []const u8, a: [32]u8, b: [32]u8, size: u32) bool {
    std.debug.print("CHUNKS {s} at {d} rows: {x} {s}\n", .{ name, size, a[0..6].*, if (std.mem.eql(u8, &a, &b)) "equal to 64 rows" else "DIFFERS from 64 rows" });
    return std.mem.eql(u8, &a, &b);
}

/// The prompt at 64 rows against each width in (0, capacity]: rings, kept pieces, states, log, logits, top pick.
pub fn run(rg: anytype, vocab: u32, ids: []const i32, sizes: []const u32, capacity: u32) !void {
    const a = try rg.gpa.alloc(u32, ids.len);
    defer rg.gpa.free(a);
    for (a, ids) |*x, v| x.* = @intCast(v);
    const base = try prefill(rg, vocab, a, 64);
    var ok = true;
    var ran: [8]u32 = undefined;
    var n_ran: usize = 0;
    for (sizes) |size| {
        if (size == 0 or size > capacity) {
            std.debug.print("CHUNKS {d} rows not run: the open fitted {d}\n", .{ size, capacity });
            continue;
        }
        if (n_ran == ran.len) return error.TooManyChunkSizes;
        ran[n_ran] = size;
        n_ran += 1;
        const got = try prefill(rg, vocab, a, size);
        ok = show("rings", base.rings, got.rings, size) and ok;
        ok = show("kept kv", base.kept, got.kept, size) and ok;
        ok = show("conv state", base.conv, got.conv, size) and ok;
        ok = show("conv log", base.log, got.log, size) and ok;
        ok = show("last logits row", base.logits, got.logits, size) and ok;
        ok = show("top id and value", base.top, got.top, size) and ok;
    }
    if (n_ran == 0) return error.NoChunkWidthRun;
    std.debug.print("CHUNKS {d} tokens at {any} rows against 64: {s}\n", .{ ids.len, ran[0..n_ran], if (ok) "ALL EQUAL" else "DIFFER" });
    if (!ok) return error.ChunksDiffer;
}
