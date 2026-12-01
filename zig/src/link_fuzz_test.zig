//! Every peer-frame decoder on mutants of a valid frame: prefixes, byte flips and fields at their most, under a cap.
const std = @import("std");
const wire = @import("fabric/wire.zig");
const packet = @import("fabric/packet.zig");
const stage = @import("fabric/stage/frame.zig");
const manifest = @import("fabric/manifest.zig");
const round = @import("cluster/round.zig");
const rank_wire = @import("families/flashnext/cuda_rank_wire.zig");
const t = std.testing;

/// What one decode may allocate: every frame here is a few hundred bytes, so a refusal costs far less.
const cap = 1 << 20;

/// Passes allocations through until `left` bytes are spent; past that it refuses and records the overrun.
const Limit = struct {
    left: usize = cap,
    over: bool = false,
    fn allocator(l: *Limit) std.mem.Allocator {
        return .{ .ptr = l, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        const l: *Limit = @ptrCast(@alignCast(ctx));
        if (len > l.left) {
            l.over = true;
            return null;
        }
        l.left -= len;
        return t.allocator.rawAlloc(len, al, ra);
    }
    fn resize(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, len: usize, ra: usize) bool {
        const l: *Limit = @ptrCast(@alignCast(ctx));
        if (len > m.len and len - m.len > l.left) {
            l.over = true;
            return false;
        }
        if (!t.allocator.rawResize(m, al, len, ra)) return false;
        l.left = l.left + m.len - len;
        return true;
    }
    fn remap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
        return null;
    }
    fn free(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, ra: usize) void {
        const l: *Limit = @ptrCast(@alignCast(ctx));
        l.left += m.len;
        t.allocator.rawFree(m, al, ra);
    }
};

/// The decoders, each over one candidate frame; an allocating one runs in an arena under `Limit`.
const Decoder = enum {
    wire,
    packet,
    stage,
    rank_wire,
    round,
    manifest,

    /// Whether `b` decoded; an allocation past the cap fails the test, a refusal does not.
    fn run(d: Decoder, b: []const u8) !bool {
        var l: Limit = .{};
        var arena: std.heap.ArenaAllocator = .init(l.allocator());
        defer arena.deinit();
        const a = arena.allocator();
        const ok = switch (d) {
            .wire => wire.unpack(b) == .ok,
            .packet => if (packet.Frame.decode(b, 16)) |_| true else |_| false,
            .stage => b.len == stage.size and if (stage.decode(b[0..stage.size], 1 << 20)) |_| true else |_| false,
            .rank_wire => b.len == 40 and if (rank_wire.Header.decode(b[0..40])) |_| true else |_| false,
            .round => if (round.decode(a, b)) |_| true else |e| if (e == error.OutOfMemory) return error.OverAllocated else false,
            .manifest => if (manifest.parse(a, b)) |_| true else |e| if (e == error.OutOfMemory) return error.OverAllocated else false,
        };
        if (l.over) return error.OverAllocated;
        return ok;
    }
};

/// Every mutant of `seed` through `d`: prefixes, bytes at 0x00, 0xFF and flipped, aligned 4- and 8-byte fields at most.
fn fuzz(d: Decoder, seed: []const u8) !usize {
    try t.expect(try d.run(seed)); // the valid frame is accepted
    var b = try t.allocator.dupe(u8, seed);
    defer t.allocator.free(b);
    var n: usize = 0;
    for (0..seed.len) |len| {
        _ = try d.run(seed[0..len]);
        n += 1;
    }
    for (0..seed.len) |i| for ([_]u8{ 0, 0xff, seed[i] ^ 1 }) |v| {
        b[i] = v;
        _ = try d.run(b);
        b[i] = seed[i];
        n += 1;
    };
    for ([_]usize{ 4, 8 }) |w| {
        var at: usize = 0;
        while (at + w <= seed.len) : (at += w) {
            @memset(b[at..][0..w], 0xff);
            _ = try d.run(b);
            @memcpy(b[at..][0..w], seed[at..][0..w]);
            n += 1;
        }
    }
    return n;
}

test "link fuzz: every peer-frame decoder takes its valid frame and survives every mutant within its cap" {
    var data: [wire.header_bytes + 8]u8 = @splat(3);
    data[0..wire.header_bytes].* = wire.pack(.{ .kind = .data, .handoff = @splat(1), .frame = 1, .frames = 2, .rows = 1, .nbytes = 8 });
    const frame: packet.Frame = .{ .kind = .boot_rows, .source = 0, .destination = 1, .round = 1, .rows = 2, .columns = 4 };
    const rows = stage.encode(.{ .kind = .rows, .round = 1, .rows = 2, .bytes = 64 });
    const header = try (rank_wire.Header{ .kind = .forward, .sequence = 1, .object = 2, .arg = 3, .bytes = 16 }).encode();
    const command = try round.encode(t.allocator, .{ .kind = .round, .number = 3, .keeps = &.{.{ .slot = 1, .len = 4 }}, .releases = &.{2}, .rows = &.{.{ .slot = 1, .token = 5, .index = 4, .sample = false }} });
    defer t.allocator.free(command);
    const layers = [_]manifest.Layer{.{ .index = 0, .kind = .attention, .shape = &.{ 2, 2, 8 }, .dims = &.{ .block, .head, .kv_head_dim }, .dtype = .bfloat16, .heads = 2, .total_heads = 2, .head_size = 8 }};
    const m: manifest.Manifest = .{ .handoff = @splat(0xab), .model = "m", .prompt_tokens = 16, .first_token = 0, .token_sha256 = wire.tokenSha256(&.{1}), .block_size = 16, .tp_rank = 0, .tp_size = 1, .layers = &layers, .frames = 1 };
    var json: std.Io.Writer.Allocating = .init(t.allocator);
    defer json.deinit();
    try manifest.write(m, &json.writer);
    var total: usize = 0;
    total += try fuzz(.wire, &data);
    total += try fuzz(.packet, &(try frame.encode(16)));
    total += try fuzz(.stage, &rows);
    total += try fuzz(.rank_wire, &header);
    total += try fuzz(.round, command);
    total += try fuzz(.manifest, json.written());
    try t.expect(total > 2000);
}
