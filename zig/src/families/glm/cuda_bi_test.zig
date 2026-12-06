//! bi: relay.biOps' postings, moved by this host fixture, leave every owner's slots as the relay's (uneven pieces too).
const std = @import("std");
const relay = @import("cuda_relay.zig");
const Relay = relay.Relay;

test "GLM bi parity: two steps along both ring directions put every rank's block of my rows into its slot, as the relay does" {
    const gpa = std.testing.allocator;
    const w = 4;
    for ([_]usize{ 768, 119, 375, 1408 }) |n| { // 119 and 375: an uneven piece (the shares differ by a row)
        const most = (n + w - 1) / w;
        const part = try gpa.alloc(u32, w * n); // rank q's partial of piece row j is q << 24 | j (one value a row)
        defer gpa.free(part);
        for (0..w) |q| for (0..n) |j| {
            part[q * n + j] = @intCast(q << 24 | j);
        };
        const room_len = w * most + 2 * (w - 2) * most; // the relay's room: the slots, then the transits
        const rooms = try gpa.alloc(u32, w * room_len);
        defer gpa.free(rooms);
        @memset(rooms, std.math.maxInt(u32));
        var sent_rows: [w]usize = @splat(0);
        var backward_sends: usize = 0;
        for (1..3) |s| {
            const Sent = struct { from: usize, to: usize, row: usize, rows: usize, from_part: bool, source: usize, owner: usize };
            var sent: [24]Sent = undefined;
            var ns: usize = 0;
            for (0..w) |r| { // every rank's sends first: a step's receives write nothing its sends read
                const x: Relay = .{ .world = w, .rank = r, .n = n };
                var ops: [6]relay.BiOp = undefined;
                const count = relay.biOps(x, s, &ops);
                try std.testing.expectEqual(@as(usize, if (s == 1) 6 else 2), count);
                for (ops[0..count]) |o| if (o.send) {
                    // own partial: its own source; step 2's transit carries prev's block on
                    try std.testing.expect(o.source == r or (o.source == x.prev() and !o.from_part and s == 2));
                    sent[ns] = .{ .from = r, .to = if (o.backward) x.prev() else x.next(), .row = o.row, .rows = o.rows, .from_part = o.from_part, .source = o.source, .owner = o.owner };
                    ns += 1;
                    sent_rows[r] += o.rows;
                    if (o.backward) backward_sends += 1;
                };
            }
            for (0..w) |r| {
                const x: Relay = .{ .world = w, .rank = r, .n = n };
                const mine = x.rows(r);
                const own = mine[1] - mine[0];
                var ops: [6]relay.BiOp = undefined;
                for (ops[0..relay.biOps(x, s, &ops)]) |o| if (!o.send) {
                    // a receive lands my rows (owner me), or the block next awaits (owner next, from prev, forward)
                    if (o.owner != r) try std.testing.expect(o.owner == x.next() and o.source == x.prev() and !o.backward);
                    var found: ?Sent = null;
                    for (sent[0..ns]) |t| if (t.to == r and t.source == o.source and t.owner == o.owner) {
                        found = t;
                    };
                    const t = found orelse return error.NoMatchingSend;
                    try std.testing.expectEqual(t.rows, o.rows);
                    const src = if (t.from_part) part[t.source * n + t.row ..] else rooms[t.from * room_len + t.row ..];
                    @memcpy(rooms[r * room_len + o.row ..][0..o.rows], src[0..o.rows]);
                    if (o.owner == r) try std.testing.expect(t.from_part or s == 2); // my rows: straight from the source, or through one transit
                    try std.testing.expect(o.row + o.rows <= room_len); // the transits fit the relay's room
                    _ = own;
                };
            }
        }
        for (0..w) |r| {
            const x: Relay = .{ .world = w, .rank = r, .n = n };
            const mine = x.rows(r);
            const own = mine[1] - mine[0];
            // the one-direction relay leaves slot q holding rank q's block of my rows (relay_plan's own test checks it)
            const sends_expected = (n - own) + (x.rows(x.next())[1] - x.rows(x.next())[0]); // my three foreign blocks, and next's far block through me
            try std.testing.expectEqual(sends_expected, sent_rows[r]);
            for (0..w) |q| {
                if (q == r) continue;
                const slot = rooms[r * room_len + q * own ..][0..own];
                for (0..own) |i| try std.testing.expectEqual(@as(u32, @intCast(q << 24 | (mine[0] + i))), slot[i]);
            }
        }
        try std.testing.expectEqual(w, backward_sends); // every rank's block for the rank behind it goes backward, once a piece
    }
}
