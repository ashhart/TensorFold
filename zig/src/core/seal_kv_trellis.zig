const std = @import("std");

// LSB-first circular stream; each reconstruction window ends at its symbol's most significant bit.
pub fn windowAt(codes: []const u8, total: usize, end: usize, width: usize) usize {
    var word: usize = 0;
    for (0..width) |i| {
        const at = (end + total - ((width - 1 - i) % total)) % total;
        word = (word << 1) | ((codes[at / 8] >> @as(u3, @intCast(at % 8))) & 1);
    }
    return word;
}

pub fn put(codes: []u8, offset: usize, bits: usize, symbol: usize) void {
    for (0..bits) |i| {
        const at = offset + i;
        const bit: u8 = @intCast((symbol >> @as(std.math.Log2Int(usize), @intCast(bits - 1 - i))) & 1);
        codes[at / 8] |= bit << @as(u3, @intCast(at % 8));
    }
}

// The caller supplies admitted finite rows, table and exact scratch extents; no allocation or publication occurs here.
pub fn search(bits: usize, width: usize, row: []const f64, book: []const f32, costs: []f64, pred: []u16, out: []u8) void {
    const shift: std.math.Log2Int(usize) = @intCast(bits);
    const states = @as(usize, 1) << @intCast(width - bits);
    const alphabet = @as(usize, 1) << shift;
    var current = costs[0..states];
    var next = costs[states..][0..states];
    var best = std.math.inf(f64);
    for (0..states) |start| {
        @memset(current, std.math.inf(f64));
        current[start] = 0;
        for (row, 0..) |value, t| {
            @memset(next, std.math.inf(f64));
            for (current, 0..) |cost, state| {
                if (!std.math.isFinite(cost)) continue;
                for (0..alphabet) |symbol| {
                    const word = (state << shift) | symbol;
                    const target = word & (states - 1);
                    const delta = value - @as(f64, book[word]);
                    const candidate = cost + delta * delta;
                    if (candidate < next[target]) {
                        next[target] = candidate;
                        pred[t * states + target] = @intCast(state);
                    }
                }
            }
            std.mem.swap([]f64, &current, &next);
        }
        if (current[start] < best) {
            best = current[start];
            @memset(out, 0);
            var state = start;
            var t = row.len;
            while (t != 0) {
                t -= 1;
                const previous: usize = pred[t * states + state];
                // When width equals bits the sole state stores no symbol, so choose it from the branch cost.
                var symbol = state & (alphabet - 1);
                if (width - bits < bits) {
                    var score = std.math.inf(f64);
                    for (0..alphabet) |candidate| {
                        if ((((previous << shift) | candidate) & (states - 1)) != state) continue;
                        const delta = row[t] - @as(f64, book[(previous << shift) | candidate]);
                        if (delta * delta < score) {
                            score = delta * delta;
                            symbol = candidate;
                        }
                    }
                }
                put(out, t * bits, bits, symbol);
                state = previous;
            }
        }
    }
}
