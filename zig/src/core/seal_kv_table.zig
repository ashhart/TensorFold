const std = @import("std");
pub const Budget = struct { scratch_bytes: usize, work: u64 };
pub const max_work: u64 = 1 << 30;
pub const max_scratch: usize = 128 * 1024 * 1024;

pub fn admit(bytes: usize, work: u64, budget: Budget) !void {
    if (bytes > budget.scratch_bytes or bytes > max_scratch) return error.ScratchBudget;
    if (work > budget.work or work > max_work) return error.WorkBudget;
}

fn uniform(state: *u64) f64 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return (@as(f64, @floatFromInt(state.* >> 11)) + 0.5) / 9007199254740992.0;
}

// A fixed Box-Muller sample; repeat determinism is scoped to the same compiler/target arithmetic.
pub fn gaussian(state: *u64) f64 {
    const u = uniform(state);
    const v = uniform(state);
    return @sqrt(-2 * @log(u)) * @cos(2 * std.math.pi * v);
}

// Quantile initialization, Lloyd refits and a fixed shuffle give every circular window a reconstruction value.
pub fn fit(a: std.mem.Allocator, width: u8, samples: usize, iterations: u8, budget: Budget, out: []f32) !void {
    if (width < 2 or width > 10 or samples < 16 or samples > 16384 or iterations == 0 or iterations > 32) return error.BadConfig;
    const entries = @as(usize, 1) << @as(std.math.Log2Int(usize), @intCast(width));
    if (out.len != entries or samples < entries) return error.BadLength;
    const bytes = try std.math.add(usize, try std.math.mul(usize, samples, 8), try std.math.mul(usize, entries, 28));
    const work = try std.math.add(u64, try std.math.mul(u64, samples, samples), try std.math.mul(u64, try std.math.mul(u64, samples, entries), iterations));
    try admit(bytes, work, budget);
    const data = try a.alloc(f64, samples);
    defer a.free(data);
    const centers = try a.alloc(f64, entries);
    defer a.free(centers);
    const sums = try a.alloc(f64, entries);
    defer a.free(sums);
    const counts = try a.alloc(usize, entries);
    defer a.free(counts);
    const staged = try a.alloc(f32, entries);
    defer a.free(staged);
    var seed: u64 = 0x5345414c5f4b5632;
    for (data) |*x| x.* = gaussian(&seed);
    std.mem.sort(f64, data, {}, std.sort.asc(f64));
    for (centers, 0..) |*x, i| x.* = data[(2 * i + 1) * samples / (2 * entries)];
    for (0..iterations) |_| {
        @memset(sums, 0);
        @memset(counts, 0);
        for (data) |x| {
            var best: usize = 0;
            var distance = std.math.inf(f64);
            for (centers, 0..) |c, i| {
                const d = (x - c) * (x - c);
                if (d < distance) {
                    distance = d;
                    best = i;
                }
            }
            sums[best] += x;
            counts[best] += 1;
        }
        for (centers, sums, counts) |*c, sum, n| if (n != 0) {
            c.* = sum / @as(f64, @floatFromInt(n));
        };
    }
    for (staged, centers) |*x, c| x.* = @floatCast(c);
    var i = entries;
    while (i > 1) {
        i -= 1;
        seed = seed *% 6364136223846793005 +% 1442695040888963407;
        const j: usize = @intCast(seed % (i + 1));
        std.mem.swap(f32, &staged[i], &staged[j]);
    }
    @memcpy(out, staged);
}
