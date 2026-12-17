//! Exact scalar model of the shared serving adapter's BF16 argmax projection.
const r = @import("metal_fused_router.zig");

fn reduce32(input: [32]f32) f32 {
    var values = input;
    var off: usize = 16;
    while (off != 0) : (off >>= 1) {
        const old = values;
        for (0..32) |i| values[i] = old[i] + old[i ^ off];
    }
    return values[0];
}

pub fn column(x: []const u16, w: []const u16, aligned: bool) f32 {
    var total: f32 = 0;
    var first: usize = 0;
    if (aligned) {
        while (first + 512 <= x.len) : (first += 512) {
            for (0..8) |group| {
                var p: [4][8]f32 = undefined;
                for (0..4) |lane| for (0..8) |j| {
                    const i = first + group * 64 + lane * 8 + j;
                    p[lane][j] = @mulAdd(f32, r.bf16ToF32(x[i]), r.bf16ToF32(w[i]), 0);
                    p[lane][j] = @mulAdd(f32, r.bf16ToF32(x[i + 32]), r.bf16ToF32(w[i + 32]), p[lane][j]);
                };
                for ([_]usize{ 2, 1 }) |off| {
                    const old = p;
                    for (0..4) |lane| for (0..8) |j| {
                        p[lane][j] = old[lane][j] + old[lane ^ off][j];
                    };
                }
                const v = p[0];
                total += ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
            }
        }
    }
    while (first < x.len) : (first += 64) {
        var lanes: [32]f32 = @splat(0);
        for (0..32) |lane| {
            var i = first + lane;
            while (i < @min(first + 64, x.len)) : (i += 32) {
                lanes[lane] = @mulAdd(f32, r.bf16ToF32(x[i]), r.bf16ToF32(w[i]), lanes[lane]);
            }
        }
        total += reduce32(lanes);
    }
    return total;
}
