//! NVFP4 experts' prompt tiles with the decode form's sums (tf_nvfp4_fact_*); experts.zig re-exports it.
const std = @import("std");
const launch_ = @import("launch.zig");
const prompt_layout = @import("experts_prompt_layout.zig");
const Stream = @import("stream.zig").Stream;
const Plan = @import("grouped.zig").Plan;
const experts = @import("experts.zig");
const Nvfp4Experts = experts.Nvfp4Experts;
const Epi = experts.Epi;
const Rows = experts.Rows;
const Layer = experts.Layer;

/// SwiGLU gate-up, fp32 down, or bf16 down on 64-pair items: run's bits at every row, weights read once.
pub fn runFact(e: *const Nvfp4Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
    return run(e, s, epi, in, l, p, out, items, skip, false);
}

/// The same FACT arithmetic on 128-pair items: WM=2 shares each staged weight tile across two M-warps.
pub fn runFact128(e: *const Nvfp4Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
    return run(e, s, epi, in, l, p, out, items, skip, true);
}

fn run(e: *const Nvfp4Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, wide: bool) !void {
    const gate = epi == .up;
    if ((wide and epi == .down_bf16) or (gate and l.relu2)) return error.EpilogueNotBuilt;
    const nb = (if (gate) l.width else l.dims) / Nvfp4Experts.cols;
    if (items < 1) return;
    var a: launch_.Args = .{};
    a.add(in.x);
    a.add(@as(i32, @intCast(in.stride)));
    a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
    a.add(if (gate) l.up else l.down);
    a.add(if (gate) l.up_scale else l.down_scale);
    a.add(@as(i32, @intCast((if (gate) l.dims else l.width) / 32)));
    a.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
    a.add(if (gate) l.limit else @as(f32, 0.0));
    a.add(skip);
    const fi: usize = switch (epi) {
        .up => 0,
        .down_f32 => 1,
        .down_bf16 => 2,
    };
    const wn = if (wide) Nvfp4Experts.fact128_wn[fi] else Nvfp4Experts.fact_wn[fi];
    const sh = shape(gate, wide);
    const cfg: launch_.Config = .{ .grid = .{ .x = grid(items, nb, wn), .y = 1, .z = 1 }, .block = .{ .x = sh.threads, .y = 1, .z = 1 }, .shared = sh.shared };
    try launch_.launch(if (wide) e.fact128_fns[fi] else e.fact_fns[fi], cfg, s, &a);
}

/// A FACT launch's block threads and dynamic shared bytes: what `run` passes, and what its contract records must say.
pub fn shape(gate: bool, wide: bool) struct { threads: u32, shared: u32 } {
    const fi: usize = if (gate) 0 else 1;
    const wn = if (wide) Nvfp4Experts.fact128_wn[fi] else Nvfp4Experts.fact_wn[fi];
    const wm: usize = if (wide) 2 else 1;
    return .{ .threads = @intCast(wm * wn * 32), .shared = prompt_layout.promptSmemWM(if (gate) 2 else 1, wm, wn) };
}

/// Every item's ceil(nb / wn) column groups: prompt_body decodes blockIdx.x back into (item, group) the same way.
pub fn grid(items: usize, nb: usize, wn: usize) u32 {
    return @intCast(items * ((nb + wn - 1) / wn));
}

/// Prompt4<M, 4, WM, WN>'s staging as nvfp4_experts.cu declares it: 16*4*WM rows of 8 uint4, WN x 2 blocks of M*36.
fn prompt4Smem(m: usize, wm: usize, wn: usize) u32 {
    const su: u32 = @intCast(16 * 4 * wm * 8 + wn * 2 * m * 36);
    const stages: u32 = if (su * 16 * 4 <= 49152) 4 else if (su * 16 * 3 <= 49152) 3 else 2;
    return stages * su * 16;
}

test "experts FACT layout: FACT128's staging bytes are the kernel's, and the grid covers each column group once" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 41984), prompt_layout.promptSmemWM(1, 2, 4));
    try t.expectEqual(@as(u32, 51200), prompt_layout.promptSmemWM(2, 2, 4));
    for ([_][3]usize{ .{ 1, 2, 4 }, .{ 2, 2, 4 }, .{ 2, 1, 4 }, .{ 1, 1, 8 } }) |c| try t.expectEqual(prompt4Smem(c[0], c[1], c[2]), prompt_layout.promptSmemWM(c[0], c[1], c[2]));
    try t.expectEqual(@as(u32, 41984), shape(false, true).shared);
    try t.expectEqual(@as(u32, 51200), shape(true, true).shared);
    for ([_]usize{ 1, 3 }) |items| for ([_]usize{ 4, 8 }) |wn| for ([_]usize{ 1, 4, 5, 80, 81 }) |nb| {
        var seen: [3 * 81]u8 = @splat(0);
        const nbt = (nb + wn - 1) / wn;
        // as prompt_body decodes it: it = b / nbt, cbt = b - it * nbt, then min(wn, nb - cbt * wn) columns
        for (0..grid(items, nb, wn)) |b| {
            const it = b / nbt;
            const cbt = b - it * nbt;
            for (cbt * wn..@min(nb, cbt * wn + wn)) |cb| seen[it * nb + cb] += 1;
        }
        for (seen[0 .. items * nb]) |v| try t.expectEqual(@as(u8, 1), v);
    };
}

test {
    _ = @import("experts_pair.zig");
}
