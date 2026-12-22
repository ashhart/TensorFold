//! ERNIE 5.5 split ckv and router. The prompt lane borrows the module owned by the regular lane.
const std = @import("std");
const cuda = @import("cuda");
const q = cuda.qmmf;

pub fn load(base: *const q.Lane, d: *const cuda.Driver) !q.Lane {
    var copy = base.*;
    try copy.loadPrompt(d);
    if (copy.prompt == null) return error.PromptUnavailable;
    return copy;
}

pub fn serving(base: *const q.Lane, d: *const cuda.Driver) ?q.Lane {
    const copy = load(base, d) catch |err| {
        std.log.warn("ernie5_5: BF16 prompt tiles disabled, lane fallback ({t})", .{err});
        return null;
    };
    std.log.info("ernie5_5: BF16 prompt tiles loaded, TP2 ckv/router 1024x4096 SK=8 f32, SMs={d}", .{copy.prompt_sms});
    return copy;
}

/// Only offer the borrowed lane to this projection family. Lane.usesPrompt still owns the grid gate.
pub fn laneFor(
    base: *const q.Lane,
    prompt: ?*const q.Lane,
    m: usize,
    w: q.Weight,
    out: q.Out,
    ldx: usize,
) *const q.Lane {
    const copy = prompt orelse return base;
    if (m < q.prompt_rows or w.mode != .bf16 or out != .f32 or w.n != 1024 or w.k != 4096 or ldx != w.k)
        return base;
    return if (q.slices(w) == 8) copy else base;
}

test "only ckv and router can use the borrowed lane and the original grid gate still applies" {
    const expect = std.testing.expect;
    const base: q.Lane = undefined;
    var copy: q.Lane = undefined;
    copy.prompt = @as([2][2]cuda.Function, @splat(@splat(undefined)));
    copy.prompt_sms = 48;
    copy.clusters = true;
    const w = cuda.modelopt.bf16Weight(16, 1024, 4096);
    for ([_]usize{ 1, 8, 256, 511 }) |m|
        try expect(laneFor(&base, &copy, m, w, .f32, 4096) == &base);
    for ([_]usize{ 512, 513, 1024, 1856, 2048 }) |m| {
        try expect(laneFor(&base, &copy, m, w, .f32, 4096) == &copy);
        try expect(copy.usesPrompt(m, w));
    }
    copy.prompt_sms = 64;
    try expect(!copy.usesPrompt(512, w));
    try expect(copy.usesPrompt(513, w));
    try expect(laneFor(&base, null, 1024, w, .f32, 4096) == &base);
    try expect(laneFor(&base, &copy, 1024, w, .bf16, 4096) == &base);
    try expect(laneFor(&base, &copy, 1024, w, .f32, 8192) == &base);
    try expect(laneFor(&base, &copy, 1024, try q.pinned(w, 4), .f32, 4096) == &base);
    for ([_]usize{ 64, 128 }) |n| {
        const narrow = cuda.modelopt.bf16Weight(16, n, 4096);
        try expect(laneFor(&base, &copy, 2048, narrow, .f32, 4096) == &base);
    }
    for ([_]q.Mode{ .fp8g, .mxfp8, .fp4 }) |mode| {
        var other = w;
        other.mode = mode;
        try expect(laneFor(&base, &copy, 1024, other, .f32, 4096) == &base);
    }
}
