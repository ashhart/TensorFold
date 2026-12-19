//! Regression gate for row-width-invariant NemoChonk verification.
const std = @import("std");
const mtl = @import("metal");
const nc = @import("nemochonk");
const bench = @import("check_bench.zig");

const Fixture = struct {
    prompt: []const u32,
    output: []const u32,
    prefix: usize,
};
const flash = Fixture{
    .prompt = &.{
        1,     3,    212988, 11564, 1327, 36636, 21053, 18677, 1320, 4195,
        58077, 1046, 4,      34,    35,
    },
    .output = &.{
        2599,  36636, 21053, 18677,  5484, 68559,  1320, 1327, 32609, 2083,
        48569, 44615, 71068, 204321, 1398, 109973, 1044, 4107, 18677, 1413,
    },
    .prefix = 4,
};
const nano = Fixture{
    .prompt = &.{
        1,     3,    212988, 4087, 163876, 13648, 52694, 30615, 1320, 4195,
        58077, 1046, 4,      34,   35,
    },
    .output = &.{
        53533, 1870,   1460,   1263,   17806, 145948, 1721,   152627, 7031,   2655,
        1320,  1327,   147829, 1413,   51169, 24100,  108526, 11899,  1569,   1263,
        1834,  6597,   1398,   159160, 1046,  3055,   11899,  23153,  145576, 1320,
        1327,  147829, 2083,   104309, 10713, 1044,   31127,  1327,   52694,  1376,
        16565, 1413,   30615,  1046,   2,
    },
    .prefix = 37,
};

const Context = struct {
    model: *const nc.weights.Model,
    kernels: *const nc.kernels.Kernels,
    state: *nc.state.State,
    scratch: *nc.round.Scratch,
    queue: mtl.Queue,

    fn encode(c: Context, logits_rows: u32) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = c.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(c.model, c.kernels, c.state, c.scratch, enc, .{ .logits_rows = logits_rows });
        enc.end();
        try bench.runCmd(cb);
    }

    fn feed(c: Context, ids: []const u32, logits_rows: u32) !void {
        const rows: u32 = @intCast(ids.len);
        try c.scratch.load(c.state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, ids);
        try c.encode(logits_rows);
        c.state.advance(0, rows, true, rows);
    }

    fn resetPrefix(c: Context, f: Fixture) !void {
        c.state.reset(0);
        try c.feed(f.prompt[0..2], 0);
        try c.feed(f.prompt[2 .. f.prompt.len - 1], 0);
        try c.feed(f.prompt[f.prompt.len - 1 ..], 0);
        for (0..f.prefix) |i| try c.feed(f.output[i..][0..1], 0);
    }
};

pub fn run(
    gpa: std.mem.Allocator,
    model: *const nc.weights.Model,
    kernels: *const nc.kernels.Kernels,
    state: *nc.state.State,
    scratch: *nc.round.Scratch,
    queue: mtl.Queue,
) !void {
    const fixture = if (model.c.hidden >= 4096) flash else nano;
    const c = Context{ .model = model, .kernels = kernels, .state = state, .scratch = scratch, .queue = queue };
    const maximum = 16;
    const hidden: usize = model.c.hidden;
    const vocab: usize = model.c.vocab;
    const reference_hidden = try gpa.alloc(u16, maximum * hidden);
    defer gpa.free(reference_hidden);
    const reference_logits = try gpa.alloc(f32, maximum * vocab);
    defer gpa.free(reference_logits);
    var input: [maximum]u32 = undefined;
    var parents: [maximum]i32 = undefined;
    var reference_tokens: [maximum]u32 = undefined;

    // Teacher-force the same continuation in the serial reference and each verification width.
    try c.resetPrefix(fixture);
    for (0..maximum) |r| {
        input[r] = fixture.output[(fixture.prefix + r) % fixture.output.len];
        parents[r] = @as(i32, @intCast(r)) - 1;
        try c.feed(input[r..][0..1], 1);
        @memcpy(reference_hidden[r * hidden ..][0..hidden], scratch.h_final.slice(u16, hidden));
        @memcpy(reference_logits[r * vocab ..][0..vocab], scratch.logits.slice(f32, vocab));
        reference_tokens[r] = scratch.tokens.slice(u32, 1)[0];
    }

    var compared: usize = 0;
    for ([_]bool{ false, true }) |tree| {
        for ([_]u32{ 1, 2, 4, 8, 12, 16 }) |width| {
            try c.resetPrefix(fixture);
            if (tree) {
                try scratch.loadTree(state, 0, input[0..width], parents[0..width]);
            } else {
                try scratch.load(state, &.{.{ .slot = 0, .rows = width, .commit = false }}, input[0..width]);
            }
            try c.encode(width);
            const n: usize = width;
            if (!std.mem.eql(u16, reference_hidden[0 .. n * hidden], scratch.h_final.slice(u16, n * hidden)) or
                !std.mem.eql(u8, std.mem.sliceAsBytes(reference_logits[0 .. n * vocab]), std.mem.sliceAsBytes(scratch.logits.slice(f32, n * vocab))) or
                !std.mem.eql(u32, reference_tokens[0..n], scratch.tokens.slice(u32, n)))
            {
                std.debug.print("verification parity mismatch: tree={} width={d}\n", .{ tree, width });
                return error.VerificationParityMismatch;
            }
            compared += n;
        }
    }
    // A shared linear window can keep rows before a subsequent lone tree round.
    const kept: u32 = 4;
    const remaining: u32 = maximum - kept;
    try c.resetPrefix(fixture);
    try scratch.load(state, &.{.{ .slot = 0, .rows = maximum, .commit = false }}, &input);
    try c.encode(maximum);
    state.advance(0, maximum, false, kept);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.layer_tree.encodeLinearCommit(model, kernels, state, scratch, enc, 0, kept);
        enc.end();
        try bench.runCmd(cb);
    }
    state.streams[0].kept = 0;
    try scratch.loadTree(state, 0, input[kept..], parents[0..remaining]);
    try c.encode(remaining);
    if (!std.mem.eql(u16, reference_hidden[@as(usize, kept) * hidden ..], scratch.h_final.slice(u16, @as(usize, remaining) * hidden)) or
        !std.mem.eql(u8, std.mem.sliceAsBytes(reference_logits[@as(usize, kept) * vocab ..]), std.mem.sliceAsBytes(scratch.logits.slice(f32, @as(usize, remaining) * vocab))) or
        !std.mem.eql(u32, reference_tokens[kept..], scratch.tokens.slice(u32, remaining)))
    {
        return error.LinearToTreeParityMismatch;
    }
    compared += remaining;
    std.debug.print("verification parity: {d} rows, hidden states, logits and tokens bit-identical\n", .{compared});
}
