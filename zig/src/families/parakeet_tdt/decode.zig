//! The TDT greedy loop: a token and a duration a frame, blank always advances, symbols bounded.
const std = @import("std");
const cfg = @import("config.zig");
const joint_mod = @import("joint.zig");
const pred_mod = @import("prediction.zig");
const Config = cfg.Config;

pub const Model = struct {
    ctx: *anyopaque,
    eval: *const fn (ctx: *anyopaque, frame: usize, out: []f32) anyerror!void,
    emit: *const fn (ctx: *anyopaque, token: usize) anyerror!void,
};

pub const Options = struct {
    frames: usize,
    vocab: usize,
    blank: usize,
    durations: []const usize,
    max_symbols: usize,
    max_tokens: usize = 0, // zero: no token cap besides the frame and step guards
};

pub const Step = struct {
    frame: usize,
    token: usize,
    duration_index: usize,
    duration: usize,
    blank: bool,
    token_margin: f32,
    duration_margin: f32,
};

pub const Result = struct {
    tokens: []u32,
    steps: []Step,

    pub fn deinit(r: *Result, gpa: std.mem.Allocator) void {
        gpa.free(r.tokens);
        gpa.free(r.steps);
        r.* = undefined;
    }
};

pub fn greedy(gpa: std.mem.Allocator, model: Model, o: Options) !Result {
    if (o.vocab == 0 or o.blank >= o.vocab or o.durations.len == 0 or o.max_symbols == 0) return error.BadDecodeOptions;
    var tokens: std.ArrayListUnmanaged(u32) = .empty;
    errdefer tokens.deinit(gpa);
    var steps: std.ArrayListUnmanaged(Step) = .empty;
    errdefer steps.deinit(gpa);
    const logits = try gpa.alloc(f32, o.vocab + o.durations.len);
    defer gpa.free(logits);
    const vocab_logits = logits[0..o.vocab];
    const duration_logits = logits[o.vocab..];
    const budget = (o.frames +| 1) *| (o.max_symbols +| 1) +| 1;
    var frame: usize = 0;
    var symbols: usize = 0;
    while (frame < o.frames) {
        try model.eval(model.ctx, frame, logits);
        const tok = try top(vocab_logits);
        const dur = try top(duration_logits);
        const skip = o.durations[dur.index];
        try steps.append(gpa, .{
            .frame = frame,
            .token = tok.index,
            .duration_index = dur.index,
            .duration = skip,
            .blank = tok.index == o.blank,
            .token_margin = tok.margin,
            .duration_margin = dur.margin,
        });
        if (steps.items.len > budget) return error.DecodeDidNotTerminate;
        if (tok.index == o.blank) {
            frame +|= @max(skip, 1);
            symbols = 0;
            continue;
        }
        try tokens.append(gpa, @intCast(tok.index));
        try model.emit(model.ctx, tok.index);
        if (o.max_tokens > 0 and tokens.items.len >= o.max_tokens) break;
        if (skip > 0) {
            frame +|= skip;
            symbols = 0;
        } else {
            symbols += 1;
            if (symbols >= o.max_symbols) {
                frame +|= 1;
                symbols = 0;
            }
        }
    }
    return .{ .tokens = try tokens.toOwnedSlice(gpa), .steps = try steps.toOwnedSlice(gpa) };
}

const Top = struct { index: usize, margin: f32 };

fn top(logits: []const f32) !Top {
    if (logits.len == 0) return error.BadDecodeOptions;
    for (logits) |v| if (!std.math.isFinite(v)) return error.NonFiniteLogit;
    var best: usize = 0;
    var second: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > logits[best]) {
            second = logits[best];
            best = i;
        } else if (i != best and v > second) second = v;
    }
    return .{ .index = best, .margin = if (logits.len == 1) std.math.inf(f32) else logits[best] - second };
}

const Ctx = struct {
    joint: *const joint_mod.Joint,
    pred: *pred_mod.Prediction,
    enc: []const f32,
    d: usize,
    scratch: []f32,
};

fn eval(ctx: *anyopaque, frame: usize, out: []f32) anyerror!void {
    const c: *const Ctx = @ptrCast(@alignCast(ctx));
    if (frame >= c.enc.len / c.d) return error.FramePastEncoder;
    try c.joint.logits(c.enc[frame * c.d ..][0..c.d], c.pred.hidden(), c.scratch, out);
}

fn emit(ctx: *anyopaque, token: usize) anyerror!void {
    const c: *const Ctx = @ptrCast(@alignCast(ctx));
    _ = try c.pred.step(token);
}

/// Greedy TDT over enc [frames][d], starting on blank (or zero when blank-as-pad).
pub fn decode(gpa: std.mem.Allocator, c: Config, j: *const joint_mod.Joint, p: *pred_mod.Prediction, enc: []const f32, frames: usize) !Result {
    if (c.blank_as_pad) try p.startZero() else try p.start(c.blank);
    const scratch = try gpa.alloc(f32, c.joint_hidden);
    defer gpa.free(scratch);
    var ctx: Ctx = .{ .joint = j, .pred = p, .enc = enc, .d = c.encoder.d, .scratch = scratch };
    return greedy(gpa, .{ .ctx = &ctx, .eval = eval, .emit = emit }, .{
        .frames = frames,
        .vocab = c.vocab,
        .blank = c.blank,
        .durations = c.durations.slice(),
        .max_symbols = c.max_symbols,
    });
}
