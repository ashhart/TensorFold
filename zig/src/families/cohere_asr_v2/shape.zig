//! Cohere ASR v2 request admission: mel lengths, prompt and token budget to a checked shape plan, refusals by name.
const std = @import("std");
const cfg = @import("config.zig");
const encoder = @import("encoder.zig");

pub const Config = cfg.Config;
pub const Problem = cfg.Problem;
pub const Error = error{ BadRequest, NoAudio, TooLong, Overflow, OverBudget };

/// Mel lengths the encoder's FP32 valid mask counts exactly; longer items refuse whatever `max_mel_frames` allows.
pub const exact_mel_frames: u32 = 1 << 24;

/// Caller-set ceilings; `max_elements` 0 sets no element budget.
pub const Limits = struct {
    max_batch: u32 = 256,
    max_mel_frames: u32 = 1 << 24,
    max_elements: u64 = 0,
};

/// One batch: each item's real mel frames (padded to the longest), decoder prompt length and tokens to generate.
pub const Request = struct {
    mel_frames: []const u32,
    prompt: u32,
    new_tokens: u32,
    /// Whether the word timestamp and word boundary heads run.
    alignment: bool = false,
};

/// Element counts of every buffer the request sizes, batch included; the caller multiplies by its element width.
pub const Plan = struct {
    batch: u64,
    /// The longest item's mel frames: the padded encoder input.
    mel_frames: u64,
    /// Encoder frames of the padded input, the cross-attention key count.
    frames: u64,
    /// Decoder positions: the prompt and every generated token.
    positions: u64,
    mel: u64,
    encoder_hidden: u64,
    /// One encoder layer's attention scores, every head at once.
    encoder_scores: u64,
    /// Every decoder layer's cross-attention keys and values, projected once.
    cross_kv: u64,
    /// Every decoder layer's self-attention keys and values at the last position.
    self_kv: u64,
    prefill_logits: u64,
    step_logits: u64,
    timestamp_logits: u64,
    boundary_logits: u64,

    /// The sum of every counted buffer.
    pub fn elements(p: Plan) Error!u64 {
        var total: u64 = 0;
        inline for (.{ "mel", "encoder_hidden", "encoder_scores", "cross_kv", "self_kv", "prefill_logits", "step_logits", "timestamp_logits", "boundary_logits" }) |f| {
            total = std.math.add(u64, total, @field(p, f)) catch return error.Overflow;
        }
        return total;
    }
};

fn refuse(p: *Problem, e: Error, comptime fmt: []const u8, args: anytype) Error {
    var w: std.Io.Writer = .fixed(&p.bytes);
    w.print(fmt, args) catch {}; // full: the text is cut, not refused
    p.len = w.end;
    return e;
}

fn product(p: *Problem, what: []const u8, factors: []const u64) Error!u64 {
    var n: u64 = 1;
    for (factors) |f| n = std.math.mul(u64, n, f) catch return refuse(p, error.Overflow, "request: {s} overflows 64 bits", .{what});
    return n;
}

/// Encoder frames for `n` real mel frames: the keys the decoder sees, as the encoder's FP32 mask counts them.
pub fn validFrames(c: Config, n: u32) u64 {
    return encoder.maskLength(c.encoder, n);
}

/// Encoder frames a padded input of `n` mel frames occupies: the integer convolution extent buffers are sized by.
pub fn physicalFrames(c: Config, n: u32) u64 {
    return c.encoder.frames(n);
}

/// A batch's item count as u32, or a named refusal when the slice holds more than u32 can count.
pub fn batchCount(len: usize, p: *Problem) Error!u32 {
    return std.math.cast(u32, len) orelse refuse(p, error.TooLong, "request: batch {d} is past the 4294967295 items a plan counts", .{len});
}

/// The plan for `r` under `limits`, or a typed error with `p` naming the first field it cannot run.
pub fn admit(c: Config, r: Request, limits: Limits, p: *Problem) Error!Plan {
    const e = c.encoder;
    const d = c.decoder;
    const batch = try batchCount(r.mel_frames.len, p);
    if (batch == 0) return refuse(p, error.NoAudio, "request: the batch holds no audio", .{});
    if (batch > limits.max_batch) return refuse(p, error.TooLong, "request: batch {d} is past the limit {d}", .{ batch, limits.max_batch });
    var longest: u32 = 0;
    for (r.mel_frames, 0..) |n, i| {
        if (n > limits.max_mel_frames)
            return refuse(p, error.TooLong, "request: item {d} has {d} mel frames, past the limit {d}", .{ i, n, limits.max_mel_frames });
        if (n > exact_mel_frames)
            return refuse(p, error.TooLong, "request: item {d} has {d} mel frames, past the {d} the encoder's FP32 mask counts exactly", .{ i, n, exact_mel_frames });
        if (validFrames(c, n) == 0)
            return refuse(p, error.NoAudio, "request: item {d} has {d} mel frames, which leave no encoder frame", .{ i, n });
        longest = @max(longest, n);
    }
    if (r.prompt == 0) return refuse(p, error.BadRequest, "request: the prompt is empty; the decoder starts from decoder_start_token_id", .{});
    if (r.new_tokens == 0) return refuse(p, error.BadRequest, "request: new_tokens is 0", .{});
    const positions = @as(u64, r.prompt) + r.new_tokens;
    if (positions > d.max_pos)
        return refuse(p, error.TooLong, "request: prompt {d} and {d} new tokens are {d} positions, past max_position_embeddings {d}", .{ r.prompt, r.new_tokens, positions, d.max_pos });
    const frames = physicalFrames(c, longest);
    const al = c.alignment;
    const plan: Plan = .{
        .batch = batch,
        .mel_frames = longest,
        .frames = frames,
        .positions = positions,
        .mel = try product(p, "the mel input", &.{ batch, longest, e.mels }),
        .encoder_hidden = try product(p, "the encoder hidden state", &.{ batch, frames, e.hidden }),
        .encoder_scores = try product(p, "the encoder attention scores", &.{ batch, e.heads, frames, frames }),
        .cross_kv = try product(p, "the cross-attention keys and values", &.{ batch, d.layers, 2, frames, d.qWidth() }),
        .self_kv = try product(p, "the self-attention cache", &.{ batch, d.layers, 2, positions, d.kvWidth() }),
        .prefill_logits = try product(p, "the prompt logits", &.{ batch, r.prompt, d.vocab }),
        .step_logits = try product(p, "one step's logits", &.{ batch, d.vocab }),
        .timestamp_logits = if (r.alignment) try product(p, "the timestamp logits", &.{ batch, frames, al.vocab }) else 0,
        .boundary_logits = if (r.alignment) try product(p, "the boundary logits", &.{ batch, longest, 2 }) else 0,
    };
    const total = plan.elements() catch return refuse(p, error.Overflow, "request: the plan's total overflows 64 bits", .{});
    if (limits.max_elements != 0 and total > limits.max_elements)
        return refuse(p, error.OverBudget, "request: the plan needs {d} elements, past the budget {d}", .{ total, limits.max_elements });
    return plan;
}

/// Refuses a prompt whose ids leave the vocabulary or that does not open with decoder_start_token_id.
pub fn admitPrompt(c: Config, ids: []const u32, p: *Problem) Error!void {
    if (ids.len == 0) return refuse(p, error.BadRequest, "prompt: no tokens; the decoder starts from decoder_start_token_id", .{});
    if (ids[0] != c.tokens.decoder_start)
        return refuse(p, error.BadRequest, "prompt: opens with {d}, not decoder_start_token_id {d}", .{ ids[0], c.tokens.decoder_start });
    for (ids, 0..) |id, i| if (id >= c.decoder.vocab)
        return refuse(p, error.BadRequest, "prompt: token {d} is {d}, past the {d}-token vocabulary", .{ i, id, c.decoder.vocab });
}
