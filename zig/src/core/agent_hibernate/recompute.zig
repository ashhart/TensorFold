//! Recomputes a continuation by prefilling the snapshot's stored tokens on the target model, without its KV state.
const std = @import("std");
const fwd = @import("../gguf_forward.zig");
const format = @import("format.zig");
const sampler = @import("sampler.zig");
const runner = @import("gguf_runner.zig");
const Allocator = std.mem.Allocator;

pub const Options = struct {
    extra_tokens: []const u32 = &.{},
    steps: u32,
};

pub const Output = struct {
    gpa: Allocator,
    continuation_tokens: []u32,
    continuation_hash: [32]u8,
    prompt_hash: [32]u8,
    elapsed_us: u64,

    pub fn deinit(self: *Output) void {
        self.gpa.free(self.continuation_tokens);
        self.* = undefined;
    }
};

/// Prefills `tokens`, steps `extra_tokens`, and samples `steps` tokens using `header.sampling`.
pub fn run(
    gpa: Allocator,
    io: std.Io,
    rt: *const runner.LoadedRuntime,
    tokens: []const u32,
    header: format.Header,
    opts: Options,
) !Output {
    if (tokens.len == 0) return error.EmptyPrompt;
    const cfg = rt.model.info();
    const total_seq = tokens.len + opts.extra_tokens.len + opts.steps;
    if (total_seq > cfg.context_length) return error.ContextExceeded;
    const start = std.Io.Clock.awake.now(io);
    var cache = try fwd.KvCache.init(gpa, cfg, total_seq + 1);
    defer cache.deinit();
    var scratch = try fwd.Scratch.init(gpa, cfg, total_seq + 1);
    defer scratch.deinit();
    for (tokens, 0..) |tok, i| try fwd.stepToken(rt.model, &cache, &scratch, tok, i + 1 == tokens.len);
    for (opts.extra_tokens, 0..) |tok, i| try fwd.stepToken(rt.model, &cache, &scratch, tok, i + 1 == opts.extra_tokens.len);
    const cont = try gpa.alloc(u32, opts.steps);
    errdefer gpa.free(cont);
    var sampling = header.sampling;
    for (0..opts.steps) |step| {
        const next = try sampler.drawToken(gpa, cache.logits, cfg.vocab_size, sampling, cache.len);
        cont[step] = next;
        const need_logits = step + 1 < opts.steps;
        try fwd.stepToken(rt.model, &cache, &scratch, next, need_logits);
        sampling.rng_step = cache.len;
    }
    const prompt_slice = tokens[0..@min(tokens.len, header.prompt_len)];
    const elapsed_ns = start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    return .{
        .gpa = gpa,
        .continuation_tokens = cont,
        .continuation_hash = runner.hashTokenIds(cont),
        .prompt_hash = runner.hashTokenIds(prompt_slice),
        .elapsed_us = @intCast(@max(0, @divTrunc(elapsed_ns, 1000))),
    };
}
