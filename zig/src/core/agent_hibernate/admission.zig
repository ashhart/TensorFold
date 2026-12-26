//! Runs the admission gate's choice: exact snapshot thaw or recompute from the snapshot's stored tokens.
const std = @import("std");
const format = @import("format.zig");
const gate = @import("gate.zig");
const runner = @import("gguf_runner.zig");
const recompute = @import("recompute.zig");
const Allocator = std.mem.Allocator;

pub const Result = struct {
    gpa: Allocator,
    decision: gate.Decision,
    header: format.Header,
    continuation_tokens: []u32,
    continuation_hash: [32]u8,
    prompt_hash: [32]u8,
    tool_state_json: []u8,
    elapsed_us: u64,

    pub fn deinit(self: *Result) void {
        self.gpa.free(self.continuation_tokens);
        self.gpa.free(self.tool_state_json);
        self.* = undefined;
    }
};

pub fn targetOf(rt: *const runner.LoadedRuntime) gate.Target {
    const cfg = rt.model.info();
    return .{
        .model_digest = rt.model_digest,
        .contract_digest = rt.contract_digest,
        .backend = .cpu_gguf_f32,
        .kv_layout = .f32_split16,
        .layers = cfg.layers,
        .kv_heads = cfg.kv_heads,
        .head_dim = cfg.head_dim,
        .vocab_size = cfg.vocab_size,
    };
}

/// Decides the route from the snapshot header and measured rates, then runs it.
pub fn run(
    gpa: Allocator,
    io: std.Io,
    rt: *const runner.LoadedRuntime,
    tfsnap_bytes: []const u8,
    extra_tokens: []const u32,
    steps: u32,
    rates: gate.Rates,
) !Result {
    const info = try format.inspect(tfsnap_bytes);
    const decision = gate.decide(info.header, targetOf(rt), rates);
    if (decision.route == .snapshot) {
        var thawed = try runner.runThaw(gpa, io, rt, tfsnap_bytes, .{ .steps = steps, .extra_tokens = extra_tokens });
        defer thawed.deinit();
        const cont = try gpa.dupe(u32, thawed.continuation_tokens);
        errdefer gpa.free(cont);
        return .{
            .gpa = gpa,
            .decision = decision,
            .header = thawed.header,
            .continuation_tokens = cont,
            .continuation_hash = thawed.continuation_hash,
            .prompt_hash = thawed.prompt_hash,
            .tool_state_json = try gpa.dupe(u8, thawed.tool_state_json),
            .elapsed_us = thawed.thaw_us,
        };
    }
    var prefix = try format.readPrefix(gpa, tfsnap_bytes);
    defer prefix.deinit();
    var out = try recompute.run(gpa, io, rt, prefix.tokens, prefix.header, .{ .steps = steps, .extra_tokens = extra_tokens });
    defer out.deinit();
    const cont = try gpa.dupe(u32, out.continuation_tokens);
    errdefer gpa.free(cont);
    return .{
        .gpa = gpa,
        .decision = decision,
        .header = prefix.header,
        .continuation_tokens = cont,
        .continuation_hash = out.continuation_hash,
        .prompt_hash = out.prompt_hash,
        .tool_state_json = try gpa.dupe(u8, prefix.tool_state_json),
        .elapsed_us = out.elapsed_us,
    };
}
