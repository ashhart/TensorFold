const std = @import("std");
const host = @import("batch_host.zig");
const owner = @import("batch.zig");
const samp_mod = @import("sampler.zig");
const StreamSpec = owner.StreamSpec;
const WaveStats = host.WaveStats;
const StreamTokenCallback = owner.StreamTokenCallback;

pub fn runWave(
    self: anytype,
    shared_prefix: []const u32,
    specs: []const StreamSpec,
    out_lists: ?[]std.ArrayList(u32),
    out_alloc: std.mem.Allocator,
    on_token: ?StreamTokenCallback,
    cb_ctx: ?*anyopaque,
) !WaveStats {
    const n = specs.len;
    if (n == 0 or n > self.capacity_streams or self.m.max_rows == 0) return error.InvalidBatchSize;
    if (out_lists) |lists| {
        if (lists.len != n) return error.InvalidBatchSize;
    }
    for (specs) |spec| if (spec.delta_tokens.len >= self.max_suffix) return error.StreamKvBudgetExceeded;
    // No shared prefix and an empty delta leave no logits for a first token: refuse instead of emitting token 0.
    if (shared_prefix.len == 0) {
        for (specs) |spec| if (spec.max_tokens > 0 and spec.delta_tokens.len == 0) return error.EmptyPrompt;
    }
    const m = self.m;

    var state = try host.State.init(self.a, n);
    defer state.deinit(self.a);
    const pending = state.pending;
    const suffix_pos = state.suffix_pos;
    const done = state.done;
    const rngs = state.rngs;

    var stats = WaveStats{
        .per_stream_tokens = try host.zeroed(usize, self.a, n),
        .num_streams = n,
        .prefix_tokens = shared_prefix.len,
        .cached_tokens = try host.checkedCachedTokens(shared_prefix.len, n),
    };
    errdefer stats.deinit(self.a);

    try m.reset();
    const t0 = self.timeMs();
    var prefix_next_tok: u32 = 0;
    if (shared_prefix.len > 0) {
        prefix_next_tok = try m.prefill(shared_prefix);
    }
    stats.prefill_ms = self.timeMs() - t0;
    const prefix_len: u32 = m.pos;

    const t1 = self.timeMs();
    try self.forkGdnState(n);
    stats.fork_ms = self.timeMs() - t1;

    const t2 = self.timeMs();
    for (0..n) |sid| {
        rngs[sid] = samp_mod.Rng.init(specs[sid].sampling.seed +% sid);
        if (specs[sid].max_tokens == 0) {
            done[sid] = true;
            continue;
        }
        const first_tok = if (specs[sid].delta_tokens.len > 0) blk: {
            const ft = try self.prefillStreamDelta(sid, prefix_len, specs[sid].delta_tokens, specs[sid].sampling, &rngs[sid]);
            suffix_pos[sid] = @intCast(specs[sid].delta_tokens.len);
            break :blk ft;
        } else blk: {
            if (specs[sid].sampling.temperature > 1e-6 and shared_prefix.len > 0) {
                break :blk try m.sampleLogits(specs[sid].sampling, &rngs[sid], null);
            }
            break :blk prefix_next_tok;
        };

        if (m.c.isEos(first_tok)) {
            done[sid] = true;
            continue;
        }
        if (out_lists) |lists| try lists[sid].append(out_alloc, first_tok);
        if (on_token) |cb| {
            if (!cb(cb_ctx, sid, first_tok)) {
                done[sid] = true;
                continue;
            }
        }
        stats.per_stream_tokens[sid] += 1;
        stats.total_generated += 1;
        pending[sid] = first_tok;
        if (stats.per_stream_tokens[sid] >= specs[sid].max_tokens or suffix_pos[sid] + 1 >= self.max_suffix) {
            done[sid] = true;
        }
    }
    stats.delta_prefill_ms = self.timeMs() - t2;

    const t3 = self.timeMs();
    const active_sids = state.active_sids;
    const active_toks = state.active_toks;
    const active_spos = state.active_spos;

    while (true) {
        var b: usize = 0;
        for (0..n) |sid| {
            if (!done[sid]) {
                active_sids[b] = @intCast(sid);
                active_toks[b] = pending[sid];
                active_spos[b] = suffix_pos[sid];
                b += 1;
            }
        }
        if (b == 0) break;

        var base: usize = 0;
        while (base < b) {
            const end = host.chunkEnd(base, b, @min(@as(usize, 16), m.max_rows));
            try self.forwardBatch(prefix_len, active_sids[base..end], active_toks[base..end], active_spos[base..end]);
            for (base..end) |row| {
                const sid = active_sids[row];
                suffix_pos[sid] += 1;
                const next_tok = try self.sampleRow(row - base, specs[sid].sampling, &rngs[sid]);
                if (m.c.isEos(next_tok)) {
                    done[sid] = true;
                    continue;
                }
                if (out_lists) |lists| try lists[sid].append(out_alloc, next_tok);
                if (on_token) |cb| {
                    if (!cb(cb_ctx, sid, next_tok)) {
                        done[sid] = true;
                        continue;
                    }
                }
                stats.per_stream_tokens[sid] += 1;
                stats.total_generated += 1;
                pending[sid] = next_tok;
                if (stats.per_stream_tokens[sid] >= specs[sid].max_tokens or suffix_pos[sid] + 1 >= self.max_suffix) {
                    done[sid] = true;
                }
            }
            base = end;
        }
        stats.decode_steps += 1;
    }
    stats.decode_ms = self.timeMs() - t3;
    return stats;
}

test "stream wave: an empty shared prefix with an empty delta refuses before any reset or token" {
    const Model = struct {
        const Config = struct {
            fn isEos(_: @This(), _: u32) bool {
                return false;
            }
        };
        c: Config = .{},
        pos: u32 = 0,
        max_rows: u32 = 16,
        resets: usize = 0,
        fn reset(self: *@This()) !void {
            self.resets += 1;
        }
        fn prefill(self: *@This(), tokens: []const u32) !u32 {
            self.pos = @intCast(tokens.len);
            return 5;
        }
        fn sampleLogits(_: *@This(), _: samp_mod.SamplingParams, _: *samp_mod.Rng, _: ?*anyopaque) !u32 {
            return 7;
        }
    };
    const Engine = struct {
        a: std.mem.Allocator,
        m: *Model,
        capacity_streams: usize = 2,
        max_suffix: u32 = 8,
        fn timeMs(_: *const @This()) f64 {
            return 0;
        }
        fn forkGdnState(_: *@This(), _: usize) !void {}
        fn prefillStreamDelta(_: *@This(), _: usize, _: u32, _: []const u32, _: samp_mod.SamplingParams, _: *samp_mod.Rng) !u32 {
            return 6;
        }
        fn forwardBatch(_: *@This(), _: u32, _: []const u32, _: []const u32, _: []const u32) !void {}
        fn sampleRow(_: *@This(), _: usize, _: samp_mod.SamplingParams, _: *samp_mod.Rng) !u32 {
            return 6;
        }
    };
    const a = std.testing.allocator;
    var model: Model = .{};
    var eng = Engine{ .a = a, .m = &model };
    var outs: [2]std.ArrayList(u32) = .{ .empty, .empty };
    defer for (&outs) |*o| o.deinit(a);
    var specs = [_]StreamSpec{ .{ .delta_tokens = &.{3}, .max_tokens = 2 }, .{ .delta_tokens = &.{}, .max_tokens = 2 } };
    try std.testing.expectError(error.EmptyPrompt, runWave(&eng, &.{}, &specs, &outs, a, null, null));
    try std.testing.expectEqual(@as(usize, 0), model.resets);
    try std.testing.expectEqual(@as(usize, 0), outs[1].items.len);
    specs[1].max_tokens = 0;
    var stats = try runWave(&eng, &.{}, &specs, &outs, a, null, null);
    defer stats.deinit(a);
    try std.testing.expectEqualSlices(u32, &.{ 6, 6 }, outs[0].items);
    try std.testing.expectEqual(@as(usize, 0), outs[1].items.len);
}
