//! Bounded opt-in cross-session aggregate prefill scheduling for Qwen4 CUDA with exact solo parity.
const arena = @import("arena.zig");
const admission = @import("native_admission.zig");

/// Maximum concurrent sessions admitted into one aggregate prefill call: per-pass segments sit on the stack.
pub const max_streams: usize = 64;

/// Maximum per-prompt token length accepted by aggregate prefill (capped by model context).
pub const max_prompt_rows: usize = 8192;

/// Maximum queued segments between CUDA stream synchronizations to bound copy-source custody.
pub const drain_segment_cap: usize = 64;

comptime {
    if (max_streams > drain_segment_cap) @compileError("one pass's segments must fit one drain window");
}

/// Aggregate prefill activates only when opted in on CUDA without wide prefill and with >1 lane.
pub fn enabled(l: anytype) bool {
    const E = @TypeOf(l.e.*);
    return l.aggregate_prefill and E.Gpu.kind == .cuda and l.e.o.prefill_window == 0 and l.lanes.len > 1;
}

pub fn manyRows(l: anytype) u32 {
    if (!enabled(l)) return 0;
    return @intCast(@min(max_prompt_rows, l.e.o.capacity));
}

pub fn manyStreams(l: anytype) u32 {
    if (!enabled(l)) return 0;
    return @intCast(@min(max_streams, l.lanes.len));
}

/// Minimal LM-head row selection for a packed chunk whose finishing segments sit at the tail.
pub fn selectHeadRows(total_rows: usize, first_finish: ?usize) arena.HeadRows {
    const start = first_finish orelse return .none;
    if (start + 1 == total_rows) return .last;
    return .{ .window = .{ .start = start, .count = total_rows - start } };
}

pub fn run(l: anytype, streams: anytype) !bool {
    return runMode(l, streams, null, &.{});
}

pub fn runFeatures(l: anytype, streams: anytype, taps: []const u32, sink: anytype) !bool {
    return runMode(l, streams, sink, taps);
}

fn runMode(l: anytype, streams: anytype, sink: anytype, taps: []const u32) !bool {
    const E = @TypeOf(l.e.*);
    const has_sink = @TypeOf(sink) != @TypeOf(null);
    if (!enabled(l) or streams.len < 2 or streams.len > max_streams) return false;
    if (!l.e.healthy()) return error.Qwen4EngineFailed;
    if (l.e.trace != null or l.e.loopPromptSplit()) return false;
    if (l.e.loop4hc != null or l.e.hc_cascade != null) return false;
    if (has_sink) {
        if (!l.e.features or !l.kept(taps)) return error.Qwen4FeatureTaps;
    }
    var free: usize = 0;
    for (l.lanes) |lane| free += @intFromBool(lane.stream == null);
    if (streams.len > free) return false;
    const rows = @min(@as(usize, 128), @min(l.e.plan.rows, try admission.verifyRows(l.e.o)));
    const window = l.e.o.window;
    if (window == 0 or window > 16 or rows < window) return false;
    const base_limit = @min(max_prompt_rows, l.e.o.capacity);
    const prompt_limit = if (!has_sink and l.e.features) @min(base_limit, l.e.featureRows()) else base_limit;
    for (streams, 0..) |s, i| {
        for (streams[0..i]) |prior| if (prior == s) return false;
        for (l.lanes) |lane| if (lane.stream == s) return false;
        if (s.isCancelled() or s.yields()) return false;
        if (s.prompt_len == 0 or s.prompt_len > prompt_limit or s.prompt_len > l.e.o.capacity) return false;
        if (s.max_new > l.e.o.capacity - s.prompt_len) return false;
        if (s.images.len != 0 or s.embedding != null or s.reuse.saved != null) return false;
        if (s.logprobs != null or s.prompt_logprobs != null) return false;
        for (s.chunks) |cut| if (cut > 0 and cut < s.prompt_len) return false;
        for (s.reuse.marks) |cut| if (cut > 0 and cut < s.prompt_len) return false;
        for (s.prompt()) |token| if (token >= l.e.c.vocab) return false;
    }
    var acquired: usize = 0;
    var pending_drain = false;
    errdefer {
        if (pending_drain and l.e.healthy()) l.e.backend.drain() catch l.e.fail();
        for (streams[0..acquired]) |s| {
            l.backend().release(s);
            s.cached = 0;
            s.fill_at.store(0, .release);
        }
    }
    for (streams) |s| {
        _ = try l.acquire(s);
        acquired += 1;
    }
    var segments: [max_streams]E.Segment = undefined;
    var selected: [max_streams]usize = undefined;
    var nf_idx: [max_streams]usize = undefined;
    var nf_len: [max_streams]usize = undefined;
    var fin_idx: [max_streams]usize = undefined;
    var fin_len: [max_streams]usize = undefined;
    var cursor: usize = 0;
    var queued_segments: usize = 0;
    while (true) {
        var nf_count: usize = 0;
        var nf_rows: usize = 0;
        var fin_count: usize = 0;
        var used: usize = 0;
        var next_cursor: ?usize = null;
        for (0..streams.len) |step| {
            const i = (cursor + step) % streams.len;
            const s = streams[i];
            if (s.isCancelled()) return error.Cancelled;
            if (s.yields()) return error.Yielded;
            const lane = try l.find(s);
            if (lane.filled == s.prompt_len) continue;
            const n = @min(window, s.prompt_len - lane.filled);
            if (n > rows - used) {
                if (next_cursor == null) next_cursor = i;
                continue;
            }
            if (lane.filled + n == s.prompt_len) {
                fin_idx[fin_count] = i;
                fin_len[fin_count] = n;
                fin_count += 1;
            } else {
                nf_idx[nf_count] = i;
                nf_len[nf_count] = n;
                nf_count += 1;
                nf_rows += n;
            }
            used += n;
        }
        const count = nf_count + fin_count;
        if (count == 0) break;
        cursor = next_cursor orelse 0;
        var out_i: usize = 0;
        var skip_taps = l.e.features and l.e.tap_count > 0 and l.tap_reach > 0;
        for (nf_idx[0..nf_count], nf_len[0..nf_count]) |i, n| {
            const s = streams[i];
            const lane = try l.find(s);
            segments[out_i] = .{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..][0..n], .commit_mode = .full_or_zero };
            selected[out_i] = i;
            skip_taps = skip_taps and (lane.filled + n <= (s.prompt_len - 1) -| l.tap_reach);
            out_i += 1;
        }
        for (fin_idx[0..fin_count], fin_len[0..fin_count]) |i, n| {
            const s = streams[i];
            const lane = try l.find(s);
            segments[out_i] = .{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..][0..n], .commit_mode = .full_or_zero };
            selected[out_i] = i;
            skip_taps = skip_taps and (lane.filled + n <= (s.prompt_len - 1) -| l.tap_reach);
            out_i += 1;
        }
        const first_finish: ?usize = if (fin_count > 0) nf_rows + fin_len[0] - 1 else null;
        const head_rows = selectHeadRows(used, first_finish);
        var problem: @import("config.zig").Problem = .{};
        if (@hasDecl(E, "forwardRowsPrefill")) {
            try l.e.forwardRowsPrefill(segments[0..count], head_rows, true, skip_taps, E.NoDraw{}, &problem);
        } else try l.e.forwardRowsMode(segments[0..count], head_rows, true, E.NoDraw{}, &problem);
        for (segments[0..count], selected[0..count]) |seg, i| {
            const lane = try l.find(streams[i]);
            try l.e.keep(lane.slot.?, seg.tokens.len);
        }
        pending_drain = true;
        queued_segments += count;
        for (segments[0..count], selected[0..count]) |seg, i| {
            const lane = try l.find(streams[i]);
            const start = lane.filled;
            lane.filled += seg.tokens.len;
            if (has_sink) if (!skip_taps) {
                const f: @TypeOf(l.*).Features = .{
                    .buffer = 0,
                    .rows = @intCast(seg.tokens.len),
                    .row_bytes = @intCast(l.e.featureRowBytes()),
                    .space = .device,
                    .dtype = .bf16,
                };
                try sink.take(sink.ptr, streams[i], f, start);
            };
        }
        if (queued_segments >= drain_segment_cap) {
            l.e.backend.drain() catch |err| {
                l.e.fail();
                return err;
            };
            pending_drain = false;
            queued_segments = 0;
            for (streams) |s| {
                const lane = try l.find(s);
                s.fill_at.store(@intCast(lane.filled), .release);
            }
        }
    }
    if (pending_drain) {
        l.e.backend.drain() catch |err| {
            l.e.fail();
            return err;
        };
        pending_drain = false;
    }
    for (streams) |s| {
        const lane = try l.find(s);
        s.fill_at.store(@intCast(lane.filled), .release);
        for (s.reuse.marks) |cut| if (cut == s.prompt_len) {
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(cut));
            break;
        };
    }
    return true;
}
