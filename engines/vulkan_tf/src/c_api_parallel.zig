// C ABI implementation exported by libvulkantf / vulkantf.dll matching include/vulkan_tf.h.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const os = @import("os.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const samp_mod = @import("sampler.zig");
const srv_mod = @import("server.zig");
const pcache_mod = @import("prefix_cache.zig");
const drafter_mod = @import("drafter.zig");
const batch_mod = @import("batch.zig");
const vision_mod = @import("vision.zig");
const conv_mod = @import("convert.zig");
const tfq3_conv = @import("tfq3_convert.zig");
const gguf = @import("gguf.zig");
const inkling2 = @import("inkling2.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;

const owner = @import("c_api.zig");
const VkTfEngine = owner.VkTfEngine;
const VkTfGenOptions = owner.VkTfGenOptions;
const VkTfStats = owner.VkTfStats;
const VkTfTokenCb = owner.VkTfTokenCb;
const VkTfWaveTokenCb = owner.VkTfWaveTokenCb;
const cSliceOpt = owner.cSliceOpt;
const fillStats = owner.fillStats;

pub const PrepareError = error{
    InvalidStreamCount,
    NullInputPointer,
    EmptyPrompt,
    ContextLengthExceeded,
    StatsBudgetExceeded,
    EncodeFailed,
    OutOfMemory,
};

pub const PreparedWave = struct {
    shared_ids: []u32 = &.{},
    delta_owned: [][]u32 = &.{},
    specs: []batch_mod.StreamSpec = &.{},

    pub fn deinit(self: *PreparedWave, a: std.mem.Allocator) void {
        for (self.delta_owned) |d| {
            if (d.len > 0) a.free(d);
        }
        if (self.delta_owned.len > 0) a.free(self.delta_owned);
        if (self.specs.len > 0) a.free(self.specs);
        if (self.shared_ids.len > 0) a.free(self.shared_ids);
        self.* = .{};
    }
};

pub fn prepareWave(
    a: std.mem.Allocator,
    tok: anytype,
    max_ctx: u32,
    shared_ptr: ?[*]const u8,
    shared_len: usize,
    n_streams: u32,
    opt_deltas: ?[*]const ?[*]const u8,
    delta_lens: ?[*]const usize,
    max_tokens_arr: ?[*]const u32,
    temps_arr: ?[*]const f32,
    check_stats: bool,
) PrepareError!PreparedWave {
    batch_mod.host.admit(0, n_streams) catch return error.InvalidStreamCount;
    if (shared_len > 0 and shared_ptr == null) return error.NullInputPointer;
    const lens_ptr = delta_lens orelse return error.NullInputPointer;
    for (0..n_streams) |i| {
        const dlen = lens_ptr[i];
        if (dlen > 0) {
            const ptrs = opt_deltas orelse return error.NullInputPointer;
            if (ptrs[i] == null) return error.NullInputPointer;
        } else if (shared_len == 0) {
            return error.EmptyPrompt;
        }
    }
    if (max_ctx == 0) return error.ContextLengthExceeded;

    var prep: PreparedWave = .{};
    errdefer prep.deinit(a);

    if (shared_len > 0) {
        prep.shared_ids = tok.encode(a, shared_ptr.?[0..shared_len]) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else error.EncodeFailed;
        };
    }
    prep.delta_owned = try a.alloc([]u32, n_streams);
    @memset(prep.delta_owned, &.{});
    prep.specs = try a.alloc(batch_mod.StreamSpec, n_streams);

    for (0..n_streams) |i| {
        const dlen = lens_ptr[i];
        if (dlen > 0) {
            prep.delta_owned[i] = tok.encode(a, opt_deltas.?[i].?[0..dlen]) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else error.EncodeFailed;
            };
        }
        const total_in = std.math.add(usize, prep.shared_ids.len, prep.delta_owned[i].len) catch {
            return error.ContextLengthExceeded;
        };
        if (total_in == 0) return error.EmptyPrompt;
        if (total_in >= max_ctx) return error.ContextLengthExceeded;
        const req_max = if (max_tokens_arr) |arr| arr[i] else 128;
        const raw_temp = if (temps_arr) |arr| arr[i] else 0.0;
        const req_temp: f32 = if (std.math.isFinite(raw_temp) and raw_temp >= 0.0) raw_temp else 0.0;
        const avail: u32 = @intCast(@as(usize, max_ctx) - total_in);
        prep.specs[i] = .{
            .delta_tokens = prep.delta_owned[i],
            .max_tokens = @min(req_max, avail),
            .sampling = .{
                .temperature = req_temp,
                .seed = 42 +% i,
            },
        };
    }
    if (check_stats) {
        batch_mod.host.checkCStatsBudget(prep.shared_ids.len, n_streams, prep.specs[0..n_streams]) catch {
            return error.StatsBudgetExceeded;
        };
    }
    return prep;
}

pub fn vktf_stream_parallel(
    eng: ?*VkTfEngine,
    shared_ptr: ?[*]const u8,
    shared_len: usize,
    n_streams: u32,
    deltas_ptrs: ?[*]const ?[*]const u8,
    delta_lens: ?[*]const usize,
    max_tokens_arr: ?[*]const u32,
    temps_arr: ?[*]const f32,
    cb: VkTfWaveTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*VkTfStats,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    var prep = prepareWave(
        e.a,
        &e.tok,
        e.maxContext(),
        shared_ptr,
        shared_len,
        n_streams,
        deltas_ptrs,
        delta_lens,
        max_tokens_arr,
        temps_arr,
        out_stats != null,
    ) catch |err| return switch (err) {
        error.InvalidStreamCount => -2,
        error.NullInputPointer, error.EmptyPrompt => -5,
        error.ContextLengthExceeded => -6,
        error.StatsBudgetExceeded => -7,
        error.EncodeFailed, error.OutOfMemory => -3,
    };
    defer prep.deinit(e.a);
    const shared_ids = prep.shared_ids;
    const specs = prep.specs;

    const WaveBridge = struct {
        tok: *Tokenizer,
        cb: VkTfWaveTokenCb,
        ud: ?*anyopaque,

        fn onTok(raw: ?*anyopaque, sid: usize, tok_id: u32) bool {
            const b: *@This() = @ptrCast(@alignCast(raw.?));
            if (b.cb) |f| {
                const piece = b.tok.decodeToken(tok_id);
                return f(b.ud, @intCast(sid), tok_id, piece.ptr, piece.len) != 0;
            }
            return true;
        }
    };
    var wb = WaveBridge{ .tok = &e.tok, .cb = cb, .ud = user_data };
    const zig_wcb: ?batch_mod.StreamTokenCallback = if (cb != null) WaveBridge.onTok else null;

    if (!e.wave_unsupported and e.wave_runner == null) {
        switch (e.backend) {
            .standard => |m| {
                const ms: u32 = @min(m.max_context, 2048);
                e.wave_runner = batch_mod.WaveRunner.init(e.a, m, n_streams, ms) catch |err| blk: {
                    if (err != error.Unsupported) return -3;
                    e.wave_unsupported = true;
                    break :blk null;
                };
            },
            .inkling2 => {
                e.wave_unsupported = true;
            },
        }
    }

    var wstats: batch_mod.WaveStats = .{};
    defer wstats.deinit(e.a);
    if (e.wave_runner) |*wr| {
        wr.ensureCapacity(n_streams) catch return -3;
        wstats = wr.streamParallel(shared_ids, specs[0..n_streams], zig_wcb, &wb) catch return -4;
    } else {
        wstats.num_streams = n_streams;
        wstats.prefix_tokens = shared_ids.len;
        wstats.per_stream_tokens = batch_mod.host.zeroed(usize, e.a, n_streams) catch return -3;
        var full_ids: std.ArrayList(u32) = .empty;
        defer full_ids.deinit(e.a);
        for (0..n_streams) |sid| {
            full_ids.clearRetainingCapacity();
            full_ids.appendSlice(e.a, shared_ids) catch return -3;
            full_ids.appendSlice(e.a, specs[sid].delta_tokens) catch return -3;
            const SeqBridge = struct {
                wb: *WaveBridge,
                sid: usize,
                fn onTok(raw: ?*anyopaque, tid: u32) bool {
                    const sb: *@This() = @ptrCast(@alignCast(raw.?));
                    return WaveBridge.onTok(sb.wb, sb.sid, tid);
                }
            };
            var sb = SeqBridge{ .wb = &wb, .sid = sid };
            const scb: model_mod.TokenCallback = if (cb != null) SeqBridge.onTok else null;
            const st = switch (e.backend) {
                .standard => |m| m.generate(full_ids.items, .{
                    .max_tokens = specs[sid].max_tokens,
                    .sampling = specs[sid].sampling,
                    .stop_on_eos = true,
                }, scb, &sb) catch return -4,
                .inkling2 => |ink2| srv_mod.runInkling2Generate(
                    e.a,
                    ink2,
                    full_ids.items,
                    .{
                        .max_tokens = specs[sid].max_tokens,
                        .sampling = specs[sid].sampling,
                        .stop_on_eos = true,
                    },
                    e.dspark_draft_depth,
                    false,
                    null,
                    scb,
                    &sb,
                ) catch return -4,
            };
            wstats.per_stream_tokens[sid] = st.completion_tokens;
            wstats.total_generated = std.math.add(usize, wstats.total_generated, st.completion_tokens) catch return -7;
            wstats.prefill_ms += st.prefill_ms;
            wstats.decode_ms += st.decode_ms;
        }
    }

    if (out_stats) |os_ptr| {
        const counts = batch_mod.host.checkedCStatsCounts(wstats) catch return -7;
        const total_ms = wstats.prefill_ms + wstats.fork_ms + wstats.delta_prefill_ms + wstats.decode_ms;
        os_ptr.* = .{
            .prompt_tokens = counts.prompt_tokens,
            .completion_tokens = counts.completion_tokens,
            .rounds = counts.rounds,
            .drafts_accepted = 0,
            .drafts_proposed = 0,
            .cached_tokens = counts.cached_tokens,
            .prefill_ms = wstats.prefill_ms,
            .decode_ms = wstats.decode_ms,
            .total_ms = total_ms,
            .tok_per_sec = wstats.decodeTokPerSec(),
        };
    }
    return 0;
}

test "c_api_parallel: null delta pointers and mismatched shared_ptr/shared_len refuse before allocation" {
    // The exported C entry itself: its declared parameters take the NULLs a C caller may pass.
    const call = owner.vktf_stream_parallel;

    var fake_model: Model = undefined;
    fake_model.max_context = 128;
    var fake_eng: VkTfEngine = undefined;
    fake_eng.a = std.testing.allocator;
    fake_eng.backend = .{ .standard = &fake_model };

    // Null delta_lens, null deltas_ptrs, null element, and mismatched shared_ptr/shared_len refuse with -5.
    try std.testing.expectEqual(@as(i32, -1), call(null, null, 0, 1, null, null, null, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -2), call(&fake_eng, null, 0, 0, null, null, null, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -5), call(&fake_eng, null, 0, 1, null, null, null, null, null, null, null));
    const lens1 = [_]usize{3};
    try std.testing.expectEqual(@as(i32, -5), call(&fake_eng, null, 0, 1, null, &lens1, null, null, null, null, null));
    const ptrs_null = [_]?[*]const u8{null};
    try std.testing.expectEqual(@as(i32, -5), call(&fake_eng, null, 0, 1, &ptrs_null, &lens1, null, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -5), call(&fake_eng, null, 4, 1, &ptrs_null, &lens1, null, null, null, null, null));
    const lens0 = [_]usize{0};
    try std.testing.expectEqual(@as(i32, -5), call(&fake_eng, null, 0, 1, null, &lens0, null, null, null, null, null));
}

test "c_api_parallel: prepareWave validates context bounds, temperatures, stats budget, and OOM cleanup" {
    const FakeTok = struct {
        calls: usize = 0,
        fn encode(self: *@This(), a: std.mem.Allocator, text: []const u8) ![]u32 {
            self.calls += 1;
            const out = try a.alloc(u32, text.len);
            for (text, 0..) |ch, i| out[i] = ch;
            return out;
        }
    };

    const a = std.testing.allocator;
    const d0 = "abc";
    const d1 = "de";
    const ptrs = [_]?[*]const u8{ d0.ptr, d1.ptr };
    const lens = [_]usize{ d0.len, d1.len };
    const maxs = [_]u32{ 50, 2 };
    const temps = [_]f32{ 0.7, std.math.nan(f32) };

    var tok = FakeTok{};
    var prep = try prepareWave(a, &tok, 10, "xy".ptr, 2, 2, &ptrs, &lens, &maxs, &temps, true);
    defer prep.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), tok.calls);
    try std.testing.expectEqualSlices(u32, &.{ 'x', 'y' }, prep.shared_ids);
    try std.testing.expectEqual(@as(u32, 5), prep.specs[0].max_tokens);
    try std.testing.expectEqual(@as(u32, 2), prep.specs[1].max_tokens);
    try std.testing.expectEqual(@as(f32, 0.7), prep.specs[0].sampling.temperature);
    try std.testing.expectEqual(@as(f32, 0.0), prep.specs[1].sampling.temperature);

    // Context limit exceeded refuses cleanly without leaking prior encoded deltas.
    var tok_ctx = FakeTok{};
    try std.testing.expectError(error.ContextLengthExceeded, prepareWave(a, &tok_ctx, 5, "xy".ptr, 2, 2, &ptrs, &lens, null, null, false));

    // Zero context refuses before invoking tokenizer.
    var tok_zero = FakeTok{};
    try std.testing.expectError(error.ContextLengthExceeded, prepareWave(a, &tok_zero, 0, "xy".ptr, 2, 2, &ptrs, &lens, null, null, false));
    try std.testing.expectEqual(@as(usize, 0), tok_zero.calls);

    // Every OOM point during wave preparation releases all partial allocations cleanly.
    const oomRun = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var t = FakeTok{};
            const dp = [_]?[*]const u8{ "abc".ptr, "defg".ptr };
            const dl = [_]usize{ 3, 4 };
            var p = try prepareWave(alloc, &t, 32, "shared".ptr, 6, 2, &dp, &dl, null, null, true);
            defer p.deinit(alloc);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(a, oomRun, .{});
}

test "c_api_parallel: an allocation failure on the sequential path reports -3, not the stream-count -2" {
    const a = std.testing.allocator;
    var fake_model: Model = undefined;
    fake_model.max_context = 128;
    var fake_eng: VkTfEngine = undefined;
    fake_eng.backend = .{ .standard = &fake_model };
    fake_eng.wave_unsupported = true;
    fake_eng.wave_runner = null;
    fake_eng.tok = try Tokenizer.loadFromSlice(a, "{\"model\":{\"vocab\":{\"a\":0,\"b\":1,\"ab\":2},\"merges\":[\"a b\"]}}");
    defer fake_eng.tok.deinit();
    const ptrs = [_]?[*]const u8{"ab".ptr};
    const lens = [_]usize{2};

    // prepareWave's allocations, then the per-stream counters; the next one is the prompt copy for stream 0.
    var probe = std.testing.FailingAllocator.init(a, .{});
    var prep = try prepareWave(probe.allocator(), &fake_eng.tok, 128, null, 0, 1, &ptrs, &lens, null, null, false);
    prep.deinit(probe.allocator());
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = probe.alloc_index + 1 });
    fake_eng.a = failing.allocator();
    try std.testing.expectEqual(@as(i32, -3), vktf_stream_parallel(&fake_eng, null, 0, 1, &ptrs, &lens, null, null, null, null, null));
    try std.testing.expect(failing.has_induced_failure);
}
