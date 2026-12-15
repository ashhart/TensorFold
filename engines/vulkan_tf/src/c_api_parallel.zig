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

pub fn vktf_stream_parallel(
    eng: ?*VkTfEngine,
    shared_ptr: ?[*]const u8,
    shared_len: usize,
    n_streams: u32,
    deltas_ptrs: [*]const [*]const u8,
    delta_lens: [*]const usize,
    max_tokens_arr: ?[*]const u32,
    temps_arr: ?[*]const f32,
    cb: VkTfWaveTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*VkTfStats,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    batch_mod.host.admit(0, n_streams) catch return -2;

    var shared_ids: []u32 = &.{};
    defer if (shared_ids.len > 0) e.a.free(shared_ids);
    if (shared_ptr != null and shared_len > 0) {
        shared_ids = e.tok.encode(e.a, shared_ptr.?[0..shared_len]) catch return -3;
    }

    const delta_owned = e.a.alloc([]u32, n_streams) catch return -3;
    @memset(delta_owned, &.{});
    defer {
        for (0..n_streams) |i| {
            if (delta_owned[i].len > 0) e.a.free(delta_owned[i]);
        }
        e.a.free(delta_owned);
    }

    const max_ctx = e.maxContext();
    const specs = e.a.alloc(batch_mod.StreamSpec, n_streams) catch return -3;
    defer e.a.free(specs);
    for (0..n_streams) |i| {
        const dlen = delta_lens[i];
        if (dlen > 0) {
            delta_owned[i] = e.tok.encode(e.a, deltas_ptrs[i][0..dlen]) catch return -3;
        }
        const total_in = shared_ids.len + delta_owned[i].len;
        if (total_in == 0) return -5;
        if (total_in >= max_ctx) return -6;
        const req_max = if (max_tokens_arr) |arr| arr[i] else 128;
        const req_temp = if (temps_arr) |arr| arr[i] else 0.0;
        const avail: u32 = @intCast(@as(usize, max_ctx) - total_in);
        specs[i] = .{
            .delta_tokens = delta_owned[i],
            .max_tokens = @min(req_max, avail),
            .sampling = .{
                .temperature = req_temp,
                .seed = 42 +% i,
            },
        };
    }
    if (out_stats != null) {
        batch_mod.host.checkCStatsBudget(shared_ids.len, n_streams, specs[0..n_streams]) catch return -7;
    }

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
            full_ids.appendSlice(e.a, shared_ids) catch return -2;
            full_ids.appendSlice(e.a, specs[sid].delta_tokens) catch return -2;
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
            wstats.total_generated += st.completion_tokens;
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
