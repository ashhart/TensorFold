//! Chunked prefill and lossless N-gram prompt-lookup speculative decode loop for the Qwen4 iOS bridge.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const L = @import("lanes");
const probes = @import("ios_probes.zig");

const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);
const D = F.metal_draw.Drawer(M, L, B);

fn emitTok(h: anytype, alloc: std.mem.Allocator, tok: u32, thinking: *bool, cb_opt: probes.TfTokenCallback, cb_ctx: ?*anyopaque) bool {
    var is_think_tag = false;
    if (h.think_open_id) |tid| if (tok == tid) {
        thinking.* = true;
        is_think_tag = true;
    };
    if (h.think_close_id) |tid| if (tok == tid) {
        thinking.* = false;
        is_think_tag = true;
    };
    if (!is_think_tag) {
        const tok_bytes_opt = h.tokenizer.tokenBytes(alloc, tok) catch null;
        defer if (tok_bytes_opt) |tb| alloc.free(tb);
        if (cb_opt) |cb| {
            const bytes = tok_bytes_opt orelse "";
            if (cb(bytes.ptr, bytes.len, tok, @intFromBool(thinking.*), cb_ctx) != 0) return true;
        }
    }
    return false;
}

pub fn runPrefillAndDecode(
    h: anytype,
    prompt_ids: []const u32,
    base_pos: usize,
    params: *const probes.TfQwen4GenParams,
    token_cb: probes.TfTokenCallback,
    token_ctx: ?*anyopaque,
    stats: *probes.TfQwen4GenStats,
    err_buf: ?[*]u8,
    err_cap: usize,
) c_int {
    const a = h.a;
    const sampling: L.Sampling = .{
        .temperature = if (params.temperature < 0) 0 else params.temperature,
        .top_p = if (params.top_p <= 0 or params.top_p > 1) 1.0 else params.top_p,
        .top_k = params.top_k,
        .seed = params.seed,
    };
    const Draw = struct {
        d: *D,
        pos: u64,
        sampling: L.Sampling,
        pub fn encode(c: @This(), _: *G, x: E.Tensor, _: []const E.Segment) !void {
            try c.d.draw(x, 0, &.{c.pos}, c.sampling, &.{});
        }
    };
    const DrawMany = struct {
        d: *D,
        positions: []const u64,
        sampling: L.Sampling,
        pub fn encode(c: @This(), _: *G, x: E.Tensor, _: []const E.Segment) !void {
            try c.d.draw(x, 0, c.positions, c.sampling, &.{});
        }
    };

    var problem: F.Problem = .{};
    const es_before = h.engine.gpu.exl3Stats();
    const chunk_max: usize = @min(@max(@as(usize, 1), h.engine.plan.rows), 128);
    const t_pre0 = M.clock.seconds();
    var off: usize = 0;
    const total_chunks = (prompt_ids.len + chunk_max - 1) / chunk_max;
    var chunk_idx: usize = 0;
    while (off < prompt_ids.len) {
        chunk_idx += 1;
        const end = @min(prompt_ids.len, off + chunk_max);
        var pbuf: [96]u8 = undefined;
        if (std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "Prefilling chunk {d}/{d} ({d}/{d} tok)...", .{ chunk_idx, total_chunks, end, prompt_ids.len })) |s| {
            pbuf[s.len] = 0;
            h.emitStatus("prefill", @as(f32, @floatFromInt(end)) / @as(f32, @floatFromInt(prompt_ids.len)), pbuf[0..s.len :0]);
        } else |_| {}
        const seg = [_]E.Segment{.{ .state = &h.slot.state, .tokens = prompt_ids[off..end] }};
        if (end == prompt_ids.len) {
            h.engine.forwardRows(&seg, .last, Draw{ .d = &h.drawer, .pos = @intCast(base_pos + end), .sampling = sampling }, &problem) catch |err| {
                probes.writeErr(err_buf, err_cap, "prefill failed: {s} ({s})", .{ @errorName(err), problem.name() });
                return -6;
            };
        } else {
            h.engine.forwardRows(&seg, .none, E.NoDraw{}, &problem) catch |err| {
                probes.writeErr(err_buf, err_cap, "prefill chunk failed: {s} ({s})", .{ @errorName(err), problem.name() });
                return -6;
            };
        }
        h.engine.keep(h.slot, end - off) catch |err| {
            probes.writeErr(err_buf, err_cap, "prefill keep failed: {s}", .{@errorName(err)});
            return -6;
        };
        off = end;
    }
    h.emitStatus("decode", 1.0, "");

    var first_tok: [1]u32 = .{0};
    h.drawer.read(0, &first_tok) catch |err| {
        probes.writeErr(err_buf, err_cap, "read first token failed: {s}", .{@errorName(err)});
        return -7;
    };
    const t_pre1 = M.clock.seconds();
    stats.prompt_tokens = @intCast(prompt_ids.len);
    stats.prefill_ms = (t_pre1 - t_pre0) * 1000.0;
    stats.prefill_tok_s = if (t_pre1 > t_pre0) @as(f64, @floatFromInt(prompt_ids.len)) / (t_pre1 - t_pre0) else 0;

    var in_thinking = (params.enable_thinking != 0);
    var cur_tok: u32 = first_tok[0];
    const max_new: u32 = if (params.max_new_tokens == 0) 256 else params.max_new_tokens;
    const t_dec0 = M.clock.seconds();
    var gen: u32 = 0;

    while (gen < max_new) {
        if (h.isEos(cur_tok)) break;
        if (emitTok(h, a, cur_tok, &in_thinking, token_cb, token_ctx)) break;
        gen += 1;
        if (gen >= max_new) break;
        const step_base_pos = h.slot.state.pos;
        if (step_base_pos + 1 >= h.context_capacity) break;

        var feed_buf: [8]u32 = undefined;
        var pos_buf: [8]u64 = undefined;
        var out_buf: [8]u32 = undefined;
        var draft_buf: [8]u32 = undefined;
        feed_buf[0] = cur_tok;
        pos_buf[0] = @intCast(step_base_pos + 1);

        var draft_n: usize = 0;
        if (h.spec_window >= 3) {
            const rem_gen: usize = @intCast(max_new - gen);
            const rem_ctx: usize = @as(usize, h.context_capacity) - 1 - step_base_pos;
            const max_draft: usize = @min(h.spec_window - 1, @min(rem_gen, rem_ctx));
            if (max_draft >= 2) draft_n = h.findNgramDraft(h.slot.state.history(), cur_tok, draft_buf[0..max_draft]);
        }

        const k_rows: usize = 1 + draft_n;
        for (0..draft_n) |i| {
            feed_buf[1 + i] = draft_buf[i];
            pos_buf[1 + i] = @intCast(step_base_pos + 2 + i);
        }
        const seg = [_]E.Segment{.{ .state = &h.slot.state, .tokens = feed_buf[0..k_rows] }};
        h.engine.forward(&seg, DrawMany{ .d = &h.drawer, .positions = pos_buf[0..k_rows], .sampling = sampling }, &problem) catch |err| {
            probes.writeErr(err_buf, err_cap, "decode step failed: {s} ({s})", .{ @errorName(err), problem.name() });
            return -8;
        };
        h.drawer.read(0, out_buf[0..k_rows]) catch |err| {
            probes.writeErr(err_buf, err_cap, "decode read failed: {s}", .{@errorName(err)});
            return -9;
        };

        if (draft_n == 0) {
            h.engine.keep(h.slot, 1) catch |err| {
                probes.writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
                return -8;
            };
            cur_tok = out_buf[0];
            continue;
        }

        var matched: usize = 0;
        var stopped = false;
        while (matched < draft_n and out_buf[matched] == draft_buf[matched]) {
            const accepted_tok = draft_buf[matched];
            if (h.isEos(accepted_tok)) {
                h.engine.keep(h.slot, 1 + matched) catch |err| {
                    probes.writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
                    return -8;
                };
                stopped = true;
                break;
            }
            const canceled = emitTok(h, a, accepted_tok, &in_thinking, token_cb, token_ctx);
            gen += 1;
            matched += 1;
            if (canceled or gen >= max_new or step_base_pos + 1 + matched >= h.context_capacity) {
                h.engine.keep(h.slot, 1 + matched) catch |err| {
                    probes.writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
                    return -8;
                };
                stopped = true;
                break;
            }
        }
        if (stopped) break;
        h.engine.keep(h.slot, 1 + matched) catch |err| {
            probes.writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
            return -8;
        };
        cur_tok = out_buf[matched];
    }

    const t_dec1 = M.clock.seconds();
    const es_after = h.engine.gpu.exl3Stats();
    stats.generated_tokens = gen;
    stats.decode_ms = (t_dec1 - t_dec0) * 1000.0;
    stats.decode_tok_s = if (t_dec1 > t_dec0 and gen > 0) @as(f64, @floatFromInt(gen)) / (t_dec1 - t_dec0) else 0;
    stats.expert_cache_hits = es_after.hits -| es_before.hits;
    stats.expert_cache_misses = es_after.misses -| es_before.misses;
    stats.expert_io_ms = @as(f64, @floatFromInt(es_after.io_ns -| es_before.io_ns)) / 1e6;
    stats.metal_allocated_bytes = h.device.allocated();
    stats.proc_available_bytes = probes.procAvailableMemory();
    stats.phys_footprint_bytes = probes.physFootprint();
    return 0;
}
