//! OpenAI-compatible HTTP/1.1 HIP server for Mistral 5 Nano/Flash (2x R9700 TP2, 500K NVMe KV, MTP3, Pixtral).
const std = @import("std");
const engine_mod = @import("hip_engine.zig");
const hip_batch_mtp = @import("hip_batch_mtp.zig");
const hip_mtp = @import("hip_mtp.zig");
const hip_mtp_adapt = @import("hip_mtp_adapt.zig");
const hip_prefill = @import("hip_prefill.zig");
const hip_graph = @import("hip_graph.zig");
const hip_sched = @import("hip_sched.zig");
const kv_tiered = @import("hip_kv_tiered.zig");
const http = @import("http_util.zig");
const tool_chat = @import("tool_chat.zig");
const hip_bench_kernels = @import("hip_bench_kernels.zig");
const chat_mod = @import("chat.zig");
const vision_mod = @import("vision.zig");
const mtp_mod = @import("mtp.zig");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;
const DecodeTicket = hip_sched.DecodeTicket;
const SharedState = hip_sched.SharedState;

const c = std.c;
const posix = std.posix;

fn isBenchKernelsSubcmd(a: Allocator, raw_args: std.process.Args) !bool {
    var it = try raw_args.iterateAllocator(a);
    defer it.deinit();
    _ = it.next();
    return if (it.next()) |arg| std.mem.eql(u8, arg, "bench-kernels") else false;
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    if (try isBenchKernelsSubcmd(a, init.minimal.args)) {
        try hip_bench_kernels.runCli(io, a, init.minimal.args);
        return;
    }
    const cli = try http.parseCli(a, init.minimal.args, init.environ_map);
    const num_slots: u32 = @min(cli.num_slots, @as(u32, engine_mod.max_decode_batch));

    std.debug.print("Loading Tekken v15 tokenizer from {s}...\n", .{cli.model_dir});
    var tk = try tekken.Tekken.load(io, a, cli.model_dir);
    defer tk.deinit();
    const draft_ids = try http.buildDraftVocabIds(a, &tk, cli.policy.mtp_shortlist);
    defer a.free(draft_ids);

    std.debug.print(
        "Loading Mistral 5 HIP engine (tp={d}, max_seq={d}, slots={d}, kv={s}, exl3_int8={}, vision={})...\n",
        .{ cli.tp_size, cli.max_seq, num_slots, @tagName(cli.policy.kv_mode), cli.policy.exl3_int8, cli.vision_enabled },
    );
    const t0 = std.Io.Clock.awake.now(io);
    var eng = try engine_mod.HipEngine.load(io, a, .{
        .model_dir = cli.model_dir,
        .kernels_dir = cli.kernels_dir,
        .max_seq = cli.max_seq,
        .num_slots = num_slots,
        .tp_size = cli.tp_size,
        .devices = cli.devices,
        .policy = cli.policy,
        .draft_vocab_ids = draft_ids,
    });
    defer eng.deinit();
    hip_graph.warmupSmallPrefillGraphs(&eng);
    hip_batch_mtp.warmupBatchMtpGraphs(&eng);
    hip_mtp.warmupSingleMtpGraphs(&eng);
    const t1 = std.Io.Clock.awake.now(io);
    const load_s = @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e9;

    const model_id: []const u8 = if (cli.name.len > 0)
        cli.name
    else if (eng.cfg.dim == 3072)
        "NemoChonk-Nano-95B"
    else
        "NemoChonk-Flash-422B-A24B-Preview";

    std.debug.print(
        "Mistral 5 HIP ready in {d:.2}s on port {d} (model={s}, tp={d}, ctx={d}, kv={s}, mtp={}, vision={})\n",
        .{ load_s, cli.port, model_id, eng.world, eng.max_seq, @tagName(eng.policy.kv_mode), eng.mtp_enabled, cli.vision_enabled },
    );

    const listen_fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (listen_fd < 0) return error.SocketFailed;
    defer _ = c.close(listen_fd);

    var yes: c_int = 1;
    _ = c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr: posix.sockaddr.in = std.mem.zeroes(posix.sockaddr.in);
    addr.family = posix.AF.INET;
    addr.addr = 0;
    addr.port = std.mem.nativeToBig(u16, cli.port);

    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) < 0) return error.BindFailed;
    if (c.listen(listen_fd, 64) < 0) return error.ListenFailed;

    const vis_opt: ?vision_mod.SidecarEndpoint = if (cli.vision_enabled) cli.vision_ep else null;
    var shared = try SharedState.init(a, io, &eng, &tk, num_slots, model_id, vis_opt);
    defer shared.deinit();

    var req_counter: u64 = 1;
    while (true) {
        const fd = c.accept(listen_fd, null, null);
        if (fd < 0) continue;
        var nodelay: c_int = 1;
        _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, @ptrCast(&nodelay), @sizeOf(c_int));
        const id = req_counter;
        req_counter += 1;
        shared.beginRequestArrival();
        const th = std.Thread.spawn(.{}, workerEntry, .{ &shared, fd, id }) catch {
            shared.endRequestArrival();
            _ = c.close(fd);
            continue;
        };
        th.detach();
    }
}

fn workerEntry(shared: *SharedState, fd: c_int, req_id: u64) void {
    defer _ = c.close(fd);
    var in_arrival = true;
    defer if (in_arrival) shared.endRequestArrival();
    var rng = std.Random.DefaultPrng.init(0x5eed1234abcd5678 ^ req_id);
    handleConn(shared, fd, &rng, req_id, &in_arrival) catch |err| {
        std.debug.print("Request #{d} error: {s}\n", .{ req_id, @errorName(err) });
    };
}

fn handleConn(shared: *SharedState, fd: c_int, rng: *std.Random.DefaultPrng, req_id: u64, in_arrival: *bool) !void {
    const a = shared.a;
    const raw = try http.readHttpRequest(a, fd);
    defer a.free(raw);
    if (raw.len == 0) return;

    const line_end = std.mem.indexOf(u8, raw, "\r\n") orelse return;
    var parts = std.mem.splitScalar(u8, raw[0..line_end], ' ');
    const method = parts.next() orelse return;
    const path_raw = parts.next() orelse return;
    const path = if (std.mem.indexOfScalar(u8, path_raw, '?')) |q| path_raw[0..q] else path_raw;
    const body_start = (std.mem.indexOf(u8, raw, "\r\n\r\n") orelse raw.len) + 4;
    const body = if (body_start <= raw.len) raw[body_start..] else "";

    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/healthz"))) {
        const hjson = try shared.metrics.formatHealthJson(a, shared.model_id);
        defer a.free(hjson);
        return http.sendJson(a, fd, "200 OK", hjson);
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/metrics")) {
        const prom = try shared.metrics.formatPrometheus(a, shared.model_id);
        defer a.free(prom);
        return http.sendText(a, fd, "200 OK", "text/plain; version=0.0.4", prom);
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"mistralai\",\"max_model_len\":{d},\"vision\":{},\"tp\":{d},\"kv_mode\":\"{s}\"}}]}}",
            .{ shared.model_id, shared.eng.max_seq, shared.vision_ep != null, shared.eng.world, @tagName(shared.eng.policy.kv_mode) },
        );
        defer a.free(resp);
        return http.sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/tokenize")) {
        return http.handleTokenize(a, fd, shared.tk, body);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/completions")) {
        return handleCompletions(shared, fd, rng, req_id, body, false, in_arrival);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) {
        return handleCompletions(shared, fd, rng, req_id, body, true, in_arrival);
    }
    return http.sendJson(a, fd, "404 Not Found", "{\"error\":\"not found\"}");
}

fn handleCompletions(shared: *SharedState, fd: c_int, rng: *std.Random.DefaultPrng, req_id: u64, body: []const u8, is_chat: bool, in_arrival: *bool) !void {
    const a = shared.a;
    const io = shared.io;
    const eng = shared.eng;
    const tk = shared.tk;

    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        return http.sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
    };
    defer parsed.deinit();
    if (parsed.value != .object) return http.sendJson(a, fd, "400 Bad Request", "{\"error\":\"expected object\"}");
    const o = parsed.value.object;

    const max_tokens = http.getJsonU32(o, "max_tokens", http.getJsonU32(o, "max_completion_tokens", 1024));
    const temperature = http.getJsonF32(o, "temperature", 0.0);
    const top_k = http.getJsonU32(o, "top_k", 0);
    const top_p = http.getJsonF32(o, "top_p", 1.0);
    const min_p = http.getJsonF32(o, "min_p", 0.005);
    const stream = http.getJsonBool(o, "stream", false);

    var vis_batch: ?vision_mod.VisionBatch = null;
    defer if (vis_batch) |*vb| vb.deinit();
    var vis_row_map: ?[]i32 = null;
    defer if (vis_row_map) |rm| a.free(rm);

    var in_ids: []u32 = undefined;
    if (is_chat) {
        const msgs_val = o.get("messages") orelse return http.sendJson(a, fd, "400 Bad Request", "{\"error\":\"missing messages\"}");
        if (msgs_val != .array) return http.sendJson(a, fd, "400 Bad Request", "{\"error\":\"messages must be array\"}");
        var b64_images: std.ArrayList([]const u8) = .empty;
        defer b64_images.deinit(a);
        for (msgs_val.array.items) |mv| {
            if (mv != .object) continue;
            if (mv.object.get("content")) |cv| if (cv == .array) {
                for (cv.array.items) |part| {
                    if (part != .object) continue;
                    if (part.object.get("image_url")) |iu| if (iu == .object) {
                        if (iu.object.get("url")) |uv| if (uv == .string) {
                            const payload = vision_mod.extractBase64Payload(uv.string) catch {
                                return http.sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid image_url payload\"}");
                            };
                            try b64_images.append(a, payload);
                        };
                    };
                }
            };
        }
        if (b64_images.items.len > 0) {
            const ep = shared.vision_ep orelse return http.sendJson(a, fd, "400 Bad Request", "{\"error\":\"vision sidecar disabled\"}");
            vis_batch = vision_mod.encodeImagesTcp(a, ep, b64_images.items, eng.cfg.dim) catch {
                return http.sendJson(a, fd, "502 Bad Gateway", "{\"error\":\"vision sidecar encoding failed\"}");
            };
        }
        var msgs: std.ArrayList(chat_mod.Message) = .empty;
        defer msgs.deinit(a);
        var parts_arena = std.heap.ArenaAllocator.init(a);
        defer parts_arena.deinit();
        const pa = parts_arena.allocator();
        const tool_choice_none = if (o.get("tool_choice")) |tc| (tc == .string and std.mem.eql(u8, tc.string, "none")) else false;
        const tools_json: ?[]u8 = if (!tool_choice_none) (if (o.get("tools")) |tv| try tool_chat.serializeToolsJson(pa, tv) else null) else null;
        var img_cursor: usize = 0;
        for (msgs_val.array.items) |mv| {
            if (mv != .object) continue;
            const mo = mv.object;
            const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
            const reason = if (mo.get("reasoning_content")) |rv| (if (rv == .string) rv.string else "") else "";
            const tcid = if (mo.get("tool_call_id")) |tv| (if (tv == .string) tv.string else "") else "";
            var content: []const u8 = "";
            var parts_slice: []const chat_mod.ContentPart = &.{};
            if (mo.get("content")) |cv| {
                if (cv == .string) {
                    content = cv.string;
                } else if (cv == .array) {
                    var cparts: std.ArrayList(chat_mod.ContentPart) = .empty;
                    for (cv.array.items) |part| {
                        if (part != .object) continue;
                        if (part.object.get("text")) |tv| if (tv == .string) try cparts.append(pa, .{ .text = tv.string });
                        if (part.object.get("image_url") != null and vis_batch != null and img_cursor < vis_batch.?.images.len) {
                            try cparts.append(pa, .{ .image = vis_batch.?.images[img_cursor].grid });
                            img_cursor += 1;
                        }
                    }
                    parts_slice = try cparts.toOwnedSlice(pa);
                }
            }
            var tcalls: std.ArrayList(chat_mod.ToolCall) = .empty;
            if (mo.get("tool_calls")) |tcv| if (tcv == .array) {
                for (tcv.array.items) |tc| {
                    if (tc != .object) continue;
                    const cid = if (tc.object.get("id")) |iv| (if (iv == .string) iv.string else "") else "";
                    const fn_v = tc.object.get("function") orelse continue;
                    if (fn_v != .object) continue;
                    const fn_name = if (fn_v.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                    if (fn_name.len == 0) continue;
                    var fn_args: []const u8 = "{}";
                    if (fn_v.object.get("arguments")) |av| {
                        if (av == .string) {
                            fn_args = av.string;
                        } else {
                            var abuf: std.ArrayList(u8) = .empty;
                            try tool_chat.appendJsonValue(pa, &abuf, av, false);
                            fn_args = abuf.items;
                        }
                    }
                    try tcalls.append(pa, .{ .id = cid, .name = fn_name, .arguments = fn_args });
                }
            };
            if (content.len > 0 or parts_slice.len > 0 or tcalls.items.len > 0 or reason.len > 0 or std.mem.eql(u8, role, "tool")) {
                try msgs.append(a, .{
                    .role = role,
                    .content = content,
                    .reasoning = reason,
                    .tool_call_id = tcid,
                    .tool_calls = try tcalls.toOwnedSlice(pa),
                    .parts = parts_slice,
                });
            }
        }
        in_ids = try chat_mod.formatMessagesWithTools(a, tk, msgs.items, tools_json);
        if (vis_batch) |*vb| {
            vis_row_map = try vision_mod.buildVisionRowMap(a, in_ids, chat_mod.Special.image, vb.totalRows());
        }
    } else {
        const prompt = if (o.get("prompt")) |v| (if (v == .string) v.string else "") else "";
        const raw_enc = try tk.encode(prompt, false);
        defer a.free(raw_enc);
        in_ids = try a.alloc(u32, raw_enc.len + 1);
        in_ids[0] = chat_mod.Special.bos;
        @memcpy(in_ids[1..], raw_enc);
    }
    defer a.free(in_ids);

    if (in_ids.len + 2 >= eng.max_seq) {
        return http.sendJson(a, fd, "400 Bad Request", "{\"error\":\"prompt exceeds max_seq\"}");
    }

    const min_max: u32 = @intCast(in_ids.len + 2);
    const want_hot: u32 = @intCast(@min(in_ids.len + @min(@as(usize, max_tokens), 4096) + 8, eng.max_seq));
    const acq = shared.acquireSlot(want_hot, min_max, in_ids, vis_batch == null);
    const slot = acq.slot;
    defer shared.releaseSlot(slot);
    var prefix_clean = false;
    defer if (!prefix_clean) shared.prefix.invalidate(slot);

    shared.metrics.incRunning();
    defer shared.metrics.decRunning();
    shared.metrics.addPrompt(@intCast(in_ids.len));
    const slot_hot: u32 = eng.ranks[0].slots[slot].slot_hot_tokens;
    const slot_cap: u32 = eng.ranks[0].slots[slot].slot_max_seq;
    var tracked_kv: u64 = 0;
    defer if (tracked_kv > 0) {
        _ = shared.metrics.kv_used_tokens.fetchSub(tracked_kv, .monotonic);
    };

    const reuse_len: u32 = @intCast(acq.reuse_len);
    if (acq.reuse_kind != .none) shared.metrics.addPrefixHit(reuse_len);
    const row_bytes: usize = @as(usize, eng.cfg.dim) * 2;
    const pf_tok = shared.beginPrefill((in_ids.len - acq.reuse_len) <= 2048);
    const prefill_mtp = pf_tok.allow_mtp and eng.mtp_enabled and slot < hip_batch_mtp.max_mtp_batch and
        (acq.reuse_kind == .none or acq.reuse_mtp_valid);
    var in_prefill = true;
    defer if (in_prefill) shared.abortPrefill(pf_tok.held_barrier);
    if (acq.reuse_kind == .none) shared.prefix.invalidate(slot);

    var emitter = tool_chat.ChatEmitter.init(a, req_id, shared.model_id, is_chat, stream);
    defer emitter.deinit();
    var sse_headers_sent = false;
    var tok0_emitted = false;
    var comp_tokens: u32 = 0;
    var finish_reason: []const u8 = "length";
    var step: u32 = 0;

    var pos: u32 = reuse_len;
    var next_tok: u32 = 0;
    const can_coalesce_pf = (vis_batch == null and acq.reuse_kind == .none and in_ids.len >= 2 and
        in_ids.len <= eng.cfg.dsa.topk and in_ids.len <= slot_hot and in_ids.len <= eng.prefill_chunk_cap);
    if (can_coalesce_pf) {
        var pjob: hip_sched.PrefillJob = .{
            .slot = slot, .token_ids = in_ids, .prefill_mtp = prefill_mtp,
            .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
        };
        const fin_arr = in_arrival.*;
        in_arrival.* = false;
        try shared.runBatchedPrefill(&pjob, fin_arr);
        next_tok = pjob.out_tok;
        pos = @intCast(in_ids.len);
        tracked_kv = @min(pos, slot_hot);
        if (tracked_kv > 0) _ = shared.metrics.kv_used_tokens.fetchAdd(tracked_kv, .monotonic);
        if (in_ids.len >= 1024 and in_ids.len <= slot_hot) {
            shared.gpu_mu.lockUncancelable(io);
            defer shared.gpu_mu.unlock(io);
            shared.prefix.savePrefillSnap(eng, slot, in_ids, prefill_mtp) catch {};
        }
        if (stream) {
            try emitFirstSseToken(shared, &emitter, fd, next_tok, pos, max_tokens, slot_cap, &sse_headers_sent, &tok0_emitted, &comp_tokens, &step, &finish_reason);
        }
    } else {
        if (in_arrival.*) { in_arrival.* = false; shared.endRequestArrival(); }
        var did_init_slot = false;
        var chunk_vis_buf: std.ArrayList(u8) = .empty;
        defer chunk_vis_buf.deinit(a);
        while (pos < in_ids.len) {
            if (pos > reuse_len and http.isPeerClosed(fd)) return error.WriteFailed;
            const rem: usize = in_ids.len - pos;
            const cmax: usize = if (shared.activeDecoders() > 0) @min(eng.prefill_chunk_cap, 2048) else eng.prefill_chunk_cap;
            const n: usize = @min(rem, cmax);
            const is_last = (pos + n == in_ids.len);
            var cmap: [engine_mod.prefill_chunk_max]i32 = @splat(-1);
            chunk_vis_buf.clearRetainingCapacity();
            if (vis_row_map) |rm| if (vis_batch) |vb| for (0..n) |ci| {
                const r_raw = rm[pos + ci];
                if (r_raw >= 0) {
                    const r_idx: usize = @intCast(r_raw);
                    cmap[ci] = @intCast(chunk_vis_buf.items.len / row_bytes);
                    try chunk_vis_buf.appendSlice(a, vb.bf16_bytes[r_idx * row_bytes .. (r_idx + 1) * row_bytes]);
                }
            };
            const v_rows: ?[]const u8 = if (chunk_vis_buf.items.len > 0) chunk_vis_buf.items else null;
            const v_map: ?[]const i32 = if (chunk_vis_buf.items.len > 0) cmap[0..n] else null;
            const mtp_end: usize = @min(pos + n + 1, in_ids.len);
            const mtp_next: ?[]const u32 = if (prefill_mtp and pos + 1 < mtp_end) in_ids[pos + 1 .. mtp_end] else null;
            {
                shared.gpu_mu.lockUncancelable(io);
                defer shared.gpu_mu.unlock(io);
                shared.invalidateSingleMtpCache();
                if (!did_init_slot) {
                    did_init_slot = true;
                    if (acq.reuse_kind == .none) {
                        try eng.resetSlot(slot);
                    } else {
                        kv_tiered.resetSlotTieredStore(eng, slot);
                        if (acq.reuse_kind == .prefill_snap) try shared.prefix.restorePrefillSnap(eng, slot);
                        if (prefill_mtp) try hip_mtp.fillMtpBridgeToken(eng, slot, pos - 1, in_ids[pos]);
                    }
                }
                if (n == 1 and !prefill_mtp) {
                    next_tok = try eng.forwardTokenSlot(slot, in_ids[pos], pos, v_rows, is_last, temperature, top_k, top_p, min_p, rng);
                } else if (is_last and stream) {
                    const use_g = v_rows == null and hip_graph.canUseSmallPrefillGraph(eng, slot, pos, n);
                    if (use_g) {
                        next_tok = try hip_graph.runSmallPrefillGraph(eng, slot, in_ids[pos .. pos + n], pos, temperature, top_k, top_p, min_p, rng);
                    } else {
                        try hip_prefill.runChunkLayers(eng, slot, in_ids[pos .. pos + n], pos, v_rows, v_map, false, false);
                        next_tok = try hip_prefill.sampleLastPrefillRow(eng, slot, @intCast(n), temperature, top_k, top_p, min_p, rng);
                    }
                    try emitFirstSseToken(shared, &emitter, fd, next_tok, pos + @as(u32, @intCast(n)), max_tokens, slot_cap, &sse_headers_sent, &tok0_emitted, &comp_tokens, &step, &finish_reason);
                    if (next_tok != chat_mod.Special.eos and step < max_tokens) {
                        if (mtp_next) |nids| if (nids.len > 0) try hip_mtp.runMtpPrefillHistory(eng, slot, pos, nids);
                    }
                } else {
                    next_tok = try eng.forwardPrefillChunk(slot, in_ids[pos .. pos + n], pos, v_rows, v_map, mtp_next, is_last, temperature, top_k, top_p, min_p, rng);
                }
                pos += @intCast(n);
                const new_kv: u64 = @min(pos, slot_hot);
                if (new_kv > tracked_kv) { _ = shared.metrics.kv_used_tokens.fetchAdd(new_kv - tracked_kv, .monotonic); tracked_kv = new_kv; }
                if (is_last and vis_batch == null and in_ids.len >= 1024 and in_ids.len <= slot_hot) {
                    shared.prefix.savePrefillSnap(eng, slot, in_ids, prefill_mtp) catch {};
                }
            }
            if (pos < in_ids.len and shared.activeDecoders() > 0) std.Thread.yield() catch {};
        }
    }

    if (stream and !sse_headers_sent) try http.sendSseHeaders(fd);

    var fed_tokens: std.ArrayList(u32) = .empty;
    defer fed_tokens.deinit(a);
    if (vis_batch == null and in_ids.len <= slot_hot) try fed_tokens.appendSlice(a, in_ids);

    var mtp_valid = prefill_mtp;
    var mtp_pos: u32 = if (in_ids.len > 0) @intCast(in_ids.len - 1) else 0;
    const raw_mdepth: u32 = @min(@max(eng.policy.mtp_depth, 1), @as(u32, mtp_mod.max_mtp_depth));
    const max_mdepth: u32 = if (temperature > 0.0 and eng.policy.mtp_stoch_max_depth > 0) @min(raw_mdepth, eng.policy.mtp_stoch_max_depth) else raw_mdepth;
    const has_ee_thresh = (eng.policy.mtp_conf_thresh > 0.0) or (temperature > 0.0 and eng.policy.mtp_stoch_thresh > 0.0);
    const gpu_ee = eng.policy.mtp_adaptive and has_ee_thresh and eng.world == 2 and eng.p2p_enabled and eng.policy.graphs and eng.policy.shm_ar;
    var mtp_ctrl = hip_mtp_adapt.AdaptiveMtpController.init(max_mdepth, eng.policy.mtp_adaptive);
    if (!tok0_emitted) {
        if (next_tok == chat_mod.Special.eos) {
            finish_reason = "stop";
        } else if (step < max_tokens and pos + 1 < slot_cap) {
            try emitter.feedToken(fd, tk, next_tok, null);
            comp_tokens += 1;
            shared.metrics.addGen(1);
            step += 1;
        }
    }
    if (next_tok != chat_mod.Special.eos and step < max_tokens and pos + 1 < slot_cap and eng.policy.auto_continue) {
        var dstream: hip_sched.DecodeStream = .{
            .slot = slot, .slot_cap = slot_cap, .slot_hot = slot_hot, .max_tokens = max_tokens, .eos_tok = chat_mod.Special.eos,
            .max_mdepth = max_mdepth, .gpu_ee = gpu_ee, .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
            .tok = next_tok, .pos = pos, .mtp_pos = mtp_pos, .step = step, .mtp_valid = mtp_valid, .mtp_ctrl = mtp_ctrl,
        };
        in_prefill = false;
        try shared.enterDecodeStream(pf_tok.held_barrier, &dstream);
        defer shared.cancelDecodeStream(&dstream);
        while (try shared.popDecodeStream(&dstream)) |ch| {
            if (ch.mtp_invalidated) mtp_valid = false;
            const kv_pos_after: u32 = pos + @as(u32, ch.count);
            mtp_pos += @as(u32, ch.count);
            var emit_n: usize = 0;
            for (0..ch.count) |ei| {
                const et = ch.emitted[ei]; pos += 1;
                if (et == chat_mod.Special.eos) { finish_reason = "stop"; break; }
                emit_n += 1; comp_tokens += 1; step += 1;
                if (step >= max_tokens or pos + 1 >= slot_cap) break;
            }
            if (fed_tokens.items.len > 0) {
                if (fed_tokens.items.len + ch.count <= slot_hot) {
                    try fed_tokens.append(a, ch.in_tok);
                    if (ch.count > 1) try fed_tokens.appendSlice(a, ch.emitted[0 .. ch.count - 1]);
                } else fed_tokens.clearRetainingCapacity();
            }
            const new_kv: u64 = @min(kv_pos_after, slot_hot);
            if (new_kv > tracked_kv) { _ = shared.metrics.kv_used_tokens.fetchAdd(new_kv - tracked_kv, .monotonic); tracked_kv = new_kv; }
            if (emit_n > 0) shared.metrics.addGen(@intCast(emit_n));
            for (0..emit_n) |ei| try emitter.feedTokenBuffered(tk, ch.emitted[ei]);
            try emitter.flushSse(fd);
        }
    } else {
        var tickets: [2]DecodeTicket = undefined;
        var t_cur: usize = 0; var in_flight = false; var in_decode = false;
        defer if (in_decode) shared.leaveDecode();
        defer if (in_flight) { shared.waitDecode(&tickets[t_cur]) catch {}; };
        if (next_tok != chat_mod.Special.eos and step < max_tokens and pos + 1 < slot_cap) {
            tickets[t_cur] = makeDecodeTicket(slot, next_tok, pos, mtp_pos, slot_cap, slot_hot, max_mdepth, gpu_ee, mtp_valid, &mtp_ctrl, temperature, top_k, top_p, min_p, rng);
            in_prefill = false;
            try shared.enterDecodeAndSubmit(pf_tok.held_barrier, &tickets[t_cur]);
            in_decode = true; in_flight = true;
        } else { in_prefill = false; shared.abortPrefill(pf_tok.held_barrier); }
        while (in_flight) {
            in_flight = false;
            try shared.waitDecode(&tickets[t_cur]);
            const t = &tickets[t_cur];
            if (t.out_proposed > 0) mtp_ctrl.observe(t.out_proposed, t.out_accepted, null);
            if (t.mtp_invalidated) mtp_valid = false;
            const kv_pos_after: u32 = pos + @as(u32, @intCast(t.out_count));
            mtp_pos += @intCast(t.out_count);
            var emit_n: usize = 0; var hit_stop = false;
            for (0..t.out_count) |ei| {
                const et = t.out_emitted[ei]; pos += 1;
                if (et == chat_mod.Special.eos) { finish_reason = "stop"; hit_stop = true; break; }
                emit_n += 1; comp_tokens += 1; step += 1;
                if (step >= max_tokens or pos + 1 >= slot_cap) { hit_stop = true; break; }
            }
            if (!hit_stop) {
                const t_nxt = t_cur ^ 1; next_tok = t.out_emitted[t.out_count - 1];
                tickets[t_nxt] = makeDecodeTicket(slot, next_tok, pos, mtp_pos, slot_cap, slot_hot, max_mdepth, gpu_ee, mtp_valid, &mtp_ctrl, temperature, top_k, top_p, min_p, rng);
                try shared.submitDecode(&tickets[t_nxt]);
                t_cur = t_nxt; in_flight = true;
            } else if (in_decode) { in_decode = false; shared.leaveDecode(); }
            if (fed_tokens.items.len > 0) {
                if (fed_tokens.items.len + t.out_count <= slot_hot) {
                    try fed_tokens.append(a, t.tok);
                    if (t.out_count > 1) try fed_tokens.appendSlice(a, t.out_emitted[0 .. t.out_count - 1]);
                } else fed_tokens.clearRetainingCapacity();
            }
            const new_kv: u64 = @min(kv_pos_after, slot_hot);
            if (new_kv > tracked_kv) { _ = shared.metrics.kv_used_tokens.fetchAdd(new_kv - tracked_kv, .monotonic); tracked_kv = new_kv; }
            if (emit_n > 0) shared.metrics.addGen(@intCast(emit_n));
            for (0..emit_n) |ei| try emitter.feedTokenBuffered(tk, t.out_emitted[ei]);
            try emitter.flushSse(fd);
        }
    }
    if (vis_batch == null and in_ids.len <= slot_hot) {
        if (fed_tokens.items.len >= in_ids.len and fed_tokens.items.len <= slot_hot) shared.prefix.saveEndTokens(slot, fed_tokens.items, mtp_valid) catch {};
        prefix_clean = true;
    }
    try emitter.finish(fd, null);
    if (is_chat and emitter.hasToolCalls() and std.mem.eql(u8, finish_reason, "stop")) finish_reason = "tool_calls";
    if (stream) {
        const obj_type = if (is_chat) "chat.completion.chunk" else "text_completion";
        const done = try std.fmt.allocPrint(a, "data: {{\"id\":\"cmpl-{d}\",\"object\":\"{s}\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\ndata: [DONE]\n\n", .{ req_id, obj_type, shared.model_id, finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens });
        defer a.free(done);
        return http.writeAll(fd, done);
    }
    var resp: std.ArrayList(u8) = .empty;
    defer resp.deinit(a);
    if (is_chat) {
        const hdr = try std.fmt.allocPrint(a, "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":", .{ req_id, shared.model_id });
        defer a.free(hdr);
        try resp.appendSlice(a, hdr);
        if (emitter.gen_content.items.len == 0 and emitter.tool_calls.items.len > 0) try resp.appendSlice(a, "null") else try http.appendJsonEscaped(a, &resp, emitter.gen_content.items);
        if (emitter.gen_reason.items.len > 0) { try resp.appendSlice(a, ",\"reasoning_content\":"); try http.appendJsonEscaped(a, &resp, emitter.gen_reason.items); }
        if (emitter.tool_calls.items.len > 0) try emitter.appendToolCallsJson(&resp);
        const tail = try std.fmt.allocPrint(a, "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{ finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens });
        defer a.free(tail);
        try resp.appendSlice(a, tail);
    } else {
        const hdr = try std.fmt.allocPrint(a, "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":", .{ req_id, shared.model_id });
        defer a.free(hdr);
        try resp.appendSlice(a, hdr);
        try http.appendJsonEscaped(a, &resp, emitter.gen_content.items);
        const tail = try std.fmt.allocPrint(a, ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{ finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens });
        defer a.free(tail);
        try resp.appendSlice(a, tail);
    }
    return http.sendJson(a, fd, "200 OK", resp.items);
}

fn emitFirstSseToken(shared: *SharedState, emitter: *tool_chat.ChatEmitter, fd: c_int, tok: u32, pos: u32, max_tokens: u32, slot_cap: u32, hdr_sent: *bool, tok0_em: *bool, comp: *u32, step: *u32, finish: *[]const u8) !void {
    try emitter.sse_buf.appendSlice(shared.a, http.sse_headers);
    hdr_sent.* = true;
    if (max_tokens > 0 and pos + 1 < slot_cap) {
        if (tok == chat_mod.Special.eos) { finish.* = "stop"; } else {
            try emitter.feedTokenBuffered(shared.tk, tok);
            comp.* += 1; shared.metrics.addGen(1); step.* += 1;
        }
        tok0_em.* = true;
    }
    try emitter.flushSse(fd);
}

fn makeDecodeTicket(slot: usize, tok: u32, pos: u32, mtp_pos: u32, slot_cap: u32, slot_hot: u32, max_mdepth: u32, gpu_ee: bool, mtp_valid: bool, mtp_ctrl: *hip_mtp_adapt.AdaptiveMtpController, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: *std.Random.DefaultPrng) DecodeTicket {
    const rem_cap: u32 = if (pos + 2 < slot_cap) slot_cap - pos - 2 else 0;
    const max_cap: u32 = @min(max_mdepth, rem_cap);
    const cur_depth: u32 = if (gpu_ee and pos + max_cap + 1 <= slot_hot and mtp_pos + max_cap <= slot_hot) max_cap else mtp_ctrl.nextDepth(max_cap);
    return .{
        .slot = slot, .tok = tok, .pos = pos, .mtp_pos = mtp_pos, .mtp_depth = cur_depth,
        .use_mtp = mtp_valid and cur_depth >= 1 and pos + cur_depth + 1 < slot_cap,
        .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
    };
}
