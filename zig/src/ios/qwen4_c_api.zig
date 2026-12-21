//! C ABI bridge exposing the Metal 4 Qwen4 engine, streaming LRU cache, vision, and N-gram decode to Swift.
const std = @import("std");
const builtin = @import("builtin");
const M = @import("metal");
const F = @import("qwen4").family;
const L = @import("lanes");
const Tok = @import("tokenizer");
const sys = @import("sys");
const tf = @import("tensorfold");
const ios_io = @import("ios_io.zig");
const probes = @import("ios_probes.zig");
const vision = @import("qwen4_vision.zig");
const decode = @import("qwen4_decode.zig");

/// Enable Metal 4 command queues & NAX residency tracking in zig/src/metal/metal4.zig.
pub const tf_metal4 = true;

/// Route std.debug I/O through our iOS-safe POSIX std.Io so Zig 0.17 never instantiates Io.Threaded.spawnDarwin.
pub const std_options_debug_threaded_io: ?*std.Io.Threaded = null;
pub const std_options_debug_io: std.Io = ios_io.io();

pub const std_options: std.Options = .{ .logFn = iosLogFn };

comptime {
    _ = probes;
}

fn iosLogFn(comptime level: std.log.Level, comptime scope: @EnumLiteral(), comptime format: []const u8, args: anytype) void {
    var buf: [1024]u8 = undefined;
    const msg = std.fmt.bufPrint(&buf, "[tf/{s}/{s}] " ++ format ++ "\n", .{ @tagName(level), @tagName(scope) } ++ args) catch return;
    _ = std.c.write(2, msg.ptr, msg.len);
}

const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);
const D = F.metal_draw.Drawer(M, L, B);

const Loader = struct {
    use_q8: bool,
    pub fn load(self: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        var g = try G.load(a, b, c, p, .hf);
        if (self.use_q8) g.enableQ8(a);
        return g;
    }
};

pub const TfQwen4Handle = struct {
    a: std.mem.Allocator,
    model_dir: []u8,
    device: M.Device,
    queue: M.Queue,
    commands: M.CommandSession,
    storage: B,
    engine: *E,
    drawer: D,
    slot: *E.Slot,
    tokenizer: Tok.Tokenizer,
    eos_ids: [8]u32 = @splat(0),
    eos_count: usize = 0,
    think_open_id: ?u32 = null,
    think_close_id: ?u32 = null,
    im_end_id: ?u32 = null,
    context_capacity: u32 = 0,
    spec_window: usize = 1,
    vision_cfg: ?tf.qwen_vl.Config = null,
    vision_rows: ?M.Buffer = null,
    vision_rows_cap: u32 = 0,
    vision_rows_used: u32 = 0,
    vision_spans: std.ArrayList(E.State.VisionSpan) = .empty,
    vision_pos3: std.ArrayList(i32) = .empty,
    vision_frame_end: u32 = 0,
    vision_delta: i32 = 0,
    status_cb: probes.TfLoadProgressCallback = null,
    status_ctx: ?*anyopaque = null,

    pub fn emitStatus(self: *const TfQwen4Handle, stage: [:0]const u8, pct: f32, detail: [:0]const u8) void {
        if (self.status_cb) |f| f(stage.ptr, pct, detail.ptr, self.status_ctx);
    }

    pub fn isEos(self: *const TfQwen4Handle, id: u32) bool {
        for (self.eos_ids[0..self.eos_count]) |e| if (e == id) return true;
        if (self.im_end_id) |im| if (im == id) return true;
        return false;
    }

    pub fn findNgramDraft(self: *const TfQwen4Handle, history: []const u32, cur_tok: u32, out_draft: []u32) usize {
        if (out_draft.len < 2 or history.len < 3) return 0;
        const max_n: usize = @min(@as(usize, 5), history.len);
        var n: usize = max_n;
        while (n >= 3) : (n -= 1) {
            const tail = history[history.len - (n - 1) .. history.len];
            var j: usize = history.len;
            while (j > n - 1) {
                j -= 1;
                if (history[j] != cur_tok) continue;
                if (!std.mem.eql(u32, history[j - (n - 1) .. j], tail)) continue;
                const period = history.len - j;
                var d: usize = 0;
                while (d < out_draft.len) : (d += 1) {
                    const src_idx = j + 1 + d;
                    const tok: u32 = if (src_idx < history.len)
                        history[src_idx]
                    else if (src_idx == history.len)
                        cur_tok
                    else
                        out_draft[d - period];
                    if (self.isEos(tok)) break;
                    out_draft[d] = tok;
                }
                if (d >= 2) return d;
                break;
            }
        }
        return 0;
    }

    fn resetVisionState(self: *TfQwen4Handle) void {
        self.vision_rows_used = 0;
        self.vision_spans.clearRetainingCapacity();
        self.vision_pos3.clearRetainingCapacity();
        self.vision_frame_end = 0;
        self.vision_delta = 0;
        self.slot.state.vision = null;
    }
};

fn emitProgress(cb: probes.TfLoadProgressCallback, ctx: ?*anyopaque, stage: [:0]const u8, pct: f32, detail: [:0]const u8) void {
    if (cb) |f| f(stage.ptr, pct, detail.ptr, ctx);
}

export fn tf_qwen4_open(
    params_opt: ?*const probes.TfQwen4OpenParams,
    progress_cb: probes.TfLoadProgressCallback,
    progress_ctx: ?*anyopaque,
    out_handle: ?*?*TfQwen4Handle,
    err_buf: ?[*]u8,
    err_cap: usize,
) callconv(.c) c_int {
    const params = params_opt orelse {
        probes.writeErr(err_buf, err_cap, "null params", .{});
        return -1;
    };
    const out_h = out_handle orelse {
        probes.writeErr(err_buf, err_cap, "null out_handle", .{});
        return -1;
    };
    out_h.* = null;
    const pool = M.objc.Pool.push();
    defer pool.pop();

    const a = std.heap.c_allocator;
    const dir = std.mem.span(params.model_dir);
    emitProgress(progress_cb, progress_ctx, "metal", 0.05, "Initializing Metal 4 device and command queue");
    const h = a.create(TfQwen4Handle) catch {
        probes.writeErr(err_buf, err_cap, "out of memory allocating handle", .{});
        return -2;
    };
    errdefer a.destroy(h);

    h.* = .{
        .a = a,
        .model_dir = a.dupe(u8, dir) catch {
            probes.writeErr(err_buf, err_cap, "oom model_dir", .{});
            return -2;
        },
        .device = undefined,
        .queue = undefined,
        .commands = undefined,
        .storage = undefined,
        .engine = undefined,
        .drawer = undefined,
        .slot = undefined,
        .tokenizer = undefined,
    };
    errdefer a.free(h.model_dir);
    const io = ios_io.io();

    h.device = M.Device.init() catch {
        probes.writeErr(err_buf, err_cap, "MTLCreateSystemDefaultDevice failed", .{});
        return -3;
    };
    errdefer h.device.deinit();

    h.queue = blk: {
        if (h.device.queue4()) |q| break :blk q else |_| {}
        break :blk h.device.queue() catch {
            probes.writeErr(err_buf, err_cap, "Metal command queue creation failed", .{});
            return -4;
        };
    };
    errdefer h.queue.deinit();

    h.commands = M.CommandSession.init(a, h.queue);
    errdefer h.commands.deinit() catch {};
    h.storage = .{
        .device = h.device,
        .queue = h.queue,
        .commands = &h.commands,
        .metal4_kernels = h.queue.isMetal4() and h.device.tensorUnits(),
    };

    emitProgress(progress_cb, progress_ctx, "tokenizer", 0.15, "Loading tokenizer.json");
    const tok_path = std.fs.path.join(a, &.{ dir, "tokenizer.json" }) catch {
        probes.writeErr(err_buf, err_cap, "oom joining tokenizer path", .{});
        return -5;
    };
    defer a.free(tok_path);
    h.tokenizer = Tok.loadTokenizer(io, a, tok_path) catch |err| {
        probes.writeErr(err_buf, err_cap, "tokenizer load failed: {s}", .{@errorName(err)});
        return -6;
    };
    errdefer h.tokenizer.deinit();

    h.think_open_id = h.tokenizer.specialTokenId("<think>");
    h.think_close_id = h.tokenizer.specialTokenId("</think>");
    h.im_end_id = h.tokenizer.specialTokenId("<|im_end|>");

    emitProgress(progress_cb, progress_ctx, "weights", 0.30, "Loading Qwen4 Metal 4 weights and compiling kernels");
    const ctx_len: usize = if (params.context_len == 0) 2048 else @intCast(params.context_len);
    const avail = probes.procAvailableMemory();
    const ws = h.device.maxWorkingSet();
    const ceiling: u64 = if (avail > 0 and ws > 0) @min(avail, ws) else if (ws > 0) ws else avail;
    const tight_ios = (comptime builtin.os.tag == .ios) and ceiling > 0 and ceiling <= (4096 << 20);
    const max_rows: usize = if (params.max_batch_rows == 0) 128 else @min(@as(usize, @intCast(params.max_batch_rows)), 128);
    const reserve: u64 = if (tight_ios) @as(u64, 512 << 20) else if (comptime builtin.os.tag == .ios) @as(u64, 768 << 20) else sys.memory_policy.margin;
    const budget: u64 = ceiling -| h.device.allocated() -| reserve;
    const expert_cache_bytes: u64 = if (params.expert_cache_mb > 0)
        @as(u64, params.expert_cache_mb) * 1024 * 1024
    else if (comptime builtin.os.tag == .ios)
        std.math.maxInt(u64)
    else
        0;

    const spec_window: usize = if (tight_ios) 3 else 5;
    var problem: F.Problem = .{};
    const opts: F.native_admission.Options = .{
        .budget = budget,
        .capacity = ctx_len,
        .streams = 1,
        .window = spec_window,
        .prefill_window = @min(ctx_len, max_rows),
        .unmapped = params.pread_mode != 0,
        .expert_cache_bytes = expert_cache_bytes,
    };
    h.engine = E.open(a, io, dir, &h.storage, opts, &problem, Loader{ .use_q8 = params.use_q8_backbone != 0 }) catch |err| {
        probes.writeErr(err_buf, err_cap, "qwen4 open failed: {s} ({s})", .{ @errorName(err), problem.name() });
        return -7;
    };
    errdefer h.engine.close() catch {};

    h.eos_count = 0;
    for ([_][]const u8{ "<|endoftext|>", "<|im_end|>" }) |tok_name| {
        if (h.tokenizer.specialTokenId(tok_name)) |eid| {
            if (h.eos_count < h.eos_ids.len) {
                h.eos_ids[h.eos_count] = eid;
                h.eos_count += 1;
            }
        }
    }

    emitProgress(progress_cb, progress_ctx, "sampler", 0.90, "Preparing Metal sampler and stream slot");
    h.drawer = D.load(a, &h.storage, h.engine.c.vocab, spec_window, 1) catch |err| {
        probes.writeErr(err_buf, err_cap, "drawer load failed: {s}", .{@errorName(err)});
        return -8;
    };
    errdefer h.drawer.close() catch {};

    h.slot = h.engine.lease() catch |err| {
        probes.writeErr(err_buf, err_cap, "lease slot failed: {s}", .{@errorName(err)});
        return -9;
    };
    if (F.profile.requested()) |every| h.engine.gpu.profile = .{ .every = every };
    h.context_capacity = @intCast(ctx_len);
    h.spec_window = spec_window;
    h.vision_cfg = vision.detectVisionConfig(a, io, dir, h.engine.c.hidden);
    probes.releaseHeapPressure();

    emitProgress(progress_cb, progress_ctx, "ready", 1.0, "Model ready");
    out_h.* = h;
    return 0;
}

export fn tf_qwen4_has_vision(handle_opt: ?*TfQwen4Handle) callconv(.c) c_int {
    const h = handle_opt orelse return 0;
    return if (h.vision_cfg != null) 1 else 0;
}

export fn tf_qwen4_set_status_cb(handle_opt: ?*TfQwen4Handle, cb: probes.TfLoadProgressCallback, ctx: ?*anyopaque) callconv(.c) void {
    const h = handle_opt orelse return;
    h.status_cb = cb;
    h.status_ctx = ctx;
}

export fn tf_qwen4_suspend_cache(handle_opt: ?*TfQwen4Handle) callconv(.c) void {
    const h = handle_opt orelse return;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    h.storage.drain() catch {};
    h.engine.gpu.suspendExl3Lru() catch {};
    if (comptime M.metal4.enabled) M.metal4.purgeDropped() catch {};
    probes.releaseHeapPressure();
}

export fn tf_qwen4_resume_cache(handle_opt: ?*TfQwen4Handle) callconv(.c) c_int {
    const h = handle_opt orelse return -1;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    h.engine.gpu.resumeExl3Lru() catch return -2;
    return 0;
}

export fn tf_qwen4_reset(handle_opt: ?*TfQwen4Handle) callconv(.c) c_int {
    const h = handle_opt orelse return -1;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    h.slot.state.reset() catch return -2;
    h.slot.has_logits = false;
    h.slot.rows_end = 0;
    h.resetVisionState();
    return 0;
}

export fn tf_qwen4_stats(handle_opt: ?*TfQwen4Handle, out_opt: ?*probes.TfQwen4MemoryStats) callconv(.c) c_int {
    const h = handle_opt orelse return -1;
    const out = out_opt orelse return -1;
    const es = h.engine.gpu.exl3Stats();
    out.* = .{
        .metal_allocated_bytes = h.device.allocated(),
        .proc_available_bytes = probes.procAvailableMemory(),
        .phys_footprint_bytes = probes.physFootprint(),
        .expert_cache_slots_used = es.slots_used,
        .expert_cache_slots_total = es.slots_total,
        .expert_cache_bytes = es.cache_bytes,
        .expert_cache_hits = es.hits,
        .expert_cache_misses = es.misses,
        .resident_all_experts = @intFromBool(es.resident_all),
        .context_capacity = h.context_capacity,
        .current_pos = @intCast(h.slot.state.pos),
    };
    return 0;
}

export fn tf_qwen4_generate(
    handle_opt: ?*TfQwen4Handle,
    params_opt: ?*const probes.TfQwen4GenParams,
    token_cb: probes.TfTokenCallback,
    token_ctx: ?*anyopaque,
    out_stats_opt: ?*probes.TfQwen4GenStats,
    err_buf: ?[*]u8,
    err_cap: usize,
) callconv(.c) c_int {
    return tf_qwen4_generate_multimodal(handle_opt, params_opt, null, 0, 1, token_cb, token_ctx, out_stats_opt, err_buf, err_cap);
}

export fn tf_qwen4_generate_multimodal(
    handle_opt: ?*TfQwen4Handle,
    params_opt: ?*const probes.TfQwen4GenParams,
    images_opt: ?[*]const probes.TfQwen4Image,
    image_count: u32,
    reset_state: u32,
    token_cb: probes.TfTokenCallback,
    token_ctx: ?*anyopaque,
    out_stats_opt: ?*probes.TfQwen4GenStats,
    err_buf: ?[*]u8,
    err_cap: usize,
) callconv(.c) c_int {
    const h = handle_opt orelse {
        probes.writeErr(err_buf, err_cap, "null handle", .{});
        return -1;
    };
    const params = params_opt orelse {
        probes.writeErr(err_buf, err_cap, "null params", .{});
        return -1;
    };
    const pool = M.objc.Pool.push();
    defer pool.pop();

    var stats: probes.TfQwen4GenStats = .{};
    const a = h.a;
    const io = ios_io.io();
    const user_text = std.mem.span(params.prompt);
    const sys_text = if (params.system_prompt) |sp| std.mem.span(sp) else "You are a helpful assistant.";

    const formatted = (if (params.raw_prompt != 0)
        a.dupe(u8, user_text)
    else if (params.enable_thinking != 0)
        std.fmt.allocPrint(a, "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n", .{ sys_text, user_text })
    else
        std.fmt.allocPrint(a, "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .{ sys_text, user_text })) catch {
        probes.writeErr(err_buf, err_cap, "oom prompt", .{});
        return -2;
    };
    defer a.free(formatted);

    const raw_ids = h.tokenizer.encode(a, formatted) catch |err| {
        probes.writeErr(err_buf, err_cap, "tokenize failed: {s}", .{@errorName(err)});
        return -3;
    };
    defer a.free(raw_ids);
    if (raw_ids.len == 0) {
        probes.writeErr(err_buf, err_cap, "empty prompt", .{});
        return -4;
    }

    if (reset_state != 0) {
        h.slot.state.reset() catch |err| {
            probes.writeErr(err_buf, err_cap, "state reset failed: {s}", .{@errorName(err)});
            return -5;
        };
        h.slot.has_logits = false;
        h.slot.rows_end = 0;
        h.resetVisionState();
    }

    const base_pos: usize = h.slot.state.pos;
    var expanded_ids: std.ArrayList(u32) = .empty;
    defer expanded_ids.deinit(a);
    if (image_count > 0) {
        const rc = vision.encodeAndExpand(h, io, raw_ids, base_pos, images_opt, image_count, &expanded_ids, err_buf, err_cap);
        if (rc != 0) return rc;
    }

    h.engine.gpu.resumeExl3Lru() catch |err| {
        probes.writeErr(err_buf, err_cap, "failed to restore expert cache: {s}", .{@errorName(err)});
        return -23;
    };

    const prompt_ids: []const u32 = if (image_count > 0) expanded_ids.items else raw_ids;
    if (base_pos + prompt_ids.len + 1 >= h.context_capacity) {
        probes.writeErr(err_buf, err_cap, "context window full ({d}/{d} tokens) - tap Clear to start a new chat", .{ base_pos + prompt_ids.len, h.context_capacity });
        return -22;
    }

    const rc = decode.runPrefillAndDecode(h, prompt_ids, base_pos, params, token_cb, token_ctx, &stats, err_buf, err_cap);
    if (rc != 0) return rc;
    if (out_stats_opt) |os| os.* = stats;
    return 0;
}

export fn tf_qwen4_close(handle_opt: ?*TfQwen4Handle) callconv(.c) void {
    const h = handle_opt orelse return;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const a = h.a;
    h.slot.state.vision = null;
    if (h.vision_rows) |vr| vr.deinit();
    h.vision_spans.deinit(a);
    h.vision_pos3.deinit(a);
    a.free(h.model_dir);
    h.engine.release(h.slot) catch {};
    h.drawer.close() catch {};
    h.engine.close() catch {};
    h.tokenizer.deinit();
    h.commands.deinit() catch {};
    h.queue.deinit();
    h.device.deinit();
    a.destroy(h);
}
