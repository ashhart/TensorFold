//! CLI entrypoints (`generate`, `model-bench`, `serve`) and chat-completions API HTTP/SSE server
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_cfg = @import("nemochonk_config.zig");
const nc_text = @import("nemochonk_text.zig");
const samp = @import("sampler.zig");
const net = @import("server_net.zig").net;

const NemochonkModel = nc_model.NemochonkModel;
const NemochonkTokenizer = nc_text.NemochonkTokenizer;

pub fn outPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [2048]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    os.writeStdout(s);
}

pub fn errPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [2048]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    os.writeStderr(s);
}

pub const CommonFlags = struct {
    dev_idx: ?u32 = null,
    max_ctx: u32 = 8192,
    use_mtp: bool = true,
    use_tree: bool = true,
    use_copy: bool = true,
    draft_depth: u32 = 2,
    tree_beam: u32 = 3,
    tree_max_depth: u32 = 4,
    tree_stop_thresh: f32 = 0.12,
    draft_dir: ?[]const u8 = null,
    linear_dflash: bool = false,
};

pub fn parseCommonFlags(args: []const [:0]const u8) !CommonFlags {
    var f = CommonFlags{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--device") and i + 1 < args.len) {
            i += 1;
            f.dev_idx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-context") and i + 1 < args.len) {
            i += 1;
            f.max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            f.use_mtp = false;
        } else if (std.mem.eql(u8, a, "--no-copy")) {
            f.use_copy = false;
        } else if ((std.mem.eql(u8, a, "--draft-depth") or std.mem.eql(u8, a, "--nc-draft-depth")) and i + 1 < args.len) {
            i += 1;
            f.draft_depth = std.math.clamp(try std.fmt.parseInt(u32, args[i], 10), 1, 4);
        } else if (std.mem.eql(u8, a, "--no-tree")) {
            f.use_tree = false;
        } else if (std.mem.eql(u8, a, "--tree-beam") and i + 1 < args.len) {
            i += 1;
            f.tree_beam = std.math.clamp(try std.fmt.parseInt(u32, args[i], 10), 1, 4);
        } else if (std.mem.eql(u8, a, "--tree-depth") and i + 1 < args.len) {
            i += 1;
            f.tree_max_depth = std.math.clamp(try std.fmt.parseInt(u32, args[i], 10), 1, 7);
        } else if (std.mem.eql(u8, a, "--tree-thresh") and i + 1 < args.len) {
            i += 1;
            f.tree_stop_thresh = try std.fmt.parseFloat(f32, args[i]);
        } else if ((std.mem.eql(u8, a, "--draft") or std.mem.eql(u8, a, "--drafter")) and i + 1 < args.len) {
            i += 1;
            f.draft_dir = args[i];
        } else if (std.mem.eql(u8, a, "--linear-dflash")) {
            f.linear_dflash = true;
        }
    }
    return f;
}

pub const GenerateFlags = struct {
    prompt: []const u8 = "Hello",
    max_tokens: usize = 128,
    temp: f32 = nc_cfg.DEFAULT_TEMPERATURE,
    top_p: f32 = nc_cfg.DEFAULT_TOP_P,
    top_k: u32 = nc_cfg.DEFAULT_TOP_K,
    min_p: f32 = nc_cfg.DEFAULT_MIN_P,
    seed: u64 = 42,
    no_chat: bool = false,
};

pub fn parseGenerateFlags(rest: []const [:0]const u8) !GenerateFlags {
    var f = GenerateFlags{};
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--prompt") and i + 1 < rest.len) {
            i += 1;
            f.prompt = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--max-tokens") and i + 1 < rest.len) {
            i += 1;
            f.max_tokens = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--temp") and i + 1 < rest.len) {
            i += 1;
            f.temp = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--top-p") and i + 1 < rest.len) {
            i += 1;
            f.top_p = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--top-k") and i + 1 < rest.len) {
            i += 1;
            f.top_k = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--min-p") and i + 1 < rest.len) {
            i += 1;
            f.min_p = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--seed") and i + 1 < rest.len) {
            i += 1;
            f.seed = try std.fmt.parseInt(u64, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--no-chat")) {
            f.no_chat = true;
        }
    }
    return f;
}

pub fn cmdGenerate(a: std.mem.Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    const cf = try parseCommonFlags(rest);
    const gf = try parseGenerateFlags(rest);

    var ctx = try gpu.Context.init(a, cf.dev_idx);
    defer ctx.deinit();

    var tok = try NemochonkTokenizer.load(a, model_dir);
    defer tok.deinit();

    var m = try NemochonkModel.init(a, &ctx, model_dir, cf.max_ctx, .{
        .load_mtp = cf.use_mtp,
        .load_draft_head = cf.use_mtp or cf.draft_dir != null,
    }, cf.use_mtp, cf.draft_depth);
    defer m.deinit();
    if (cf.draft_dir) |dd| {
        try m.loadDFlash2(dd);
        if (cf.linear_dflash) m.dflash2.?.tree_mode = false;
    }
    m.use_copy_draft = cf.use_copy;
    m.use_tree_mtp = cf.use_tree;
    m.tree_beam = cf.tree_beam;
    m.tree_max_depth = cf.tree_max_depth;
    m.tree_stop_thresh = cf.tree_stop_thresh;

    errPrint("{s} loaded in {d:.1} ms | VRAM={d:.2} GiB | precision=exact_bf16_mxfp4 kv=bf16 mtp={} depth={d}\n", .{
        m.w.c.variantName(),
        m.load_ms,
        @as(f64, @floatFromInt(m.totalVramBytes())) / (1024.0 * 1024.0 * 1024.0),
        m.use_mtp,
        m.draft_depth,
    });

    const prompt_ids = if (gf.no_chat)
        try tok.encode(a, gf.prompt, true)
    else blk: {
        var wrapped: std.ArrayList(u8) = .empty;
        defer wrapped.deinit(a);
        try wrapped.appendSlice(a, "<s>[INST]");
        try wrapped.appendSlice(a, gf.prompt);
        try wrapped.appendSlice(a, "[/INST]");
        break :blk try tok.encode(a, wrapped.items, false);
    };
    defer a.free(prompt_ids);

    const StreamCtx = struct {
        tok: *const NemochonkTokenizer,
        fn onTok(ud: ?*anyopaque, id: u32) bool {
            const s: *@This() = @ptrCast(@alignCast(ud.?));
            const piece = s.tok.tokenPiece(id);
            if (piece.len > 0) os.writeStdout(piece);
            return true;
        }
    };
    var sc = StreamCtx{ .tok = &tok };
    const st = try m.generate(prompt_ids, gf.max_tokens, .{
        .temperature = gf.temp,
        .top_p = gf.top_p,
        .top_k = gf.top_k,
        .min_p = gf.min_p,
        .seed = gf.seed,
    }, false, StreamCtx.onTok, &sc);

    os.writeStdout("\n");
    errPrint("[STATS] prompt={d} gen={d} prefill={d:.1}ms ({d:.1} tok/s) decode={d:.1}ms ({d:.2} tok/s) spec_rnd={d} spec_acc={d} copy_rnd={d} copy_acc={d}\n", .{
        st.prompt_tokens,
        st.generated_tokens,
        st.prefill_ms,
        st.prefillTps(),
        st.decode_ms,
        st.decodeTps(),
        st.spec_rounds,
        st.spec_accepted,
        st.copy_rounds,
        st.copy_accepted,
    });
    return 0;
}

fn resolveContextLimit(cf_max_ctx: u32, prefill_len: usize, decode_tokens: usize) !u32 {
    const total_tokens = std.math.add(usize, prefill_len, decode_tokens) catch return error.ContextTooLarge;
    const needed = std.math.add(usize, total_tokens, 256) catch return error.ContextTooLarge;
    const needed_u32 = std.math.cast(u32, needed) orelse return error.ContextTooLarge;
    return @max(cf_max_ctx, needed_u32);
}

pub fn cmdModelBench(a: std.mem.Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    const cf = try parseCommonFlags(rest);
    var golden_path: ?[]const u8 = null;
    var prefill_len: usize = 1024;
    var decode_tokens: usize = 128;
    var do_profile = false;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--golden") and i + 1 < rest.len) {
            i += 1;
            golden_path = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--prompt-len") and i + 1 < rest.len) {
            i += 1;
            prefill_len = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--tokens") and i + 1 < rest.len) {
            i += 1;
            decode_tokens = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--profile")) {
            do_profile = true;
        }
    }

    var ctx = try gpu.Context.init(a, cf.dev_idx);
    defer ctx.deinit();

    var tok = try NemochonkTokenizer.load(a, model_dir);
    defer tok.deinit();

    const max_ctx = try resolveContextLimit(cf.max_ctx, prefill_len, decode_tokens);
    var m = try NemochonkModel.init(a, &ctx, model_dir, max_ctx, .{
        .load_mtp = cf.use_mtp,
        .load_draft_head = cf.use_mtp or cf.draft_dir != null,
    }, cf.use_mtp, cf.draft_depth);
    defer m.deinit();
    if (cf.draft_dir) |dd| {
        try m.loadDFlash2(dd);
        if (cf.linear_dflash) m.dflash2.?.tree_mode = false;
    }
    m.use_copy_draft = cf.use_copy;
    m.use_tree_mtp = cf.use_tree;
    m.tree_beam = cf.tree_beam;
    m.tree_max_depth = cf.tree_max_depth;
    m.tree_stop_thresh = cf.tree_stop_thresh;

    outPrint("========================================================================\n", .{});
    outPrint("{s} Vulkan Benchmark (Device: {s})\n", .{ m.w.c.variantName(), ctx.caps.name[0..ctx.caps.name_len] });
    outPrint("Cold load: {d:.1} ms | VRAM: {d:.2} GiB (weights={d:.2} state={d:.2} scratch={d:.2})\n", .{
        m.load_ms,
        @as(f64, @floatFromInt(m.totalVramBytes())) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(m.w.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(m.st.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(m.sc.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    outPrint("Config: precision=exact_bf16_mxfp4 kv=bf16 wmma_bf16={} draft=utf8_64k tree={} beam={d} depth={d} thresh={d:.2} copy={}\n", .{
        ctx.caps.has_wmma_bf16_f32,
        m.use_tree_mtp,
        m.tree_beam,
        m.tree_max_depth,
        m.tree_stop_thresh,
        m.use_copy_draft,
    });
    outPrint("========================================================================\n", .{});

    if (golden_path) |gp| {
        try m.verifyGolden(gp);
    }

    if (do_profile) {
        try m.runProfile();
    }

    const NoopCb = struct {
        fn f(_: ?*anyopaque, _: u32) bool {
            return true;
        }
    };

    // 1. Prefill benchmark (skipped when --prompt-len 0)
    if (prefill_len >= 16) {
        const ptoks = try a.alloc(u32, prefill_len);
        defer a.free(ptoks);
        const seed = [_]u32{ 1, 3, 19089, 1263, 19553, 2663, 1376, 9953, 131187, 10329, 1046, 4 };
        for (ptoks, 0..) |*t, idx| t.* = seed[idx % seed.len];
        const saved_mtp = m.use_mtp;
        const saved_df = m.use_dflash2;
        m.use_mtp = false;
        m.use_dflash2 = false;
        defer {
            m.use_mtp = saved_mtp;
            m.use_dflash2 = saved_df;
        }
        // Warmup 1 small call
        _ = try m.generate(ptoks[0..16], 1, .{ .temperature = 0.0 }, false, NoopCb.f, null);
        const pf = try m.generate(ptoks, 1, .{ .temperature = 0.0 }, false, NoopCb.f, null);
        outPrint("\n[PREFILL {d} tok] {d:.1} ms -> {d:.1} tok/s\n", .{ prefill_len, pf.prefill_ms, pf.prefillTps() });
    }

    if (m.dflash2) |df| {
        outPrint("DFlash2: layers={d} block={d} top_k={d} tree={} shortlist={d} block_ms={d:.2} ms VRAM={d:.2} GiB\n", .{
            df.loaded.config.layers,
            df.loaded.config.block,
            df.loaded.config.top,
            df.tree_mode,
            df.head_vocab,
            df.block_ms,
            @as(f64, @floatFromInt(df.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
    }

    // 2. 4-Domain Unseen Decode Benchmarks (Direct Prose, Thinking, Code, Tool-Calling)
    const prose_prompt = "<s>[INST]Explain in detail how memory bandwidth, cache hierarchies, and speculative decoding govern large language model inference throughput on unified memory architectures.[/INST][THINK][/THINK]";
    const think_prompt = "<s>[SYSTEM_PROMPT]Reasoning effort: medium.[/SYSTEM_PROMPT][INST]A server processes 3 independent request queues with arrival rates 4, 6, and 10 req/s and service times 80ms, 50ms, and 30ms. Derive the steady-state utilization and average wait time of each M/M/1 queue step by step.[/INST][THINK]";
    const code_prompt = "<s>[INST]Write a complete, well-commented Zig implementation of an LRU cache with O(1) get, put, and eviction using a doubly-linked list and hash map, including unit tests.[/INST][THINK][/THINK]";
    const tool_prompt = "<s>[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"query_metrics\",\"description\":\"Fetch telemetry series\",\"parameters\":{\"type\":\"object\",\"properties\":{\"host\":{\"type\":\"string\"},\"metric\":{\"type\":\"string\"},\"window_min\":{\"type\":\"integer\"}},\"required\":[\"host\",\"metric\"]}}}][/AVAILABLE_TOOLS][INST]Check GPU utilization and memory bandwidth on node-alpha over the last 15 minutes, then inspect disk latency on node-beta over the last 60 minutes.[/INST][THINK][/THINK]";

    const cases = [_]struct { name: []const u8, text: []const u8 }{
        .{ .name = "PROSE", .text = prose_prompt },
        .{ .name = "THINK", .text = think_prompt },
        .{ .name = "CODE ", .text = code_prompt },
        .{ .name = "TOOL ", .text = tool_prompt },
    };

    const TokCap = struct {
        a: std.mem.Allocator,
        ids: std.ArrayListUnmanaged(u32) = .empty,
        fn cb(ud: ?*anyopaque, tid: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ud.?));
            self.ids.append(self.a, tid) catch return false;
            return true;
        }
    };

    for (cases) |tc| {
        const pids = try tok.encode(a, tc.text, false);
        defer a.free(pids);

        var cap_p = TokCap{ .a = a };
        defer cap_p.ids.deinit(a);
        const saved_mtp = m.use_mtp;
        const saved_df = m.use_dflash2;
        m.use_mtp = false;
        m.use_dflash2 = false;
        const st_plain = try m.generate(pids, decode_tokens, .{ .temperature = 0.0 }, false, TokCap.cb, &cap_p);
        m.use_mtp = saved_mtp;
        m.use_dflash2 = saved_df;

        outPrint("[{s} PLAIN] gen={d} decode={d:.1} ms -> {d:.2} tok/s\n", .{
            tc.name, st_plain.generated_tokens, st_plain.decode_ms, st_plain.decodeTps(),
        });

        if (m.dflash2 != null) {
            var cap_df = TokCap{ .a = a };
            defer cap_df.ids.deinit(a);
            m.use_dflash2 = true;
            const st_df = try m.generate(pids, decode_tokens, .{ .temperature = 0.0 }, false, TokCap.cb, &cap_df);
            var nmatch_d: usize = 0;
            const ncmp_d = @min(cap_p.ids.items.len, cap_df.ids.items.len);
            while (nmatch_d < ncmp_d and cap_p.ids.items[nmatch_d] == cap_df.ids.items[nmatch_d]) : (nmatch_d += 1) {}
            const tpr_d = if (st_df.spec_rounds > 0) @as(f64, @floatFromInt(st_df.spec_accepted + st_df.spec_rounds)) / @as(f64, @floatFromInt(st_df.spec_rounds)) else 1.0;
            outPrint("[{s} DFLSH2] gen={d} exact={d}/{d} decode={d:.1} ms -> {d:.2} tok/s ({d:.2}x, {d:.2} tok/rnd, rnd={d})\n", .{
                tc.name,
                st_df.generated_tokens,
                nmatch_d,
                cap_p.ids.items.len,
                st_df.decode_ms,
                st_df.decodeTps(),
                if (st_plain.decodeTps() > 0) st_df.decodeTps() / st_plain.decodeTps() else 0.0,
                tpr_d,
                st_df.spec_rounds,
            });
            m.use_dflash2 = false;
        }
        if (m.use_mtp) {
            const modes: []const bool = if (m.use_tree_mtp) &.{true} else &.{false};
            const saved_tree = m.use_tree_mtp;
            defer m.use_tree_mtp = saved_tree;
            for (modes) |is_tree| {
                m.use_tree_mtp = is_tree;
                var cap_m = TokCap{ .a = a };
                defer cap_m.ids.deinit(a);
                const st_mtp = try m.generate(pids, decode_tokens, .{ .temperature = 0.0 }, false, TokCap.cb, &cap_m);
                var nmatch: usize = 0;
                const ncmp = @min(cap_p.ids.items.len, cap_m.ids.items.len);
                while (nmatch < ncmp and cap_p.ids.items[nmatch] == cap_m.ids.items[nmatch]) : (nmatch += 1) {}
                const tot_rnd = st_mtp.spec_rounds + st_mtp.copy_rounds;
                const tot_acc = st_mtp.spec_accepted + st_mtp.copy_accepted;
                const tpr = if (tot_rnd > 0) @as(f64, @floatFromInt(tot_acc + tot_rnd)) / @as(f64, @floatFromInt(tot_rnd)) else 1.0;
                outPrint("[{s} {s}] gen={d} exact={d}/{d} decode={d:.1} ms -> {d:.2} tok/s ({d:.2}x, {d:.2} tok/rnd, mtp={d} copy={d})\n", .{
                    tc.name,
                    if (is_tree) "TREE  " else "LINEAR",
                    st_mtp.generated_tokens,
                    nmatch,
                    cap_p.ids.items.len,
                    st_mtp.decode_ms,
                    st_mtp.decodeTps(),
                    if (st_plain.decodeTps() > 0) st_mtp.decodeTps() / st_plain.decodeTps() else 0.0,
                    tpr,
                    st_mtp.spec_rounds,
                    st_mtp.copy_rounds,
                });
            }
        }
    }
    return 0;
}

test "nemochonk cli: model-bench context length rejects overflow and truncation" {
    try std.testing.expectError(error.ContextTooLarge, resolveContextLimit(8192, std.math.maxInt(usize), 1));
    try std.testing.expectError(error.ContextTooLarge, resolveContextLimit(8192, std.math.maxInt(usize) - 16, 32));
    try std.testing.expectError(error.ContextTooLarge, resolveContextLimit(8192, @as(usize, std.math.maxInt(u32)), 0));
    try std.testing.expectError(error.ContextTooLarge, resolveContextLimit(8192, 0, @as(usize, std.math.maxInt(u32))));
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), try resolveContextLimit(0, @as(usize, std.math.maxInt(u32)) - 256, 0));
    try std.testing.expectError(error.ContextTooLarge, resolveContextLimit(0, @as(usize, std.math.maxInt(u32)) - 255, 0));
    try std.testing.expectEqual(@as(u32, 8192), try resolveContextLimit(8192, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1408), try resolveContextLimit(1024, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1408), try resolveContextLimit(1408, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1408), try resolveContextLimit(1407, 1024, 128));
}

// Chat-Completions API HTTP / SSE Server (streaming [THINK] + [TOOL_CALLS] + Prompt Cache)
