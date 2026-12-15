//! The Metal entry points' refusals before any load, its family capabilities and Nemotron's plain sharing.
const std = @import("std");
const metal = @import("metal.zig");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const nemotron = tf.nemotron;
const open = metal.open;
const openFlashNext = metal.openFlashNext;
const families = metal.families;
const prompt_int8_refusal = metal.prompt_int8_refusal;

test "prompt precision: Metal refuses int8 before any model or family-specific load" {
    for ([_][]const u8{ "qwen3_5", "fish_omni", "nemotron_h", "gemma4", "unknown" }) |model| {
        var why: []const u8 = "";
        const opened = try open(std.testing.allocator, std.testing.allocator, std.testing.io, .{ .dir = "missing-prompt-int8-model", .model_type = model, .prompt_int8 = true }, &why);
        try std.testing.expect(opened == null);
        try std.testing.expectEqualStrings(prompt_int8_refusal, why);
    }
}

test "slide admission: Metal entry points refuse before checkpoint or device access" {
    const check = @import("slide_open_test.zig").check;
    const kimi = @import("kimi_metal.zig");
    for (families) |f| {
        if (std.mem.eql(u8, f.model_type, "nemotron_h") or std.mem.eql(u8, f.model_type, "qwen3_5") or std.mem.eql(u8, f.model_type, "qwen3_5_moe")) continue;
        if (std.mem.eql(u8, f.model_type, "kimi_k3") or std.mem.eql(u8, f.model_type, "kimi_k31")) {
            const want = "Kimi: learned states and on-disk prompt states are not implemented";
            try @import("slide_open_test.zig").message(open, f.model_type, want);
            try @import("slide_open_test.zig").message(kimi.open, f.model_type, want);
        } else try check(open, "Macs", &.{f.model_type});
    }
    try check(@import("gemma4.zig").open, "Macs", &.{"gemma4"});
    try check(@import("lfm2_moe.zig").open, "Macs", &.{"lfm2_moe"});
    try check(@import("step5.zig").open, "Macs", &.{"step5_vl"});
    try check(@import("spark25.zig").open, "Macs", &.{"spark2_5"});
    try check(@import("minimax_m3.zig").open, "Macs", &.{"minimax_m3_vl"});
    try check(@import("uocr.zig").open, "Macs", &.{"unlimited-ocr"});
    try check(openFlashNext, "Macs", &.{"qwen4_exp"});
}

test "Metal capabilities: fish_omni retains FP8 and includes its native NVFP4 expert format" {
    var fp8 = false;
    var nvfp4 = false;
    for (families) |family| if (std.mem.eql(u8, family.model_type, "fish_omni")) {
        for (family.formats) |format| {
            fp8 = fp8 or std.mem.eql(u8, format, "fp8-block128");
            nvfp4 = nvfp4 or std.mem.eql(u8, format, "nvfp4");
        }
    };
    try std.testing.expect(fp8 and nvfp4);
}

test "plain sharing: Nemotron without a head shares streams without widening its window" {
    var b: nemotron.backend.Metal = undefined;
    b.o = .{ .capacity = 4096, .streams = 4, .batch_rows = 32, .drafts = false };
    b.head = null;
    b.costs = .{};
    const facts = b.facts();
    try std.testing.expect(facts.plain_share and facts.hidden_rows);
    try std.testing.expectEqual(@as(u32, 1), facts.exact_width);
    try std.testing.expect(!facts.mtp and !facts.speculate and !facts.allocate_shared_drafts);
    var config = try lanes.Config.init(std.testing.allocator, facts, nemotron.backend.max_window, nemotron.backend.max_window - 1);
    defer config.deinit(std.testing.allocator);
    try std.testing.expect(config.family_streams and config.pipelined);
    try std.testing.expectEqual(@as(u32, 4), config.batch_streams);
    try std.testing.expectEqual(@as(u32, 1), config.family_width);
    try std.testing.expectEqual(@as(u32, 0), config.max_copy);
    try std.testing.expectEqual(@as(u32, 0), config.most_drafts);
    try std.testing.expect(!config.family_mtp);
}

test "openFlashNext refuses unsupported 35B options and over-trained context before weight load" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const fixtures = [_][2][]const u8{
        .{ "zig/src/families/flashnext/fixtures/qwen4_35b_4bit_config.json", "zig/src/families/flashnext/fixtures/qwen4_35b_4bit_index.json" },
        .{ "zig/src/families/flashnext/fixtures/qwen4_35b_8bit_config.json", "zig/src/families/flashnext/fixtures/qwen4_35b_8bit_index.json" },
    };
    for (fixtures, 0..) |fx_pair, fi| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fx_pair[0], a, .limited(1 << 24));
        defer a.free(cfg_bytes);
        const idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fx_pair[1], a, .limited(1 << 24));
        defer a.free(idx_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_bytes });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_bytes });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const cases = [_]@import("engine_api").Open{
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .speed_up = "peer.json" },
            .{ .dir = dir, .model_type = "qwen4_exp", .speed_up = "peer.json" },
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .learn = "learn-dir" },
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .learn_conversations = true },
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .mtp_drafts = 2 },
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .mtp_confidence = 0.5 },
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .context = 1_048_577 },
        };
        for (cases) |opts| {
            var why: []const u8 = "";
            const opened = try openFlashNext(arena.allocator(), a, io, opts, &why);
            try std.testing.expect(opened == null);
            try std.testing.expect(why.len > 0);
            try std.testing.expect(std.mem.indexOf(u8, why, "FileNotFound") == null);
        }
        // Both 35B layouts admit --ple-on-ssd past admission while refusing --ssd-experts and --fsr-route-trace.
        const ple_cases = [_]@import("engine_api").Open{
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .ple_on_ssd = true },
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .ple_on_ssd = true, .lanes = 1, .lanes_fixed = true },
        };
        for (ple_cases) |opts| {
            var why: []const u8 = "";
            const opened = try openFlashNext(arena.allocator(), a, io, opts, &why);
            try std.testing.expect(opened == null);
            try std.testing.expect(std.mem.indexOf(u8, why, "FileNotFound") != null);
            try std.testing.expect(std.mem.indexOf(u8, why, "bare text tensor layout") == null);
            try std.testing.expect(std.mem.indexOf(u8, why, "BareTextPleOnSsdUnsupported") == null);
            try std.testing.expect(std.mem.indexOf(u8, why, "--ple-on-ssd") == null);
        }
        const fsr_refusals = [_]struct { opts: @import("engine_api").Open, flag: []const u8 }{
            .{ .opts = .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .ssd_experts_gib = 8.0 }, .flag = "--ssd-experts" },
            .{ .opts = .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .fsr_trace = "route.jsonl" }, .flag = "--fsr-route-trace" },
            .{ .opts = .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .ssd_experts_gib = 8.0, .lanes = 1, .lanes_fixed = true }, .flag = "--ssd-experts" },
            .{ .opts = .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .fsr_trace = "route.jsonl", .lanes = 1, .lanes_fixed = true }, .flag = "--fsr-route-trace" },
        };
        const reason = if (fi == 0) "bare text tensor layout" else "Qwen4-35B-A3B";
        for (fsr_refusals) |fc| {
            var why: []const u8 = "";
            const opened = try openFlashNext(arena.allocator(), a, io, fc.opts, &why);
            try std.testing.expect(opened == null);
            try std.testing.expect(std.mem.indexOf(u8, why, "FileNotFound") == null);
            try std.testing.expect(std.mem.indexOf(u8, why, fc.flag) != null);
            try std.testing.expect(std.mem.indexOf(u8, why, reason) != null);
        }
        if (fi == 1) {
            const combined = [_]struct { opts: @import("engine_api").Open, needle: []const u8 }{
                .{ .opts = .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .ple_on_ssd = true, .ssd_experts_gib = 8.0 }, .needle = "--ssd-experts" },
                .{ .opts = .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .ple_on_ssd = true, .fsr_trace = "route.jsonl" }, .needle = "--fsr-route-trace" },
                .{ .opts = .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .ple_on_ssd = true, .speed_up = "peer.json" }, .needle = "--speed-up" },
                .{ .opts = .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .ple_on_ssd = true, .mtp_drafts = 2 }, .needle = "--mtp-drafts" },
            };
            for (combined) |cc| {
                var why: []const u8 = "";
                const opened = try openFlashNext(arena.allocator(), a, io, cc.opts, &why);
                try std.testing.expect(opened == null);
                try std.testing.expect(std.mem.indexOf(u8, why, "FileNotFound") == null);
                try std.testing.expect(std.mem.indexOf(u8, why, cc.needle) != null);
            }
        }
    }
}

test "openFlashNext refuses a 35B vision out_hidden_size mismatch before weight load" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const fixtures = [_][2][]const u8{
        .{ "zig/src/families/flashnext/fixtures/qwen4_35b_4bit_config.json", "zig/src/families/flashnext/fixtures/qwen4_35b_4bit_index.json" },
        .{ "zig/src/families/flashnext/fixtures/qwen4_35b_8bit_config.json", "zig/src/families/flashnext/fixtures/qwen4_35b_8bit_index.json" },
    };
    for (fixtures) |fx_pair| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fx_pair[0], a, .limited(1 << 24));
        defer a.free(cfg_bytes);
        const bad_cfg = try std.mem.replaceOwned(u8, a, cfg_bytes, "\"out_hidden_size\": 2048", "\"out_hidden_size\": 2560");
        defer a.free(bad_cfg);
        try std.testing.expect(!std.mem.eql(u8, cfg_bytes, bad_cfg));
        const idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fx_pair[1], a, .limited(1 << 24));
        defer a.free(idx_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bad_cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_bytes });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        for ([_]@import("engine_api").Open{
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{} },
            .{ .dir = dir, .model_type = "qwen4_exp", .vision = .{}, .lanes = 1, .lanes_fixed = true },
        }) |opts| {
            var why: []const u8 = "";
            const opened = try openFlashNext(arena.allocator(), a, io, opts, &why);
            try std.testing.expect(opened == null);
            try std.testing.expect(why.len > 0);
            try std.testing.expect(std.mem.indexOf(u8, why, "FileNotFound") == null);
            try std.testing.expect(std.mem.indexOf(u8, why, "--vision:") != null);
        }
    }
}

test "Metal capabilities: open refuses unsupported --variant, --drafter and --vision before load" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    for ([_][]const u8{ "spark2_5", "nemotron_h" }) |t| {
        var why: []const u8 = "";
        try std.testing.expect((try open(a, std.testing.allocator, io, .{ .dir = "missing", .model_type = t, .variant = "v1" }, &why)) == null);
        try std.testing.expectEqualStrings("--variant selects an EXLR8 manifest; this family has no native variant selector", why);
    }
    {
        var why: []const u8 = "";
        try std.testing.expect((try open(a, std.testing.allocator, io, .{ .dir = "missing", .model_type = "inkling2", .drafter = "d" }, &why)) == null);
        try std.testing.expectStringEndsWith(why, "(MissingManifest)");
    }
    for ([_][]const u8{ "nemotron_h", "spark2_5", "sensenova_loop" }) |t| {
        var why: []const u8 = "";
        try std.testing.expect((try open(a, std.testing.allocator, io, .{ .dir = "missing", .model_type = t, .drafter = "d" }, &why)) == null);
        try std.testing.expectStringStartsWith(why, "--drafter is supported for ");
    }
    for ([_][]const u8{ "spark2_5", "llama", "nemotron_h", "glm_moe_dsa" }) |t| {
        var why: []const u8 = "";
        try std.testing.expect((try open(a, std.testing.allocator, io, .{ .dir = "missing", .model_type = t, .vision = .{} }, &why)) == null);
        try std.testing.expectStringEndsWith(why, try std.fmt.allocPrint(a, ", not {s} checkpoints", .{t}));
    }
    for ([_]struct { t: []const u8, name: []const u8 }{
        .{ .t = "spark2_5", .name = "Spark-X2.6" },
        .{ .t = "ricursive", .name = "Ripple" },
        .{ .t = "nemotron_h_puzzle", .name = "Nemotron 3.5 Bolt" },
    }) |c| {
        var why: []const u8 = "";
        try std.testing.expect((try open(a, std.testing.allocator, io, .{ .dir = "missing", .model_type = c.t, .speed_up = "pair.json" }, &why)) == null);
        try std.testing.expectStringEndsWith(why, try std.fmt.allocPrint(a, ": serve {s} without it", .{c.name}));
    }
    for ([_]struct { t: []const u8, name: []const u8 }{
        .{ .t = "glm_moe_dsa", .name = "GLM-5.3 (EXLR8)" },
        .{ .t = "flint", .name = "Flint" },
    }) |c| {
        var why: []const u8 = "";
        try std.testing.expect((try open(a, std.testing.allocator, io, .{ .dir = "missing", .model_type = c.t, .learn = "/l" }, &why)) == null);
        try std.testing.expectStringEndsWith(why, try std.fmt.allocPrint(a, ": serve {s} without --learn, --learn-dir or --learn-gib", .{c.name}));
    }
    var why: []const u8 = "";
    try std.testing.expect((try open(a, std.testing.allocator, io, .{ .dir = "missing", .model_type = "qwen4_exp", .recall = true }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "--recall drafts from a record in the lane engine's rounds;");
}

test "Qwen4 chunk grid opener: other Metal families and Flash Next refuse 1 by name before their own checks" {
    const gate = @import("chunk_grid_gate.zig");
    const Open = @import("engine_api").Open;
    for ([_][]const u8{ "fish_omni", "hy_v4_flash" }) |t| try gate.expectOpener(open, Open{ .dir = "d", .model_type = t, .loops = 3 }, "--loops:");
    for ([_][]const u8{ "zonos3", "kimi_k3", "qwen3", "mistral_contrastive" }) |t| try gate.expectOpener(open, Open{ .dir = "d", .model_type = t, .hc_cascade = "adapter.safetensors" }, "--hc-cascade:");
    try gate.expectOpener(openFlashNext, Open{ .dir = "/missing-chunk-grid", .model_type = "qwen4_exp" }, "");
}

test "Qwen4 chunk grid opener: Qwen4's own Metal route passes the gate with the switch on" {
    const env = @import("sys").env;
    defer _ = env.unsetenv(@import("chunk_grid_gate.zig").name);
    try std.testing.expectEqual(@as(c_int, 0), env.setenv(@import("chunk_grid_gate.zig").name, "1", 1));
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text" }) |t| {
        const o: @import("engine_api").Open = .{ .dir = "/missing-chunk-grid", .model_type = t };
        try std.testing.expect(@import("qwen4_metal.zig").owns(a, a, std.testing.io, o));
        var problem: []const u8 = "";
        const got = open(a, a, std.testing.io, o, &problem) catch null; // past the gate, the load fails
        try std.testing.expect(got == null and !std.mem.eql(u8, problem, @import("chunk_grid_gate.zig").unwired));
    }
    try std.testing.expect(!@import("qwen4_metal.zig").owns(a, a, std.testing.io, .{ .dir = "/missing-chunk-grid", .model_type = "qwen3" }));
}

test "Qwen4 chunk grid opener: malformed owner and enabled shared tag perform zero checkpoint accesses" {
    const gate = @import("chunk_grid_gate.zig");
    const env = @import("sys").env;
    const Io = std.Io;
    const Probe = struct {
        calls: usize = 0,
        fn of(p: ?*anyopaque) *@This() {
            return @ptrCast(@alignCast(p.?));
        }
        fn openFile(p: ?*anyopaque, _: Io.Dir, _: []const u8, _: Io.Dir.OpenFileOptions) Io.File.OpenError!Io.File {
            of(p).calls += 1;
            return error.FileNotFound;
        }
        fn stat(p: ?*anyopaque, _: Io.Dir, _: []const u8, _: Io.Dir.StatFileOptions) Io.Dir.StatFileError!Io.File.Stat {
            of(p).calls += 1;
            return error.FileNotFound;
        }
        fn access(p: ?*anyopaque, _: Io.Dir, _: []const u8, _: Io.Dir.AccessOptions) Io.Dir.AccessError!void {
            of(p).calls += 1;
            return error.FileNotFound;
        }
    };
    defer _ = env.unsetenv(gate.name);
    var table = std.testing.io.vtable.*;
    table.dirOpenFile = Probe.openFile;
    table.dirStatFile = Probe.stat;
    table.dirAccess = Probe.access;
    var probe: Probe = .{};
    const io: Io = .{ .userdata = &probe, .vtable = &table };
    for ([_][]const u8{ "", "typo", "2", " 1" }) |raw| {
        const value = try std.testing.allocator.dupeSentinel(u8, raw, 0);
        defer std.testing.allocator.free(value);
        _ = env.setenv(gate.name, value, 1);
        var problem: []const u8 = "";
        try std.testing.expect(try open(std.testing.failing_allocator, std.testing.failing_allocator, io, .{ .dir = "missing", .model_type = "qwen4", .prompt_int8 = true }, &problem) == null);
        try std.testing.expectEqualStrings(gate.malformed, problem);
    }
    _ = env.setenv(gate.name, "1", 1);
    var problem: []const u8 = "";
    try std.testing.expect(try open(std.testing.failing_allocator, std.testing.failing_allocator, io, .{ .dir = "missing", .model_type = "qwen4_exp" }, &problem) == null);
    try std.testing.expectEqualStrings(gate.unwired, problem);
    try std.testing.expectEqual(@as(usize, 0), probe.calls);
}
