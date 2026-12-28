//! `tensorfold session <freeze|thaw|fork|resume|control|verify|bench>`: exact `.tfsnap` agent hibernation CLI.
const std = @import("std");
const core = @import("core");
const hib = core.agent_hibernate;
const sub_mod = @import("session_fork_cmd.zig");
const resume_mod = @import("session_resume_cmd.zig");
const bench_cmd = @import("session_bench_cmd.zig");
const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: tensorfold session freeze --model FILE.gguf (--prompt TEXT | --tokens CSV) --steps N --out FILE.tfsnap
    \\              [--temperature F] [--seed N] [--top-k N] [--top-p F] [--min-p F]
    \\              [--tool-state JSON] [--receipt FILE.json] [--key FILE] [--rev STR]
    \\       tensorfold session thaw --model FILE.gguf --in FILE.tfsnap --steps M
    \\              [--extra-prompt TEXT | --extra-tokens CSV] [--out FILE.tfsnap] [--branch-id N]
    \\              [--control-hash HEX] [--freeze-ms F] [--receipt FILE.json] [--key FILE] [--rev STR]
    \\       tensorfold session fork --model FILE.gguf --in FILE.tfsnap --steps M --branch TEXT [--branch TEXT]...
    \\              [--control-hash HEX]... [--freeze-ms F] [--receipt-prefix PATH] [--key FILE] [--rev STR]
    \\       tensorfold session resume --model FILE.gguf --in FILE.tfsnap --steps M
    \\              [--extra-prompt TEXT | --extra-tokens CSV]
    \\              [--prefill-tps F] [--read-mib-s F] [--decode-mib-s F] [--deadline-ms N] [--json]
    \\       tensorfold session control --model FILE.gguf (--prompt TEXT | --tokens CSV) --prefix N --steps M
    \\              [--extra-prompt TEXT | --extra-tokens CSV] [--temperature F] [--seed N] [--top-k N] [--top-p F]
    \\       tensorfold session verify --receipt FILE.json [--tfsnap FILE.tfsnap] [--pubkey HEX]
    \\       tensorfold session verify --chain FILE.json [--pubkey HEX]
    \\       tensorfold session bench --model FILE.gguf [--prompt TEXT | --tokens CSV] [--steps N] [--rounds K]
    \\              [--disk-read-mib-s F] [--gpu-cost-per-hr F] [--ram-cost-per-gb-hr F] [--retain-hours F]
    \\              [--temperature F --seed N --top-k N] [--snapshot FILE.tfsnap] [--keep-snapshot] [--json]
    \\
;

pub fn run(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, args: []const []const u8) !u8 {
    if (args.len == 0 or std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")) {
        try out.writeAll(usage);
        return 0;
    }
    const sub = args[0];
    if (std.mem.eql(u8, sub, "freeze")) return runFreeze(gpa, io, out, err, args[1..]);
    if (std.mem.eql(u8, sub, "thaw")) return runThaw(gpa, io, out, err, args[1..]);
    if (std.mem.eql(u8, sub, "fork")) return sub_mod.runFork(gpa, io, out, err, args[1..]);
    if (std.mem.eql(u8, sub, "resume")) return resume_mod.runResume(gpa, io, out, err, args[1..]);
    if (std.mem.eql(u8, sub, "control")) return sub_mod.runControl(gpa, io, out, err, args[1..]);
    if (std.mem.eql(u8, sub, "verify")) return sub_mod.runVerify(gpa, io, out, err, args[1..]);
    if (std.mem.eql(u8, sub, "bench")) return bench_cmd.run(gpa, io, out, err, args[1..]);
    try err.print("tensorfold session: unknown subcommand '{s}'\n{s}", .{ sub, usage });
    return 2;
}

fn runFreeze(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, args: []const []const u8) !u8 {
    var model_path: ?[]const u8 = null;
    var prompt_text: ?[]const u8 = null;
    var tokens_csv: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var receipt_path: ?[]const u8 = null;
    var key_path: ?[]const u8 = null;
    var tool_state: []const u8 = "";
    var code_rev: []const u8 = "dev";
    var steps: u32 = 8;
    var sampling: hib.SamplingState = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            prompt_text = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--tokens")) {
            tokens_csv = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = std.fmt.parseInt(u32, sub_mod.nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--temperature")) {
            sampling.temperature = std.fmt.parseFloat(f64, sub_mod.nextArg(args, &i) orelse return 2) catch return 2;
            if (sampling.temperature > 0.0) sampling.enabled = true;
        } else if (std.mem.eql(u8, arg, "--seed")) {
            sampling.seed = std.fmt.parseInt(u64, sub_mod.nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--top-k")) {
            sampling.top_k = std.fmt.parseInt(u32, sub_mod.nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--top-p")) {
            sampling.top_p = std.fmt.parseFloat(f64, sub_mod.nextArg(args, &i) orelse return 2) catch return 2;
        } else if (std.mem.eql(u8, arg, "--min-p")) {
            sampling.min_p = std.fmt.parseFloat(f64, sub_mod.nextArg(args, &i) orelse return 2) catch return 2;
        } else if (std.mem.eql(u8, arg, "--tool-state")) {
            tool_state = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--receipt")) {
            receipt_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--key")) {
            key_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--rev")) {
            code_rev = sub_mod.nextArg(args, &i) orelse return 2;
        } else {
            try err.print("tensorfold session freeze: unknown flag '{s}'\n", .{arg});
            return 2;
        }
    }
    if (model_path == null or out_path == null or (prompt_text == null and tokens_csv == null)) {
        try err.writeAll("tensorfold session freeze: requires --model, --out, and --prompt or --tokens\n");
        return 2;
    }

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var rt = hib.LoadedRuntime.open(gpa, io, model_path.?, a, &problem) catch {
        try err.print("tensorfold session freeze: {s}\n", .{if (problem.len > 0) problem else "failed to load model"});
        return 1;
    };
    defer rt.deinit();

    const prompt_ids = try sub_mod.resolvePrompt(a, &rt, prompt_text, tokens_csv, true);
    var res = try hib.runFreeze(gpa, io, &rt, .{
        .prompt_tokens = prompt_ids,
        .prefix_steps = steps,
        .sampling = sampling,
        .tool_state_json = tool_state,
    });
    defer res.deinit();

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path.?, .data = res.freeze_res.bytes });
    const prefix_text = try rt.decodeTokens(a, res.prefix_tokens);
    const ratio_e6 = hib.receipt.ratioE6(res.freeze_res.uncompressed_bytes, res.freeze_res.compressed_bytes);

    if (receipt_path) |rp| {
        const kp = try hib.loadOrCreateKeyPair(gpa, io, key_path);
        const doc = try hib.signReceipt(gpa, .{
            .model_digest = rt.model_digest,
            .contract_digest = rt.contract_digest,
            .prompt_hash = res.prompt_hash,
            .state_hash = res.freeze_res.state_sha256,
            .tfsnap_sha256 = res.freeze_res.file_sha256,
            .continuation_hash = hib.hashTokenIds(res.prefix_tokens),
            .prompt_tokens = @intCast(prompt_ids.len),
            .prefix_generated_tokens = steps,
            .continuation_tokens = 0,
            .sampling_mode = if (sampling.enabled) "seeded" else "greedy",
            .seed = sampling.seed,
            .temperature_e6 = hib.receipt.floatToE6(sampling.temperature),
            .uncompressed_bytes = res.freeze_res.uncompressed_bytes,
            .compressed_tfsnap_bytes = res.freeze_res.compressed_bytes,
            .compression_ratio_e6 = ratio_e6,
            .freeze_us = res.freeze_us,
            .thaw_us = 0,
            .code_rev = code_rev,
            .exact_match = true,
        }, kp);
        defer gpa.free(doc);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = rp, .data = doc });
    }

    const m_hex = std.fmt.bytesToHex(rt.model_digest, .lower);
    const c_hex = std.fmt.bytesToHex(rt.contract_digest, .lower);
    const p_hex = std.fmt.bytesToHex(res.prompt_hash, .lower);
    const s_hex = std.fmt.bytesToHex(res.freeze_res.state_sha256, .lower);
    const f_hex = std.fmt.bytesToHex(res.freeze_res.file_sha256, .lower);

    try out.print(
        "{{\"action\":\"freeze\",\"model_digest\":\"{s}\",\"contract_digest\":\"{s}\"," ++
            "\"prompt_hash\":\"{s}\",\"state_hash\":\"{s}\",\"tfsnap_sha256\":\"{s}\",\"tfsnap_path\":",
        .{ &m_hex, &c_hex, &p_hex, &s_hex, &f_hex },
    );
    try sub_mod.writeJsonStr(out, out_path.?);
    try out.print(",\"prompt_tokens\":{d},\"prefix_generated_tokens\":{d},\"prefix_tokens\":", .{ prompt_ids.len, steps });
    try sub_mod.writeU32Array(out, res.prefix_tokens);
    try out.writeAll(",\"prefix_text\":");
    try sub_mod.writeJsonStr(out, prefix_text);
    try out.print(
        ",\"uncompressed_bytes\":{d},\"compressed_tfsnap_bytes\":{d}," ++
            "\"compression_ratio\":{d}.{d:0>6},\"freeze_ms\":{d}.{d:0>3}," ++
            "\"kv_pages\":{d},\"exp_pack_pages\":{d},\"rle_pages\":{d},\"raw_pages\":{d}}}\n",
        .{
            res.freeze_res.uncompressed_bytes,
            res.freeze_res.compressed_bytes,
            ratio_e6 / 1_000_000,
            ratio_e6 % 1_000_000,
            res.freeze_us / 1000,
            res.freeze_us % 1000,
            res.freeze_res.kv_pages,
            res.freeze_res.mode_counts.exp_plane_pack,
            res.freeze_res.mode_counts.byte_plane_rle,
            res.freeze_res.mode_counts.raw_passthrough,
        },
    );
    return 0;
}

fn runThaw(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, args: []const []const u8) !u8 {
    var model_path: ?[]const u8 = null;
    var in_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var extra_prompt: ?[]const u8 = null;
    var extra_csv: ?[]const u8 = null;
    var receipt_path: ?[]const u8 = null;
    var key_path: ?[]const u8 = null;
    var control_hash_hex: ?[]const u8 = null;
    var code_rev: []const u8 = "dev";
    var steps: u32 = 16;
    var branch_id: u32 = 0;
    var freeze_us: u64 = 0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--in")) {
            in_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = std.fmt.parseInt(u32, sub_mod.nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--extra-prompt")) {
            extra_prompt = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--extra-tokens")) {
            extra_csv = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--branch-id")) {
            branch_id = std.fmt.parseInt(u32, sub_mod.nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--control-hash")) {
            control_hash_hex = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--freeze-ms")) {
            const ms = std.fmt.parseFloat(f64, sub_mod.nextArg(args, &i) orelse return 2) catch return 2;
            freeze_us = if (ms > 0.0) @intFromFloat(@round(ms * 1000.0)) else 0;
        } else if (std.mem.eql(u8, arg, "--receipt")) {
            receipt_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--key")) {
            key_path = sub_mod.nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--rev")) {
            code_rev = sub_mod.nextArg(args, &i) orelse return 2;
        } else {
            try err.print("tensorfold session thaw: unknown flag '{s}'\n", .{arg});
            return 2;
        }
    }
    if (model_path == null or in_path == null) {
        try err.writeAll("tensorfold session thaw: requires --model and --in\n");
        return 2;
    }

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var rt = hib.LoadedRuntime.open(gpa, io, model_path.?, a, &problem) catch {
        try err.print("tensorfold session thaw: {s}\n", .{if (problem.len > 0) problem else "failed to load model"});
        return 1;
    };
    defer rt.deinit();

    const snap_bytes = try std.Io.Dir.cwd().readFileAlloc(io, in_path.?, gpa, .limited(hib.format.max_snapshot_bytes));
    defer gpa.free(snap_bytes);
    const extra_ids: []const u32 = if (extra_prompt != null or extra_csv != null)
        try sub_mod.resolvePrompt(a, &rt, extra_prompt, extra_csv, false)
    else
        &.{};

    var res = try hib.runThaw(gpa, io, &rt, snap_bytes, .{
        .steps = steps,
        .extra_tokens = extra_ids,
        .branch_id = branch_id,
        .save_branch_tfsnap = out_path != null,
    });
    defer res.deinit();

    if (out_path) |op| if (res.branch_tfsnap) |b| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = op, .data = b.bytes });
    };

    const cont_hex = std.fmt.bytesToHex(res.continuation_hash, .lower);
    const exact_match: bool = if (control_hash_hex) |want| std.ascii.eqlIgnoreCase(&cont_hex, want) else true;
    const ratio_e6 = hib.receipt.ratioE6(res.header.uncompressed_bytes, res.header.total_file_bytes);

    const kp = try hib.loadOrCreateKeyPair(gpa, io, key_path);
    const receipt_json = try hib.signReceipt(gpa, .{
        .model_digest = rt.model_digest,
        .contract_digest = rt.contract_digest,
        .prompt_hash = res.prompt_hash,
        .state_hash = res.header.state_sha256,
        .tfsnap_sha256 = res.file_sha256,
        .continuation_hash = res.continuation_hash,
        .parent_state_hash = if (branch_id > 0) res.header.state_sha256 else res.header.parent_state_sha256,
        .prompt_tokens = res.header.prompt_len,
        .prefix_generated_tokens = res.header.seq_len -| res.header.prompt_len,
        .continuation_tokens = steps,
        .branch_id = branch_id,
        .sampling_mode = if (res.header.sampling.enabled) "seeded" else "greedy",
        .seed = res.header.sampling.seed,
        .temperature_e6 = hib.receipt.floatToE6(res.header.sampling.temperature),
        .uncompressed_bytes = res.header.uncompressed_bytes,
        .compressed_tfsnap_bytes = res.header.total_file_bytes,
        .compression_ratio_e6 = ratio_e6,
        .freeze_us = freeze_us,
        .thaw_us = res.thaw_us,
        .code_rev = code_rev,
        .exact_match = exact_match,
    }, kp);
    defer gpa.free(receipt_json);

    if (receipt_path) |rp| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = rp, .data = receipt_json });

    const cont_text = try rt.decodeTokens(a, res.continuation_tokens);
    const s_hex = std.fmt.bytesToHex(res.header.state_sha256, .lower);
    try out.print(
        "{{\"action\":\"thaw\",\"state_hash\":\"{s}\",\"continuation_hash\":\"{s}\"," ++
            "\"exact_match\":{s},\"thaw_ms\":{d}.{d:0>3},\"continuation_tokens\":",
        .{ &s_hex, &cont_hex, if (exact_match) "true" else "false", res.thaw_us / 1000, res.thaw_us % 1000 },
    );
    try sub_mod.writeU32Array(out, res.continuation_tokens);
    try out.writeAll(",\"continuation_text\":");
    try sub_mod.writeJsonStr(out, cont_text);
    try out.writeAll(",\"tool_state\":");
    try sub_mod.writeJsonStr(out, res.tool_state_json);
    try out.print(",\"receipt\":{s}}}\n", .{std.mem.trim(u8, receipt_json, " \t\r\n")});
    return if (exact_match) 0 else 1;
}
