//! `tensorfold session <freeze|thaw|fork|resume|control|verify|bench>`: exact `.tfsnap` agent hibernation CLI.
const std = @import("std");
const core = @import("core");
const hib = core.agent_hibernate;
const sub_mod = @import("session_fork_cmd.zig");
const resume_mod = @import("session_resume_cmd.zig");
const bench_cmd = @import("session_bench_cmd.zig");
const cli_build_options = @import("cli_build_options");
const emit = hib.session_chain_emit;
const Allocator = std.mem.Allocator;
pub const usage =
    \\usage: tensorfold session freeze --model FILE.gguf (--prompt TEXT | --tokens CSV) --steps N --out FILE.tfsnap
    \\              [--temperature F] [--seed N] [--top-k N] [--top-p F] [--min-p F]
    \\              [--tool-state JSON] [--receipt FILE.json] [--key FILE] [--rev STR]
    \\              [--chain FILE.json --session-id ID]
    \\       tensorfold session thaw --model FILE.gguf --in FILE.tfsnap --steps M
    \\              [--extra-prompt TEXT | --extra-tokens CSV] [--out FILE.tfsnap] [--branch-id N]
    \\              [--control-hash HEX] [--freeze-ms F] [--receipt FILE.json] [--key FILE] [--rev STR]
    \\              [--chain FILE.json [--session-id ID]]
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
fn chainFileExists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return true,
    };
    return true;
}
// Shared serialized chain size cap (16 MiB) for freeze, thaw read and append.
const chain_max_bytes: usize = 16 << 20;
fn checkChainSize(bytes: []const u8) !void {
    if (bytes.len > chain_max_bytes) return error.ChainTooLarge;
}
fn pathsSame(a: []const u8, b: []const u8) bool {
    if (std.mem.eql(u8, a, b)) return true;
    const na = std.fs.path.resolveAlloc(std.heap.page_allocator, &.{a}) catch return false;
    defer std.heap.page_allocator.free(na);
    const nb = std.fs.path.resolveAlloc(std.heap.page_allocator, &.{b}) catch return false;
    defer std.heap.page_allocator.free(nb);
    return std.mem.eql(u8, na, nb);
}
fn checkDistinctDestinations(err: *std.Io.Writer, cmd: []const u8, named: [3]struct { name: []const u8, path: ?[]const u8 }) !bool {
    const dests = [_]struct { name: []const u8, path: ?[]const u8 }{
        .{ .name = "--out", .path = named[0].path },
        .{ .name = "--receipt", .path = named[1].path },
        .{ .name = "--chain", .path = named[2].path },
    };
    for (dests, 0..) |d1, i| {
        if (d1.path == null) continue;
        for (dests[i + 1 ..]) |d2| {
            if (d2.path != null and pathsSame(d1.path.?, d2.path.?)) {
                try err.print("tensorfold session {s}: destination paths must be distinct: {s} and {s}\n", .{ cmd, d1.name, d2.name });
                return false;
            }
        }
    }
    return true;
}
fn writeChainAtomicNoReplace(io: std.Io, path: []const u8, bytes: []const u8) !void {
    var atomic = try std.Io.Dir.cwd().createFileAtomic(io, path, .{
        .replace = false,
        .permissions = if (@hasDecl(std.Io.File.Permissions, "fromMode")) std.Io.File.Permissions.fromMode(0o600) else .default_file,
    });
    defer atomic.deinit(io);
    try atomic.file.writeStreamingAll(io, bytes);
    try atomic.file.sync(io);
    try atomic.replace(io);
}
fn writeChainAtomic(io: std.Io, path: []const u8, bytes: []const u8) !void {
    var atomic = try std.Io.Dir.cwd().createFileAtomic(io, path, .{
        .replace = true,
        .permissions = if (@hasDecl(std.Io.File.Permissions, "fromMode")) std.Io.File.Permissions.fromMode(0o600) else .default_file,
    });
    defer atomic.deinit(io);
    try atomic.file.writeStreamingAll(io, bytes);
    try atomic.file.sync(io);
    try atomic.replace(io);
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
    var chain_flags: emit.ChainFlags = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        switch (emit.parseChainFlag(args, &i, &chain_flags)) {
            .matched => continue,
            .missing_value => {
                try err.writeAll("tensorfold session freeze: --chain and --session-id require a value\n");
                return 2;
            },
            .not_chain => {},
        }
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
    if (!try checkDistinctDestinations(err, "freeze", .{
        .{ .name = "--out", .path = out_path },
        .{ .name = "--receipt", .path = receipt_path },
        .{ .name = "--chain", .path = chain_flags.chain_path },
    })) return 2;
    if (chain_flags.chain_path) |cp| {
        const sid = chain_flags.session_id orelse {
            try err.writeAll("tensorfold session freeze: --chain requires --session-id\n");
            return 2;
        };
        if (!emit.validSessionId(sid)) {
            try err.print("tensorfold session freeze: invalid session id '{s}' (8..64 of [A-Za-z0-9._-])\n", .{sid});
            return 2;
        }
        if (chainFileExists(io, cp)) {
            try err.print("tensorfold session freeze: chain file already exists: {s}\n", .{cp});
            return 1;
        }
    } else if (chain_flags.session_id != null) {
        try err.writeAll("tensorfold session freeze: --session-id requires --chain\n");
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
    var chain_out: ?[]u8 = null;
    defer if (chain_out) |c| gpa.free(c);
    var chain_head: ?[]const u8 = null;
    var chain_signed = false;
    if (chain_flags.chain_path) |cp| {
        const signer: ?emit.Ed25519.KeyPair = if (key_path != null) try hib.loadOrCreateKeyPair(gpa, io, key_path) else null;
        chain_signed = signer != null;
        chain_out = emit.newChain(gpa, .{
            .session_id = chain_flags.session_id.?,
            .engine_model = std.fs.path.basename(model_path.?),
            .engine_version = cli_build_options.version,
            .engine_backend = "cpu",
            .prompt_sha256 = res.prompt_hash,
            .tokens_in = @intCast(prompt_ids.len),
            .tokens = res.prefix_tokens,
            .state = res.freeze_res.state_sha256,
            .tfsnap = res.freeze_res.file_sha256,
            .seed = if (sampling.enabled) sampling.seed else null,
            .temperature = if (sampling.enabled) sampling.temperature else null,
        }, signer) catch |e| {
            try err.print("tensorfold session freeze: chain emit refused: {s}\n", .{@errorName(e)});
            return 1;
        };
        chain_head = try emit.chainHead(a, chain_out.?);
        checkChainSize(chain_out.?) catch |e| {
            try err.print("tensorfold session freeze: chain refused: {s}\n", .{@errorName(e)});
            return 1;
        };
        writeChainAtomicNoReplace(io, cp, chain_out.?) catch |e| {
            try err.print("tensorfold session freeze: chain write failed: {s} (already exists)\n", .{@errorName(e)});
            return 1;
        };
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
            "\"kv_pages\":{d},\"exp_pack_pages\":{d},\"rle_pages\":{d},\"raw_pages\":{d}",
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
    if (chain_out != null) {
        try out.writeAll(",\"chain_path\":");
        try sub_mod.writeJsonStr(out, chain_flags.chain_path.?);
        try out.print(",\"chain_head\":\"{s}\",\"chain_turn\":0,\"chain_signed\":{s}", .{ chain_head.?, if (chain_signed) "true" else "false" });
    }
    try out.writeAll("}\n");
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
    var chain_flags: emit.ChainFlags = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        switch (emit.parseChainFlag(args, &i, &chain_flags)) {
            .matched => continue,
            .missing_value => {
                try err.writeAll("tensorfold session thaw: --chain and --session-id require a value\n");
                return 2;
            },
            .not_chain => {},
        }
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
    if (!try checkDistinctDestinations(err, "thaw", .{
        .{ .name = "--out", .path = out_path },
        .{ .name = "--receipt", .path = receipt_path },
        .{ .name = "--chain", .path = chain_flags.chain_path },
    })) return 2;
    if (chain_flags.chain_path) |cp| {
        if (std.Io.Dir.cwd().statFile(io, cp, .{ .follow_symlinks = false })) |st| {
            if (st.kind == .sym_link) {
                try err.print("tensorfold session thaw: --chain path is a symlink: {s}\n", .{cp});
                return 1;
            }
        } else |_| {}
    }
    var existing_chain: ?[]u8 = null;
    defer if (existing_chain) |b| gpa.free(b);
    var prior_turns: usize = 0;
    if (chain_flags.chain_path) |cp| {
        if (out_path == null) {
            try err.writeAll("tensorfold session thaw: --chain requires --out (the new saved state)\n");
            return 2;
        }
        if (chain_flags.session_id) |sid| {
            if (!emit.validSessionId(sid)) {
                try err.print("tensorfold session thaw: invalid session id '{s}' (8..64 of [A-Za-z0-9._-])\n", .{sid});
                return 2;
            }
        }
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, cp, gpa, .limited(chain_max_bytes)) catch |e| {
            try err.print("tensorfold session thaw: cannot read chain {s}: {s}\n", .{ cp, @errorName(e) });
            return 1;
        };
        prior_turns = emit.chainTurnCount(gpa, bytes) catch |e| {
            gpa.free(bytes);
            try err.print("tensorfold session thaw: chain {s} refused: {s}\n", .{ cp, @errorName(e) });
            return 1;
        };
        existing_chain = bytes;
    } else if (chain_flags.session_id != null) {
        try err.writeAll("tensorfold session thaw: --session-id requires --chain\n");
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
    var new_chain: ?[]u8 = null;
    defer if (new_chain) |c| gpa.free(c);
    var chain_head: ?[]const u8 = null;
    var chain_signed = false;
    var chain_skipped = false;
    if (existing_chain) |old_chain| {
        if (!exact_match) {
            chain_skipped = true;
        } else {
            const snap = res.branch_tfsnap orelse {
                try err.writeAll("tensorfold session thaw: internal error: missing saved branch snapshot\n");
                return 1;
            };
            const signer: ?emit.Ed25519.KeyPair = if (key_path != null) try hib.loadOrCreateKeyPair(gpa, io, key_path) else null;
            chain_signed = signer != null;
            const extra_len: u32 = std.math.cast(u32, extra_ids.len) orelse {
                try err.writeAll("tensorfold session thaw: too many extra tokens\n");
                return 2;
            };
            const tokens_in = std.math.add(u32, res.header.prompt_len, extra_len) catch {
                try err.writeAll("tensorfold session thaw: input token count overflow\n");
                return 2;
            };
            const bytes = emit.appendTurn(gpa, old_chain, .{
                .session_id = chain_flags.session_id orelse "",
                .engine_model = std.fs.path.basename(model_path.?),
                .engine_version = cli_build_options.version,
                .engine_backend = "cpu",
                .prompt_sha256 = res.input_hash,
                .tokens_in = tokens_in,
                .tokens = res.continuation_tokens,
                .state = snap.state_sha256,
                .parent_state = res.header.state_sha256,
                .tfsnap = snap.file_sha256,
                .seed = if (res.header.sampling.enabled) res.header.sampling.seed else null,
                .temperature = if (res.header.sampling.enabled) res.header.sampling.temperature else null,
            }, signer) catch |e| {
                try err.print("tensorfold session thaw: chain append refused: {s}\n", .{@errorName(e)});
                return 1;
            };
            // one-owner cleanup: the conditional errdefer is the safety net when a
            // failing stderr write propagates an error; each handled refusal frees the
            // buffer AFTER the fallible print, so the buffer is never freed twice.
            errdefer if (new_chain == null) gpa.free(bytes);
            chain_head = emit.chainHead(a, bytes) catch |e| {
                try err.print("tensorfold session thaw: chain head failed: {s}\n", .{@errorName(e)});
                gpa.free(bytes);
                return 1;
            };
            checkChainSize(bytes) catch |e| {
                try err.print("tensorfold session thaw: chain refused: {s}\n", .{@errorName(e)});
                gpa.free(bytes);
                return 1;
            };
            writeChainAtomic(io, chain_flags.chain_path.?, bytes) catch |e| {
                try err.print("tensorfold session thaw: chain write failed: {s}\n", .{@errorName(e)});
                gpa.free(bytes);
                return 1;
            };
            new_chain = bytes;
        }
    }
    if (out_path) |op| if (res.branch_tfsnap) |b| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = op, .data = b.bytes });
    };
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
    try out.print(",\"receipt\":{s}", .{std.mem.trim(u8, receipt_json, " \t\r\n")});
    if (chain_skipped) try out.writeAll(",\"chain_skipped\":true");
    if (new_chain != null) {
        try out.writeAll(",\"chain_path\":");
        try sub_mod.writeJsonStr(out, chain_flags.chain_path.?);
        try out.print(",\"chain_head\":\"{s}\",\"chain_turn\":{d},\"chain_signed\":{s}", .{
            chain_head.?, prior_turns, if (chain_signed) "true" else "false",
        });
    }
    try out.writeAll("}\n");
    return if (exact_match) 0 else 1;
}
test "session_cmd: chain flags validate session id, existing chain, and --out before any model load" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, &err_w.writer, &.{"--help"}));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "--chain FILE.json") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "verify --chain FILE.json") != null);
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const missing_sid = try run(a, io, &out.writer, &err_w.writer, &.{
        "freeze", "--model", "m.gguf", "--tokens", "1", "--out", "s.tfsnap", "--chain", "c.json",
    });
    try std.testing.expectEqual(@as(u8, 2), missing_sid);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "--chain requires --session-id") != null);
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const bad_sid = try run(a, io, &out.writer, &err_w.writer, &.{
        "freeze", "--model", "m.gguf", "--tokens", "1", "--out", "s.tfsnap", "--chain", "c.json", "--session-id", "short",
    });
    try std.testing.expectEqual(@as(u8, 2), bad_sid);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "invalid session id") != null);
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const sid_without_chain = try run(a, io, &out.writer, &err_w.writer, &.{
        "thaw", "--model", "m.gguf", "--in", "i.tfsnap", "--session-id", "sess-cli-0001",
    });
    try std.testing.expectEqual(@as(u8, 2), sid_without_chain);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "--session-id requires --chain") != null);
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const no_out = try run(a, io, &out.writer, &err_w.writer, &.{
        "thaw", "--model", "m.gguf", "--in", "i.tfsnap", "--chain", "c.json",
    });
    try std.testing.expectEqual(@as(u8, 2), no_out);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "--chain requires --out") != null);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "chain.json", .data = "{}" });
    const chain_path = try tmp.dir.realPathFileAlloc(io, "chain.json", a);
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const exists = try run(a, io, &out.writer, &err_w.writer, &.{
        "freeze",  "--model",  "m.gguf",       "--tokens",      "1", "--out", "s.tfsnap",
        "--chain", chain_path, "--session-id", "sess-cli-0001",
    });
    try std.testing.expectEqual(@as(u8, 1), exists);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "chain file already exists") != null);
}
