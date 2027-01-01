//! `tensorfold session <fork|control|verify>` handlers and shared CLI serialization helpers.
const std = @import("std");
const core = @import("core");
const hib = core.agent_hibernate;
const Allocator = std.mem.Allocator;

pub fn parseCsvTokens(a: Allocator, csv: []const u8) ![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(a);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |raw| {
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (t.len == 0) continue;
        try list.append(a, try std.fmt.parseInt(u32, t, 10));
    }
    return list.toOwnedSlice(a);
}

pub fn parseHex32(hex: []const u8) ![32]u8 {
    if (hex.len != 64) return error.InvalidHex;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, hex) catch return error.InvalidHex;
    return out;
}

pub fn writeJsonStr(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u{x:0>4}", .{ch}) else try w.writeByte(ch),
    };
    try w.writeByte('"');
}

pub fn writeU32Array(w: *std.Io.Writer, items: []const u32) !void {
    try w.writeByte('[');
    for (items, 0..) |v, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{v});
    }
    try w.writeByte(']');
}

pub fn nextArg(args: []const []const u8, i: *usize) ?[]const u8 {
    if (i.* + 1 >= args.len) return null;
    i.* += 1;
    return args[i.*];
}
/// Absolute, symlink-resolved form of a destination path: cwd-joined, else parent realpath + basename.
fn canonicalDestPath(a: Allocator, io: std.Io, path: []const u8) ![]u8 {
    var cbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const cwd_len = try std.process.currentPath(io, &cbuf);
    const abs = try std.fs.path.resolve(a, &.{ cbuf[0..cwd_len], path });
    defer a.free(abs);
    var rbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (std.Io.Dir.cwd().access(io, abs, .{})) |_| {
        if (std.Io.Dir.cwd().realPathFile(io, abs, &rbuf)) |n| return a.dupe(u8, rbuf[0..n]) else |_| {}
    } else |_| {}
    const parent = std.fs.path.dirname(abs) orelse return a.dupe(u8, abs);
    var pdir = std.Io.Dir.cwd().openDir(io, parent, .{}) catch return a.dupe(u8, abs);
    defer pdir.close(io);
    const pn = pdir.realPath(io, &rbuf) catch return a.dupe(u8, abs);
    return std.fs.path.join(a, &.{ rbuf[0..pn], std.fs.path.basename(abs) });
}
/// True when two destination paths name the same file (relative, absolute, dotdot or symlink aliases).
pub fn pathsSame(io: std.Io, x: []const u8, y: []const u8) bool {
    if (std.mem.eql(u8, x, y)) return true;
    const a = std.heap.page_allocator;
    const cx = canonicalDestPath(a, io, x) catch return false;
    defer a.free(cx);
    const cy = canonicalDestPath(a, io, y) catch return false;
    defer a.free(cy);
    if (std.mem.eql(u8, cx, cy)) return true;
    return sameFileIdentity(io, cx, cy);
}

fn sameFileIdentity(io: std.Io, x: []const u8, y: []const u8) bool {
    const cwd = std.Io.Dir.cwd();
    const fx = cwd.openFile(io, x, .{}) catch return false;
    defer fx.close(io);
    const fy = cwd.openFile(io, y, .{}) catch return false;
    defer fy.close(io);
    const kx = core.digest_cache.Key.of(fx, io) catch return false;
    const ky = core.digest_cache.Key.of(fy, io) catch return false;
    return kx.device == ky.device and kx.inode == ky.inode;
}

pub fn resolvePrompt(a: Allocator, rt: *const hib.LoadedRuntime, prompt: ?[]const u8, csv: ?[]const u8, add_special: bool) ![]u32 {
    if (csv) |c| return parseCsvTokens(a, c);
    if (prompt) |p| return rt.encodePrompt(a, p, add_special);
    return error.MissingPrompt;
}

pub fn runFork(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, args: []const []const u8) !u8 {
    var model_path: ?[]const u8 = null;
    var in_path: ?[]const u8 = null;
    var receipt_prefix: ?[]const u8 = null;
    var key_path: ?[]const u8 = null;
    var code_rev: []const u8 = "dev";
    var steps: u32 = 16;
    var freeze_us: u64 = 0;
    var branch_prompts: std.ArrayList([]const u8) = .empty;
    defer branch_prompts.deinit(gpa);
    var control_hashes: std.ArrayList([]const u8) = .empty;
    defer control_hashes.deinit(gpa);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--in")) {
            in_path = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = std.fmt.parseInt(u32, nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--branch")) {
            try branch_prompts.append(gpa, nextArg(args, &i) orelse return 2);
        } else if (std.mem.eql(u8, arg, "--control-hash")) {
            try control_hashes.append(gpa, nextArg(args, &i) orelse return 2);
        } else if (std.mem.eql(u8, arg, "--freeze-ms")) {
            const ms = std.fmt.parseFloat(f64, nextArg(args, &i) orelse return 2) catch return 2;
            freeze_us = if (ms > 0.0) @intFromFloat(@round(ms * 1000.0)) else 0;
        } else if (std.mem.eql(u8, arg, "--receipt-prefix")) {
            receipt_prefix = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--key")) {
            key_path = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--rev")) {
            code_rev = nextArg(args, &i) orelse return 2;
        } else {
            try err.print("tensorfold session fork: unknown flag '{s}'\n", .{arg});
            return 2;
        }
    }
    if (model_path == null or in_path == null or branch_prompts.items.len == 0) {
        try err.writeAll("tensorfold session fork: requires --model, --in, and at least one --branch\n");
        return 2;
    }

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var rt = hib.LoadedRuntime.open(gpa, io, model_path.?, a, &problem) catch {
        try err.print("tensorfold session fork: {s}\n", .{if (problem.len > 0) problem else "failed to load model"});
        return 1;
    };
    defer rt.deinit();

    const snap_bytes = try std.Io.Dir.cwd().readFileAlloc(io, in_path.?, gpa, .limited(hib.format.max_snapshot_bytes));
    defer gpa.free(snap_bytes);

    const encoded = try a.alloc([]const u32, branch_prompts.items.len);
    for (branch_prompts.items, 0..) |bp, idx| encoded[idx] = try rt.encodePrompt(a, bp, false);

    var batch = try hib.runForkBatch(gpa, io, &rt, snap_bytes, encoded, steps);
    defer batch.deinit();

    const kp = try hib.loadOrCreateKeyPair(gpa, io, key_path);
    const ratio_e6 = hib.receipt.ratioE6(batch.header.uncompressed_bytes, batch.header.total_file_bytes);
    const s_hex = std.fmt.bytesToHex(batch.header.state_sha256, .lower);
    var all_match = true;

    try out.print(
        "{{\"action\":\"fork\",\"parent_state_hash\":\"{s}\",\"shared_prefix_pages\":{d}," ++
            "\"root_thaw_ms\":{d}.{d:0>3},\"branches\":[",
        .{ &s_hex, batch.shared_prefix_pages, batch.root_thaw_us / 1000, batch.root_thaw_us % 1000 },
    );
    for (batch.branches, 0..) |br, idx| {
        if (idx > 0) try out.writeByte(',');
        const c_hex = std.fmt.bytesToHex(br.continuation_hash, .lower);
        const exact = if (idx < control_hashes.items.len) std.ascii.eqlIgnoreCase(&c_hex, control_hashes.items[idx]) else true;
        if (!exact) all_match = false;
        const rdoc = try hib.signReceipt(gpa, .{
            .model_digest = rt.model_digest,
            .contract_digest = rt.contract_digest,
            .prompt_hash = batch.prompt_hash,
            .state_hash = batch.header.state_sha256,
            .tfsnap_sha256 = batch.file_sha256,
            .continuation_hash = br.continuation_hash,
            .parent_state_hash = batch.header.state_sha256,
            .prompt_tokens = batch.header.prompt_len,
            .prefix_generated_tokens = batch.header.seq_len -| batch.header.prompt_len,
            .continuation_tokens = steps,
            .branch_id = br.branch_id,
            .sampling_mode = if (batch.header.sampling.enabled) "seeded" else "greedy",
            .seed = batch.header.sampling.seed,
            .temperature_e6 = hib.receipt.floatToE6(batch.header.sampling.temperature),
            .uncompressed_bytes = batch.header.uncompressed_bytes,
            .compressed_tfsnap_bytes = batch.header.total_file_bytes,
            .compression_ratio_e6 = ratio_e6,
            .freeze_us = freeze_us,
            .thaw_us = batch.root_thaw_us + br.fork_us,
            .code_rev = code_rev,
            .exact_match = exact,
        }, kp);
        defer gpa.free(rdoc);
        if (receipt_prefix) |pref| {
            const rp = try std.fmt.allocPrint(a, "{s}-{d}.json", .{ pref, br.branch_id });
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = rp, .data = rdoc });
        }
        const txt = try rt.decodeTokens(a, br.continuation_tokens);
        try out.print(
            "{{\"branch_id\":{d},\"shared_prefix_pages\":{d},\"fork_ms\":{d}.{d:0>3}," ++
                "\"continuation_hash\":\"{s}\",\"exact_match\":{s},\"continuation_tokens\":",
            .{ br.branch_id, br.shared_prefix_pages, br.fork_us / 1000, br.fork_us % 1000, &c_hex, if (exact) "true" else "false" },
        );
        try writeU32Array(out, br.continuation_tokens);
        try out.writeAll(",\"continuation_text\":");
        try writeJsonStr(out, txt);
        try out.print(",\"receipt\":{s}}}", .{std.mem.trim(u8, rdoc, " \t\r\n")});
    }
    try out.print("],\"all_exact_match\":{s}}}\n", .{if (all_match) "true" else "false"});
    return if (all_match) 0 else 1;
}

pub fn runControl(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, args: []const []const u8) !u8 {
    var model_path: ?[]const u8 = null;
    var prompt_text: ?[]const u8 = null;
    var tokens_csv: ?[]const u8 = null;
    var extra_prompt: ?[]const u8 = null;
    var extra_csv: ?[]const u8 = null;
    var prefix_steps: u32 = 8;
    var steps: u32 = 16;
    var sampling: hib.SamplingState = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            prompt_text = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--tokens")) {
            tokens_csv = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--extra-prompt")) {
            extra_prompt = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--extra-tokens")) {
            extra_csv = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--prefix")) {
            prefix_steps = std.fmt.parseInt(u32, nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = std.fmt.parseInt(u32, nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--temperature")) {
            sampling.temperature = std.fmt.parseFloat(f64, nextArg(args, &i) orelse return 2) catch return 2;
            if (sampling.temperature > 0.0) sampling.enabled = true;
        } else if (std.mem.eql(u8, arg, "--seed")) {
            sampling.seed = std.fmt.parseInt(u64, nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--top-k")) {
            sampling.top_k = std.fmt.parseInt(u32, nextArg(args, &i) orelse return 2, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--top-p")) {
            sampling.top_p = std.fmt.parseFloat(f64, nextArg(args, &i) orelse return 2) catch return 2;
        } else {
            try err.print("tensorfold session control: unknown flag '{s}'\n", .{arg});
            return 2;
        }
    }
    if (model_path == null or (prompt_text == null and tokens_csv == null)) {
        try err.writeAll("tensorfold session control: requires --model and --prompt or --tokens\n");
        return 2;
    }

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var rt = hib.LoadedRuntime.open(gpa, io, model_path.?, a, &problem) catch {
        try err.print("tensorfold session control: {s}\n", .{if (problem.len > 0) problem else "failed to load model"});
        return 1;
    };
    defer rt.deinit();

    const prompt_ids = try resolvePrompt(a, &rt, prompt_text, tokens_csv, true);
    const extra_ids: []const u32 = if (extra_prompt != null or extra_csv != null)
        try resolvePrompt(a, &rt, extra_prompt, extra_csv, false)
    else
        &.{};
    var ctrl = try hib.runControl(gpa, &rt, prompt_ids, prefix_steps, extra_ids, steps, sampling);
    defer ctrl.deinit();

    const cont_hex = std.fmt.bytesToHex(ctrl.continuation_hash, .lower);
    const cont_text = try rt.decodeTokens(a, ctrl.continuation_tokens);
    try out.print("{{\"action\":\"control\",\"continuation_hash\":\"{s}\",\"prefix_tokens\":", .{&cont_hex});
    try writeU32Array(out, ctrl.prefix_tokens);
    try out.writeAll(",\"continuation_tokens\":");
    try writeU32Array(out, ctrl.continuation_tokens);
    try out.writeAll(",\"continuation_text\":");
    try writeJsonStr(out, cont_text);
    try out.writeAll("}\n");
    return 0;
}

pub fn runVerify(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, args: []const []const u8) !u8 {
    var receipt_path: ?[]const u8 = null;
    var chain_path: ?[]const u8 = null;
    var tfsnap_path: ?[]const u8 = null;
    var pubkey_hex: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--receipt")) {
            receipt_path = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--chain")) {
            chain_path = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--tfsnap")) {
            tfsnap_path = nextArg(args, &i) orelse return 2;
        } else if (std.mem.eql(u8, arg, "--pubkey")) {
            pubkey_hex = nextArg(args, &i) orelse return 2;
        } else {
            try err.print("tensorfold session verify: unknown flag '{s}'\n", .{arg});
            return 2;
        }
    }
    if (receipt_path != null and chain_path != null) {
        try err.writeAll("tensorfold session verify: --receipt and --chain are mutually exclusive\n");
        return 2;
    }
    if (receipt_path == null and chain_path == null) {
        try err.writeAll("tensorfold session verify: requires --receipt FILE.json or --chain FILE.json\n");
        return 2;
    }

    const expected_pk: ?[32]u8 = if (pubkey_hex) |h| parseHex32(h) catch {
        try err.writeAll("tensorfold session verify: --pubkey must be 64 hex chars\n");
        return 2;
    } else null;

    if (chain_path) |cp| {
        if (tfsnap_path != null) {
            try err.writeAll("tensorfold session verify: --tfsnap is only valid with --receipt\n");
            return 2;
        }
        return runVerifyChain(gpa, io, out, err, cp, expected_pk);
    }

    const rbytes = std.Io.Dir.cwd().readFileAlloc(io, receipt_path.?, gpa, .limited(1 << 20)) catch |e| {
        try err.print("tensorfold session verify: cannot read receipt ({s})\n", .{@errorName(e)});
        return 1;
    };
    defer gpa.free(rbytes);

    var verified = hib.verifyReceipt(gpa, rbytes, expected_pk) catch |e| {
        try err.print("tensorfold session verify: FAILED ({s})\n", .{@errorName(e)});
        return 1;
    };
    defer verified.deinit();

    if (tfsnap_path) |sp| {
        const sbytes = std.Io.Dir.cwd().readFileAlloc(io, sp, gpa, .limited(hib.format.max_snapshot_bytes)) catch |e| {
            try err.print("tensorfold session verify: cannot read tfsnap ({s})\n", .{@errorName(e)});
            return 1;
        };
        defer gpa.free(sbytes);
        const info = hib.inspect(sbytes) catch |e| {
            try err.print("tensorfold session verify: tfsnap corrupted ({s})\n", .{@errorName(e)});
            return 1;
        };
        if (!std.mem.eql(u8, &info.file_sha256, &verified.fields.tfsnap_sha256) or
            !std.mem.eql(u8, &info.header.state_sha256, &verified.fields.state_hash))
        {
            try err.writeAll("tensorfold session verify: FAILED (tfsnap digest mismatch against receipt)\n");
            return 1;
        }
    }

    const pk_hex = std.fmt.bytesToHex(verified.public_key, .lower);
    const cont_hex = std.fmt.bytesToHex(verified.fields.continuation_hash, .lower);
    try out.print(
        "{{\"action\":\"verify\",\"valid\":true,\"exact_match\":{s},\"branch_id\":{d}," ++
            "\"continuation_hash\":\"{s}\",\"public_key\":\"{s}\"}}\n",
        .{ if (verified.fields.exact_match) "true" else "false", verified.fields.branch_id, &cont_hex, &pk_hex },
    );
    return if (verified.fields.exact_match) 0 else 1;
}

fn runVerifyChain(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, chain_path: []const u8, expected_pk: ?[32]u8) !u8 {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, chain_path, gpa, .limited(64 << 20)) catch |e| {
        try err.print("ERROR: cannot read {s}: {s}\n", .{ chain_path, @errorName(e) });
        return 2;
    };
    defer gpa.free(bytes);
    var res = hib.session_chain.verifyChain(gpa, bytes, .{ .expected_pubkey = expected_pk }) catch |e| {
        try err.print("ERROR: cannot verify {s}: {s}\n", .{ chain_path, @errorName(e) });
        return 2;
    };
    defer res.deinit();

    try out.print("file: {s}\n", .{chain_path});
    try out.print("session: {s}\n", .{res.session});
    for (res.rows) |row| {
        try out.print(
            "turn {d}: parent={s} receipt={s} state={s} finish_reason={s}\n",
            .{ row.index, row.parent, row.receipt, row.state, row.finish },
        );
    }
    for (res.failures) |f| {
        try out.print("FAIL {s} {s} {s}\n", .{ f.where, f.name, f.detail });
    }
    const verified_note: []const u8 = if (expected_pk != null and res.failures.len == 0 and res.signatures_present > 0) "Ed25519 verified" else "Ed25519 not verified";
    try out.print(
        "checks: {d} run, {d} failed; turns: {d}; signatures_present: {d} ({s})\n",
        .{ res.checks, res.failures.len, res.turns, res.signatures_present, verified_note },
    );
    if (res.failures.len > 0) {
        try out.print("RESULT: FAIL ({d} failed checks)\n", .{res.failures.len});
        return 1;
    }
    try out.print("RESULT: PASS  head={s}\n", .{res.head orelse "-"});
    return 0;
}
