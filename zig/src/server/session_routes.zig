//! HTTP routes `POST /v1/sessions/{freeze,thaw,fork,resume,control,verify}` for exact `.tfsnap` agent hibernation.
const std = @import("std");
const core = @import("core");
const hib = core.agent_hibernate;
const json = @import("json");
const errors = @import("errors.zig");
const http_conn = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const keyless_local = @import("keyless_local.zig");
const Server = @import("server.zig").Server;
const Conn = http_conn.Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const Op = enum { freeze, thaw, fork, @"resume", control, verify };

pub fn match(route: []const u8) ?Op {
    if (std.mem.eql(u8, route, "/v1/sessions/freeze")) return .freeze;
    if (std.mem.eql(u8, route, "/v1/sessions/thaw")) return .thaw;
    if (std.mem.eql(u8, route, "/v1/sessions/fork")) return .fork;
    if (std.mem.eql(u8, route, "/v1/sessions/resume")) return .@"resume";
    if (std.mem.eql(u8, route, "/v1/sessions/control")) return .control;
    if (std.mem.eql(u8, route, "/v1/sessions/verify")) return .verify;
    return null;
}

const CachedState = struct {
    mutex: std.Io.Mutex = .init,
    path: ?[]u8 = null,
    rt: ?hib.LoadedRuntime = null,
};

var cached: CachedState = .{};

fn sendErr(conn: *Conn, a: Allocator, status: u16, code: []const u8, msg: []const u8) void {
    const val = routes.errorValue(a, msg, "invalid_request_error", code) catch return;
    routes.sendValue(conn, a, status, val);
}

fn appendJsonStr(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| switch (ch) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        else => if (ch < 0x20) {
            var tmp: [6]u8 = undefined;
            const esc = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{ch}) catch unreachable;
            try out.appendSlice(a, esc);
        } else try out.append(a, ch),
    };
    try out.append(a, '"');
}

fn appendU32Array(a: Allocator, out: *std.ArrayList(u8), items: []const u32) !void {
    try out.append(a, '[');
    for (items, 0..) |v, i| {
        if (i > 0) try out.append(a, ',');
        const txt = try std.fmt.allocPrint(a, "{d}", .{v});
        try out.appendSlice(a, txt);
    }
    try out.append(a, ']');
}

fn optU32(body: Value, key: []const u8, default: u32) u32 {
    const f = body.field(key) orelse return default;
    const v = f.float64() orelse return default;
    if (!std.math.isFinite(v) or v < 0.0) return default;
    return @intFromFloat(@min(v, @as(f64, @floatFromInt(std.math.maxInt(u32)))));
}

fn optU64(body: Value, key: []const u8, default: u64) u64 {
    const f = body.field(key) orelse return default;
    if (f == .int) return std.fmt.parseInt(u64, f.int, 10) catch default;
    const v = f.float64() orelse return default;
    if (!std.math.isFinite(v) or v < 0.0) return default;
    if (v >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
    return @intFromFloat(v);
}

fn optF64(body: Value, key: []const u8, default: f64) f64 {
    const f = body.field(key) orelse return default;
    const v = f.float64() orelse return default;
    return if (std.math.isFinite(v)) v else default;
}

fn samplingFromBody(body: Value) hib.SamplingState {
    const temp = optF64(body, "temperature", 0.0);
    return .{
        .enabled = temp > 0.0,
        .seed = optU64(body, "seed", 0),
        .temperature = temp,
        .top_k = optU32(body, "top_k", 20),
        .top_p = optF64(body, "top_p", 0.95),
        .min_p = optF64(body, "min_p", 0.0),
    };
}

fn ensureRuntimeLocked(io: std.Io, model_path: []const u8, a: Allocator, problem: *[]const u8) !*hib.LoadedRuntime {
    if (cached.path) |p| {
        if (std.mem.eql(u8, p, model_path) and cached.rt != null) return &cached.rt.?;
        if (cached.rt) |*old| old.deinit();
        std.heap.smp_allocator.free(p);
        cached.path = null;
        cached.rt = null;
    }
    const rt = try hib.LoadedRuntime.open(std.heap.smp_allocator, io, model_path, a, problem);
    const dup = try std.heap.smp_allocator.dupe(u8, model_path);
    cached.path = dup;
    cached.rt = rt;
    return &cached.rt.?;
}

/// Dispatches POST /v1/sessions/{freeze,thaw,fork,resume,control,verify} with loopback/admin checks on file I/O.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, op: Op) void {
    if (op != .verify and op != .control) {
        if (!keyless_local.authorizeAdmin(srv, conn, a, "freeze, thaw, resume or fork session snapshots", true)) return;
    }
    var cx: errors.Cx = .{ .a = a };
    const body = http_body.readJson(conn, &cx) catch {
        return sendErr(conn, a, 400, "invalid_json", cx.message);
    };
    if (body != .object) return sendErr(conn, a, 400, "invalid_body", "request body must be a JSON object");
    switch (op) {
        .verify => handleVerify(srv, conn, a, body),
        .freeze => handleFreeze(srv, conn, a, body),
        .thaw => handleThaw(srv, conn, a, body),
        .fork => handleFork(srv, conn, a, body),
        .@"resume" => handleResume(srv, conn, a, body),
        .control => handleControl(srv, conn, a, body),
    }
}

fn modelPathFor(srv: *const Server, body: Value, allow_override: bool) ?[]const u8 {
    return hib.resolveServedModelPath(srv.config.model_dir, body.strField("model_path"), allow_override) catch null;
}

fn handleFreeze(srv: *Server, conn: *Conn, a: Allocator, body: Value) void {
    const model_path = modelPathFor(srv, body, true) orelse {
        return sendErr(conn, a, 400, "unsupported_model", "live session hibernation requires a served dense GGUF checkpoint");
    };
    const prompt = body.strField("prompt") orelse return sendErr(conn, a, 400, "missing_prompt", "prompt is required");
    const tfsnap_path = body.strField("tfsnap_path") orelse return sendErr(conn, a, 400, "missing_path", "tfsnap_path is required");
    const prefix_steps = optU32(body, "prefix_steps", 8);
    const tool_state = body.strField("tool_state") orelse "";
    const sampling = samplingFromBody(body);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };

    const prompt_ids = rt.encodePrompt(a, prompt, true) catch return sendErr(conn, a, 500, "tokenize_failed", "tokenization failed");
    var res = hib.runFreeze(srv.gpa, srv.io, rt, .{
        .prompt_tokens = prompt_ids,
        .prefix_steps = prefix_steps,
        .sampling = sampling,
        .tool_state_json = tool_state,
    }) catch |e| return sendErr(conn, a, 500, "freeze_failed", @errorName(e));
    defer res.deinit();

    std.Io.Dir.cwd().writeFile(srv.io, .{ .sub_path = tfsnap_path, .data = res.freeze_res.bytes }) catch {
        return sendErr(conn, a, 500, "write_failed", "cannot write .tfsnap file");
    };

    const prefix_text = rt.decodeTokens(a, res.prefix_tokens) catch "";
    const ratio_e6 = hib.receipt.ratioE6(res.freeze_res.uncompressed_bytes, res.freeze_res.compressed_bytes);
    const m_hex = std.fmt.bytesToHex(rt.model_digest, .lower);
    const c_hex = std.fmt.bytesToHex(rt.contract_digest, .lower);
    const p_hex = std.fmt.bytesToHex(res.prompt_hash, .lower);
    const s_hex = std.fmt.bytesToHex(res.freeze_res.state_sha256, .lower);
    const f_hex = std.fmt.bytesToHex(res.freeze_res.file_sha256, .lower);

    var out: std.ArrayList(u8) = .empty;
    out.appendSlice(a, std.fmt.allocPrint(
        a,
        "{{\"object\":\"session.frozen\",\"model_digest\":\"{s}\",\"contract_digest\":\"{s}\"," ++
            "\"prompt_hash\":\"{s}\",\"state_hash\":\"{s}\",\"tfsnap_sha256\":\"{s}\",\"tfsnap_path\":",
        .{ &m_hex, &c_hex, &p_hex, &s_hex, &f_hex },
    ) catch return) catch return;
    appendJsonStr(a, &out, tfsnap_path) catch return;
    out.appendSlice(a, std.fmt.allocPrint(a, ",\"prompt_tokens\":{d},\"prefix_generated_tokens\":{d},\"prefix_tokens\":", .{ prompt_ids.len, prefix_steps }) catch return) catch return;
    appendU32Array(a, &out, res.prefix_tokens) catch return;
    out.appendSlice(a, ",\"prefix_text\":") catch return;
    appendJsonStr(a, &out, prefix_text) catch return;
    out.appendSlice(a, std.fmt.allocPrint(
        a,
        ",\"uncompressed_bytes\":{d},\"compressed_tfsnap_bytes\":{d}," ++
            "\"compression_ratio\":{d}.{d:0>6},\"freeze_ms\":{d}.{d:0>3},\"kv_pages\":{d}}}",
        .{
            res.freeze_res.uncompressed_bytes,
            res.freeze_res.compressed_bytes,
            ratio_e6 / 1_000_000,
            ratio_e6 % 1_000_000,
            res.freeze_us / 1000,
            res.freeze_us % 1000,
            res.freeze_res.kv_pages,
        },
    ) catch return) catch return;
    conn.sendJson(200, out.items);
}

fn handleThaw(srv: *Server, conn: *Conn, a: Allocator, body: Value) void {
    const model_path = modelPathFor(srv, body, true) orelse {
        return sendErr(conn, a, 400, "unsupported_model", "live session thaw requires a served dense GGUF checkpoint");
    };
    const tfsnap_path = body.strField("tfsnap_path") orelse return sendErr(conn, a, 400, "missing_path", "tfsnap_path is required");
    const steps = optU32(body, "steps", 16);
    const extra_prompt = body.strField("extra_prompt");
    const control_hash = body.strField("control_hash");
    const receipt_path = body.strField("receipt_path");
    const key_path = body.strField("key_path");
    const code_rev = body.strField("code_rev") orelse "dev";
    const freeze_ms = optF64(body, "freeze_ms", 0.0);
    const freeze_us: u64 = if (freeze_ms > 0.0) @intFromFloat(@round(freeze_ms * 1000.0)) else 0;

    const snap_bytes = std.Io.Dir.cwd().readFileAlloc(srv.io, tfsnap_path, srv.gpa, .limited(hib.format.max_snapshot_bytes)) catch {
        return sendErr(conn, a, 404, "tfsnap_not_found", "cannot read .tfsnap file");
    };
    defer srv.gpa.free(snap_bytes);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };

    const extra_ids: []const u32 = if (extra_prompt) |ep| (rt.encodePrompt(a, ep, false) catch return sendErr(conn, a, 500, "tokenize_failed", "tokenization failed")) else &.{};
    var res = hib.runThaw(srv.gpa, srv.io, rt, snap_bytes, .{ .steps = steps, .extra_tokens = extra_ids }) catch |e| {
        return sendErr(conn, a, 400, "thaw_failed", @errorName(e));
    };
    defer res.deinit();

    const cont_hex = std.fmt.bytesToHex(res.continuation_hash, .lower);
    const exact_match = if (control_hash) |want| std.ascii.eqlIgnoreCase(&cont_hex, want) else true;
    const ratio_e6 = hib.receipt.ratioE6(res.header.uncompressed_bytes, res.header.total_file_bytes);

    const kp = hib.loadOrCreateKeyPair(srv.gpa, srv.io, key_path) catch return sendErr(conn, a, 500, "key_error", "failed to load signing key");
    const rdoc = hib.signReceipt(srv.gpa, .{
        .model_digest = rt.model_digest,
        .contract_digest = rt.contract_digest,
        .prompt_hash = res.prompt_hash,
        .state_hash = res.header.state_sha256,
        .tfsnap_sha256 = res.file_sha256,
        .continuation_hash = res.continuation_hash,
        .parent_state_hash = res.header.parent_state_sha256,
        .prompt_tokens = res.header.prompt_len,
        .prefix_generated_tokens = res.header.seq_len -| res.header.prompt_len,
        .continuation_tokens = steps,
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
    }, kp) catch return sendErr(conn, a, 500, "sign_failed", "receipt signing failed");
    defer srv.gpa.free(rdoc);

    if (receipt_path) |rp| std.Io.Dir.cwd().writeFile(srv.io, .{ .sub_path = rp, .data = rdoc }) catch {};
    const cont_text = rt.decodeTokens(a, res.continuation_tokens) catch "";

    var out: std.ArrayList(u8) = .empty;
    out.appendSlice(a, std.fmt.allocPrint(
        a,
        "{{\"object\":\"session.thawed\",\"continuation_hash\":\"{s}\",\"exact_match\":{s}," ++
            "\"thaw_ms\":{d}.{d:0>3},\"continuation_tokens\":",
        .{ &cont_hex, if (exact_match) "true" else "false", res.thaw_us / 1000, res.thaw_us % 1000 },
    ) catch return) catch return;
    appendU32Array(a, &out, res.continuation_tokens) catch return;
    out.appendSlice(a, ",\"continuation_text\":") catch return;
    appendJsonStr(a, &out, cont_text) catch return;
    out.appendSlice(a, ",\"tool_state\":") catch return;
    appendJsonStr(a, &out, res.tool_state_json) catch return;
    out.appendSlice(a, ",\"receipt\":") catch return;
    out.appendSlice(a, std.mem.trim(u8, rdoc, " \t\r\n")) catch return;
    out.append(a, '}') catch return;
    conn.sendJson(200, out.items);
}

fn handleFork(srv: *Server, conn: *Conn, a: Allocator, body: Value) void {
    const model_path = modelPathFor(srv, body, true) orelse {
        return sendErr(conn, a, 400, "unsupported_model", "live session fork requires a served dense GGUF checkpoint");
    };
    const tfsnap_path = body.strField("tfsnap_path") orelse return sendErr(conn, a, 400, "missing_path", "tfsnap_path is required");
    const branches_val = body.field("branches") orelse return sendErr(conn, a, 400, "missing_branches", "branches array is required");
    const items = branches_val.items() orelse return sendErr(conn, a, 400, "invalid_branches", "branches must be an array of strings");
    if (items.len == 0 or items.len > 64) return sendErr(conn, a, 400, "invalid_branches", "branches must have 1..64 entries");
    const steps = optU32(body, "steps", 16);
    const key_path = body.strField("key_path");
    const code_rev = body.strField("code_rev") orelse "dev";
    const freeze_ms = optF64(body, "freeze_ms", 0.0);
    const freeze_us: u64 = if (freeze_ms > 0.0) @intFromFloat(@round(freeze_ms * 1000.0)) else 0;
    const ctrl_arr = if (body.field("control_hashes")) |v| v.items() else null;

    const snap_bytes = std.Io.Dir.cwd().readFileAlloc(srv.io, tfsnap_path, srv.gpa, .limited(hib.format.max_snapshot_bytes)) catch {
        return sendErr(conn, a, 404, "tfsnap_not_found", "cannot read .tfsnap file");
    };
    defer srv.gpa.free(snap_bytes);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };

    const encoded = a.alloc([]const u32, items.len) catch return;
    for (items, 0..) |it, idx| {
        const txt = it.str() orelse return sendErr(conn, a, 400, "invalid_branch", "each branch must be a string");
        encoded[idx] = rt.encodePrompt(a, txt, false) catch return sendErr(conn, a, 500, "tokenize_failed", "tokenization failed");
    }

    var batch = hib.runForkBatch(srv.gpa, srv.io, rt, snap_bytes, encoded, steps) catch |e| {
        return sendErr(conn, a, 400, "fork_failed", @errorName(e));
    };
    defer batch.deinit();

    const kp = hib.loadOrCreateKeyPair(srv.gpa, srv.io, key_path) catch return sendErr(conn, a, 500, "key_error", "failed to load signing key");
    const ratio_e6 = hib.receipt.ratioE6(batch.header.uncompressed_bytes, batch.header.total_file_bytes);
    const s_hex = std.fmt.bytesToHex(batch.header.state_sha256, .lower);
    var all_match = true;

    var out: std.ArrayList(u8) = .empty;
    out.appendSlice(a, std.fmt.allocPrint(
        a,
        "{{\"object\":\"session.forked\",\"parent_state_hash\":\"{s}\",\"shared_prefix_pages\":{d}," ++
            "\"root_thaw_ms\":{d}.{d:0>3},\"branches\":[",
        .{ &s_hex, batch.shared_prefix_pages, batch.root_thaw_us / 1000, batch.root_thaw_us % 1000 },
    ) catch return) catch return;

    for (batch.branches, 0..) |br, idx| {
        if (idx > 0) out.append(a, ',') catch return;
        const c_hex = std.fmt.bytesToHex(br.continuation_hash, .lower);
        const want = if (ctrl_arr) |ca| (if (idx < ca.len) ca[idx].str() else null) else null;
        const exact = if (want) |w| std.ascii.eqlIgnoreCase(&c_hex, w) else true;
        if (!exact) all_match = false;
        const rdoc = hib.signReceipt(srv.gpa, .{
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
        }, kp) catch return sendErr(conn, a, 500, "sign_failed", "receipt signing failed");
        defer srv.gpa.free(rdoc);
        const txt = rt.decodeTokens(a, br.continuation_tokens) catch "";
        out.appendSlice(a, std.fmt.allocPrint(
            a,
            "{{\"branch_id\":{d},\"shared_prefix_pages\":{d},\"fork_ms\":{d}.{d:0>3}," ++
                "\"continuation_hash\":\"{s}\",\"exact_match\":{s},\"continuation_tokens\":",
            .{ br.branch_id, br.shared_prefix_pages, br.fork_us / 1000, br.fork_us % 1000, &c_hex, if (exact) "true" else "false" },
        ) catch return) catch return;
        appendU32Array(a, &out, br.continuation_tokens) catch return;
        out.appendSlice(a, ",\"continuation_text\":") catch return;
        appendJsonStr(a, &out, txt) catch return;
        out.appendSlice(a, ",\"receipt\":") catch return;
        out.appendSlice(a, std.mem.trim(u8, rdoc, " \t\r\n")) catch return;
        out.append(a, '}') catch return;
    }
    out.appendSlice(a, std.fmt.allocPrint(a, "],\"all_exact_match\":{s}}}", .{if (all_match) "true" else "false"}) catch return) catch return;
    conn.sendJson(200, out.items);
}

fn handleControl(srv: *Server, conn: *Conn, a: Allocator, body: Value) void {
    var allow_override = false;
    if (body.field("model_path") != null) {
        if (!keyless_local.authorizeAdmin(srv, conn, a, "override the served model path", false)) return;
        if (body.strField("model_path") == null) {
            return sendErr(conn, a, 400, "invalid_model_path", "model_path must be a GGUF file path string");
        }
        allow_override = true;
    }
    const model_path = modelPathFor(srv, body, allow_override) orelse {
        return sendErr(conn, a, 400, "unsupported_model", "live session control requires a served dense GGUF checkpoint");
    };
    const prompt = body.strField("prompt") orelse return sendErr(conn, a, 400, "missing_prompt", "prompt is required");
    const extra_prompt = body.strField("extra_prompt");
    const prefix_steps = optU32(body, "prefix_steps", 8);
    const steps = optU32(body, "steps", 16);
    const sampling = samplingFromBody(body);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };

    const prompt_ids = rt.encodePrompt(a, prompt, true) catch return sendErr(conn, a, 500, "tokenize_failed", "tokenization failed");
    const extra_ids: []const u32 = if (extra_prompt) |ep| (rt.encodePrompt(a, ep, false) catch return sendErr(conn, a, 500, "tokenize_failed", "tokenization failed")) else &.{};
    var ctrl = hib.runControl(srv.gpa, rt, prompt_ids, prefix_steps, extra_ids, steps, sampling) catch |e| {
        return sendErr(conn, a, 500, "control_failed", @errorName(e));
    };
    defer ctrl.deinit();

    const c_hex = std.fmt.bytesToHex(ctrl.continuation_hash, .lower);
    const cont_text = rt.decodeTokens(a, ctrl.continuation_tokens) catch "";
    var out: std.ArrayList(u8) = .empty;
    out.appendSlice(a, std.fmt.allocPrint(a, "{{\"object\":\"session.control\",\"continuation_hash\":\"{s}\",\"prefix_tokens\":", .{&c_hex}) catch return) catch return;
    appendU32Array(a, &out, ctrl.prefix_tokens) catch return;
    out.appendSlice(a, ",\"continuation_tokens\":") catch return;
    appendU32Array(a, &out, ctrl.continuation_tokens) catch return;
    out.appendSlice(a, ",\"continuation_text\":") catch return;
    appendJsonStr(a, &out, cont_text) catch return;
    out.append(a, '}') catch return;
    conn.sendJson(200, out.items);
}

fn appendOptU64(a: Allocator, out: *std.ArrayList(u8), value: ?u64) !void {
    if (value) |n| {
        try out.appendSlice(a, try std.fmt.allocPrint(a, "{d}", .{n}));
    } else {
        try out.appendSlice(a, "null");
    }
}

fn handleResume(srv: *Server, conn: *Conn, a: Allocator, body: Value) void {
    const model_path = modelPathFor(srv, body, true) orelse {
        return sendErr(conn, a, 400, "unsupported_model", "live session resume requires a served dense GGUF checkpoint");
    };
    const tfsnap_path = body.strField("tfsnap_path") orelse return sendErr(conn, a, 400, "missing_path", "tfsnap_path is required");
    const steps = optU32(body, "steps", 16);
    const extra_prompt = body.strField("extra_prompt");
    const rates: hib.gate.Rates = .{
        .prefill_tokens_per_s = optF64(body, "prefill_tps", 0.0),
        .snapshot_read_bytes_per_s = optF64(body, "read_mib_s", 0.0) * 1048576.0,
        .snapshot_decode_bytes_per_s = optF64(body, "decode_mib_s", 0.0) * 1048576.0,
        .deadline_ms = optU64(body, "deadline_ms", 0),
    };
    const snap_bytes = std.Io.Dir.cwd().readFileAlloc(srv.io, tfsnap_path, srv.gpa, .limited(hib.format.max_snapshot_bytes)) catch {
        return sendErr(conn, a, 404, "tfsnap_not_found", "cannot read .tfsnap file");
    };
    defer srv.gpa.free(snap_bytes);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };
    const extra_ids: []const u32 = if (extra_prompt) |ep| (rt.encodePrompt(a, ep, false) catch return sendErr(conn, a, 500, "tokenize_failed", "tokenization failed")) else &.{};
    var res = hib.admission.run(srv.gpa, srv.io, rt, snap_bytes, extra_ids, steps, rates) catch |e| {
        return sendErr(conn, a, 400, "resume_failed", @errorName(e));
    };
    defer res.deinit();

    const cont_hex = std.fmt.bytesToHex(res.continuation_hash, .lower);
    const prompt_hex = std.fmt.bytesToHex(res.prompt_hash, .lower);
    const cont_text = rt.decodeTokens(a, res.continuation_tokens) catch "";
    var out: std.ArrayList(u8) = .empty;
    const head = std.fmt.allocPrint(a, "{{\"object\":\"session.resumed\",\"route\":\"{s}\",\"reason\":\"{s}\",\"restore_ms\":", .{ @tagName(res.decision.route), @tagName(res.decision.reason) }) catch return;
    out.appendSlice(a, head) catch return;
    appendOptU64(a, &out, res.decision.restore_ms) catch return;
    out.appendSlice(a, ",\"recompute_ms\":") catch return;
    appendOptU64(a, &out, res.decision.recompute_ms) catch return;
    const tail = std.fmt.allocPrint(a, ",\"elapsed_ms\":{d}.{d:0>3},\"seq_len\":{d},\"prompt_hash\":\"{s}\",\"continuation_hash\":\"{s}\",\"continuation_tokens\":", .{ res.elapsed_us / 1000, res.elapsed_us % 1000, res.header.seq_len, &prompt_hex, &cont_hex }) catch return;
    out.appendSlice(a, tail) catch return;
    appendU32Array(a, &out, res.continuation_tokens) catch return;
    out.appendSlice(a, ",\"continuation_text\":") catch return;
    appendJsonStr(a, &out, cont_text) catch return;
    out.appendSlice(a, ",\"tool_state\":") catch return;
    appendJsonStr(a, &out, res.tool_state_json) catch return;
    out.append(a, '}') catch return;
    conn.sendJson(200, out.items);
}

fn handleVerify(srv: *Server, conn: *Conn, a: Allocator, body: Value) void {
    const r_bytes: []const u8 = if (body.field("receipt")) |rv|
        (json.stringify(a, rv, .{}) catch return sendErr(conn, a, 400, "invalid_receipt", "cannot stringify receipt"))
    else if (body.strField("receipt_path")) |rp| blk: {
        if (!keyless_local.authorizeAdmin(srv, conn, a, "read receipt file from disk", false)) return;
        break :blk std.Io.Dir.cwd().readFileAlloc(srv.io, rp, a, .limited(1 << 20)) catch {
            return sendErr(conn, a, 404, "receipt_not_found", "cannot read receipt file");
        };
    } else return sendErr(conn, a, 400, "missing_receipt", "receipt object or receipt_path is required");

    var expected_pk: ?[32]u8 = null;
    if (body.strField("public_key")) |pk_hex| {
        if (pk_hex.len != 64) return sendErr(conn, a, 400, "invalid_pubkey", "public_key must be 64 hex chars");
        var buf: [32]u8 = undefined;
        _ = std.fmt.hexToBytes(&buf, pk_hex) catch return sendErr(conn, a, 400, "invalid_pubkey", "public_key must be hex");
        expected_pk = buf;
    }

    var verified = hib.verifyReceipt(srv.gpa, r_bytes, expected_pk) catch |e| {
        return sendErr(conn, a, 400, "verification_failed", @errorName(e));
    };
    defer verified.deinit();

    const pk_hex = std.fmt.bytesToHex(verified.public_key, .lower);
    const cont_hex = std.fmt.bytesToHex(verified.fields.continuation_hash, .lower);
    const resp = std.fmt.allocPrint(
        a,
        "{{\"object\":\"session.verified\",\"valid\":true,\"exact_match\":{s},\"branch_id\":{d}," ++
            "\"continuation_hash\":\"{s}\",\"public_key\":\"{s}\"}}",
        .{ if (verified.fields.exact_match) "true" else "false", verified.fields.branch_id, &cont_hex, &pk_hex },
    ) catch return;
    conn.sendJson(200, resp);
}

test "session routes: resume path maps to the resume op" {
    try std.testing.expectEqual(Op.@"resume", match("/v1/sessions/resume").?);
    try std.testing.expectEqual(Op.thaw, match("/v1/sessions/thaw").?);
    try std.testing.expect(match("/v1/sessions/unknown") == null);
}

test "security: session routes optU64 clamps huge floats without panic" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const parsed = switch (try json.parse(arena.allocator(), "{\"deadline_ms\":1e30,\"neg\":-5,\"ok\":42}")) {
        .ok => |v| v,
        .err => return error.InvalidJson,
    };
    try std.testing.expectEqual(std.math.maxInt(u64), optU64(parsed, "deadline_ms", 0));
    try std.testing.expectEqual(@as(u64, 7), optU64(parsed, "neg", 7));
    try std.testing.expectEqual(@as(u64, 42), optU64(parsed, "ok", 0));
}
