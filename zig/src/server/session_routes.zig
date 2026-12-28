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
const request_gate = @import("request_gate.zig");
const sj = @import("session_json.zig");
const files = @import("session_files.zig");
const scope = @import("auth_scope.zig");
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

/// The session directory while the routes are on: `--session-dir` given and `--confidential` off.
pub fn enabledDir(srv: *const Server) ?[]const u8 {
    if (srv.config.confidential) return null;
    return srv.config.session_dir;
}

/// Fields that once named client paths or a model: refused, so no caller steers file or model access.
const refused_fields = [_][]const u8{ "model_path", "key_path", "tfsnap_path", "receipt_path" };

/// Keyed: an explicitly listed `[admin]` key; keyless: a direct loopback caller. `unread`: the body is still due.
fn authorizeAdmin(srv: *Server, conn: *Conn, a: Allocator, unread: bool) bool {
    const keyed = conn.auth_enabled or (if (srv.keys) |k| k.enabled() else false);
    if (keyed and !scope.mayAdminSessions(conn.key_scopes)) {
        @import("auth_scope_reply.zig").deny(conn, false, .route);
        return false;
    }
    return keyless_local.authorizeAdmin(srv, conn, a, "freeze, thaw, fork, resume or run session controls", unread);
}

/// Dispatches POST /v1/sessions/{freeze,thaw,fork,resume,control,verify}: 404 without --session-dir.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, op: Op) void {
    const dir = enabledDir(srv) orelse {
        conn.close = true; // the body stays unread, so the connection ends with this reply
        return routes.unknown(conn, a);
    };
    if (op != .verify and !authorizeAdmin(srv, conn, a, true)) return;
    // control decodes on the served checkpoint: it takes an admission slot like any inference request
    const text: request_gate.RouteKind = .{ .text = true, .embedding = false, .rerank = false, .systemone = false };
    var entered: ?request_gate.Entered = if (op == .control) request_gate.enterConn(srv, conn, a, conn.key_digest, .other, text) else null;
    defer if (entered) |*e| e.held.release();
    if (entered) |e| if (e.refusal) |r| return routes.gateRefusal(conn, a, r);
    var cx: errors.Cx = .{ .a = a };
    const body = http_body.readJson(conn, &cx) catch {
        return sj.sendErr(conn, a, 400, "invalid_json", cx.message);
    };
    if (body != .object) return sj.sendErr(conn, a, 400, "invalid_body", "request body must be a JSON object");
    for (refused_fields) |f| if (body.field(f) != null)
        return sj.sendErr(conn, a, 400, "field_not_allowed", "model_path, key_path, tfsnap_path and receipt_path are not accepted: sessions are named and kept in --session-dir");
    switch (op) {
        .verify => handleVerify(srv, conn, a, body, dir),
        .freeze => handleFreeze(srv, conn, a, body, dir),
        .thaw => handleThaw(srv, conn, a, body, dir),
        .fork => handleFork(srv, conn, a, body, dir),
        .@"resume" => handleResume(srv, conn, a, body, dir),
        .control => handleControl(srv, conn, a, body),
    }
}

/// The served checkpoint; requests never name another.
fn servedModel(srv: *const Server) ?[]const u8 {
    return hib.resolveServedModelPath(srv.config.model_dir, null, false) catch null;
}

/// `key`'s session name, or null after a 400: 1 to 128 letters, digits, `_` or `-`.
fn nameField(conn: *Conn, a: Allocator, body: Value, key: []const u8, required: bool) error{Sent}!?[]const u8 {
    const name = body.strField(key) orelse {
        if (body.field(key) != null or required) {
            sj.sendErr(conn, a, 400, "invalid_name", "a session name of 1 to 128 letters, digits, _ or - is required");
            return error.Sent;
        }
        return null;
    };
    if (files.safeName(name)) return name;
    sj.sendErr(conn, a, 400, "invalid_name", "a session name of 1 to 128 letters, digits, _ or - is required");
    return error.Sent;
}

fn fileErr(conn: *Conn, a: Allocator, e: files.Error) void {
    switch (e) {
        error.BadName => sj.sendErr(conn, a, 400, "invalid_name", "a session name of 1 to 128 letters, digits, _ or - is required"),
        error.Exists => sj.sendErr(conn, a, 409, "session_exists", "a session file of that name already exists"),
        error.NotFound => sj.sendErr(conn, a, 404, "session_not_found", "no session file of that name"),
        error.TooLarge => sj.sendErr(conn, a, 413, "session_too_large", "the session file exceeds its size limit"),
        error.Io, error.OutOfMemory => sj.sendErr(conn, a, 500, "session_io_failed", "the session file could not be read or written"),
    }
}

/// The signing key kept in `dir`, created owner-only on first use.
fn keyPair(srv: *Server, a: Allocator, dir: []const u8) ?hib.receipt.Ed25519.KeyPair {
    const path = files.keyPath(a, dir) catch return null;
    return hib.loadOrCreateKeyPair(srv.gpa, srv.io, path) catch null;
}

fn readSnapshot(srv: *Server, conn: *Conn, a: Allocator, dir: []const u8, name: []const u8) ?[]u8 {
    return files.read(srv.io, srv.gpa, dir, name, files.snapshot_ext, hib.format.max_snapshot_bytes) catch |e| {
        fileErr(conn, a, e);
        return null;
    };
}

fn handleFreeze(srv: *Server, conn: *Conn, a: Allocator, body: Value, dir: []const u8) void {
    const model_path = servedModel(srv) orelse {
        return sj.sendErr(conn, a, 400, "unsupported_model", "live session hibernation requires a served dense GGUF checkpoint");
    };
    const prompt = body.strField("prompt") orelse return sj.sendErr(conn, a, 400, "missing_prompt", "prompt is required");
    const name = (nameField(conn, a, body, "name", true) catch return).?;
    const prefix_steps = sj.optU32(body, "prefix_steps", 8);
    const tool_state = body.strField("tool_state") orelse "";
    const sampling = sj.samplingFromBody(body);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sj.sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };

    const prompt_ids = rt.encodePrompt(a, prompt, true) catch return sj.sendErr(conn, a, 500, "tokenize_failed", "tokenization failed");
    var res = hib.runFreeze(srv.gpa, srv.io, rt, .{
        .prompt_tokens = prompt_ids,
        .prefix_steps = prefix_steps,
        .sampling = sampling,
        .tool_state_json = tool_state,
    }) catch |e| return sj.sendErr(conn, a, 500, "freeze_failed", @errorName(e));
    defer res.deinit();

    files.create(srv.io, dir, name, files.snapshot_ext, res.freeze_res.bytes) catch |e| return fileErr(conn, a, e);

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
            "\"prompt_hash\":\"{s}\",\"state_hash\":\"{s}\",\"tfsnap_sha256\":\"{s}\",\"name\":",
        .{ &m_hex, &c_hex, &p_hex, &s_hex, &f_hex },
    ) catch return) catch return;
    sj.appendJsonStr(a, &out, name) catch return;
    out.appendSlice(a, std.fmt.allocPrint(a, ",\"prompt_tokens\":{d},\"prefix_generated_tokens\":{d},\"prefix_tokens\":", .{ prompt_ids.len, prefix_steps }) catch return) catch return;
    sj.appendU32Array(a, &out, res.prefix_tokens) catch return;
    out.appendSlice(a, ",\"prefix_text\":") catch return;
    sj.appendJsonStr(a, &out, prefix_text) catch return;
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

fn handleThaw(srv: *Server, conn: *Conn, a: Allocator, body: Value, dir: []const u8) void {
    const model_path = servedModel(srv) orelse {
        return sj.sendErr(conn, a, 400, "unsupported_model", "live session thaw requires a served dense GGUF checkpoint");
    };
    const name = (nameField(conn, a, body, "name", true) catch return).?;
    const steps = sj.optU32(body, "steps", 16);
    const extra_prompt = body.strField("extra_prompt");
    const control_hash = body.strField("control_hash");
    const receipt_name = nameField(conn, a, body, "receipt_name", false) catch return;
    const code_rev = body.strField("code_rev") orelse "dev";
    const freeze_us = sj.millisToMicros(body, "freeze_ms") orelse return sj.sendErr(conn, a, 400, "invalid_freeze_ms", "freeze_ms must be a finite, non-negative number of milliseconds");

    const snap_bytes = readSnapshot(srv, conn, a, dir, name) orelse return;
    defer srv.gpa.free(snap_bytes);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sj.sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };

    const extra_ids: []const u32 = if (extra_prompt) |ep| (rt.encodePrompt(a, ep, false) catch return sj.sendErr(conn, a, 500, "tokenize_failed", "tokenization failed")) else &.{};
    var res = hib.runThaw(srv.gpa, srv.io, rt, snap_bytes, .{ .steps = steps, .extra_tokens = extra_ids }) catch |e| {
        return sj.sendErr(conn, a, 400, "thaw_failed", @errorName(e));
    };
    defer res.deinit();

    const cont_hex = std.fmt.bytesToHex(res.continuation_hash, .lower);
    const exact_match = if (control_hash) |want| std.ascii.eqlIgnoreCase(&cont_hex, want) else true;
    const ratio_e6 = hib.receipt.ratioE6(res.header.uncompressed_bytes, res.header.total_file_bytes);

    const kp = keyPair(srv, a, dir) orelse return sj.sendErr(conn, a, 500, "key_error", "failed to load signing key");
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
    }, kp) catch return sj.sendErr(conn, a, 500, "sign_failed", "receipt signing failed");
    defer srv.gpa.free(rdoc);

    if (receipt_name) |rn| files.create(srv.io, dir, rn, files.receipt_ext, rdoc) catch |e| return fileErr(conn, a, e);
    const cont_text = rt.decodeTokens(a, res.continuation_tokens) catch "";

    var out: std.ArrayList(u8) = .empty;
    out.appendSlice(a, std.fmt.allocPrint(
        a,
        "{{\"object\":\"session.thawed\",\"continuation_hash\":\"{s}\",\"exact_match\":{s}," ++
            "\"thaw_ms\":{d}.{d:0>3},\"continuation_tokens\":",
        .{ &cont_hex, if (exact_match) "true" else "false", res.thaw_us / 1000, res.thaw_us % 1000 },
    ) catch return) catch return;
    sj.appendU32Array(a, &out, res.continuation_tokens) catch return;
    out.appendSlice(a, ",\"continuation_text\":") catch return;
    sj.appendJsonStr(a, &out, cont_text) catch return;
    out.appendSlice(a, ",\"tool_state\":") catch return;
    sj.appendJsonStr(a, &out, res.tool_state_json) catch return;
    out.appendSlice(a, ",\"receipt\":") catch return;
    out.appendSlice(a, std.mem.trim(u8, rdoc, " \t\r\n")) catch return;
    out.append(a, '}') catch return;
    conn.sendJson(200, out.items);
}

fn handleFork(srv: *Server, conn: *Conn, a: Allocator, body: Value, dir: []const u8) void {
    const model_path = servedModel(srv) orelse {
        return sj.sendErr(conn, a, 400, "unsupported_model", "live session fork requires a served dense GGUF checkpoint");
    };
    const name = (nameField(conn, a, body, "name", true) catch return).?;
    const branches_val = body.field("branches") orelse return sj.sendErr(conn, a, 400, "missing_branches", "branches array is required");
    const items = branches_val.items() orelse return sj.sendErr(conn, a, 400, "invalid_branches", "branches must be an array of strings");
    if (items.len == 0 or items.len > 64) return sj.sendErr(conn, a, 400, "invalid_branches", "branches must have 1..64 entries");
    const steps = sj.optU32(body, "steps", 16);
    const code_rev = body.strField("code_rev") orelse "dev";
    const freeze_us = sj.millisToMicros(body, "freeze_ms") orelse return sj.sendErr(conn, a, 400, "invalid_freeze_ms", "freeze_ms must be a finite, non-negative number of milliseconds");
    const ctrl_arr = if (body.field("control_hashes")) |v| v.items() else null;

    const snap_bytes = readSnapshot(srv, conn, a, dir, name) orelse return;
    defer srv.gpa.free(snap_bytes);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sj.sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };

    const encoded = a.alloc([]const u32, items.len) catch return;
    for (items, 0..) |it, idx| {
        const txt = it.str() orelse return sj.sendErr(conn, a, 400, "invalid_branch", "each branch must be a string");
        encoded[idx] = rt.encodePrompt(a, txt, false) catch return sj.sendErr(conn, a, 500, "tokenize_failed", "tokenization failed");
    }

    var batch = hib.runForkBatch(srv.gpa, srv.io, rt, snap_bytes, encoded, steps) catch |e| {
        return sj.sendErr(conn, a, 400, "fork_failed", @errorName(e));
    };
    defer batch.deinit();

    const kp = keyPair(srv, a, dir) orelse return sj.sendErr(conn, a, 500, "key_error", "failed to load signing key");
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
        }, kp) catch return sj.sendErr(conn, a, 500, "sign_failed", "receipt signing failed");
        defer srv.gpa.free(rdoc);
        const txt = rt.decodeTokens(a, br.continuation_tokens) catch "";
        out.appendSlice(a, std.fmt.allocPrint(
            a,
            "{{\"branch_id\":{d},\"shared_prefix_pages\":{d},\"fork_ms\":{d}.{d:0>3}," ++
                "\"continuation_hash\":\"{s}\",\"exact_match\":{s},\"continuation_tokens\":",
            .{ br.branch_id, br.shared_prefix_pages, br.fork_us / 1000, br.fork_us % 1000, &c_hex, if (exact) "true" else "false" },
        ) catch return) catch return;
        sj.appendU32Array(a, &out, br.continuation_tokens) catch return;
        out.appendSlice(a, ",\"continuation_text\":") catch return;
        sj.appendJsonStr(a, &out, txt) catch return;
        out.appendSlice(a, ",\"receipt\":") catch return;
        out.appendSlice(a, std.mem.trim(u8, rdoc, " \t\r\n")) catch return;
        out.append(a, '}') catch return;
    }
    out.appendSlice(a, std.fmt.allocPrint(a, "],\"all_exact_match\":{s}}}", .{if (all_match) "true" else "false"}) catch return) catch return;
    conn.sendJson(200, out.items);
}

fn handleControl(srv: *Server, conn: *Conn, a: Allocator, body: Value) void {
    const model_path = servedModel(srv) orelse {
        return sj.sendErr(conn, a, 400, "unsupported_model", "live session control requires a served dense GGUF checkpoint");
    };
    const prompt = body.strField("prompt") orelse return sj.sendErr(conn, a, 400, "missing_prompt", "prompt is required");
    const extra_prompt = body.strField("extra_prompt");
    const prefix_steps = sj.optU32(body, "prefix_steps", 8);
    const steps = sj.optU32(body, "steps", 16);
    const sampling = sj.samplingFromBody(body);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sj.sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };

    const prompt_ids = rt.encodePrompt(a, prompt, true) catch return sj.sendErr(conn, a, 500, "tokenize_failed", "tokenization failed");
    const extra_ids: []const u32 = if (extra_prompt) |ep| (rt.encodePrompt(a, ep, false) catch return sj.sendErr(conn, a, 500, "tokenize_failed", "tokenization failed")) else &.{};
    var ctrl = hib.runControl(srv.gpa, rt, prompt_ids, prefix_steps, extra_ids, steps, sampling) catch |e| {
        return sj.sendErr(conn, a, 500, "control_failed", @errorName(e));
    };
    defer ctrl.deinit();

    const c_hex = std.fmt.bytesToHex(ctrl.continuation_hash, .lower);
    const cont_text = rt.decodeTokens(a, ctrl.continuation_tokens) catch "";
    var out: std.ArrayList(u8) = .empty;
    out.appendSlice(a, std.fmt.allocPrint(a, "{{\"object\":\"session.control\",\"continuation_hash\":\"{s}\",\"prefix_tokens\":", .{&c_hex}) catch return) catch return;
    sj.appendU32Array(a, &out, ctrl.prefix_tokens) catch return;
    out.appendSlice(a, ",\"continuation_tokens\":") catch return;
    sj.appendU32Array(a, &out, ctrl.continuation_tokens) catch return;
    out.appendSlice(a, ",\"continuation_text\":") catch return;
    sj.appendJsonStr(a, &out, cont_text) catch return;
    out.append(a, '}') catch return;
    conn.sendJson(200, out.items);
}

fn handleResume(srv: *Server, conn: *Conn, a: Allocator, body: Value, dir: []const u8) void {
    const model_path = servedModel(srv) orelse {
        return sj.sendErr(conn, a, 400, "unsupported_model", "live session resume requires a served dense GGUF checkpoint");
    };
    const name = (nameField(conn, a, body, "name", true) catch return).?;
    const steps = sj.optU32(body, "steps", 16);
    const extra_prompt = body.strField("extra_prompt");
    const rates: hib.gate.Rates = .{
        .prefill_tokens_per_s = sj.optF64(body, "prefill_tps", 0.0),
        .snapshot_read_bytes_per_s = sj.optF64(body, "read_mib_s", 0.0) * 1048576.0,
        .snapshot_decode_bytes_per_s = sj.optF64(body, "decode_mib_s", 0.0) * 1048576.0,
        .deadline_ms = sj.optU64(body, "deadline_ms", 0),
    };
    const snap_bytes = readSnapshot(srv, conn, a, dir, name) orelse return;
    defer srv.gpa.free(snap_bytes);

    cached.mutex.lockUncancelable(srv.io);
    defer cached.mutex.unlock(srv.io);
    var problem: []const u8 = "";
    const rt = ensureRuntimeLocked(srv.io, model_path, a, &problem) catch {
        return sj.sendErr(conn, a, 500, "model_open_failed", if (problem.len > 0) problem else "failed to open GGUF model");
    };
    const extra_ids: []const u32 = if (extra_prompt) |ep| (rt.encodePrompt(a, ep, false) catch return sj.sendErr(conn, a, 500, "tokenize_failed", "tokenization failed")) else &.{};
    var res = hib.admission.run(srv.gpa, srv.io, rt, snap_bytes, extra_ids, steps, rates) catch |e| {
        return sj.sendErr(conn, a, 400, "resume_failed", @errorName(e));
    };
    defer res.deinit();

    const cont_hex = std.fmt.bytesToHex(res.continuation_hash, .lower);
    const prompt_hex = std.fmt.bytesToHex(res.prompt_hash, .lower);
    const cont_text = rt.decodeTokens(a, res.continuation_tokens) catch "";
    var out: std.ArrayList(u8) = .empty;
    const head = std.fmt.allocPrint(a, "{{\"object\":\"session.resumed\",\"route\":\"{s}\",\"reason\":\"{s}\",\"restore_ms\":", .{ @tagName(res.decision.route), @tagName(res.decision.reason) }) catch return;
    out.appendSlice(a, head) catch return;
    sj.appendOptU64(a, &out, res.decision.restore_ms) catch return;
    out.appendSlice(a, ",\"recompute_ms\":") catch return;
    sj.appendOptU64(a, &out, res.decision.recompute_ms) catch return;
    const tail = std.fmt.allocPrint(a, ",\"elapsed_ms\":{d}.{d:0>3},\"seq_len\":{d},\"prompt_hash\":\"{s}\",\"continuation_hash\":\"{s}\",\"continuation_tokens\":", .{ res.elapsed_us / 1000, res.elapsed_us % 1000, res.header.seq_len, &prompt_hex, &cont_hex }) catch return;
    out.appendSlice(a, tail) catch return;
    sj.appendU32Array(a, &out, res.continuation_tokens) catch return;
    out.appendSlice(a, ",\"continuation_text\":") catch return;
    sj.appendJsonStr(a, &out, cont_text) catch return;
    out.appendSlice(a, ",\"tool_state\":") catch return;
    sj.appendJsonStr(a, &out, res.tool_state_json) catch return;
    out.append(a, '}') catch return;
    conn.sendJson(200, out.items);
}

fn handleVerify(srv: *Server, conn: *Conn, a: Allocator, body: Value, dir: []const u8) void {
    const receipt_name = nameField(conn, a, body, "receipt_name", false) catch return;
    const r_bytes: []const u8 = if (body.field("receipt")) |rv|
        (json.stringify(a, rv, .{}) catch return sj.sendErr(conn, a, 400, "invalid_receipt", "cannot stringify receipt"))
    else if (receipt_name) |rn| blk: {
        if (!authorizeAdmin(srv, conn, a, false)) return;
        break :blk files.read(srv.io, a, dir, rn, files.receipt_ext, 1 << 20) catch |e| return fileErr(conn, a, e);
    } else return sj.sendErr(conn, a, 400, "missing_receipt", "a receipt object or receipt_name is required");

    var expected_pk: ?[32]u8 = null;
    if (body.strField("public_key")) |pk_hex| {
        if (pk_hex.len != 64) return sj.sendErr(conn, a, 400, "invalid_pubkey", "public_key must be 64 hex chars");
        var buf: [32]u8 = undefined;
        _ = std.fmt.hexToBytes(&buf, pk_hex) catch return sj.sendErr(conn, a, 400, "invalid_pubkey", "public_key must be hex");
        expected_pk = buf;
    }

    var verified = hib.verifyReceipt(srv.gpa, r_bytes, expected_pk) catch |e| {
        return sj.sendErr(conn, a, 400, "verification_failed", @errorName(e));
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
