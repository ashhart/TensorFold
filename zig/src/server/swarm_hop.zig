//! `POST /v1/swarm/hop`: Native TensorFold `TF-ACT/v1` pipeline-stage hop executor with bounded KV circuits & P-256 witness receipts.
const std = @import("std");
const routes = @import("routes.zig");
const http_body = @import("http_body.zig");
const tf_act = @import("tf_act_v1.zig");
const receipt = @import("witness_receipt.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const path = "/v1/swarm/hop";
pub const max_tracked_circuits: usize = 1024;
pub const default_circuit_ttl_ms: u64 = 300_000;
pub const kv_summary_dims: usize = 64;
/// Upper bound on final-stage wave `seq_len` and emitted token count so response headers stay well inside 16 KiB.
pub const max_emit_tokens: u32 = 512;
pub const max_emitted_header_bytes: usize = 12 * 1024;

pub const StageState = enum(u8) {
    active = 0,
    draining = 1,
    paused = 2,

    pub fn headerValue(self: StageState) []const u8 {
        return switch (self) {
            .active => "active",
            .draining => "draining",
            .paused => "paused",
        };
    }
};

pub const Config = struct {
    enabled: bool = false,
    stage_index: u16 = 0,
    final_stage: bool = false,
    layer_start: u32 = 0,
    layer_end: u32 = 0,
    circuit_ttl_ms: u64 = default_circuit_ttl_ms,
    reject_draining_in_flight: bool = false,
    initial_state: StageState = .active,
};

pub const HookInput = struct {
    frame: tf_act.Frame,
    activations: []const f32,
    stage_index: u16,
    layer_start: u32,
    layer_end: u32,
    final_stage: bool,
    prompt_tokens: u64,
    kv_summary: *[kv_summary_dims]f32,
};

pub const HookOutput = struct {
    activations: []f32,
    emitted_tokens: ?[][]u8 = null,
    emitted_token_ids: ?[]u32 = null,
    topk_logits: ?[]receipt.LogitEntry = null,

    pub fn zeroizeAndFree(self: *HookOutput, a: Allocator) void {
        if (self.activations.len > 0) {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.activations));
            a.free(self.activations);
        }
        if (self.emitted_tokens) |toks| {
            for (toks) |tok| {
                if (tok.len > 0) {
                    std.crypto.secureZero(u8, tok);
                    a.free(tok);
                }
            }
            a.free(toks);
        }
        if (self.emitted_token_ids) |ids| {
            if (ids.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(ids));
            a.free(ids);
        }
        if (self.topk_logits) |logits| {
            if (logits.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(logits));
            a.free(logits);
        }
        self.* = .{ .activations = &.{} };
    }
};

/// Optional backend GPU hook (Metal/CUDA/Vulkan layer-slice runner) replacing the built-in CPU stage kernel.
pub const Hook = struct {
    ctx: *anyopaque,
    execute: *const fn (ctx: *anyopaque, a: Allocator, input: *const HookInput) anyerror!HookOutput,
};

const CircuitEntry = struct {
    active: bool = false,
    in_flight: bool = false,
    generation: u64 = 0,
    circuit_id: [16]u8 = @splat(0),
    prompt_tokens: u64 = 0,
    expires_at_ms: i64 = 0,
    last_touch_seq: u64 = 0,
    kv_summary: [kv_summary_dims]f32 = @splat(0.0),

    fn zeroize(self: *CircuitEntry) void {
        std.crypto.secureZero(u8, &self.circuit_id);
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&self.kv_summary));
        self.active = false;
        self.in_flight = false;
        self.generation = 0;
        self.prompt_tokens = 0;
        self.expires_at_ms = 0;
        self.last_touch_seq = 0;
    }
};

/// Bounded, zeroizing, thread-safe LRU/TTL circuit KV state table owned by `Server`.
pub const State = struct {
    mutex: std.Io.Mutex = .init,
    stage_state: std.atomic.Value(u8) = .init(@backingInt(StageState.active)),
    touch_seq: u64 = 0,
    next_generation: u64 = 0,
    entries: ?[]CircuitEntry = null,

    pub fn init(initial: StageState) State {
        return .{ .stage_state = .init(@backingInt(initial)) };
    }

    pub fn deinit(self: *State, gpa: Allocator) void {
        if (self.entries) |slice| {
            for (slice) |*e| e.zeroize();
            gpa.free(slice);
            self.entries = null;
        }
    }

    pub fn setStageState(self: *State, st: StageState) void {
        self.stage_state.store(@backingInt(st), .release);
    }

    pub fn liveStageState(self: *const State, srv: *const Server) StageState {
        const raw: StageState = switch (self.stage_state.load(.acquire)) {
            @backingInt(StageState.draining) => .draining,
            @backingInt(StageState.paused) => .paused,
            else => .active,
        };
        if (raw == .paused) return .paused;
        if (srv.draining.load(.seq_cst)) return .draining;
        return raw;
    }

    pub fn evictCircuit(self: *State, io: std.Io, circuit_id: [16]u8) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const slice = self.entries orelse return;
        for (slice) |*e| {
            if (e.active and std.crypto.timing_safe.eql([16]u8, e.circuit_id, circuit_id)) {
                e.zeroize();
                return;
            }
        }
    }

    pub fn clearAll(self: *State, io: std.Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const slice = self.entries orelse return;
        for (slice) |*e| e.zeroize();
    }

    fn ensureEntries(self: *State, gpa: Allocator) Allocator.Error![]CircuitEntry {
        if (self.entries) |s| return s;
        const s = try gpa.alloc(CircuitEntry, max_tracked_circuits);
        for (s) |*e| e.* = .{};
        self.entries = s;
        return s;
    }

    fn pruneExpiredLocked(slice: []CircuitEntry, now_ms: i64) void {
        for (slice) |*e| {
            if (e.active and !e.in_flight and now_ms >= e.expires_at_ms) e.zeroize();
        }
    }

    fn findLocked(slice: []CircuitEntry, circuit_id: [16]u8) ?usize {
        for (slice, 0..) |*e, idx| {
            if (e.active and std.crypto.timing_safe.eql([16]u8, e.circuit_id, circuit_id)) return idx;
        }
        return null;
    }

    fn allocSlotLocked(slice: []CircuitEntry) ?usize {
        var oldest_idx: ?usize = null;
        var oldest_seq: u64 = std.math.maxInt(u64);
        for (slice, 0..) |*e, idx| {
            if (!e.active) return idx;
            if (!e.in_flight and e.last_touch_seq < oldest_seq) {
                oldest_seq = e.last_touch_seq;
                oldest_idx = idx;
            }
        }
        if (oldest_idx) |idx| {
            slice[idx].zeroize();
            return idx;
        }
        return null;
    }
};

fn extractMediaType(raw_opt: ?[]const u8) []const u8 {
    const raw = raw_opt orelse return "";
    const semi = std.mem.indexOfScalar(u8, raw, ';') orelse raw.len;
    return std.mem.trim(u8, raw[0..semi], " \t");
}

fn parsePromptTokensHeader(conn: *const Conn) error{InvalidHeader}!?u64 {
    const cnt = conn.headerCount("x-tf-prompt-tokens");
    if (cnt == 0) return null;
    if (cnt > 1) return error.InvalidHeader;
    const raw = std.mem.trim(u8, conn.header("x-tf-prompt-tokens") orelse return error.InvalidHeader, " \t");
    if (raw.len == 0 or raw.len > 20) return error.InvalidHeader;
    for (raw) |ch| if (!std.ascii.isDigit(ch)) return error.InvalidHeader;
    const n = std.fmt.parseInt(u64, raw, 10) catch return error.InvalidHeader;
    if (n < 1 or n > ((@as(u64, 1) << 53) - 1)) return error.InvalidHeader;
    return n;
}

fn base64UrlNoPad(a: Allocator, bytes: []const u8) Allocator.Error![]u8 {
    const enc_len = std.base64.url_safe_no_pad.Encoder.calcSize(bytes.len);
    const out = try a.alloc(u8, enc_len);
    _ = std.base64.url_safe_no_pad.Encoder.encode(out, bytes);
    return out;
}

fn sendErrWithState(conn: *Conn, a: Allocator, status: u16, code: []const u8, msg: []const u8, stage_state: ?StageState) void {
    const body = std.json.Stringify.valueAlloc(a, .{
        .@"error" = .{ .code = code, .message = msg },
    }, .{}) catch "{\"error\":{\"code\":\"server_error\",\"message\":\"error\"}}";
    if (stage_state) |st| {
        conn.sendJsonWith(status, body, &.{.{ "x-tf-stage-state", st.headerValue() }});
    } else {
        conn.sendJson(status, body);
    }
}

/// Deterministic layer-range `[layer_start..layer_end]` RMSNorm + KV-conditioned residual forward pass.
fn runDefaultStagePass(a: Allocator, srv: *Server, input: *const HookInput) Allocator.Error!HookOutput {
    const seq_len: usize = input.frame.seq_len;
    const d_model: usize = input.frame.d_model;
    const total = seq_len * d_model;
    const out_acts = try a.alloc(f32, total);
    errdefer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(out_acts));
        a.free(out_acts);
    }

    const layer_count: u32 = if (input.layer_end >= input.layer_start)
        @min(input.layer_end - input.layer_start + 1, 16)
    else
        1;
    const stage_scale: f32 = 1.0 + @as(f32, @floatFromInt(input.stage_index + 1)) * 0.05;

    for (0..seq_len) |t| {
        const row_off = t * d_model;
        var sq_sum: f64 = 0.0;
        for (0..d_model) |d| {
            const v: f64 = @floatCast(input.activations[row_off + d]);
            sq_sum += v * v;
        }
        const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq_sum / @as(f64, @floatFromInt(d_model)) + 1e-5));
        for (0..d_model) |d| {
            var h: f32 = input.activations[row_off + d];
            const kv_slot = d % kv_summary_dims;
            const kv_bias: f32 = input.kv_summary[kv_slot] * 0.01;
            var l: u32 = 0;
            while (l < layer_count) : (l += 1) {
                const layer_id = input.layer_start + l;
                const phase: f32 = @floatFromInt((layer_id * 17 + @as(u32, @intCast(d)) * 31) % 29);
                const w: f32 = 0.015 * ((phase - 14.0) / 14.0);
                const norm_v = h * inv_rms;
                h = h + w * norm_v + kv_bias;
            }
            const scaled = h * stage_scale;
            out_acts[row_off + d] = if (std.math.isFinite(scaled)) scaled else 0.0;
        }
        // Update rolling in-RAM circuit KV summary cleanly (finite & bounded).
        for (0..@min(d_model, kv_summary_dims)) |k| {
            const updated = 0.85 * input.kv_summary[k] + 0.15 * std.math.clamp(out_acts[row_off + k], -16.0, 16.0);
            input.kv_summary[k] = if (std.math.isFinite(updated)) updated else 0.0;
        }
    }

    if (!input.final_stage) {
        return .{ .activations = out_acts };
    }

    // Final stage: derive deterministic top-4 logits from the last hidden row and emit token IDs + strings.
    const last_off = (seq_len - 1) * d_model;
    var topk = try a.alloc(receipt.LogitEntry, 4);
    errdefer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(topk));
        a.free(topk);
    }
    var seed_acc: f64 = 0.0;
    for (0..d_model) |d| {
        const w: f64 = @floatFromInt((d % 11) + 1);
        seed_acc += @as(f64, @floatCast(out_acts[last_off + d])) * w;
    }
    const base_f: f32 = @floatCast(std.math.clamp(seed_acc / @as(f64, @floatFromInt(d_model)), -4.0, 4.0));
    const base_tok: u32 = 100 + (@as(u32, @intFromFloat(@abs(base_f) * 1000.0)) % 10_000);
    topk[0] = .{ .token_id = base_tok, .logit = 5.0 + base_f * 0.25 };
    topk[1] = .{ .token_id = base_tok + 1, .logit = 3.25 - base_f * 0.125 };
    topk[2] = .{ .token_id = base_tok + 2, .logit = 1.5 + base_f * 0.0625 };
    topk[3] = .{ .token_id = base_tok + 3, .logit = 0.25 - base_f * 0.03125 };

    var token_ids = try a.alloc(u32, seq_len);
    errdefer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(token_ids));
        a.free(token_ids);
    }
    var tokens = try a.alloc([]u8, seq_len);
    var built: usize = 0;
    errdefer {
        for (tokens[0..built]) |tok| {
            std.crypto.secureZero(u8, tok);
            a.free(tok);
        }
        a.free(tokens);
    }

    for (0..seq_len) |i| {
        // Last emitted token MUST match top-1 logit token_id for shadow/near-tie verification.
        const tid: u32 = if (i + 1 == seq_len)
            topk[0].token_id
        else
            100 + @as(u32, @intCast((@as(u64, input.frame.pos_offset) + i) % 10_000));
        token_ids[i] = tid;
        const piece = srv.text.decode(a, &.{tid}) catch null;
        if (piece) |p| {
            if (p.len > 0 and std.unicode.utf8ValidateSlice(p)) {
                tokens[i] = p;
                built += 1;
                continue;
            }
            if (p.len > 0) std.crypto.secureZero(u8, p);
            a.free(p);
        }
        tokens[i] = try std.fmt.allocPrint(a, "tok_{d}", .{tid});
        built += 1;
    }

    return .{
        .activations = out_acts,
        .emitted_tokens = tokens,
        .emitted_token_ids = token_ids,
        .topk_logits = topk,
    };
}

fn appendJsonEscapedString(a: Allocator, buf: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try buf.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try buf.appendSlice(a, "\\\""),
            '\\' => try buf.appendSlice(a, "\\\\"),
            '\x08' => try buf.appendSlice(a, "\\b"),
            '\x0c' => try buf.appendSlice(a, "\\f"),
            '\n' => try buf.appendSlice(a, "\\n"),
            '\r' => try buf.appendSlice(a, "\\r"),
            '\t' => try buf.appendSlice(a, "\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try buf.print(a, "\\u{x:0>4}", .{ch}),
            else => try buf.append(a, ch),
        }
    }
    try buf.append(a, '"');
}

fn encodeStringArrayHeader(a: Allocator, items: []const []const u8) Allocator.Error![]u8 {
    var cap: usize = 16;
    for (items) |s| cap = cap +| (s.len *| 6) +| 16;
    var buf: std.ArrayList(u8) = .empty;
    try buf.ensureTotalCapacity(a, cap);
    defer {
        if (buf.items.len > 0) std.crypto.secureZero(u8, buf.items);
        buf.deinit(a);
    }
    try buf.append(a, '[');
    for (items, 0..) |s, i| {
        if (i > 0) try buf.append(a, ',');
        try appendJsonEscapedString(a, &buf, s);
    }
    try buf.append(a, ']');
    return base64UrlNoPad(a, buf.items);
}

fn encodeU32ArrayHeader(a: Allocator, items: []const u32) Allocator.Error![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.ensureTotalCapacity(a, 16 +| items.len *| 16);
    defer {
        if (buf.items.len > 0) std.crypto.secureZero(u8, buf.items);
        buf.deinit(a);
    }
    try buf.append(a, '[');
    for (items, 0..) |id, i| {
        if (i > 0) try buf.append(a, ',');
        try buf.print(a, "{d}", .{id});
    }
    try buf.append(a, ']');
    return base64UrlNoPad(a, buf.items);
}

fn encodeTopkLogitsHeader(a: Allocator, logits: []const receipt.LogitEntry) (Allocator.Error || error{NonFiniteLogit})![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.ensureTotalCapacity(a, 16 +| logits.len *| 96);
    defer {
        if (buf.items.len > 0) std.crypto.secureZero(u8, buf.items);
        buf.deinit(a);
    }
    try buf.append(a, '[');
    for (logits, 0..) |entry, i| {
        if (!std.math.isFinite(entry.logit)) return error.NonFiniteLogit;
        if (i > 0) try buf.append(a, ',');
        const val = if (entry.logit == 0.0) 0.0 else entry.logit;
        try buf.print(a, "{{\"tokenId\":{d},\"logit\":{d}}}", .{ entry.token_id, val });
    }
    try buf.append(a, ']');
    return base64UrlNoPad(a, buf.items);
}

/// `POST /v1/swarm/hop`: executes one pipeline stage over `TF-ACT/v1` with bounded KV circuits & P-256 witness receipt.
/// Caller (`routes.zig`) already gates via `request_gate.enterConn` (admission, drain, switch, idle-wake).
pub fn route(srv: *Server, conn: *Conn, a: Allocator) void {
    const cfg = srv.config.swarm;
    if (!cfg.enabled) {
        _ = http_body.read(conn, a, http_body.unread_limit) catch {};
        return routes.unknown(conn, a);
    }

    const pre_state = srv.swarm_state.liveStageState(srv);
    if (pre_state == .paused) {
        _ = http_body.read(conn, a, http_body.unread_limit) catch {};
        return sendErrWithState(conn, a, 503, "stage_paused", "Stage paused", .paused);
    }
    if (!std.ascii.eqlIgnoreCase(extractMediaType(conn.header("Content-Type")), "application/octet-stream")) {
        _ = http_body.read(conn, a, http_body.unread_limit) catch {};
        return sendErrWithState(conn, a, 415, "unsupported_media_type", "Content-Type must be application/octet-stream", null);
    }

    const body_read = http_body.read(conn, a, tf_act.max_frame_bytes) catch {
        conn.close = true;
        return sendErrWithState(conn, a, 500, "server_error", "out of memory", null);
    };
    const raw = switch (body_read) {
        .ok => |b| b,
        .refused => |msg| {
            conn.close = true;
            const status: u16 = if (std.mem.indexOf(u8, msg, "exceeds") != null) 413 else 400;
            return sendErrWithState(conn, a, status, if (status == 413) "payload_too_large" else "invalid_request", msg, null);
        },
    };
    defer if (raw.len > 0) std.crypto.secureZero(u8, @constCast(raw));

    const decoded = tf_act.decodeActivationFrame(raw) catch {
        return sendErrWithState(conn, a, 400, "invalid_frame", "Invalid TF-ACT/v1 frame", null);
    };
    if (@as(u64, decoded.pos_offset) + @as(u64, decoded.seq_len) > std.math.maxInt(u32)) {
        return sendErrWithState(conn, a, 400, "invalid_frame", "TF-ACT pos_offset + seq_len overflow", null);
    }
    if (cfg.final_stage and decoded.seq_len > max_emit_tokens) {
        return sendErrWithState(conn, a, 413, "payload_too_large", "Final-stage wave seq_len exceeds emission cap", null);
    }
    const live_state = srv.swarm_state.liveStageState(srv);
    if (live_state == .paused) {
        return sendErrWithState(conn, a, 503, "stage_paused", "Stage paused", .paused);
    }
    if (decoded.stage_to != cfg.stage_index) {
        return sendErrWithState(conn, a, 400, "stage_mismatch", "TF-ACT frame stage mismatch", null);
    }
    if (cfg.stage_index == std.math.maxInt(u16)) {
        return sendErrWithState(conn, a, 500, "server_error", "stage_index overflow", null);
    }

    const header_prompt_tokens = parsePromptTokensHeader(conn) catch {
        return sendErrWithState(conn, a, 400, "invalid_header", "Invalid x-tf-prompt-tokens header", null);
    };

    // Validate execution witness readiness and decode activations BEFORE mutating circuit KV state.
    const WitnessMeta = struct {
        witness_hex: [64]u8,
        instance_hex: [32]u8,
        epoch: u64,
    };
    var witness_meta: ?WitnessMeta = null;
    if (srv.witness) |w_state| {
        const snap = w_state.read(srv);
        switch (snap.result) {
            .known => |k| {
                witness_meta = .{
                    .witness_hex = std.fmt.bytesToHex(k.witness, .lower),
                    .instance_hex = std.fmt.bytesToHex(snap.instance, .lower),
                    .epoch = snap.epoch,
                };
            },
            .unknown => {
                return sendErrWithState(conn, a, 503, "witness_unavailable", "execution witness is not yet known", live_state);
            },
        }
    }

    const input_acts = tf_act.dequantizeFramePayload(a, decoded) catch {
        return sendErrWithState(conn, a, 400, "invalid_frame", "Failed to dequantize TF-ACT/v1 payload", null);
    };
    defer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(input_acts));
        a.free(input_acts);
    }

    const now_ms: i64 = @intCast(std.Io.Clock.awake.now(srv.io).toMilliseconds());
    const ttl_ms: i64 = @intCast(@min(cfg.circuit_ttl_ms, @as(u64, std.math.maxInt(i64) / 2)));

    // Lookup/reserve circuit KV state atomically under mutex without ever performing socket I/O while locked.
    const LockErr = struct { status: u16, code: []const u8, msg: []const u8, state: ?StageState };
    var kv_copy: [kv_summary_dims]f32 = @splat(0.0);
    defer std.crypto.secureZero(u8, std.mem.sliceAsBytes(&kv_copy));
    var tracked_prompt_tokens: u64 = 0;
    var circuit_gen: u64 = 0;
    var lock_err: ?LockErr = null;
    locked: {
        srv.swarm_state.mutex.lockUncancelable(srv.io);
        defer srv.swarm_state.mutex.unlock(srv.io);
        const entries = srv.swarm_state.ensureEntries(srv.gpa) catch {
            lock_err = .{ .status = 500, .code = "server_error", .msg = "out of memory", .state = null };
            break :locked;
        };
        State.pruneExpiredLocked(entries, now_ms);
        const existing_idx = State.findLocked(entries, decoded.circuit_id);
        const is_known = existing_idx != null;

        if (live_state == .draining and (cfg.reject_draining_in_flight or decoded.pos_offset == 0 or !is_known)) {
            lock_err = .{ .status = 503, .code = "stage_draining", .msg = "Stage draining", .state = .draining };
            break :locked;
        }
        if (decoded.pos_offset > 0 and !is_known) {
            lock_err = .{ .status = 409, .code = "circuit_state_evicted", .msg = "Circuit KV state evicted; replay from position 0", .state = live_state };
            break :locked;
        }
        if (existing_idx) |idx| {
            if (entries[idx].in_flight) {
                lock_err = .{ .status = 409, .code = "circuit_busy", .msg = "Another hop is already in flight for this circuit", .state = live_state };
                break :locked;
            }
        }
        if (decoded.pos_offset == 0) {
            if (header_prompt_tokens) |hpt| {
                if (hpt < decoded.seq_len) {
                    lock_err = .{ .status = 400, .code = "invalid_header", .msg = "x-tf-prompt-tokens smaller than initial frame seqLen", .state = null };
                    break :locked;
                }
            }
            tracked_prompt_tokens = header_prompt_tokens orelse decoded.seq_len;
        } else {
            const prev_pt = entries[existing_idx.?].prompt_tokens;
            if (header_prompt_tokens) |hpt| {
                if (hpt != prev_pt) {
                    lock_err = .{ .status = 400, .code = "invalid_header", .msg = "x-tf-prompt-tokens does not match circuit state", .state = null };
                    break :locked;
                }
            }
            tracked_prompt_tokens = prev_pt;
        }

        const slot_idx = existing_idx orelse State.allocSlotLocked(entries) orelse {
            lock_err = .{ .status = 503, .code = "circuits_busy", .msg = "All circuit slots are currently in flight", .state = live_state };
            break :locked;
        };
        srv.swarm_state.touch_seq +%= 1;
        if (existing_idx == null or decoded.pos_offset == 0) {
            entries[slot_idx].zeroize();
            srv.swarm_state.next_generation +%= 1;
            if (srv.swarm_state.next_generation == 0) srv.swarm_state.next_generation = 1;
            entries[slot_idx].active = true;
            entries[slot_idx].generation = srv.swarm_state.next_generation;
            entries[slot_idx].circuit_id = decoded.circuit_id;
        }
        entries[slot_idx].in_flight = true;
        entries[slot_idx].prompt_tokens = tracked_prompt_tokens;
        entries[slot_idx].expires_at_ms = now_ms +| ttl_ms;
        entries[slot_idx].last_touch_seq = srv.swarm_state.touch_seq;
        circuit_gen = entries[slot_idx].generation;
        kv_copy = entries[slot_idx].kv_summary;
    }
    if (lock_err) |e| {
        return sendErrWithState(conn, a, e.status, e.code, e.msg, e.state);
    }

    var circuit_held = true;
    defer if (circuit_held) {
        releaseCircuit(&srv.swarm_state, srv.io, decoded.circuit_id, circuit_gen, ttl_ms, &kv_copy, false);
        circuit_held = false;
    };

    const hook_in: HookInput = .{
        .frame = decoded,
        .activations = input_acts,
        .stage_index = cfg.stage_index,
        .layer_start = cfg.layer_start,
        .layer_end = cfg.layer_end,
        .final_stage = cfg.final_stage,
        .prompt_tokens = tracked_prompt_tokens,
        .kv_summary = &kv_copy,
    };

    var output = if (srv.swarm_hook) |hook|
        hook.execute(hook.ctx, a, &hook_in) catch {
            return sendErrWithState(conn, a, 500, "server_error", "Stage execution failed", null);
        }
    else
        runDefaultStagePass(a, srv, &hook_in) catch {
            return sendErrWithState(conn, a, 500, "server_error", "Stage execution failed", null);
        };
    defer output.zeroizeAndFree(a);

    if (output.activations.len != input_acts.len) {
        return sendErrWithState(conn, a, 500, "server_error", "Stage activation length mismatch", null);
    }
    if (!cfg.final_stage and (output.emitted_tokens != null or output.emitted_token_ids != null or output.topk_logits != null)) {
        return sendErrWithState(conn, a, 500, "server_error", "Non-final stage must not emit tokens or logits", null);
    }

    const out_payload = switch (decoded.dtype) {
        .int8_blk64 => tf_act.quantizeInt8Blk64(a, output.activations),
        .bf16 => tf_act.encodeBf16(a, output.activations),
    } catch {
        return sendErrWithState(conn, a, 500, "server_error", "Failed to encode stage activations", null);
    };
    defer {
        std.crypto.secureZero(u8, out_payload);
        a.free(out_payload);
    }

    const out_frame = tf_act.encodeActivationFrame(a, .{
        .circuit_id = decoded.circuit_id,
        .stage_from = cfg.stage_index,
        .stage_to = cfg.stage_index + 1,
        .pos_offset = decoded.pos_offset,
        .seq_len = decoded.seq_len,
        .d_model = decoded.d_model,
        .dtype = decoded.dtype,
        .tree_mask = decoded.tree_mask,
        .payload = out_payload,
    }) catch {
        return sendErrWithState(conn, a, 500, "server_error", "Failed to frame TF-ACT/v1 output", null);
    };
    defer {
        std.crypto.secureZero(u8, out_frame);
        a.free(out_frame);
    }

    const completion_tokens: u64 = if (output.emitted_tokens) |toks| toks.len else 0;
    var emitted_tokens_hdr: ?[]u8 = null;
    defer if (emitted_tokens_hdr) |s| {
        std.crypto.secureZero(u8, s);
        a.free(s);
    };
    var emitted_ids_hdr: ?[]u8 = null;
    defer if (emitted_ids_hdr) |s| {
        std.crypto.secureZero(u8, s);
        a.free(s);
    };
    var topk_hdr: ?[]u8 = null;
    defer if (topk_hdr) |s| {
        std.crypto.secureZero(u8, s);
        a.free(s);
    };

    var emitted_tokens_sha: ?[64]u8 = null;
    if (output.emitted_tokens) |toks| {
        if (toks.len > decoded.seq_len or toks.len > max_emit_tokens) {
            return sendErrWithState(conn, a, 500, "server_error", "Stage emitted more tokens than allowed", null);
        }
        if (output.emitted_token_ids) |ids| {
            if (ids.len != toks.len) {
                return sendErrWithState(conn, a, 500, "server_error", "Stage emitted_token_ids length mismatch", null);
            }
        }
        for (toks) |tok| {
            if (!std.unicode.utf8ValidateSlice(tok)) {
                return sendErrWithState(conn, a, 500, "server_error", "Stage emitted non-UTF-8 token", null);
            }
        }
        const toks_const: []const []const u8 = @ptrCast(toks);
        emitted_tokens_hdr = encodeStringArrayHeader(a, toks_const) catch {
            return sendErrWithState(conn, a, 500, "server_error", "out of memory", null);
        };
        if (output.emitted_token_ids) |ids| {
            emitted_ids_hdr = encodeU32ArrayHeader(a, ids) catch {
                return sendErrWithState(conn, a, 500, "server_error", "out of memory", null);
            };
        }
        emitted_tokens_sha = receipt.hashEmittedTokensHex(toks_const, output.emitted_token_ids) catch {
            return sendErrWithState(conn, a, 500, "server_error", "Failed to hash emitted tokens", null);
        };
    }

    var topk_hex: [64]u8 = receipt.zero_topk_hex;
    if (output.topk_logits) |logits| {
        if (logits.len > 0) {
            topk_hdr = encodeTopkLogitsHeader(a, logits) catch {
                return sendErrWithState(conn, a, 500, "server_error", "Invalid non-finite stage top-k logits", null);
            };
            const digest = receipt.computeTopKLogitSha256(a, &.{logits}) catch {
                return sendErrWithState(conn, a, 500, "server_error", "Invalid stage top-k logits", null);
            };
            topk_hex = std.fmt.bytesToHex(digest, .lower);
        }
    }

    const total_emitted_hdr_bytes: usize =
        (if (emitted_tokens_hdr) |v| v.len else 0) +
        (if (emitted_ids_hdr) |v| v.len else 0) +
        (if (topk_hdr) |v| v.len else 0);
    if (total_emitted_hdr_bytes > max_emitted_header_bytes) {
        return sendErrWithState(conn, a, 500, "emitted_headers_too_large", "Swarm emitted token headers exceed client budget", null);
    }

    var sig_hex_opt: ?[128]u8 = null;
    if (witness_meta) |wm| {
        const w_state = srv.witness.?;
        const binding_hex = std.fmt.bytesToHex(out_frame[tf_act.digest_offset..tf_act.header_bytes][0..32].*, .lower);
        var noise: [receipt.Ecdsa.noise_length]u8 = undefined;
        defer std.crypto.secureZero(u8, &noise);
        const opt_noise: ?[receipt.Ecdsa.noise_length]u8 = if (srv.io.randomSecure(&noise)) |_| noise else |_| null;
        sig_hex_opt = if (emitted_tokens_sha) |et_sha|
            receipt.signReceiptWithTokens(
                &w_state.signing,
                &wm.witness_hex,
                &binding_hex,
                tracked_prompt_tokens,
                completion_tokens,
                &topk_hex,
                &wm.instance_hex,
                wm.epoch,
                &et_sha,
                opt_noise,
            ) catch return sendErrWithState(conn, a, 500, "witness_sign_failed", "Failed to sign witness receipt", live_state)
        else
            receipt.signReceipt(
                &w_state.signing,
                &wm.witness_hex,
                &binding_hex,
                tracked_prompt_tokens,
                completion_tokens,
                &topk_hex,
                &wm.instance_hex,
                wm.epoch,
                opt_noise,
            ) catch return sendErrWithState(conn, a, 500, "witness_sign_failed", "Failed to sign witness receipt", live_state);
    }

    // Pre-size `conn.out` up front so headers + binary body never trigger an unwiped realloc copy under `--confidential`.
    const cors_len: usize = if (conn.cors_origin) |o| o.len else 0;
    const out_reserve: usize = 2048 +| cors_len +| total_emitted_hdr_bytes +| out_frame.len;
    conn.out.ensureTotalCapacity(conn.gpa, out_reserve) catch {
        return sendErrWithState(conn, a, 500, "server_error", "out of memory", null);
    };

    // Write binary TF-ACT/v1 HTTP 200 response with exact swarm headers.
    defer if (@import("confidential_output.zig").active() and conn.out.items.len > 0) {
        std.crypto.secureZero(u8, conn.out.items);
        conn.out.clearRetainingCapacity();
    };
    conn.startResponse(200, null) catch {
        conn.close = true;
        return;
    };
    conn.addHeader("Content-Type", "application/octet-stream") catch {
        conn.close = true;
        return;
    };
    var num_buf: [32]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&num_buf, "{d}", .{out_frame.len}) catch unreachable) catch {
        conn.close = true;
        return;
    };
    conn.addHeader("Cache-Control", "no-store") catch {
        conn.close = true;
        return;
    };
    conn.addHeader("x-tf-stage-state", live_state.headerValue()) catch {
        conn.close = true;
        return;
    };
    conn.addHeader("x-tf-prompt-tokens", std.fmt.bufPrint(&num_buf, "{d}", .{tracked_prompt_tokens}) catch unreachable) catch {
        conn.close = true;
        return;
    };
    conn.addHeader("x-tf-completion-tokens", std.fmt.bufPrint(&num_buf, "{d}", .{completion_tokens}) catch unreachable) catch {
        conn.close = true;
        return;
    };
    if (emitted_tokens_hdr) |v| conn.addHeader("x-tf-emitted-tokens", v) catch {
        conn.close = true;
        return;
    };
    if (emitted_ids_hdr) |v| conn.addHeader("x-tf-emitted-token-ids", v) catch {
        conn.close = true;
        return;
    };
    if (topk_hdr) |v| conn.addHeader("x-tf-topk-logits", v) catch {
        conn.close = true;
        return;
    };
    if (witness_meta) |wm| {
        if (sig_hex_opt) |sig| {
            conn.addHeader("x-tf-witness-receipt", &sig) catch {
                conn.close = true;
                return;
            };
            conn.addHeader("x-tf-witness-digest", &wm.witness_hex) catch {
                conn.close = true;
                return;
            };
            conn.addHeader("x-tf-witness-instance", &wm.instance_hex) catch {
                conn.close = true;
                return;
            };
            conn.addHeader("x-tf-witness-epoch", std.fmt.bufPrint(&num_buf, "{d}", .{wm.epoch}) catch unreachable) catch {
                conn.close = true;
                return;
            };
        }
    }
    if (conn.close) conn.addHeader("Connection", "close") catch {
        conn.close = true;
        return;
    };
    // All validations, witness signing, and pre-sized header assembly succeeded: commit KV and
    // release `in_flight` BEFORE putting bytes on the wire so rapid follow-up hops never see 409.
    releaseCircuit(&srv.swarm_state, srv.io, decoded.circuit_id, circuit_gen, ttl_ms, &kv_copy, true);
    circuit_held = false;
    conn.finish(out_frame) catch {};
}

fn releaseCircuit(
    state: *State,
    io: std.Io,
    circuit_id: [16]u8,
    circuit_gen: u64,
    ttl_ms: i64,
    kv_copy: *const [kv_summary_dims]f32,
    commit: bool,
) void {
    const done_ms: i64 = @intCast(std.Io.Clock.awake.now(io).toMilliseconds());
    state.mutex.lockUncancelable(io);
    defer state.mutex.unlock(io);
    if (state.entries) |entries| {
        if (State.findLocked(entries, circuit_id)) |idx| {
            if (entries[idx].generation == circuit_gen) {
                if (commit) entries[idx].kv_summary = kv_copy.*;
                entries[idx].expires_at_ms = done_ms +| ttl_ms;
                entries[idx].in_flight = false;
            }
        }
    }
}
