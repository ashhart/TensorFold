//! HC-Cascade v4.0 config, tokenizer think-tag resolution, and per-slot phase-gate tracker.
const std = @import("std");

pub const version_v40 = "hc-cascade-v4.0";
pub const default_base_model_id = "Qwen/Qwen4-35B-A3B";
pub const qwen4_vocab_size: usize = 248320;
pub const qwen4_think_start_id: u32 = 248068;
pub const qwen4_think_end_id: u32 = 248069;
pub const max_target_lanes: usize = 8;
pub const max_pending_rows: usize = 16;

pub const Error = error{
    BadHcCascadeConfig,
    BadHcCascadeRange,
    BadHcCascadeTargetLanes,
    HcCascadeGeometryMismatch,
    HcCascadeSidecarMissing,
    HcCascadeConflictWithLoops,
    BadHcCascadeSidecar,
};

pub const Adapter = struct {
    num_hidden_layers: usize = 40,
    hidden_size: usize = 2048,
    hc_count: usize = 4,
    num_experts: usize = 256,
    top_k: usize = 8,
    router_refine_start: usize = 12,
    router_refine_end: usize = 40,
    hop2_start: usize = 12,
    hop2_end: usize = 28,
    router_refine_rank: usize = 16,
    router_max_logit_delta: f32 = 2.0,
    hop2_query_rank: usize = 64,
    hop2_router_rank: usize = 16,
    hop2_out_rank: usize = 32,
    hop2_u_gate_bias: f32 = -2.5,
    hop2_gate_init: f32 = 0.55,
    hop2_target_lanes: [max_target_lanes]u8 = .{ 2, 3, 0, 0, 0, 0, 0, 0 },
    hop2_target_lanes_len: usize = 2,
    teacher_top_k: usize = 24,
    rms_eps: f32 = 1e-6,
    phase_gated: bool = true,
    think_start_id: ?u32 = null,
    think_end_id: ?u32 = null,

    pub fn streamDim(self: Adapter) usize {
        return self.hc_count * self.hidden_size;
    }

    pub fn routerRefineCount(self: Adapter) usize {
        return self.router_refine_end - self.router_refine_start;
    }

    pub fn hop2Count(self: Adapter) usize {
        return self.hop2_end - self.hop2_start;
    }

    pub fn targetLanes(self: *const Adapter) []const u8 {
        return self.hop2_target_lanes[0..self.hop2_target_lanes_len];
    }

    pub fn routerRefineIndex(self: Adapter, layer_id: usize) ?usize {
        if (layer_id < self.router_refine_start or layer_id >= self.router_refine_end) return null;
        return layer_id - self.router_refine_start;
    }

    pub fn hop2Index(self: Adapter, layer_id: usize) ?usize {
        if (layer_id < self.hop2_start or layer_id >= self.hop2_end) return null;
        return layer_id - self.hop2_start;
    }

    pub fn validate(self: Adapter) Error!void {
        if (self.num_hidden_layers == 0 or self.hidden_size == 0) return error.BadHcCascadeConfig;
        if (self.hc_count < 2 or self.hc_count > max_target_lanes) return error.BadHcCascadeConfig;
        if (self.num_experts == 0 or self.top_k == 0 or self.top_k > self.num_experts) return error.BadHcCascadeConfig;
        if (self.router_refine_start >= self.router_refine_end or self.router_refine_end > self.num_hidden_layers) {
            return error.BadHcCascadeRange;
        }
        if (self.hop2_start >= self.hop2_end or self.hop2_end > self.num_hidden_layers) {
            return error.BadHcCascadeRange;
        }
        if (self.router_refine_rank == 0 or self.router_refine_rank > self.streamDim()) return error.BadHcCascadeConfig;
        if (self.hop2_query_rank == 0 or self.hop2_query_rank > self.streamDim()) return error.BadHcCascadeConfig;
        if (self.hop2_router_rank == 0 or self.hop2_router_rank > self.hidden_size) return error.BadHcCascadeConfig;
        if (self.hop2_out_rank == 0 or self.hop2_out_rank > self.hidden_size) return error.BadHcCascadeConfig;
        if (!std.math.isFinite(self.router_max_logit_delta) or self.router_max_logit_delta < 0) return error.BadHcCascadeConfig;
        if (!std.math.isFinite(self.hop2_u_gate_bias) or !std.math.isFinite(self.hop2_gate_init)) return error.BadHcCascadeConfig;
        if (!std.math.isFinite(self.rms_eps) or self.rms_eps <= 0) return error.BadHcCascadeConfig;
        if (self.hop2_target_lanes_len == 0 or self.hop2_target_lanes_len > self.hc_count) {
            return error.BadHcCascadeTargetLanes;
        }
        var seen: u8 = 0;
        for (self.hop2_target_lanes[0..self.hop2_target_lanes_len]) |lane| {
            if (lane >= self.hc_count) return error.BadHcCascadeTargetLanes;
            const bit: u8 = @as(u8, 1) << @intCast(lane);
            if ((seen & bit) != 0) return error.BadHcCascadeTargetLanes;
            seen |= bit;
        }
    }
};

fn readUsize(obj: std.json.ObjectMap, key: []const u8, default: usize) Error!usize {
    const v = obj.get(key) orelse return default;
    if (v != .integer or v.integer < 0) return error.BadHcCascadeConfig;
    return std.math.cast(usize, v.integer) orelse error.BadHcCascadeConfig;
}

fn readOptionalU32(obj: std.json.ObjectMap, key: []const u8) Error!?u32 {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    if (v != .integer or v.integer < 0) return error.BadHcCascadeConfig;
    return std.math.cast(u32, v.integer) orelse error.BadHcCascadeConfig;
}

fn readF32(obj: std.json.ObjectMap, key: []const u8, default: f32) Error!f32 {
    const v = obj.get(key) orelse return default;
    const raw: f64 = switch (v) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        else => return error.BadHcCascadeConfig,
    };
    if (!std.math.isFinite(raw)) return error.BadHcCascadeConfig;
    return @floatCast(raw);
}

fn readBool(obj: std.json.ObjectMap, key: []const u8, default: bool) Error!bool {
    const v = obj.get(key) orelse return default;
    if (v != .bool) return error.BadHcCascadeConfig;
    return v.bool;
}

fn parseObjectInto(base: Adapter, obj: std.json.ObjectMap, require_version: bool) Error!Adapter {
    if (obj.get("version")) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, version_v40)) return error.BadHcCascadeConfig;
    } else if (require_version) {
        return error.BadHcCascadeConfig;
    }
    var out = base;
    out.num_hidden_layers = try readUsize(obj, "num_hidden_layers", out.num_hidden_layers);
    out.hidden_size = try readUsize(obj, "hidden_size", out.hidden_size);
    out.hc_count = try readUsize(obj, "hc_count", out.hc_count);
    out.num_experts = try readUsize(obj, "num_experts", out.num_experts);
    out.top_k = try readUsize(obj, "top_k", out.top_k);
    out.router_refine_start = try readUsize(obj, "router_refine_start", out.router_refine_start);
    out.router_refine_end = try readUsize(obj, "router_refine_end", out.router_refine_end);
    out.hop2_start = try readUsize(obj, "hop2_start", out.hop2_start);
    out.hop2_end = try readUsize(obj, "hop2_end", out.hop2_end);
    out.router_refine_rank = try readUsize(obj, "router_refine_rank", out.router_refine_rank);
    out.router_max_logit_delta = try readF32(obj, "router_max_logit_delta", out.router_max_logit_delta);
    out.hop2_query_rank = try readUsize(obj, "hop2_query_rank", out.hop2_query_rank);
    out.hop2_router_rank = try readUsize(obj, "hop2_router_rank", out.hop2_router_rank);
    out.hop2_out_rank = try readUsize(obj, "hop2_out_rank", out.hop2_out_rank);
    out.hop2_u_gate_bias = try readF32(obj, "hop2_u_gate_bias", out.hop2_u_gate_bias);
    out.hop2_gate_init = try readF32(obj, "hop2_gate_init", out.hop2_gate_init);
    out.teacher_top_k = try readUsize(obj, "teacher_top_k", out.teacher_top_k);
    out.rms_eps = try readF32(obj, "rms_eps", out.rms_eps);
    out.phase_gated = try readBool(obj, "phase_gated", out.phase_gated);
    if (obj.get("think_start_token_id") != null) out.think_start_id = try readOptionalU32(obj, "think_start_token_id");
    if (obj.get("think_end_token_id") != null) out.think_end_id = try readOptionalU32(obj, "think_end_token_id");
    if (obj.get("hop2_target_lanes")) |v| {
        if (v != .array or v.array.items.len == 0 or v.array.items.len > max_target_lanes) {
            return error.BadHcCascadeTargetLanes;
        }
        out.hop2_target_lanes = @splat(0);
        out.hop2_target_lanes_len = v.array.items.len;
        for (v.array.items, 0..) |item, i| {
            if (item != .integer or item.integer < 0 or item.integer >= max_target_lanes) {
                return error.BadHcCascadeTargetLanes;
            }
            out.hop2_target_lanes[i] = @intCast(item.integer);
        }
    }
    try out.validate();
    return out;
}

/// Parse a standalone HC-Cascade v4.0 sidecar JSON, merging onto `fallback` for omitted keys.
pub fn parseSidecarWithFallback(a: std.mem.Allocator, bytes: []const u8, fallback: Adapter) !Adapter {
    var doc = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return error.BadHcCascadeConfig;
    defer doc.deinit();
    if (doc.value != .object) return error.BadHcCascadeConfig;
    return parseObjectInto(fallback, doc.value.object, true);
}

/// Parse a standalone HC-Cascade v4.0 sidecar `config.json`.
pub fn parseSidecar(a: std.mem.Allocator, bytes: []const u8) !Adapter {
    return parseSidecarWithFallback(a, bytes, .{});
}

/// True when `bytes` is a JSON object explicitly declaring `"version": "hc-cascade-v4.0"`.
pub fn isSidecarJson(a: std.mem.Allocator, bytes: []const u8) bool {
    var doc = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const v = doc.value.object.get("version") orelse return false;
    return v == .string and std.mem.eql(u8, v.string, version_v40);
}

/// Parse an embedded `hc_cascade` metadata object inside a model's root `config.json`.
pub fn parseBundleBlock(val: std.json.Value) Error!Adapter {
    if (val != .object) return error.BadHcCascadeConfig;
    return parseObjectInto(.{}, val.object, false);
}

/// True when an explicit adapter override requests loading (non-empty and not "off"/"none" after trim).
pub fn isActiveOverride(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return t.len > 0 and !std.ascii.eqlIgnoreCase(t, "off") and !std.ascii.eqlIgnoreCase(t, "none");
}

pub const ThinkTokens = struct {
    start_id: ?u32 = null,
    end_id: ?u32 = null,
};

fn scanAddedTokensArray(items: []const std.json.Value, out: *ThinkTokens) void {
    for (items) |item| {
        if (item != .object) continue;
        const content = item.object.get("content") orelse continue;
        const id_val = item.object.get("id") orelse continue;
        if (content != .string or id_val != .integer or id_val.integer < 0) continue;
        const id = std.math.cast(u32, id_val.integer) orelse continue;
        if (out.start_id == null and std.mem.eql(u8, content.string, "<think>")) out.start_id = id;
        if (out.end_id == null and std.mem.eql(u8, content.string, "</think>")) out.end_id = id;
    }
}

fn scanAddedTokensDecoder(obj: std.json.ObjectMap, out: *ThinkTokens) void {
    var it = obj.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .object) continue;
        const content = entry.value_ptr.object.get("content") orelse continue;
        if (content != .string) continue;
        const id = std.fmt.parseInt(u32, entry.key_ptr.*, 10) catch continue;
        if (out.start_id == null and std.mem.eql(u8, content.string, "<think>")) out.start_id = id;
        if (out.end_id == null and std.mem.eql(u8, content.string, "</think>")) out.end_id = id;
    }
}

fn readThinkFromTokenizerJson(a: std.mem.Allocator, bytes: []const u8, out: *ThinkTokens) void {
    var doc = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return;
    defer doc.deinit();
    if (doc.value != .object) return;
    if (doc.value.object.get("added_tokens")) |v| if (v == .array) scanAddedTokensArray(v.array.items, out);
    if (doc.value.object.get("added_tokens_decoder")) |v| if (v == .object) scanAddedTokensDecoder(v.object, out);
    if (out.start_id != null and out.end_id != null) return;
    if (doc.value.object.get("model")) |m| if (m == .object) if (m.object.get("vocab")) |vo| if (vo == .object) {
        if (out.start_id == null) if (vo.object.get("<think>")) |v| if (v == .integer and v.integer >= 0) {
            out.start_id = std.math.cast(u32, v.integer);
        };
        if (out.end_id == null) if (vo.object.get("</think>")) |v| if (v == .integer and v.integer >= 0) {
            out.end_id = std.math.cast(u32, v.integer);
        };
    };
}

/// Resolve `<think>` and `</think>` token IDs from adapter config, tokenizer files, or Qwen4 defaults.
pub fn resolveThinkTokens(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, adp: Adapter, vocab: usize) ThinkTokens {
    var out: ThinkTokens = .{ .start_id = adp.think_start_id, .end_id = adp.think_end_id };
    if (out.start_id == null or out.end_id == null) {
        for ([_][]const u8{ "tokenizer_config.json", "tokenizer.json" }) |name| {
            const p = std.fs.path.join(a, &.{ model_dir, name }) catch continue;
            defer a.free(p);
            const bytes = std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(64 << 20)) catch continue;
            defer a.free(bytes);
            readThinkFromTokenizerJson(a, bytes, &out);
            if (out.start_id != null and out.end_id != null) break;
        }
    }
    if (vocab == qwen4_vocab_size) {
        if (out.start_id == null) out.start_id = qwen4_think_start_id;
        if (out.end_id == null) out.end_id = qwen4_think_end_id;
    }
    if (out.start_id) |id| if (id >= vocab) {
        out.start_id = null;
    };
    if (out.end_id) |id| if (id >= vocab) {
        out.end_id = null;
    };
    return out;
}

pub const StepOutcome = struct {
    next_in_think: bool,
    active: bool,
};

fn isEos(token: u32, eos: []const u32) bool {
    for (eos) |e| if (token == e) return true;
    return false;
}

/// Pure single-token transition for phase-gated HC-Cascade v4.0 execution.
pub fn stepToken(in_think: bool, token: u32, think: ThinkTokens, eos: []const u32) StepOutcome {
    if (isEos(token, eos)) return .{ .next_in_think = false, .active = false };
    if (think.end_id) |eid| if (token == eid) return .{ .next_in_think = false, .active = false };
    if (think.start_id) |sid| if (token == sid) return .{ .next_in_think = true, .active = true };
    return .{ .next_in_think = in_think, .active = in_think };
}

/// Per-slot thinking-phase tracker supporting prefill, decode, speculative verify, and rollback.
pub const PhaseTracker = struct {
    in_think: bool = false,
    saved_in_think: bool = false,
    pending_end_in_think: bool = false,
    pending_after: [max_pending_rows]bool = @splat(false),
    pending_len: usize = 0,
    pending_rows: usize = 0,

    pub fn reset(self: *PhaseTracker) void {
        self.* = .{};
    }

    pub fn initFromPrefix(self: *PhaseTracker, tokens: []const u32, think: ThinkTokens, eos: []const u32) void {
        self.reset();
        var cur = false;
        for (tokens) |tok| cur = stepToken(cur, tok, think, eos).next_in_think;
        self.in_think = cur;
        self.saved_in_think = cur;
    }

    /// Stage one forward's tokens for a slot, writing per-row 0/1 masks and returning whether any row is active.
    pub fn stage(
        self: *PhaseTracker,
        tokens: []const u32,
        is_prefill: bool,
        phase_gated: bool,
        think: ThinkTokens,
        eos: []const u32,
        out_mask: []u32,
    ) bool {
        std.debug.assert(out_mask.len == tokens.len);
        self.saved_in_think = self.in_think;
        self.pending_rows = tokens.len;
        self.pending_len = @min(tokens.len, max_pending_rows);
        var cur = self.in_think;
        var any_active = false;
        for (tokens, 0..) |tok, i| {
            const st = stepToken(cur, tok, think, eos);
            cur = st.next_in_think;
            if (i < max_pending_rows) self.pending_after[i] = cur;
            const row_active = if (!phase_gated) true else if (is_prefill) false else st.active;
            out_mask[i] = @intFromBool(row_active);
            any_active = any_active or row_active;
        }
        self.pending_end_in_think = cur;
        return any_active;
    }

    /// Commit `count` accepted tokens from the most recent staged forward (`0` rolls back cleanly).
    pub fn commit(self: *PhaseTracker, count: usize) void {
        if (count == 0) {
            self.in_think = self.saved_in_think;
        } else if (count >= self.pending_rows) {
            self.in_think = self.pending_end_in_think;
        } else if (count <= self.pending_len) {
            self.in_think = self.pending_after[count - 1];
        } else {
            self.in_think = self.pending_end_in_think;
        }
        self.saved_in_think = self.in_think;
        self.pending_rows = 0;
        self.pending_len = 0;
    }
};
