//! Fail-closed HTTP pre-flight validation for Mindfall MongrelKV across chat, completions, Messages, and Responses.
const std = @import("std");
const json = @import("json");
const mk = @import("mongrelkv");
const errors = @import("errors.zig");
const Server = @import("server.zig").Server;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

pub const Validated = struct {
    staged: *mk.StagedPage,
    disable_cache_write: bool,
};

fn hasControlChars(s: []const u8) bool {
    for (s) |ch| if (ch < 0x20) return true;
    return false;
}

fn checkSafeString(cx: *Cx, val: Value, name: []const u8, max_len: usize) errors.Refused![]const u8 {
    if (val != .string) return cx.fail(.request, "{s}: expected a string", .{name});
    if (hasControlChars(val.string)) return cx.fail(.request, "{s}: must not contain ASCII control characters", .{name});
    if (val.string.len > max_len) return cx.fail(.request, "{s}: exceeds {d} bytes", .{ name, max_len });
    return val.string;
}

fn isEffortDisabled(v: Value) bool {
    return switch (v) {
        .null => true,
        .bool => |b| !b,
        .string => |s| blk: {
            const t = std.mem.trim(u8, s, " \t\r\n");
            if (t.len == 0) break :blk true;
            for ([_][]const u8{ "none", "off", "disabled", "false", "no_think" }) |ok| {
                if (std.ascii.eqlIgnoreCase(t, ok)) break :blk true;
            }
            break :blk false;
        },
        else => false,
    };
}

fn checkZeroBudget(cx: *Cx, v: Value, name: []const u8) errors.Refused!void {
    if (v == .null) return;
    if (v != .int) return cx.fail(.request, "mongrel_kv: {s} must be 0/disabled", .{name});
    const n = v.int64() orelse return cx.fail(.request, "mongrel_kv: {s} must be 0/disabled", .{name});
    if (n != 0) return cx.fail(.request, "mongrel_kv: {s} must be 0/disabled", .{name});
}

fn checkDisabledThinkingObj(cx: *Cx, th: Value, name: []const u8) errors.Refused!void {
    switch (th) {
        .null => {},
        .bool => |b| if (b) return cx.fail(.request, "mongrel_kv: {s} must be disabled", .{name}),
        .object => |obj| {
            const tp = th.get("type") orelse return cx.fail(.request, "mongrel_kv: {s} must specify type=disabled", .{name});
            if (!(tp == .string and std.mem.eql(u8, tp.string, "disabled"))) {
                return cx.fail(.request, "mongrel_kv: {s} must be disabled", .{name});
            }
            for (obj.keys(), obj.values()) |k, v| {
                if (std.mem.eql(u8, k, "type")) continue;
                if (std.mem.eql(u8, k, "budget_tokens")) {
                    try checkZeroBudget(cx, v, "thinking.budget_tokens");
                } else if (v != .null and !(v == .bool and !v.bool)) {
                    return cx.fail(.request, "mongrel_kv: {s}.{s} must be disabled when mongrel_kv is active", .{ name, k });
                }
            }
        },
        else => return cx.fail(.request, "mongrel_kv: {s} must be disabled", .{name}),
    }
}

fn checkDisabledReasoning(cx: *Cx, rs: Value, name: []const u8) errors.Refused!void {
    switch (rs) {
        .null => {},
        .object => |obj| {
            if (obj.count() == 0) {
                return cx.fail(.request, "mongrel_kv: empty {s} object is not allowed", .{name});
            }
            for (obj.keys(), obj.values()) |k, v| {
                if (std.mem.eql(u8, k, "enabled")) {
                    if (v != .null and !(v == .bool and !v.bool)) {
                        return cx.fail(.request, "mongrel_kv: {s}.enabled must be false", .{name});
                    }
                } else if (std.mem.eql(u8, k, "effort")) {
                    if (!isEffortDisabled(v)) return cx.fail(.request, "mongrel_kv: {s}.effort must be none/disabled", .{name});
                } else if (std.mem.eql(u8, k, "summary")) {
                    if (v != .null and !(v == .string and (v.string.len == 0 or std.ascii.eqlIgnoreCase(std.mem.trim(u8, v.string, " \t"), "none")))) {
                        return cx.fail(.request, "mongrel_kv: {s}.summary must be none/disabled", .{name});
                    }
                } else if (std.mem.eql(u8, k, "budget_tokens") or std.mem.eql(u8, k, "max_tokens") or std.mem.eql(u8, k, "thinking_budget") or std.mem.eql(u8, k, "max_thinking_tokens")) {
                    try checkZeroBudget(cx, v, k);
                } else if (v != .null and !(v == .bool and !v.bool)) {
                    return cx.fail(.request, "mongrel_kv: {s}.{s} must be disabled when mongrel_kv is active", .{ name, k });
                }
            }
        },
        else => if (!isEffortDisabled(rs)) return cx.fail(.request, "mongrel_kv: {s} must be none/disabled", .{name}),
    }
}

fn checkNoThinking(cx: *Cx, raw: Value) errors.Refused!void {
    if (raw.get("enable_thinking")) |et| {
        if (et != .null and !(et == .bool and !et.bool)) {
            return cx.refuse("mongrel_kv: enable_thinking must be false");
        }
    }
    if (raw.get("preserve_thinking")) |pt| {
        if (pt != .null and !(pt == .bool and !pt.bool)) {
            return cx.refuse("mongrel_kv: preserve_thinking must be false");
        }
    }
    if (raw.get("thinking_mode")) |tm| {
        if (!isEffortDisabled(tm)) return cx.refuse("mongrel_kv: thinking_mode must be disabled");
    }
    if (raw.get("reasoning_effort")) |re| {
        if (!isEffortDisabled(re)) return cx.refuse("mongrel_kv: reasoning_effort must be none/disabled");
    }
    if (raw.get("effort")) |ef| {
        if (!isEffortDisabled(ef)) return cx.refuse("mongrel_kv: effort must be none/disabled");
    }
    if (raw.get("effort_name")) |ef| {
        if (!isEffortDisabled(ef)) return cx.refuse("mongrel_kv: effort_name must be none/disabled");
    }
    const budget_keys = [_][]const u8{
        "thinking_budget",
        "thinking_budget_tokens",
        "thinking_token_budget",
        "max_thinking_tokens",
        "reasoning_budget",
        "reasoning_budget_tokens",
        "reasoning_max_tokens",
    };
    for (budget_keys) |bkey| {
        if (raw.get(bkey)) |bv| try checkZeroBudget(cx, bv, bkey);
    }
    if (raw.get("output_config")) |oc| {
        if (oc != .null) {
            if (oc != .object) return cx.refuse("mongrel_kv: output_config must be an object");
            if (oc.get("effort")) |ef| {
                if (!isEffortDisabled(ef)) return cx.refuse("mongrel_kv: output_config.effort must be none/disabled");
            }
        }
    }
    if (raw.get("chat_template_kwargs")) |ctk| {
        if (ctk != .null) {
            if (ctk != .object) return cx.refuse("mongrel_kv: chat_template_kwargs must be an object");
            if (ctk.get("enable_thinking")) |v| {
                if (v != .null and !(v == .bool and !v.bool)) {
                    return cx.refuse("mongrel_kv: chat_template_kwargs.enable_thinking must be false");
                }
            }
            if (ctk.get("preserve_thinking")) |v| {
                if (v != .null and !(v == .bool and !v.bool)) {
                    return cx.refuse("mongrel_kv: chat_template_kwargs.preserve_thinking must be false");
                }
            }
            if (ctk.get("thinking_mode")) |v| {
                if (!isEffortDisabled(v)) return cx.refuse("mongrel_kv: chat_template_kwargs.thinking_mode must be disabled");
            }
            if (ctk.get("thinking")) |v| try checkDisabledThinkingObj(cx, v, "chat_template_kwargs.thinking");
            if (ctk.get("reasoning")) |v| try checkDisabledReasoning(cx, v, "chat_template_kwargs.reasoning");
            if (ctk.get("reasoning_effort")) |re| {
                if (!isEffortDisabled(re)) return cx.refuse("mongrel_kv: chat_template_kwargs.reasoning_effort must be none/disabled");
            }
            if (ctk.get("effort")) |ef| {
                if (!isEffortDisabled(ef)) return cx.refuse("mongrel_kv: chat_template_kwargs.effort must be none/disabled");
            }
            if (ctk.get("effort_name")) |ef| {
                if (!isEffortDisabled(ef)) return cx.refuse("mongrel_kv: chat_template_kwargs.effort_name must be none/disabled");
            }
            for (budget_keys) |bkey| {
                if (ctk.get(bkey)) |bv| try checkZeroBudget(cx, bv, bkey);
            }
        }
    }
    if (raw.get("thinking")) |th| try checkDisabledThinkingObj(cx, th, "thinking");
    if (raw.get("reasoning")) |rs| try checkDisabledReasoning(cx, rs, "reasoning");
}

fn objectHasMediaKey(v: Value) bool {
    if (v != .object) return false;
    if (v.strField("type")) |t| if (isMultimodalPartType(t)) return true;
    for ([_][]const u8{
        "image_url",
        "input_image",
        "image",
        "video_url",
        "input_video",
        "video",
        "audio",
        "audio_url",
        "input_audio",
        "document",
        "file",
        "input_file",
        "media",
        "source",
    }) |mk_key| {
        if (v.get(mk_key)) |mv| if (mv != .null) return true;
    }
    return false;
}

fn isMultimodalPartType(t: []const u8) bool {
    for ([_][]const u8{
        "image_url",
        "input_image",
        "image",
        "video_url",
        "input_video",
        "video",
        "input_audio",
        "audio",
        "audio_url",
        "document",
        "input_file",
        "file",
        "media",
    }) |m| {
        if (std.mem.eql(u8, t, m)) return true;
    }
    return false;
}

fn hasMultimodalItems(v: ?Value) bool {
    const val = v orelse return false;
    if (val != .array) return false;
    for (val.array) |item| {
        if (item != .object) continue;
        if (objectHasMediaKey(item)) return true;
        for ([_][]const u8{ "content", "output" }) |fld| {
            const sub = item.get(fld) orelse continue;
            if (sub == .object) {
                if (objectHasMediaKey(sub)) return true;
            } else if (sub == .array) {
                for (sub.array) |part| {
                    if (part != .object) continue;
                    if (objectHasMediaKey(part)) return true;
                    if (part.strField("type")) |pt| {
                        if (!std.mem.eql(u8, pt, "text") and !std.mem.eql(u8, pt, "input_text") and !std.mem.eql(u8, pt, "output_text")) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

/// Extract effective system prompt (system/developer turns joined by `\n\n`); empty when absent.
pub fn extractEffectiveSystemPrompt(a: Allocator, msgs: Value) Allocator.Error![]const u8 {
    if (msgs != .array or msgs.array.len == 0) return "";
    var out: std.ArrayList(u8) = .empty;
    var parts_added: usize = 0;
    for (msgs.array) |msg| {
        if (msg != .object) continue;
        const role = msg.strField("role") orelse continue;
        if (!std.mem.eql(u8, role, "system") and !std.mem.eql(u8, role, "developer")) continue;
        const content = msg.get("content") orelse continue;
        if (content == .string) {
            if (parts_added > 0) try out.appendSlice(a, "\n\n");
            try out.appendSlice(a, content.string);
            parts_added += 1;
        } else if (content == .array) {
            var seg: std.ArrayList(u8) = .empty;
            for (content.array) |part| {
                if (part != .object) continue;
                const pt = part.strField("type") orelse "text";
                if (!std.mem.eql(u8, pt, "text") and !std.mem.eql(u8, pt, "input_text")) continue;
                if (part.strField("text")) |t| {
                    try seg.appendSlice(a, t);
                }
            }
            if (parts_added > 0) try out.appendSlice(a, "\n\n");
            try out.appendSlice(a, seg.items);
            parts_added += 1;
        }
    }
    return out.items;
}

fn parseCrc32(cx: *Cx, v: Value) errors.Refused!u32 {
    switch (v) {
        .int => {
            const n = v.int64() orelse return cx.refuse("mongrel_kv.crc32: out of uint32 range");
            if (n < 0 or n > std.math.maxInt(u32)) return cx.refuse("mongrel_kv.crc32: out of uint32 range");
            return @intCast(n);
        },
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t");
            const hex = if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X"))
                trimmed[2..]
            else
                trimmed;
            if (hex.len == 0 or hex.len > 8) return cx.refuse("mongrel_kv.crc32: invalid hex format");
            return std.fmt.parseInt(u32, hex, 16) catch return cx.refuse("mongrel_kv.crc32: invalid hex format");
        },
        else => return cx.refuse("mongrel_kv.crc32: expected uint32 or 8-hex string"),
    }
}

/// Validate optional `"mongrel_kv"` field before streaming. Returns `null` with zero overhead when absent.
pub fn validate(
    srv: *const Server,
    cx: *Cx,
    raw: Value,
    normalized_messages: Value,
    is_chat: bool,
    n_choices: u32,
    prompts_len: usize,
) errors.Refused!?Validated {
    const raw_mk = raw.get("mongrel_kv") orelse return null;
    if (raw_mk == .null) return null;
    if (raw_mk != .object) return cx.refuse("mongrel_kv: expected a JSON object");
    if (!srv.config.mongrel_kv.enabled()) {
        return cx.refuse("mongrel_kv: disabled on this server (configure --enable-mongrel-kv-dir or --mongrel-kv-allow-inline)");
    }

    try checkNoThinking(cx, raw);
    if (hasMultimodalItems(normalized_messages) or hasMultimodalItems(raw.get("messages")) or hasMultimodalItems(raw.get("input"))) {
        return cx.refuse("mongrel_kv: multimodal inputs (images/video/audio/files) are not supported with MongrelKV");
    }
    if (n_choices > 1) return cx.refuse("mongrel_kv: n > 1 is not supported with MongrelKV");
    if (prompts_len > 1) return cx.refuse("mongrel_kv: prompt batches are not supported with MongrelKV");
    if (raw.get("echo")) |ec| if (ec.truthy()) return cx.refuse("mongrel_kv: echo is not supported with MongrelKV");
    if (raw.field("prompt_logprobs") != null) return cx.refuse("mongrel_kv: prompt_logprobs is not supported with MongrelKV");
    if (raw.field("kv_transfer_params") != null) return cx.refuse("mongrel_kv: kv_transfer_params is not supported with MongrelKV");
    if (raw.field("handover") != null) return cx.refuse("mongrel_kv: handover is not supported with MongrelKV");
    if (raw.field("session_id") != null) return cx.refuse("mongrel_kv: session_id cannot be combined with MongrelKV");
    if (srv.config.compact_at != null) return cx.refuse("mongrel_kv: --compact-at cannot be combined with MongrelKV");
    if (srv.config.cortheon and is_chat) {
        const off = if (raw.get("cortheon")) |v| (v == .bool and !v.bool) else false;
        if (!off) return cx.refuse("mongrel_kv: --cortheon cannot be combined with MongrelKV (send \"cortheon\": false)");
    }

    // Closed request schema for `mongrel_kv` so typos are never silently ignored.
    const allowed_mk_keys = [_][]const u8{
        "page_path",
        "page_b64",
        "manifest_path",
        "base_fingerprint_path",
        "pos_offset",
        "tenant_id",
        "sha256",
        "crc32",
        "system_prompt_sha256",
        "base_fingerprint",
        "runtime_oscar_rv_folded",
    };
    for (raw_mk.object.keys()) |k| {
        const known = for (allowed_mk_keys) |ak| {
            if (std.mem.eql(u8, k, ak)) break true;
        } else false;
        if (!known) {
            return cx.fail(.request, "mongrel_kv: unknown field '{s}'", .{k});
        }
    }

    var spec: mk.RequestSpec = .{};
    if (raw_mk.field("page_path")) |v| spec.page_path = try checkSafeString(cx, v, "mongrel_kv.page_path", 4096);
    if (raw_mk.field("page_b64")) |v| {
        const max_b64 = (srv.config.mongrel_kv.max_inline_bytes * 4) / 3 + 16;
        spec.page_b64 = try checkSafeString(cx, v, "mongrel_kv.page_b64", max_b64);
    }
    if ((spec.page_path == null) == (spec.page_b64 == null)) {
        return cx.refuse("mongrel_kv: specify exactly one of page_path or page_b64");
    }
    if (raw_mk.field("manifest_path")) |v| spec.manifest_path = try checkSafeString(cx, v, "mongrel_kv.manifest_path", 4096);
    if (raw_mk.field("base_fingerprint_path")) |v| spec.base_fingerprint_path = try checkSafeString(cx, v, "mongrel_kv.base_fingerprint_path", 4096);
    if (raw_mk.field("pos_offset")) |v| {
        if (v != .int) return cx.refuse("mongrel_kv.pos_offset: expected an integer in [0, 2^32 - 1]");
        const n = v.int64() orelse return cx.refuse("mongrel_kv.pos_offset: out of uint32 range");
        if (n < 0 or n > std.math.maxInt(u32)) return cx.refuse("mongrel_kv.pos_offset: out of uint32 range");
        spec.pos_offset = @intCast(n);
    }
    if (raw_mk.field("tenant_id")) |v| spec.tenant_id = try checkSafeString(cx, v, "mongrel_kv.tenant_id", 256);
    if (raw_mk.field("sha256")) |v| {
        const s = try checkSafeString(cx, v, "mongrel_kv.sha256", 64);
        var tmp: [64]u8 = undefined;
        if (!mk.normalizeHex64(s, &tmp)) return cx.refuse("mongrel_kv.sha256: expected 64 hex characters");
        spec.expected_sha256_hex = try cx.a.dupe(u8, &tmp);
    }
    if (raw_mk.field("crc32")) |v| spec.expected_crc32 = try parseCrc32(cx, v);
    if (raw_mk.field("system_prompt_sha256")) |v| {
        const s = try checkSafeString(cx, v, "mongrel_kv.system_prompt_sha256", 64);
        var tmp: [64]u8 = undefined;
        if (!mk.normalizeHex64(s, &tmp)) return cx.refuse("mongrel_kv.system_prompt_sha256: expected 64 hex characters");
        spec.expected_system_prompt_sha256 = try cx.a.dupe(u8, &tmp);
    }
    if (raw_mk.field("base_fingerprint")) |v| {
        const s = try checkSafeString(cx, v, "mongrel_kv.base_fingerprint", 64);
        var tmp: [64]u8 = undefined;
        if (!mk.normalizeHex64(s, &tmp)) return cx.refuse("mongrel_kv.base_fingerprint: expected 64 hex characters");
        spec.expected_base_fingerprint_hex = try cx.a.dupe(u8, &tmp);
    }
    if (raw_mk.field("runtime_oscar_rv_folded")) |v| {
        if (v != .bool) return cx.refuse("mongrel_kv.runtime_oscar_rv_folded: must be a strict JSON boolean");
        spec.expected_is_oscar_rv_folded = v.bool;
    }

    // Bind effective system prompt; /v1/completions has no system-role boundary and rejects system_prompt policy.
    const has_chat_msgs = is_chat or (normalized_messages == .array and normalized_messages.array.len > 0);
    spec.effective_system_prompt = if (has_chat_msgs)
        try extractEffectiveSystemPrompt(cx.a, normalized_messages)
    else
        "";
    if (!has_chat_msgs and (spec.expected_system_prompt_sha256 != null or
        srv.config.mongrel_kv.expected_system_prompt_sha256 != null or
        srv.config.mongrel_kv.require_system_prompt_sha256))
    {
        return cx.refuse("mongrel_kv: /v1/completions has no system-role boundary and cannot satisfy system_prompt_sha256 policy");
    }

    // Inline payloads cannot satisfy manifest/HMAC/provenance policy.
    if (spec.page_b64 != null) {
        const cfg = srv.config.mongrel_kv;
        if (cfg.hmac_key_file != null or cfg.hmac_key_raw != null or
            cfg.base_fingerprint_file != null or cfg.expected_vo_basis_sha256 != null or
            cfg.runtime_oscar_rv_folded != null or cfg.require_base_fingerprint or
            cfg.require_system_prompt_sha256 or cfg.expected_system_prompt_sha256 != null or
            spec.expected_system_prompt_sha256 != null or spec.expected_base_fingerprint_hex != null or
            spec.expected_is_oscar_rv_folded != null or spec.base_fingerprint_path != null)
        {
            return cx.refuse("mongrel_kv.page_b64: inline payloads cannot satisfy manifest/HMAC/provenance policy; use page_path");
        }
    }

    var diag: mk.Diag = .{};
    var staged = mk.loadAndStageCached(cx.a, srv.config.mongrel_kv, srv.mk_cache, spec, &diag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            const msg = if (diag.len > 0) diag.text() else "mongrel_kv: page validation failed";
            return cx.fail(.request, "{s}", .{msg});
        },
    };
    errdefer staged.deinit(cx.a);
    staged.adoptIntoArena(cx.a) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return cx.fail(.request, "mongrel_kv: staged wire buffer ownership invalid", .{}),
    };

    if (!has_chat_msgs) {
        if (staged.manifest) |mf| if (mf.has_system_prompt_sha256) {
            return cx.refuse("mongrel_kv: /v1/completions cannot serve a page bound to system_prompt_sha256");
        };
    }

    // Architecture support check (fail closed on unsupported engine/format combinations).
    if (!srv.info.mongrel_kv_arch.supports(staged.format)) {
        return cx.fail(.request, "mongrel_kv: unsupported architecture: {s} pages are not supported by backend '{s}' ({s})", .{
            staged.format.name(),
            srv.backendName(),
            srv.info.mongrel_kv_arch.name(),
        });
    }

    const boxed = try cx.a.create(mk.StagedPage);
    boxed.* = staged;

    return .{
        .staged = boxed,
        .disable_cache_write = boxed.is_sparse_global_only,
    };
}
