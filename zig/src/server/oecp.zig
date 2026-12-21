//! Native OECP-1 Level 0/L2 discovery, capability, and live stats endpoints with 32B zero-alloc step telemetry.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const checkpoint_config = @import("checkpoint_config");
const routes = @import("routes.zig");
const model_switch = @import("model_switch.zig");
const wait_reason = @import("wait_reason.zig");
const model_text = @import("model_text.zig");
const metrics = @import("oecp_metrics.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const Value = json.Value;

pub const well_known_path = "/.well-known/oecp";
pub const capabilities_path = "/v1/oecp/capabilities";
pub const stats_path = "/v1/oecp/stats";
pub const vocab_probe_version = "OECP_VOCAB_PROBE_V1";

/// Deterministic cross-engine probe corpus for canonical vocab_fingerprint SHA-256 verification.
pub const vocab_probe_strings = [_][]const u8{
    "The quick brown fox jumps over the lazy dog.",
    "0123456789 +-*/= () [] {}",
    "{\"role\":\"assistant\",\"content\":\"hello\\nworld\"}",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "   leading and trailing spaces\t\r\n",
    "caf\xc3\xa9 na\xc3\xafve r\xc3\xa9sum\xc3\xa9",
    "\xe4\xb8\xad\xe6\x96\x87\xe6\xb5\x8b\xe8\xaf\x95 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e",
};

pub const flag_logit_margin = metrics.flag_logit_margin;
pub const flag_top1_prob = metrics.flag_top1_prob;
pub const flag_entropy_nats = metrics.flag_entropy_nats;
pub const flag_kv_bytes_used = metrics.flag_kv_bytes_used;
pub const flag_decode_us = metrics.flag_decode_us;
pub const OecpStepMetrics = metrics.OecpStepMetrics;
pub const StepMetricsTap = metrics.StepMetricsTap;

/// Canonical OECP-1 state topology classification.
pub const TopologyKind = enum {
    full_attn,
    sliding_attn,
    mla_latent,
    gdn_recurrent,
};

pub const StateTopology = struct {
    primary: TopologyKind = .full_attn,
    full_attn_layers: u32 = 0,
    sliding_attn_layers: u32 = 0,
    mla_latent_layers: u32 = 0,
    gdn_recurrent_layers: u32 = 0,

    pub fn toJson(self: StateTopology, a: Allocator) Allocator.Error!Value {
        const o = try json.newObject(a);
        try o.put(a, "primary", .{ .string = @tagName(self.primary) });
        var kinds: std.ArrayList(Value) = .empty;
        if (self.full_attn_layers > 0 or self.primary == .full_attn) {
            try kinds.append(a, .{ .string = "full_attn" });
        }
        if (self.sliding_attn_layers > 0 or (self.primary == .sliding_attn and self.sliding_attn_layers == 0)) {
            try kinds.append(a, .{ .string = "sliding_attn" });
        }
        if (self.mla_latent_layers > 0 or (self.primary == .mla_latent and self.mla_latent_layers == 0)) {
            try kinds.append(a, .{ .string = "mla_latent" });
        }
        if (self.gdn_recurrent_layers > 0 or (self.primary == .gdn_recurrent and self.gdn_recurrent_layers == 0)) {
            try kinds.append(a, .{ .string = "gdn_recurrent" });
        }
        try o.put(a, "kinds", .{ .array = kinds.items });
        try o.put(a, "full_attn_layers", try json.intValue(a, self.full_attn_layers));
        try o.put(a, "sliding_attn_layers", try json.intValue(a, self.sliding_attn_layers));
        try o.put(a, "mla_latent_layers", try json.intValue(a, self.mla_latent_layers));
        try o.put(a, "gdn_recurrent_layers", try json.intValue(a, self.gdn_recurrent_layers));
        return .{ .object = o };
    }
};

/// Active model geometry extracted from checkpoint config.json without touching GPU state.
pub const ModelGeometry = struct {
    model_type: ?[]const u8 = null,
    num_hidden_layers: ?u32 = null,
    num_attention_heads: ?u32 = null,
    num_key_value_heads: ?u32 = null,
    head_dim: ?u32 = null,
    hidden_size: ?u32 = null,
    sliding_window: ?u32 = null,
    kv_lora_rank: ?u32 = null,
    qk_rope_head_dim: ?u32 = null,
    rope_style: []const u8 = "neox",
    head_order: []const u8 = "canonical",
    topology: StateTopology = .{},
};

/// Computes canonical SHA-256 vocab_fingerprint over OECP_VOCAB_PROBE_V1 for `text`.
pub fn vocabFingerprint(a: Allocator, text: model_text.Text) Allocator.Error![32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(vocab_probe_version);
    hasher.update("\x00");
    var le: [4]u8 = undefined;
    std.mem.writeInt(u32, &le, text.vocabSize(), .little);
    hasher.update(&le);
    const eos = text.eosIds();
    std.mem.writeInt(u32, &le, @intCast(eos.len), .little);
    hasher.update(&le);
    for (eos) |id| {
        std.mem.writeInt(u32, &le, id, .little);
        hasher.update(&le);
    }
    for (vocab_probe_strings) |probe| {
        std.mem.writeInt(u32, &le, @intCast(probe.len), .little);
        hasher.update(&le);
        hasher.update(probe);
        const ids = text.encodePlain(a, probe) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Template => &.{},
        };
        defer if (ids.len > 0) a.free(ids);
        std.mem.writeInt(u32, &le, @intCast(ids.len), .little);
        hasher.update(&le);
        for (ids) |id| {
            std.mem.writeInt(u32, &le, id, .little);
            hasher.update(&le);
        }
    }
    return hasher.finalResult();
}

/// Returns the 64-char lowercase hex encoding of `vocabFingerprint`.
pub fn vocabFingerprintHex(a: Allocator, text: model_text.Text) Allocator.Error![64]u8 {
    return std.fmt.bytesToHex(try vocabFingerprint(a, text), .lower);
}

/// Parses model geometry and active state_topology from a Hugging Face config.json Value.
pub fn parseGeometry(root: Value) ModelGeometry {
    if (root != .object) return .{};
    const cfg = if (root.get("text_config")) |tc| (if (tc == .object) tc else root) else root;
    var g: ModelGeometry = .{};
    if (cfg.strField("model_type") orelse root.strField("model_type")) |mt| g.model_type = mt;
    g.num_hidden_layers = optU32(cfg, "num_hidden_layers");
    g.num_attention_heads = optU32(cfg, "num_attention_heads");
    g.num_key_value_heads = optU32(cfg, "num_key_value_heads") orelse g.num_attention_heads;
    g.hidden_size = optU32(cfg, "hidden_size");
    g.head_dim = optU32(cfg, "head_dim") orelse blk: {
        const hs = g.hidden_size orelse break :blk null;
        const nh = g.num_attention_heads orelse break :blk null;
        if (nh == 0) break :blk null;
        break :blk hs / nh;
    };
    g.sliding_window = optU32(cfg, "sliding_window");
    g.kv_lora_rank = optU32(cfg, "kv_lora_rank");
    g.qk_rope_head_dim = optU32(cfg, "qk_rope_head_dim");
    g.topology = classifyTopology(cfg, g);
    if (g.topology.primary == .mla_latent) {
        g.rope_style = "mla_decoupled";
    } else if (cfg.get("rope_interleave")) |ri| {
        if (ri == .bool and ri.bool) g.rope_style = "gptj";
    }
    return g;
}

fn classifyTopology(cfg: Value, g: ModelGeometry) StateTopology {
    const layers = g.num_hidden_layers orelse 0;
    if ((g.kv_lora_rank orelse 0) > 0) {
        return .{ .primary = .mla_latent, .mla_latent_layers = layers };
    }
    if (cfg.get("layer_types")) |lt| if (lt == .array and lt.array.len > 0) {
        var topo: StateTopology = .{};
        for (lt.array) |item| {
            const name = item.str() orelse continue;
            if (std.mem.eql(u8, name, "linear_attention") or std.mem.eql(u8, name, "gdn") or
                std.mem.eql(u8, name, "gated_delta_net") or std.mem.eql(u8, name, "mamba"))
            {
                topo.gdn_recurrent_layers += 1;
            } else if (std.mem.eql(u8, name, "sliding_attention")) {
                topo.sliding_attn_layers += 1;
            } else if (std.mem.eql(u8, name, "mla") or std.mem.eql(u8, name, "mla_latent")) {
                topo.mla_latent_layers += 1;
            } else {
                topo.full_attn_layers += 1;
            }
        }
        topo.primary = primaryKind(topo);
        return topo;
    };
    const interval = optU32(cfg, "full_attention_interval") orelse 0;
    const has_linear = optU32(cfg, "linear_num_key_heads") != null or optU32(cfg, "linear_num_value_heads") != null;
    if (has_linear and layers > 0) {
        const attn: u32 = if (interval >= 2) layers / interval else 0;
        const linear = layers -| attn;
        return .{ .primary = .gdn_recurrent, .full_attn_layers = attn, .gdn_recurrent_layers = linear };
    }
    if ((g.sliding_window orelse 0) > 0) {
        return .{ .primary = .sliding_attn, .sliding_attn_layers = layers };
    }
    return .{ .primary = .full_attn, .full_attn_layers = layers };
}

fn primaryKind(topo: StateTopology) TopologyKind {
    if (topo.gdn_recurrent_layers > 0) return .gdn_recurrent;
    if (topo.mla_latent_layers > 0) return .mla_latent;
    if (topo.sliding_attn_layers > 0) return .sliding_attn;
    return .full_attn;
}

fn optU32(v: Value, key: []const u8) ?u32 {
    const f = v.get(key) orelse return null;
    const n = f.int64() orelse return null;
    if (n <= 0 or n > std.math.maxInt(u32)) return null;
    return @intCast(n);
}

fn vendorFor(backend: []const u8, device: []const u8) []const u8 {
    if (std.mem.eql(u8, backend, "cuda")) return "nvidia";
    if (std.mem.eql(u8, backend, "metal") or std.mem.eql(u8, backend, "mlx")) return "apple";
    if (std.mem.eql(u8, backend, "hip") or std.mem.eql(u8, backend, "rocm")) return "amd";
    if (std.mem.eql(u8, backend, "xpu")) return "intel";
    if (std.mem.eql(u8, backend, "vulkan")) return "vulkan";
    if (std.mem.eql(u8, backend, "cpu")) return "cpu";
    if (std.mem.indexOf(u8, device, "NVIDIA") != null) return "nvidia";
    if (std.mem.indexOf(u8, device, "Apple") != null) return "apple";
    if (std.mem.indexOf(u8, device, "AMD") != null) return "amd";
    return "unknown";
}

fn loadGeometry(a: Allocator, srv: *Server) ModelGeometry {
    if (srv.config.model_dir.len == 0) return .{};
    const bytes = checkpoint_config.optional(a, srv.io, srv.config.model_dir) orelse return .{};
    const parsed = json.parse(a, bytes) catch return .{};
    return switch (parsed) {
        .ok => |v| parseGeometry(v),
        .err => .{},
    };
}

fn stringArray(a: Allocator, items: []const []const u8) Allocator.Error!Value {
    const arr = try a.alloc(Value, items.len);
    for (items, arr) |s, *slot| slot.* = .{ .string = s };
    return .{ .array = arr };
}

/// Builds the canonical OECP-1 Level 0/L2 capabilities JSON document for `srv`.
pub fn capabilitiesValue(srv: *Server, a: Allocator) Allocator.Error!Value {
    const info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    const geom = loadGeometry(a, srv);
    const fp_hex = try vocabFingerprintHex(a, srv.text);
    const tp_size: u32 = info.benchmark_ranks orelse 1;
    const backend = srv.backendName();
    const vendor = vendorFor(backend, srv.config.identity.device);
    const ctx_win = info.reported_context_window orelse info.context_window;

    const root = try json.newObject(a);
    try root.put(a, "protocol", .{ .string = "oecp-1" });
    try root.put(a, "spec_version", .{ .string = "1.0" });
    const levels = try a.alloc(Value, 2);
    levels[0] = try json.intValue(a, @as(u32, 0));
    levels[1] = try json.intValue(a, @as(u32, 2));
    try root.put(a, "levels", .{ .array = levels });
    try root.put(a, "engine", .{ .string = "tensorfold" });
    try root.put(a, "engine_version", .{
        .string = if (srv.config.identity.version.len > 0) srv.config.identity.version else "dev",
    });

    const model = try json.newObject(a);
    try model.put(a, "id", .{ .string = srv.config.served_name });
    try model.put(a, "aliases", try stringArray(a, srv.config.model_ids));
    try model.put(a, "vocab_size", try json.intValue(a, srv.text.vocabSize()));
    try model.put(a, "context_window", try json.intValue(a, ctx_win));
    try model.put(a, "vocab_probe", .{ .string = vocab_probe_version });
    try model.put(a, "vocab_fingerprint", .{ .string = try a.dupe(u8, &fp_hex) });
    if (geom.model_type) |mt| try model.put(a, "model_type", .{ .string = mt });
    if (geom.num_hidden_layers) |v| try model.put(a, "num_hidden_layers", try json.intValue(a, v));
    if (geom.num_attention_heads) |v| try model.put(a, "num_attention_heads", try json.intValue(a, v));
    if (geom.num_key_value_heads) |v| try model.put(a, "num_key_value_heads", try json.intValue(a, v));
    if (geom.head_dim) |v| try model.put(a, "head_dim", try json.intValue(a, v));
    if (geom.hidden_size) |v| try model.put(a, "hidden_size", try json.intValue(a, v));
    if (geom.sliding_window) |v| try model.put(a, "sliding_window", try json.intValue(a, v));
    if (geom.kv_lora_rank) |v| try model.put(a, "kv_lora_rank", try json.intValue(a, v));
    if (geom.qk_rope_head_dim) |v| try model.put(a, "qk_rope_head_dim", try json.intValue(a, v));
    try model.put(a, "rope_style", .{ .string = geom.rope_style });
    try model.put(a, "head_order", .{ .string = geom.head_order });
    try root.put(a, "model", .{ .object = model });

    const par = try json.newObject(a);
    try par.put(a, "tp_size", try json.intValue(a, tp_size));
    try par.put(a, "vendors", try stringArray(a, &.{vendor}));
    try par.put(a, "exactness_scope", .{
        .string = if (tp_size > 1) "canonical_tp_bit_exact" else "bit_exact",
    });
    try root.put(a, "parallelism", .{ .object = par });

    try root.put(a, "state_topology", try geom.topology.toJson(a));

    const exact = try json.newObject(a);
    try exact.put(a, "bit_exact", .{ .bool = true });
    try exact.put(a, "lossless_kv_only", .{ .bool = true });
    try exact.put(a, "allowed_wire_dtypes", try stringArray(a, &.{ "f32", "f16", "bf16" }));
    try exact.put(a, "rejected_lossy_dtypes", try stringArray(a, &.{ "f8e4m3", "q8_0" }));
    try exact.put(a, "greedy_batched_exact_max_width", try json.intValue(a, info.lanes));
    try exact.put(a, "rollback_strategy", .{
        .string = if (info.prompt_cache) "exact_state_restore" else "exact_replay",
    });
    try exact.put(a, "calibration", .{ .string = "none_lossless" });
    try root.put(a, "exactness", .{ .object = exact });

    const xchg = try json.newObject(a);
    try xchg.put(a, "wire_codec", .{ .string = "XKV1" });
    try xchg.put(a, "crc32_framed", .{ .bool = true });
    try xchg.put(a, "two_segment_dedup", .{ .bool = true });
    try xchg.put(a, "shm_pool", .{ .string = "cxl_shm" });
    try xchg.put(a, "step_metrics_bytes", try json.intValue(a, @as(u32, @sizeOf(OecpStepMetrics))));
    try root.put(a, "interchange", .{ .object = xchg });
    return .{ .object = root };
}

/// Builds the live OECP-1 stats snapshot including 32-byte OecpStepMetrics telemetry.
pub fn statsValue(srv: *Server, a: Allocator) Allocator.Error!Value {
    var status: api.Status = .{};
    var memory: ?api.Memory = null;
    if (srv.idle_manager) |m| {
        m.readStatus(srv, &status, &.{});
        memory = m.readMemory(srv, false);
    } else {
        srv.engine.status(&status, &.{});
        memory = srv.engine.memory(false);
    }
    srv.metrics.mutex.lockUncancelable(srv.io);
    const prompt_total = srv.metrics.prompt;
    const gen_total = srv.metrics.generation;
    const cached_total = srv.metrics.cached;
    srv.metrics.mutex.unlock(srv.io);

    const fp_hex = try vocabFingerprintHex(a, srv.text);
    const kv_bytes: u64 = if (status.prompt_cache) |pc|
        pc.bytes
    else if (memory) |mem|
        mem.cache
    else
        0;
    const decode_us: u64 = if (status.decode_tokens_per_second > 0 and
        std.math.isFinite(status.decode_tokens_per_second))
        @intFromFloat(@round(1_000_000.0 / status.decode_tokens_per_second))
    else
        0;
    const step: OecpStepMetrics = .{
        .valid_flags = flag_kv_bytes_used | (if (decode_us > 0) flag_decode_us else 0),
        .kv_bytes_used = kv_bytes,
        .decode_us = decode_us,
    };

    const o = try json.newObject(a);
    try o.put(a, "protocol", .{ .string = "oecp-1" });
    try o.put(a, "healthy", .{ .bool = status.healthy });
    try o.put(a, "model", .{ .string = srv.config.served_name });
    try o.put(a, "vocab_fingerprint", .{ .string = try a.dupe(u8, &fp_hex) });
    try o.put(a, "running", try json.intValue(a, status.running));
    try o.put(a, "waiting", try json.intValue(a, status.waiting));
    try o.put(a, "decode_tokens_per_second", .{ .float = status.decode_tokens_per_second });
    try o.put(a, "prefill_tokens_per_second", .{ .float = status.prefill_tokens_per_second });
    try o.put(a, "prompt_tokens_total", try json.intValue(a, prompt_total));
    try o.put(a, "generation_tokens_total", try json.intValue(a, gen_total));
    try o.put(a, "cached_tokens_total", try json.intValue(a, cached_total));
    try o.put(a, "kv_bytes_used", try json.intValue(a, kv_bytes));
    try o.put(a, "step_metrics_bytes", try json.intValue(a, @as(u32, @sizeOf(OecpStepMetrics))));
    try o.put(a, "step_metrics", try step.toJson(a));
    return .{ .object = o };
}

/// GET /.well-known/oecp and GET /v1/oecp/capabilities.
pub fn capabilities(srv: *Server, conn: *Conn, a: Allocator) void {
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, "{\"status\":\"draining\"}");
    const held = model_switch.lockRead(srv);
    if (held) {
        model_switch.unlockRead(srv);
        return routes.waiting(conn, false, wait_reason.engine_switching);
    }
    const built = capabilitiesValue(srv, a);
    model_switch.unlockRead(srv);
    const val = built catch return conn.sendJson(500, "{\"error\":\"out of memory\"}");
    conn.quiet_log = true;
    routes.sendValue(conn, a, 200, val);
}

/// GET /v1/oecp/stats.
pub fn stats(srv: *Server, conn: *Conn, a: Allocator) void {
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, "{\"status\":\"draining\"}");
    const held = model_switch.lockRead(srv);
    if (held) {
        model_switch.unlockRead(srv);
        return routes.waiting(conn, false, wait_reason.engine_switching);
    }
    const built = statsValue(srv, a);
    model_switch.unlockRead(srv);
    const val = built catch return conn.sendJson(500, "{\"error\":\"out of memory\"}");
    conn.quiet_log = true;
    routes.sendValue(conn, a, 200, val);
}
