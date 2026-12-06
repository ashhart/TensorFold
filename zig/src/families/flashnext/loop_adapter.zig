//! Looped Qwen3.8-Flash-Next (qwen4_exp) overlay, host side: sidecar, checkpoint, folded pass gates, layer order.
const std = @import("std");

pub const max_passes: usize = 8;
pub const rms_eps: f32 = 1e-6;
pub const max_rank: usize = 128;

/// The projections a LoRA may sit on, in Strata's order (LoopTarget).
pub const Target = enum(u8) {
    gdn_qkv,
    gdn_z,
    gdn_a,
    gdn_b,
    gdn_out,
    qsa_q,
    qsa_k,
    qsa_v,
    qsa_o,
    moe_gate,
    sh_gate,
    sh_up,
    sh_down,

    pub const count = @typeInfo(Target).@"enum".field_names.len;

    /// The module path under a layer the checkpoint names it by.
    pub fn suffix(t: Target) []const u8 {
        return switch (t) {
            .gdn_qkv => "linear_attn.in_proj_qkv",
            .gdn_z => "linear_attn.in_proj_z",
            .gdn_a => "linear_attn.in_proj_a",
            .gdn_b => "linear_attn.in_proj_b",
            .gdn_out => "linear_attn.out_proj",
            .qsa_q => "self_attn.q_proj",
            .qsa_k => "self_attn.k_proj",
            .qsa_v => "self_attn.v_proj",
            .qsa_o => "self_attn.o_proj",
            .moe_gate => "mlp.gate",
            .sh_gate => "mlp.shared_expert.gate_proj",
            .sh_up => "mlp.shared_expert.up_proj",
            .sh_down => "mlp.shared_expert.down_proj",
        };
    }

    pub fn shared(t: Target) bool {
        return t == .sh_gate or t == .sh_up or t == .sh_down;
    }
};

/// The base model's widths the overlay is checked against (Flash Next: 48 layers, 2,560 wide, 4 streams).
pub const Geometry = struct {
    layers: usize = 48,
    hidden: usize = 2560,
    streams: usize = 4,
    /// Every `attn_interval`-th layer (1-based) is full attention (QSA); the rest are Gated DeltaNet.
    attn_interval: usize = 4,

    pub fn wide(g: Geometry) usize {
        return g.hidden * g.streams;
    }
    pub fn isAttn(g: Geometry, layer: usize) bool {
        return layer % g.attn_interval == g.attn_interval - 1;
    }
};

pub const Config = struct {
    core_start: usize = 16,
    core_end: usize = 32,
    coda_lora_layers: usize = 8,
    lora_alpha: f32 = 32.0,
    /// The checkpoint's trained pass count for clamping the pass/remaining slots; null: no cap (the slot tables' size).
    t_max: ?usize = null,
    per_pass: bool = true,
    /// The depth the checkpoint was trained at (`num_passes`); null: not stated. Deeper runs are not refused (the
    /// conditioning tables hold slots up to `max_passes`), only logged.
    num_passes: ?usize = null,
    /// LoopCD-Hidden's weight (`loop_cd_omega`; --loop-cd-omega overrides): after the last pass the streams entering the
    /// coda become m + omega (m - ref), rescaled to m's RMS when `cd_rms_match`. 0: off, the order unchanged.
    cd_omega: f32 = 0.0,
    /// `loop_cd_ref` (--loop-cd-ref overrides): false "prev" (ref = the last pass's input, m_{T-2}, vLLM's default);
    /// true "first" (ref = m_0, pass 0's output, which pass 1 takes in; Strata's C++ engine). Equal at two passes.
    cd_ref_first: bool = false,
    /// `loop_cd_rms_match`: rescale the extrapolated rows to the last pass's per-token RMS (over all four streams).
    cd_rms_match: bool = true,
    /// `loop_cd_thinking`: vLLM's engine-wide toggle; false leaves every token's streams as the last pass wrote them.
    cd_thinking: bool = true,

    pub fn coreLen(c: Config) usize {
        return c.core_end - c.core_start;
    }

    /// The highest pass/remaining slot read, or null: every slot the table holds.
    pub fn maxSlot(c: Config) ?usize {
        const t = c.t_max orelse return null;
        return if (t >= 2) t - 2 else null;
    }

    /// Whether `passes` is deeper than the checkpoint says it was trained for.
    pub fn deeperThanTrained(c: Config, passes: usize) bool {
        const n = c.num_passes orelse return false;
        return passes > n;
    }

    /// Whether LoopCD-Hidden runs at `passes`: two passes or more (a reference to extrapolate from), a weight, thinking on.
    pub fn cdOn(c: Config, passes: usize) bool {
        return passes >= 2 and c.cd_omega != 0 and c.cd_thinking;
    }

    pub fn check(c: Config, g: Geometry) error{BadLoopConfig}!void {
        if (c.core_start >= c.core_end or c.core_end > g.layers) return error.BadLoopConfig;
        if (!(c.lora_alpha >= 0) or !std.math.isFinite(c.lora_alpha)) return error.BadLoopConfig;
        if (!std.math.isFinite(c.cd_omega)) return error.BadLoopConfig;
    }
};

fn uintOf(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .float => |f| if (f >= 0 and f == @floor(f) and f < 1e9) @intFromFloat(f) else null,
        else => null,
    };
}

fn floatOf(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn readInto(o: std.json.ObjectMap, c: *Config) error{ BadLoopConfig, UnsupportedLoopMode }!void {
    if (o.get("core_start")) |v| c.core_start = uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("core_end")) |v| c.core_end = uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("coda_lora_layers")) |v| c.coda_lora_layers = uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("lora_alpha")) |v| c.lora_alpha = @floatCast(floatOf(v) orelse return error.BadLoopConfig);
    if (o.get("t_max")) |v| c.t_max = if (v == .null) null else uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("num_passes")) |v| c.num_passes = if (v == .null) null else uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("per_pass_conditioning")) |v| c.per_pass = switch (v) {
        .bool => |b| b,
        else => return error.BadLoopConfig,
    };
    if (o.get("mode")) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, "gated_workspace")) return error.UnsupportedLoopMode;
    }
    if (o.get("loop_cd_omega")) |v| c.cd_omega = @floatCast(floatOf(v) orelse return error.BadLoopConfig);
    if (o.get("loop_cd_ref")) |v| {
        if (v != .string) return error.BadLoopConfig;
        c.cd_ref_first = if (std.mem.eql(u8, v.string, "first")) true else if (std.mem.eql(u8, v.string, "prev")) false else return error.BadLoopConfig;
    }
    if (o.get("loop_cd_rms_match")) |v| c.cd_rms_match = switch (v) {
        .bool => |b| b,
        else => return error.BadLoopConfig,
    };
    if (o.get("loop_cd_thinking")) |v| c.cd_thinking = switch (v) {
        .bool => |b| b,
        else => return error.BadLoopConfig,
    };
}

/// The sidecar `<ckpt>.json`, keys top-level (Strata) or under `loop_config` (published; nested wins).
pub fn parseConfig(root: std.json.Value) error{ BadLoopConfig, UnsupportedLoopMode }!Config {
    var c: Config = .{};
    if (root != .object) return error.BadLoopConfig;
    try readInto(root.object, &c);
    if (root.object.get("loop_config")) |lc| {
        if (lc != .object) return error.BadLoopConfig;
        try readInto(lc.object, &c);
    }
    if (root.object.get("arch")) |a| if (a != .string or !std.mem.eql(u8, a.string, "qwen4_exp")) return error.BadLoopConfig;
    return c;
}

// ---- the overlay checkpoint ----------------------------------------------------------------------------------------

pub const Tensor = struct {
    shape: [4]usize = .{ 1, 1, 1, 1 },
    rank: u8 = 0,
    data: []f32,

    pub fn dim(t: Tensor, i: usize) usize {
        return if (i < t.rank) t.shape[i] else 1;
    }
    pub fn is2(t: Tensor, r: usize, c: usize) bool {
        return t.rank == 2 and t.shape[0] == r and t.shape[1] == c;
    }
    pub fn is1(t: Tensor, n: usize) bool {
        return t.rank == 1 and t.shape[0] == n;
    }
};

fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// Every tensor of a safetensors file as fp32 (F32, BF16 and F16 accepted), owned by one arena.
pub const File = struct {
    arena: std.heap.ArenaAllocator,
    map: std.StringHashMapUnmanaged(Tensor) = .empty,

    pub fn deinit(f: *File) void {
        f.arena.deinit();
    }

    pub fn get(f: *const File, name: []const u8) ?Tensor {
        return f.map.get(name);
    }

    pub fn count(f: *const File) usize {
        return f.map.count();
    }

    pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !File {
        var f: File = .{ .arena = .init(gpa) };
        errdefer f.arena.deinit();
        const a = f.arena.allocator();
        if (bytes.len < 8) return error.BadSafetensors;
        const hlen = std.mem.readInt(u64, bytes[0..8], .little);
        if (hlen > bytes.len - 8 or hlen > 100_000_000) return error.BadSafetensors;
        const data = bytes[8 + @as(usize, @intCast(hlen)) ..];
        const doc = try std.json.parseFromSlice(std.json.Value, a, bytes[8..][0..@intCast(hlen)], .{});
        if (doc.value != .object) return error.BadSafetensors;
        var it = doc.value.object.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
            const v = e.value_ptr.*;
            if (v != .object) return error.BadSafetensors;
            const dt = v.object.get("dtype") orelse return error.BadSafetensors;
            const sh = v.object.get("shape") orelse return error.BadSafetensors;
            const offs = v.object.get("data_offsets") orelse return error.BadSafetensors;
            if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2) return error.BadSafetensors;
            var t: Tensor = .{ .data = &.{} };
            if (sh.array.items.len > 4) return error.BadSafetensors;
            var n: usize = 1;
            for (sh.array.items, 0..) |d, i| {
                t.shape[i] = uintOf(d) orelse return error.BadSafetensors;
                n *= t.shape[i];
            }
            t.rank = @intCast(sh.array.items.len);
            const b0 = uintOf(offs.array.items[0]) orelse return error.BadSafetensors;
            const b1 = uintOf(offs.array.items[1]) orelse return error.BadSafetensors;
            if (b0 > b1 or b1 > data.len) return error.BadSafetensors;
            const raw = data[b0..b1];
            t.data = try a.alloc(f32, n);
            if (std.mem.eql(u8, dt.string, "F32")) {
                if (raw.len != n * 4) return error.BadSafetensors;
                @memcpy(std.mem.sliceAsBytes(t.data), raw);
            } else if (std.mem.eql(u8, dt.string, "BF16")) {
                if (raw.len != n * 2) return error.BadSafetensors;
                for (t.data, 0..) |*o, i| o.* = bf16ToF32(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
            } else if (std.mem.eql(u8, dt.string, "F16")) {
                if (raw.len != n * 2) return error.BadSafetensors;
                for (t.data, 0..) |*o, i| o.* = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[2 * i ..][0..2], .little))));
            } else return error.UnsupportedLoopDtype;
            try f.map.put(a, try a.dupe(u8, e.key_ptr.*), t);
        }
        return f;
    }
};

// ---- the gates folded for T passes ---------------------------------------------------------------------------------

/// One LoRA as the engine adds it: y += (x A^T) B_eff^T, with alpha / rank and the pass gate folded into B_eff.
pub const Lora = struct {
    a: []const f32, // [rank, in] row-major
    b_eff: []const f32, // [out, rank] row-major
    rank: usize,
    in_dim: usize,
    out_dim: usize,
};

pub const Entry = struct {
    norm_s: []const f32, // [wide]
    norm_a: []const f32, // [wide]
    a: []const f32, // [rank, 2 * wide]: the normed m_prev's columns, then the normed anchor's
    b: []const f32, // [wide, rank]
    rank: usize,
    /// Per extra pass p = 1 .. T - 1 at [p - 1]: tanh(g_state), and g_mix, each [wide].
    gs: []const []const f32,
    gm: []const []const f32,
};

pub const Mixer = struct {
    norm: []const f32, // [wide]
    a: []const f32, // [rank, wide]
    b: []const f32, // [wide, rank]
    rank: usize,
    /// Per extra pass at [p - 1]: gamma and delta_kappa, each [wide].
    g: []const []const f32,
    dk: []const []const f32,
};

pub fn clampSlot(idx: usize, n_slots: usize, max_slot: ?usize) usize {
    var cap = n_slots - 1;
    if (max_slot) |m| cap = @min(cap, m);
    return @min(idx, cap);
}

/// The overlay folded for one pass count: what the device copies, indexed as the pass reads it.
pub const Folded = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    geo: Geometry,
    passes: usize,
    entry: Entry,
    mixers: []const Mixer, // [core_len]
    core: []const ?Lora, // [(passes - 1) * core_len * Target.count]
    coda: []const ?Lora, // [coda_lora_layers * Target.count]
    hooks: usize = 0,
    /// Overlay tensors this engine does not read (dflash_bridges.*: DFlash2 draft taps), counted for the summary.
    unread: usize = 0,

    pub fn deinit(f: *Folded) void {
        f.arena.deinit();
    }

    /// The LoRA on (pass, layer, target), or null: none there (a pass 0 core layer and the prelude have none).
    pub fn lora(f: *const Folded, pass: usize, layer: usize, t: Target) ?*const Lora {
        const c = f.cfg;
        const ti = @backingInt(t);
        if (pass >= 1 and pass < f.passes and layer >= c.core_start and layer < c.core_end) {
            const at = ((pass - 1) * c.coreLen() + (layer - c.core_start)) * Target.count + ti;
            return if (f.core[at]) |*l| l else null;
        }
        if (pass == 0 and layer >= c.core_end and layer < c.core_end + c.coda_lora_layers) {
            const at = (layer - c.core_end) * Target.count + ti;
            return if (f.coda[at]) |*l| l else null;
        }
        return null;
    }

    pub fn hasAny(f: *const Folded, pass: usize, layer: usize, ts: []const Target) bool {
        for (ts) |t| if (f.lora(pass, layer, t) != null) return true;
        return false;
    }
};

const Folder = struct {
    a: std.mem.Allocator,
    file: *const File,
    cfg: Config,

    fn req(self: Folder, name: []const u8) !Tensor {
        return self.file.get(name) orelse {
            std.log.err("loop adapter: missing tensor '{s}'", .{name});
            return error.MissingLoopTensor;
        };
    }

    /// base + (pass[p] + rem[r]) for each of `n` values, Strata's order of the two adds.
    fn conditioned(self: Folder, base: Tensor, pass_t: ?Tensor, rem_t: ?Tensor, n: usize, p_idx: usize, rem_idx: usize) ![]f32 {
        const out = try self.a.dupe(f32, base.data);
        if (!self.cfg.per_pass) return out;
        const pt = pass_t orelse return out;
        const rt = rem_t orelse return out;
        if (pt.rank != 2 or rt.rank != 2 or pt.shape[1] != n or rt.shape[1] != n or pt.shape[0] == 0 or rt.shape[0] == 0) return error.BadLoopTensor;
        const pi = clampSlot(p_idx, pt.shape[0], self.cfg.maxSlot());
        const ri = clampSlot(rem_idx, pt.shape[0], self.cfg.maxSlot());
        if (ri >= rt.shape[0]) return error.BadLoopTensor;
        for (out, 0..) |*o, j| o.* += pt.data[pi * n + j] + rt.data[ri * n + j];
        return out;
    }

    fn lora(self: Folder, pfx: []const u8, p_idx: ?usize, rem_idx: usize) !?Lora {
        var buf: [256]u8 = undefined;
        const ta = self.file.get(try std.fmt.bufPrint(&buf, "{s}.lora_a", .{pfx})) orelse return null;
        const tb = self.file.get(try std.fmt.bufPrint(&buf, "{s}.lora_b", .{pfx})) orelse return null;
        if (ta.rank != 2 or tb.rank != 2 or ta.shape[0] != tb.shape[1]) return error.BadLoopTensor;
        const rank = ta.shape[0];
        if (rank == 0 or rank > max_rank) return error.BadLoopTensor;
        const scale: f32 = if (self.cfg.lora_alpha > 0) self.cfg.lora_alpha / @as(f32, @floatFromInt(rank)) else 1.0;
        const gate = try self.a.alloc(f32, rank);
        @memset(gate, 1.0);
        if (p_idx) |pi_raw| if (self.cfg.per_pass) {
            const pd = self.file.get(try std.fmt.bufPrint(&buf, "{s}.pass_delta", .{pfx}));
            const rd = self.file.get(try std.fmt.bufPrint(&buf, "{s}.rem_delta", .{pfx}));
            for ([_]?Tensor{ pd, rd }) |delta| {
                if (delta) |table| {
                    if (table.rank != 2 or table.shape[1] != rank or table.shape[0] == 0) return error.BadLoopTensor;
                }
            }
            if (pd != null and rd != null) {
                const ns = pd.?.shape[0];
                const pi = clampSlot(pi_raw, ns, self.cfg.maxSlot());
                const ri = clampSlot(rem_idx, ns, self.cfg.maxSlot());
                if (ri >= rd.?.shape[0]) return error.BadLoopTensor;
                for (gate, 0..) |*g, r| g.* += pd.?.data[pi * rank + r] + rd.?.data[ri * rank + r];
            }
        };
        const out_dim = tb.shape[0];
        const b_eff = try self.a.alloc(f32, out_dim * rank);
        for (0..out_dim) |o| for (0..rank) |r| {
            b_eff[o * rank + r] = tb.data[o * rank + r] * (gate[r] * scale);
        };
        return .{ .a = ta.data, .b_eff = b_eff, .rank = rank, .in_dim = ta.shape[1], .out_dim = out_dim };
    }
};

/// The widths each target's LoRA must have on Flash Next (in, out), checked at fold time.
pub fn targetDims(t: Target) [2]usize {
    return switch (t) {
        .gdn_qkv => .{ 2560, 10240 },
        .gdn_z => .{ 2560, 6144 },
        .gdn_a, .gdn_b => .{ 2560, 48 },
        .gdn_out => .{ 6144, 2560 },
        .qsa_q => .{ 2560, 12288 },
        .qsa_k, .qsa_v => .{ 2560, 512 },
        .qsa_o => .{ 6144, 2560 },
        .moe_gate => .{ 2560, 512 },
        .sh_gate, .sh_up => .{ 2560, 640 },
        .sh_down => .{ 640, 2560 },
    };
}

/// Folds `file` for `passes` (2 .. 8) passes: every (pass, remaining) gate summed in and pre-multiplied once.
pub fn fold(gpa: std.mem.Allocator, file: *const File, cfg: Config, geo: Geometry, passes: usize) !Folded {
    if (passes < 2 or passes > max_passes) return error.BadLoopPasses;
    try cfg.check(geo);
    var f: Folded = .{ .arena = .init(gpa), .cfg = cfg, .geo = geo, .passes = passes, .entry = undefined, .mixers = &.{}, .core = &.{}, .coda = &.{} };
    errdefer f.arena.deinit();
    const a = f.arena.allocator();
    const fo: Folder = .{ .a = a, .file = file, .cfg = cfg };
    const wide = geo.wide();
    const extra = passes - 1;
    const core_len = cfg.coreLen();

    // HCWorkspaceEntry
    {
        const ns = try fo.req("workspace_entry.norm_s.weight");
        const na = try fo.req("workspace_entry.norm_a.weight");
        const ea = try fo.req("workspace_entry.entry_a");
        const eb = try fo.req("workspace_entry.entry_b");
        const gsb = try fo.req("workspace_entry.g_state_base");
        const gmb = try fo.req("workspace_entry.g_mix_base");
        if (!ns.is1(wide) or !na.is1(wide) or ea.rank != 2 or ea.shape[1] != 2 * wide or !eb.is2(wide, ea.shape[0]) or !gsb.is1(wide) or !gmb.is1(wide)) return error.BadLoopTensor;
        if (ea.shape[0] == 0 or ea.shape[0] > max_rank) return error.BadLoopTensor;
        const gs = try a.alloc([]const f32, extra);
        const gm = try a.alloc([]const f32, extra);
        for (1..passes) |p| {
            const g = try fo.conditioned(gsb, file.get("workspace_entry.g_state_pass"), file.get("workspace_entry.g_state_rem"), wide, p - 1, passes - 1 - p);
            for (g) |*v| v.* = std.math.tanh(v.*);
            gs[p - 1] = g;
            gm[p - 1] = try fo.conditioned(gmb, file.get("workspace_entry.g_mix_pass"), file.get("workspace_entry.g_mix_rem"), wide, p - 1, passes - 1 - p);
        }
        f.entry = .{ .norm_s = ns.data, .norm_a = na.data, .a = ea.data, .b = eb.data, .rank = ea.shape[0], .gs = gs, .gm = gm };
    }

    // HCCrossPassMixer, one a core step
    const mixers = try a.alloc(Mixer, core_len);
    var buf: [256]u8 = undefined;
    for (mixers, 0..) |*m, i| {
        const nw = try fo.req(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.norm.weight", .{i}));
        const ma = try fo.req(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.mix_a", .{i}));
        const mb = try fo.req(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.mix_b", .{i}));
        const gm = try fo.req(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.gamma", .{i}));
        const dk = try fo.req(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.delta_kappa", .{i}));
        if (!nw.is1(wide) or ma.rank != 2 or ma.shape[1] != wide or !mb.is2(wide, ma.shape[0]) or !gm.is1(wide) or !dk.is1(wide)) return error.BadLoopTensor;
        if (ma.shape[0] == 0 or ma.shape[0] > max_rank) return error.BadLoopTensor;
        const gp = file.get(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.gamma_pass", .{i}));
        const gr = file.get(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.gamma_rem", .{i}));
        const dp = file.get(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.dkappa_pass", .{i}));
        const dr = file.get(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.dkappa_rem", .{i}));
        const g = try a.alloc([]const f32, extra);
        const d = try a.alloc([]const f32, extra);
        for (1..passes) |p| {
            g[p - 1] = try fo.conditioned(gm, gp, gr, wide, p - 1, passes - 1 - p);
            d[p - 1] = try fo.conditioned(dk, dp, dr, wide, p - 1, passes - 1 - p);
        }
        m.* = .{ .norm = nw.data, .a = ma.data, .b = mb.data, .rank = ma.shape[0], .g = g, .dk = d };
    }
    f.mixers = mixers;

    // per-pass core LoRAs
    const core = try a.alloc(?Lora, extra * core_len * Target.count);
    for (1..passes) |p| for (0..core_len) |i| inline for (0..Target.count) |ti| {
        const t: Target = @fromBackingInt(@intCast(ti));
        const pfx = try std.fmt.bufPrint(&buf, "core_steps.{d}.layer.{s}", .{ i, t.suffix() });
        var pbuf: [256]u8 = undefined;
        @memcpy(pbuf[0..pfx.len], pfx);
        const got = try fo.lora(pbuf[0..pfx.len], p - 1, passes - 1 - p);
        if (got) |l| {
            try checkLora(l, t, geo, cfg.core_start + i);
            f.hooks += 1;
        }
        core[((p - 1) * core_len + i) * Target.count + ti] = got;
    };
    f.core = core;

    // coda LoRAs: the layers after the core, pass 0, no pass gate
    const n_coda = @min(cfg.coda_lora_layers, geo.layers - cfg.core_end);
    f.cfg.coda_lora_layers = n_coda;
    const coda = try a.alloc(?Lora, n_coda * Target.count);
    for (0..n_coda) |j| inline for (0..Target.count) |ti| {
        const t: Target = @fromBackingInt(@intCast(ti));
        const pfx = try std.fmt.bufPrint(&buf, "coda.{d}.{s}", .{ j, t.suffix() });
        var pbuf: [256]u8 = undefined;
        @memcpy(pbuf[0..pfx.len], pfx);
        const got = try fo.lora(pbuf[0..pfx.len], null, 0);
        if (got) |l| {
            try checkLora(l, t, geo, cfg.core_end + j);
            f.hooks += 1;
        }
        coda[j * Target.count + ti] = got;
    };
    f.coda = coda;

    var it = file.map.keyIterator();
    while (it.next()) |k| if (std.mem.startsWith(u8, k.*, "dflash_bridges.")) {
        f.unread += 1;
    };
    return f;
}

fn checkLora(l: Lora, t: Target, geo: Geometry, layer: usize) !void {
    const want = targetDims(t);
    const attn_target = switch (t) {
        .qsa_q, .qsa_k, .qsa_v, .qsa_o => true,
        .gdn_qkv, .gdn_z, .gdn_a, .gdn_b, .gdn_out => false,
        else => null,
    };
    if (attn_target) |at| if (at != geo.isAttn(layer)) {
        std.log.err("loop adapter: {s} on layer {d}, which is {s}", .{ t.suffix(), layer, if (geo.isAttn(layer)) "full attention" else "DeltaNet" });
        return error.BadLoopTensor;
    };
    if (geo.hidden == 2560 and (l.in_dim != want[0] or l.out_dim != want[1])) {
        std.log.err("loop adapter: {s} on layer {d} is [{d} -> {d}], expected [{d} -> {d}]", .{ t.suffix(), layer, l.in_dim, l.out_dim, want[0], want[1] });
        return error.BadLoopTensor;
    }
}

// ---- the looped layer order ----------------------------------------------------------------------------------------

/// One step of the looped order: a base layer on a pass, and what the adapter does just before it reads the streams.
pub const Step = struct {
    layer: u16,
    pass: u8 = 0,
    /// 0 .. core_len - 1 on an extra pass; null otherwise.
    core_step: ?u8 = null,
    /// Before the step: copy the (materialized) streams to the anchor (the prelude's output; pass 0, core_start).
    save_anchor: bool = false,
    /// Before the step: copy the streams to m_prev (the previous pass's output; each extra pass's first step).
    save_mprev: bool = false,
    /// Before the step, after save_mprev: streams = HCWorkspaceEntry(anchor, m_prev) (an extra pass's first step).
    entry: bool = false,
    /// Before the step: streams = HCCrossPassMixer[core_step](streams, m_prev) (every extra pass step).
    mixer: bool = false,
    /// Before the step (the coda's first): streams = LoopCD-Hidden(streams, m_prev), m_prev the last pass's input.
    loop_cd: bool = false,
    /// Before the step (pass 1's first, beside save_mprev): copy the streams, pass 0's output m_0, to LoopCD's own scratch.
    /// Only with loop_cd_ref "first": the reference is then kept apart because m_prev moves on with every pass.
    save_m0: bool = false,

    /// The step reads materialized streams: the pending MoE write-back is applied before anything else.
    pub fn materialize(s: Step) bool {
        return s.save_anchor or s.save_mprev or s.entry or s.mixer or s.loop_cd or s.save_m0;
    }
};

/// [0, core_end) on pass 0, [core_start, core_end) on passes 1 .. T - 1, then the coda; T = 1 is the stock order.
pub fn schedule(gpa: std.mem.Allocator, cfg: Config, layers: usize, passes: usize) ![]Step {
    var out: std.ArrayList(Step) = .empty;
    errdefer out.deinit(gpa);
    if (passes <= 1) {
        for (0..layers) |l| try out.append(gpa, .{ .layer = @intCast(l) });
        return out.toOwnedSlice(gpa);
    }
    for (0..cfg.core_end) |l| try out.append(gpa, .{ .layer = @intCast(l), .save_anchor = l == cfg.core_start });
    for (1..passes) |p| for (0..cfg.coreLen()) |i| {
        try out.append(gpa, .{ .layer = @intCast(cfg.core_start + i), .pass = @intCast(p), .core_step = @intCast(i), .save_mprev = i == 0, .entry = i == 0, .mixer = true, .save_m0 = p == 1 and i == 0 and cfg.cdOn(passes) and cfg.cd_ref_first });
    };
    for (cfg.core_end..layers) |l| try out.append(gpa, .{ .layer = @intCast(l), .loop_cd = l == cfg.core_end and cfg.cdOn(passes) });
    return out.toOwnedSlice(gpa);
}

/// Extra DeltaNet and attention state slots a sequence holds for passes 1 .. T - 1.
pub fn extraSlots(cfg: Config, geo: Geometry, passes: usize) struct { linear: usize, attn: usize } {
    var lin: usize = 0;
    var att: usize = 0;
    for (cfg.core_start..cfg.core_end) |l| {
        if (geo.isAttn(l)) att += 1 else lin += 1;
    }
    const e = if (passes > 1) passes - 1 else 0;
    return .{ .linear = lin * e, .attn = att * e };
}

/// A DeltaNet slot past the sequence's base ones: the extra pass (1 ..) and the core layer it holds.
pub const LinearSlot = struct { pass: usize, layer: usize };

/// The extra DeltaNet slots in a sequence's order (pass-major, core layers ascending): slot j is out[j].
pub fn extraLinear(out: []LinearSlot, cfg: Config, geo: Geometry, passes: usize) !usize {
    var j: usize = 0;
    for (1..@max(passes, 1)) |p| for (cfg.core_start..cfg.core_end) |layer| {
        if (geo.isAttn(layer)) continue;
        if (j >= out.len) return error.LoopAdapterSlots;
        out[j] = .{ .pass = p, .layer = layer };
        j += 1;
    };
    return j;
}

// ---- CPU reference of the adapter's math (fp32), what the kernels are checked against --------------------------
