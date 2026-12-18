//! SoloSpec PEFT LoRA adapter, optional tree-head config, and drafter folder auto-detection.
const std = @import("std");
const Io = std.Io;
const pattern = @import("pattern.zig");

pub const adapter_config_file = "adapter_config.json";
pub const adapter_weights_file = "adapter_model.safetensors";
pub const tree_head_dir = "litetree";
pub const tree_head_config_file = "config.json";
pub const tree_head_weights_file = "head.safetensors";
pub const max_config_bytes: usize = 4 << 20;
pub const max_block_depth: u32 = 63;
pub const max_top_k: u32 = 64;

/// Target projection slot matched from PEFT LoRA tensor names.
pub const TargetSlot = enum {
    attn_q,
    attn_k,
    attn_v,
    attn_o,
    linear_out,
    mlp_gate,
    mlp_up,
    mlp_down,

    pub fn suffix(self: TargetSlot) []const u8 {
        return switch (self) {
            .attn_q => "q_proj",
            .attn_k => "k_proj",
            .attn_v => "v_proj",
            .attn_o => "o_proj",
            .linear_out => "out_proj",
            .mlp_gate => "gate_proj",
            .mlp_up => "up_proj",
            .mlp_down => "down_proj",
        };
    }

    pub fn isOutputProjection(self: TargetSlot) bool {
        return self == .attn_o or self == .linear_out;
    }
};

pub const LoraSide = enum { a, b };

pub const ParsedTensorName = struct {
    layer: usize,
    slot: TargetSlot,
    side: LoraSide,
    full_module: []const u8,
};

/// Parsed PEFT LoRA adapter configuration for SoloSpec.
pub const AdapterConfig = struct {
    rank: usize,
    alpha: f64,
    scale: f64,
    use_rslora: bool = false,
    base_model: ?[]const u8 = null,
    target_modules: []const []const u8 = &.{},
    target_pattern: ?[]const u8 = null,

    pub fn validate(self: AdapterConfig) !void {
        if (self.rank == 0 or self.rank > 4096) return error.InvalidAdapterRank;
        if (!std.math.isFinite(self.alpha) or self.alpha < 0) return error.InvalidAdapterAlpha;
        const rf: f64 = @floatFromInt(self.rank);
        const want = if (self.use_rslora) self.alpha / @sqrt(rf) else self.alpha / rf;
        if (!std.math.isFinite(self.scale) or @abs(self.scale - want) > 1e-12 * @max(1.0, @abs(want))) {
            return error.InvalidAdapterAlpha;
        }
        if (self.target_modules.len == 0 and self.target_pattern == null) return error.MissingTargetModules;
        for (self.target_modules, 0..) |m, i| {
            if (m.len == 0 or std.mem.eql(u8, m, "all-linear")) return error.UnsupportedTargetModules;
            for (self.target_modules[0..i]) |other| {
                if (std.mem.eql(u8, m, other)) return error.InvalidTargetModules;
            }
        }
        if (self.target_pattern) |pat| {
            if (pat.len == 0) return error.InvalidTargetModules;
            try pattern.validate(pat);
        }
    }

    /// Match a parsed full module path against list suffixes or validated PEFT target regex.
    pub fn admitsModule(self: AdapterConfig, full_module: []const u8) !bool {
        if (full_module.len == 0) return false;
        if (self.target_modules.len > 0) {
            for (self.target_modules) |m| {
                if (std.mem.eql(u8, full_module, m)) return true;
                if (full_module.len > m.len and std.mem.endsWith(u8, full_module, m) and full_module[full_module.len - m.len - 1] == '.') {
                    return true;
                }
            }
            return false;
        }
        const pat = self.target_pattern orelse return false;
        return pattern.match(pat, full_module);
    }
};

/// Optional learned tree-head configuration from litetree/config.json.
pub const TreeHeadConfig = struct {
    k: u32,
    d_embed: u32,
    d_h: u32,
    depth: u32,
    hid: u32,
    m_h: u32,
    r: u32,
    drop: f32 = 0.0,
    drop_h: f32 = 0.0,

    pub fn validate(self: TreeHeadConfig) !void {
        if (self.k == 0 or self.k > max_top_k) return error.InvalidTreeHeadConfig;
        if (self.d_embed == 0 or self.d_h == 0) return error.InvalidTreeHeadConfig;
        if (self.depth == 0 or self.depth > max_block_depth) return error.InvalidTreeHeadConfig;
        if (self.hid == 0 or self.m_h == 0 or self.r == 0) return error.InvalidTreeHeadConfig;
        if (!std.math.isFinite(self.drop) or self.drop < 0.0 or self.drop >= 1.0) return error.InvalidTreeHeadConfig;
        if (!std.math.isFinite(self.drop_h) or self.drop_h < 0.0 or self.drop_h >= 1.0) return error.InvalidTreeHeadConfig;
    }

    /// Expected MLP input width for the 17-tensor tree head layout.
    pub fn mlpIn(self: TreeHeadConfig) usize {
        return @as(usize, self.m_h) + 5 * @as(usize, self.k) + 15;
    }

    pub fn mlpOut(self: TreeHeadConfig) usize {
        return @as(usize, self.k) + 2;
    }

    pub fn qWidth(self: TreeHeadConfig) usize {
        return 2 * @as(usize, self.k) + 2;
    }
};

pub const DrafterFormat = enum {
    solospec,
    dflash,
    dspine,
    mtp,
    published,
    unknown,
    ambiguous,
};

pub const FolderProbe = struct {
    format: DrafterFormat,
    has_tree_head: bool = false,
};

/// Parse adapter_config.json into arena-owned AdapterConfig.
pub fn parseAdapterConfig(arena: std.mem.Allocator, text: []const u8) !AdapterConfig {
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{ .allocate = .alloc_always }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAdapterConfig,
    };
    if (parsed != .object) return error.InvalidAdapterConfig;
    const o = parsed.object;
    const peft = o.get("peft_type") orelse return error.UnsupportedAdapterType;
    if (peft != .string or !std.mem.eql(u8, peft.string, "LORA")) return error.UnsupportedAdapterType;
    if (boolFlag(o, "use_dora") or boolFlag(o, "fan_in_fan_out") or boolFlag(o, "lora_bias")) {
        return error.UnsupportedLoraVariant;
    }
    if (nonEmptyField(o, "rank_pattern") or nonEmptyField(o, "alpha_pattern") or nonEmptyField(o, "modules_to_save")) {
        return error.UnsupportedLoraVariant;
    }
    if (o.get("bias")) |bias| {
        if (bias != .string or !std.mem.eql(u8, bias.string, "none")) return error.UnsupportedLoraVariant;
    }
    const rank_f = jsonNumber(o.get("r")) orelse return error.InvalidAdapterRank;
    if (!std.math.isFinite(rank_f) or rank_f < 1.0 or rank_f > 4096.0 or rank_f != @floor(rank_f)) {
        return error.InvalidAdapterRank;
    }
    const rank: usize = @intFromFloat(rank_f);
    const alpha = jsonNumber(o.get("lora_alpha")) orelse return error.InvalidAdapterAlpha;
    if (!std.math.isFinite(alpha) or alpha < 0.0) return error.InvalidAdapterAlpha;
    const use_rslora = boolFlag(o, "use_rslora");
    const scale = if (use_rslora) alpha / @sqrt(rank_f) else alpha / rank_f;
    var base_model: ?[]const u8 = null;
    if (o.get("base_model_name_or_path")) |bm| {
        if (bm == .string and bm.string.len > 0) base_model = bm.string;
    }
    var target_modules: []const []const u8 = &.{};
    var target_pattern: ?[]const u8 = null;
    const tm = o.get("target_modules") orelse return error.MissingTargetModules;
    switch (tm) {
        .array => |arr| {
            const list = try arena.alloc([]const u8, arr.items.len);
            for (arr.items, list) |item, *dst| {
                if (item != .string) return error.InvalidTargetModules;
                dst.* = item.string;
            }
            target_modules = list;
        },
        .string => |pat| {
            target_pattern = pat;
        },
        else => return error.InvalidTargetModules,
    }
    const cfg: AdapterConfig = .{
        .rank = rank,
        .alpha = alpha,
        .scale = scale,
        .use_rslora = use_rslora,
        .base_model = base_model,
        .target_modules = target_modules,
        .target_pattern = target_pattern,
    };
    try cfg.validate();
    return cfg;
}

/// Parse litetree/config.json into a validated TreeHeadConfig.
pub fn parseTreeHeadConfig(gpa: std.mem.Allocator, text: []const u8) !TreeHeadConfig {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidTreeHeadConfig,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidTreeHeadConfig;
    const o = parsed.value.object;
    const cfg: TreeHeadConfig = .{
        .k = try jsonU32(o, "K"),
        .d_embed = try jsonU32(o, "d_embed"),
        .d_h = try jsonU32(o, "d_h"),
        .depth = try jsonU32(o, "depth"),
        .hid = try jsonU32(o, "hid"),
        .m_h = try jsonU32(o, "m_h"),
        .r = try jsonU32(o, "r"),
        .drop = if (o.get("drop")) |v| @floatCast(jsonNumber(v) orelse return error.InvalidTreeHeadConfig) else 0.0,
        .drop_h = if (o.get("drop_h")) |v| @floatCast(jsonNumber(v) orelse return error.InvalidTreeHeadConfig) else 0.0,
    };
    try cfg.validate();
    return cfg;
}

/// Parse a PEFT LoRA safetensors tensor key into layer index, projection slot, factor side, and full module path.
pub fn parseTensorName(name: []const u8) ?ParsedTensorName {
    const side: LoraSide, const stem: []const u8 = if (std.mem.endsWith(u8, name, ".lora_A.weight"))
        .{ .a, name[0 .. name.len - ".lora_A.weight".len] }
    else if (std.mem.endsWith(u8, name, ".lora_B.weight"))
        .{ .b, name[0 .. name.len - ".lora_B.weight".len] }
    else
        return null;
    const full_module = stripPeftPrefix(stem);
    const marker = ".layers.";
    const rest = if (std.mem.indexOf(u8, full_module, marker)) |pos|
        full_module[pos + marker.len ..]
    else if (std.mem.startsWith(u8, full_module, "layers."))
        full_module["layers.".len..]
    else
        return null;
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    const slot: TargetSlot = if (std.mem.eql(u8, tail, "self_attn.q_proj"))
        .attn_q
    else if (std.mem.eql(u8, tail, "self_attn.k_proj"))
        .attn_k
    else if (std.mem.eql(u8, tail, "self_attn.v_proj"))
        .attn_v
    else if (std.mem.eql(u8, tail, "self_attn.o_proj"))
        .attn_o
    else if (std.mem.eql(u8, tail, "linear_attn.out_proj"))
        .linear_out
    else if (std.mem.eql(u8, tail, "mlp.gate_proj"))
        .mlp_gate
    else if (std.mem.eql(u8, tail, "mlp.up_proj"))
        .mlp_up
    else if (std.mem.eql(u8, tail, "mlp.down_proj"))
        .mlp_down
    else
        return null;
    return .{ .layer = layer, .slot = slot, .side = side, .full_module = full_module };
}

fn stripPeftPrefix(stem: []const u8) []const u8 {
    if (std.mem.startsWith(u8, stem, "base_model.model.")) return stem["base_model.model.".len..];
    if (std.mem.startsWith(u8, stem, "base_model.")) return stem["base_model.".len..];
    return stem;
}

/// Classify `dir` for SoloSpec; return false immediately when no SoloSpec adapter is present.
pub fn detect(gpa: std.mem.Allocator, io: Io, dir: []const u8) !bool {
    if (!try hasSoloSpecFiles(gpa, io, dir)) return false;
    const has_dflash, const has_dspine, const has_published = try probeConfigJson(gpa, io, dir);
    const has_mtp = try hasMtpFiles(gpa, io, dir);
    if (has_dflash or has_dspine or has_published or has_mtp) return error.AmbiguousDrafterFormat;
    return true;
}

/// Classify a --drafter directory alongside DFlash2, DSpine, Published, and MTP formats without ambiguity.
pub fn inspectDir(gpa: std.mem.Allocator, io: Io, dir: []const u8) !FolderProbe {
    const has_solospec = try hasSoloSpecFiles(gpa, io, dir);
    const has_tree = if (has_solospec) try hasTreeHeadFiles(gpa, io, dir) else false;
    const has_dflash, const has_dspine, const has_published = try probeConfigJson(gpa, io, dir);
    const has_mtp = try hasMtpFiles(gpa, io, dir);
    var hits: u32 = 0;
    var chosen: DrafterFormat = .unknown;
    if (has_solospec) {
        hits += 1;
        chosen = .solospec;
    }
    if (has_dflash) {
        hits += 1;
        chosen = .dflash;
    }
    if (has_dspine) {
        hits += 1;
        chosen = .dspine;
    }
    if (has_published) {
        hits += 1;
        chosen = .published;
    }
    if (has_mtp) {
        hits += 1;
        chosen = .mtp;
    }
    if (hits > 1) return .{ .format = .ambiguous, .has_tree_head = false };
    return .{ .format = chosen, .has_tree_head = chosen == .solospec and has_tree };
}

fn hasSoloSpecFiles(gpa: std.mem.Allocator, io: Io, dir: []const u8) !bool {
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, adapter_config_file });
    defer gpa.free(cfg_path);
    const bytes = Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(max_config_bytes)) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    };
    defer gpa.free(bytes);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    _ = parseAdapterConfig(arena.allocator(), bytes) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    const w_path = try std.fs.path.join(gpa, &.{ dir, adapter_weights_file });
    defer gpa.free(w_path);
    _ = Io.Dir.cwd().statFile(io, w_path, .{}) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    };
    return true;
}

pub fn hasTreeHeadFiles(gpa: std.mem.Allocator, io: Io, dir: []const u8) !bool {
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, tree_head_dir, tree_head_config_file });
    defer gpa.free(cfg_path);
    _ = Io.Dir.cwd().statFile(io, cfg_path, .{}) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    };
    const w_path = try std.fs.path.join(gpa, &.{ dir, tree_head_dir, tree_head_weights_file });
    defer gpa.free(w_path);
    _ = Io.Dir.cwd().statFile(io, w_path, .{}) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    };
    return true;
}

fn hasMtpFiles(gpa: std.mem.Allocator, io: Io, dir: []const u8) !bool {
    const root_mtp = try std.fs.path.join(gpa, &.{ dir, "mtp.safetensors" });
    defer gpa.free(root_mtp);
    if (Io.Dir.cwd().statFile(io, root_mtp, .{})) |_| return true else |err| switch (err) {
        error.FileNotFound, error.NotDir => {},
        else => return err,
    }
    const sub_mtp = try std.fs.path.join(gpa, &.{ dir, "mtp", "head.safetensors" });
    defer gpa.free(sub_mtp);
    if (Io.Dir.cwd().statFile(io, sub_mtp, .{})) |_| return true else |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    }
}

fn probeConfigJson(gpa: std.mem.Allocator, io: Io, dir: []const u8) !struct { bool, bool, bool } {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_config_bytes)) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return .{ false, false, false },
        else => return err,
    };
    defer gpa.free(bytes);
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ false, false, false },
    };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ false, false, false };
    const o = parsed.value.object;
    const is_dspine = o.get("dspine") != null or o.get("dspine_config") != null or
        (if (o.get("model_type")) |mt| mt == .string and std.mem.eql(u8, mt.string, "dspine") else false);
    const is_dflash = !is_dspine and o.get("dflash_config") != null;
    const is_pub = !is_dspine and !is_dflash and ((if (o.get("format")) |f|
        f == .string and std.mem.eql(u8, f.string, "tensorfold.drafter")
    else
        false) or o.get("draft_vocab_size") != null or o.get("num_draft_layers") != null);
    return .{ is_dflash, is_dspine, is_pub };
}

fn boolFlag(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v == .bool and v.bool;
}

fn nonEmptyField(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return false;
    return switch (v) {
        .null => false,
        .array => |a| a.items.len > 0,
        .object => |m| m.count() > 0,
        else => true,
    };
}

fn jsonNumber(v_opt: ?std.json.Value) ?f64 {
    const v = v_opt orelse return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn jsonU32(o: std.json.ObjectMap, key: []const u8) !u32 {
    const f = jsonNumber(o.get(key)) orelse return error.InvalidTreeHeadConfig;
    if (!std.math.isFinite(f) or f < 1.0 or f > @as(f64, std.math.maxInt(u32)) or f != @floor(f)) {
        return error.InvalidTreeHeadConfig;
    }
    return @intFromFloat(f);
}
