//! Sidecar auto-discovery, safetensors validation and contiguous FP32 pre-folding for Loop4-HC v3.0.
const std = @import("std");
const st = @import("core").safetensors;
const loop_cfg = @import("loop4hc_config.zig");
const loop_adp = @import("loop4hc_adapter.zig");

pub const max_extra_slots = loop_cfg.max_trained_passes_limit - 1;
pub const Error = error{ LoopSidecarMissing, LoopSidecarMismatch, BadLoopSidecar };
pub const Range = struct { offset: usize = 0, bytes: usize = 0 };
pub const PassLayout = struct { q_emb: Range = .{}, slot_bias: Range = .{}, g_a: Range = .{}, g_b: Range = .{} };

pub const EntryLayout = struct {
    q_proj_t: Range = .{},
    k_proj_t: Range = .{},
    norm_s_w1: Range = .{},
    norm_a_w1: Range = .{},
    down_a: Range = .{},
    up_b: Range = .{},
    passes: [max_extra_slots]PassLayout = @splat(.{}),
};

pub const MixerLayout = struct {
    q_proj_t: Range = .{},
    k_proj_t: Range = .{},
    norm_w1: Range = .{},
    down_a: Range = .{},
    up_b: Range = .{},
    passes: [max_extra_slots]PassLayout = @splat(.{}),
};

pub const SlabLayout = struct {
    entry: EntryLayout = .{},
    mixers: [loop_cfg.mixer_count]MixerLayout = @splat(.{}),
    num_passes: usize = 1,
    extra_passes: usize = 0,
    bytes: usize = 0,

    fn reservePasses(end: *usize, a: loop_cfg.Adapter, extra: usize, dst: *[max_extra_slots]PassLayout) !void {
        const hq = try std.math.mul(usize, a.hc_count, a.query_dim);
        const s = a.streamDim();
        for (0..extra) |p_idx| {
            dst[p_idx] = .{
                .q_emb = try reserve(end, hq),
                .slot_bias = try reserve(end, try std.math.mul(usize, p_idx + 2, a.hc_count)),
                .g_a = try reserve(end, s),
                .g_b = try reserve(end, s),
            };
        }
    }

    pub fn init(a: loop_cfg.Adapter, num_passes: usize) !SlabLayout {
        const t = try loop_cfg.passes(a, num_passes);
        if (t < 2) return error.BadLoopCount;
        const extra = t - 1;
        const s = a.streamDim();
        const sq = try std.math.mul(usize, s, a.query_dim);
        var out: SlabLayout = .{ .num_passes = t, .extra_passes = extra };
        out.entry.q_proj_t = try reserve(&out.bytes, sq);
        out.entry.k_proj_t = try reserve(&out.bytes, sq);
        out.entry.norm_s_w1 = try reserve(&out.bytes, s);
        out.entry.norm_a_w1 = try reserve(&out.bytes, s);
        out.entry.down_a = try reserve(&out.bytes, try std.math.mul(usize, a.entry_rank, try std.math.mul(usize, 2, s)));
        out.entry.up_b = try reserve(&out.bytes, try std.math.mul(usize, s, a.entry_rank));
        try reservePasses(&out.bytes, a, extra, &out.entry.passes);
        for (&out.mixers) |*m| {
            m.q_proj_t = try reserve(&out.bytes, sq);
            m.k_proj_t = try reserve(&out.bytes, sq);
            m.norm_w1 = try reserve(&out.bytes, s);
            m.down_a = try reserve(&out.bytes, try std.math.mul(usize, a.mixer_rank, s));
            m.up_b = try reserve(&out.bytes, try std.math.mul(usize, s, a.mixer_rank));
            try reservePasses(&out.bytes, a, extra, &m.passes);
        }
        return out;
    }
};

fn reserve(end: *usize, elems: usize) !Range {
    const bytes = try std.math.mul(usize, elems, @sizeOf(f32));
    const start = (try std.math.add(usize, end.*, 15)) & ~@as(usize, 15);
    end.* = try std.math.add(usize, start, bytes);
    return .{ .offset = start, .bytes = bytes };
}

pub fn deviceBytes(a: loop_cfg.Adapter, num_passes: usize) !usize {
    return (try SlabLayout.init(a, num_passes)).bytes;
}

pub fn updateModeKey(h: *std.crypto.hash.sha2.Sha256, runtime: anytype) void {
    h.update("loop4hc-v3.0\x00");
    const passes: u32 = @intCast(runtime.schedule.num_passes);
    h.update(std.mem.asBytes(&passes));
    const split: u8 = @intFromBool(runtime.adapter.prompt_split);
    h.update(&.{split});
    const omega: u32 = @bitCast(runtime.adapter.loop_cd_omega);
    h.update(std.mem.asBytes(&omega));
    h.update(&runtime.weights.digest);
}

pub const RawEntry = struct {
    q_proj: []const f32,
    k_proj: []const f32,
    q_pass_emb: []const f32,
    q_rem_emb: []const f32,
    anchor_logit_bias: []const f32,
    slot_bias: []const f32,
    norm_s_weight: []const f32,
    norm_a_weight: []const f32,
    entry_a: []const f32,
    entry_b: []const f32,
    g_open_base: []const f32,
    g_open_pass: []const f32,
    g_open_rem: []const f32,
    g_mix_base: []const f32,
    g_mix_pass: []const f32,
    g_mix_rem: []const f32,
};

pub const RawMixer = struct {
    q_proj: []const f32,
    k_proj: []const f32,
    q_pass_emb: []const f32,
    q_rem_emb: []const f32,
    self_logit_bias: []const f32,
    slot_bias: []const f32,
    norm_weight: []const f32,
    mix_a: []const f32,
    mix_b: []const f32,
    g_state_base: []const f32,
    g_state_pass: []const f32,
    g_state_rem: []const f32,
    gamma_base: []const f32,
    gamma_pass: []const f32,
    gamma_rem: []const f32,
};

pub const HostRaw = struct {
    arena: std.heap.ArenaAllocator,
    entry: RawEntry,
    mixers: [loop_cfg.mixer_count]RawMixer,
    precision: loop_adp.Precision,
    digest: loop_adp.Digest,

    pub fn deinit(r: *HostRaw) void {
        r.arena.deinit();
        r.* = undefined;
    }
};

pub const Discovered = struct {
    safetensors_path: []u8,
    adapter: loop_cfg.Adapter,

    pub fn deinit(d: *Discovered, a: std.mem.Allocator) void {
        a.free(d.safetensors_path);
        d.* = undefined;
    }
};

const candidates = [_][]const u8{
    "loop4hc/loop4hc_v3.0_fp32.safetensors",
    "loop4hc/loop4hc_v3.0_bf16.safetensors",
    "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors",
    "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors",
    "loop4hc_v3.0_fp32.safetensors",
    "loop4hc_v3.0_bf16.safetensors",
    "loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors",
    "loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors",
};

fn exists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

fn tryCandidate(a: std.mem.Allocator, io: std.Io, dir: []const u8, rel: []const u8) !?[]u8 {
    if (!st.index.shardName(rel)) return error.BadLoopSidecar;
    const full = try std.fs.path.join(a, &.{ dir, rel });
    if (exists(io, full)) return full;
    a.free(full);
    return null;
}

fn readSidecarJson(a: std.mem.Allocator, io: std.Io, path: []const u8) !?loop_cfg.Adapter {
    if (!exists(io, path)) return null;
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch return error.BadLoopSidecar;
    defer parsed.deinit();
    return try loop_cfg.parseSidecar(parsed.value);
}

fn siblingJson(a: std.mem.Allocator, io: std.Io, st_path: []const u8, dir: []const u8) !?loop_cfg.Adapter {
    if (std.mem.endsWith(u8, st_path, ".safetensors")) {
        const json_path = try std.fmt.allocPrint(a, "{s}.json", .{st_path[0 .. st_path.len - ".safetensors".len]});
        defer a.free(json_path);
        if (try readSidecarJson(a, io, json_path)) |adp| return adp;
    }
    const cfg_path = try std.fs.path.join(a, &.{ dir, "loop4hc/adapter_config.json" });
    defer a.free(cfg_path);
    return try readSidecarJson(a, io, cfg_path);
}

fn compatible(s: loop_cfg.Adapter, b: loop_cfg.Adapter) bool {
    return s.core_start == b.core_start and s.core_end == b.core_end and
        std.mem.eql(usize, &s.mixer_layers, &b.mixer_layers) and
        s.entry_rank == b.entry_rank and s.mixer_rank == b.mixer_rank and s.query_dim == b.query_dim;
}

/// Auto-discover a Loop4-HC v3.0 sidecar in `dir` and resolve its adapter metadata.
pub fn discover(a: std.mem.Allocator, io: std.Io, dir: []const u8, root_json: std.json.ObjectMap) !?Discovered {
    var bundle_adp: ?loop_cfg.Adapter = null;
    var found: ?[]u8 = null;
    errdefer if (found) |p| a.free(p);
    if (root_json.get("loop4hc")) |val| if (val != .null) {
        bundle_adp = try loop_cfg.parseBundleBlock(val);
        if (val == .object) for ([_][]const u8{ "sidecar_fp32", "sidecar_bf16", "sidecar_path" }) |key| {
            if (val.object.get(key)) |sv| if (sv != .null) {
                if (sv != .string or !st.index.shardName(sv.string)) return error.BadLoopSidecar;
                if (found == null) if (try tryCandidate(a, io, dir, sv.string)) |p| {
                    found = p;
                };
            };
        };
    };
    if (found == null) for (candidates) |rel| {
        if (try tryCandidate(a, io, dir, rel)) |p| {
            found = p;
            break;
        }
    };
    const st_path = found orelse return null;
    var adp: loop_cfg.Adapter = .{};
    if (try siblingJson(a, io, st_path, dir)) |s| {
        adp = s;
        if (bundle_adp) |b| {
            if (!compatible(s, b)) return error.LoopSidecarMismatch;
            adp.default_passes = b.default_passes;
            adp.prompt_split = b.prompt_split;
            adp.loop_cd_omega = b.loop_cd_omega;
        }
    } else if (bundle_adp) |b| {
        adp = b;
    }
    return .{ .safetensors_path = st_path, .adapter = adp };
}

fn unpackF32(a: std.mem.Allocator, tensor: st.Tensor) ![]f32 {
    const n = tensor.numel();
    const out = try a.alloc(f32, n);
    switch (tensor.dtype) {
        .f32 => {
            if (tensor.bytes.len != n * 4) return error.WrongAdapterTensor;
            for (out, 0..) |*dst, i| dst.* = @bitCast(std.mem.readInt(u32, tensor.bytes[i * 4 ..][0..4], .little));
        },
        .bf16 => {
            if (tensor.bytes.len != n * 2) return error.WrongAdapterTensor;
            for (out, 0..) |*dst, i| dst.* = @bitCast(@as(u32, std.mem.readInt(u16, tensor.bytes[i * 2 ..][0..2], .little)) << 16);
        },
        else => return error.WrongAdapterTensor,
    }
    try loop_adp.checkFiniteF32(out);
    return out;
}

fn readNamed(a: std.mem.Allocator, file: *const st.File, comptime fmt: []const u8, args: anytype) ![]f32 {
    var buf: [128]u8 = undefined;
    const tensor = file.get(try std.fmt.bufPrint(&buf, fmt, args)) orelse return error.MissingAdapterTensor;
    return unpackF32(a, tensor);
}

/// Open, SHA-256 hash, validate and unpack all 76 Loop4-HC v3.0 tensors into FP32 host memory.
pub fn loadRaw(gpa: std.mem.Allocator, io: std.Io, path: []const u8, adp: loop_cfg.Adapter) !HostRaw {
    var file = try st.File.open(gpa, io, path);
    defer file.close(io);
    const digest = loop_adp.digest(file.map.memory);
    const probe = file.names.get("workspace_entry.entry_a") orelse return error.MissingAdapterTensor;
    const precision: loop_adp.Precision = switch (probe.dtype) {
        .f32 => .fp32,
        .bf16 => .bf16_mixed,
        else => return error.WrongAdapterTensor,
    };
    try loop_adp.check(adp, precision, &file.names);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const entry: RawEntry = .{
        .q_proj = try readNamed(a, &file, "workspace_entry.q_proj", .{}),
        .k_proj = try readNamed(a, &file, "workspace_entry.k_proj", .{}),
        .q_pass_emb = try readNamed(a, &file, "workspace_entry.q_pass_emb", .{}),
        .q_rem_emb = try readNamed(a, &file, "workspace_entry.q_rem_emb", .{}),
        .anchor_logit_bias = try readNamed(a, &file, "workspace_entry.anchor_logit_bias", .{}),
        .slot_bias = try readNamed(a, &file, "workspace_entry.slot_bias", .{}),
        .norm_s_weight = try readNamed(a, &file, "workspace_entry.norm_s.weight", .{}),
        .norm_a_weight = try readNamed(a, &file, "workspace_entry.norm_a.weight", .{}),
        .entry_a = try readNamed(a, &file, "workspace_entry.entry_a", .{}),
        .entry_b = try readNamed(a, &file, "workspace_entry.entry_b", .{}),
        .g_open_base = try readNamed(a, &file, "workspace_entry.g_open_base", .{}),
        .g_open_pass = try readNamed(a, &file, "workspace_entry.g_open_pass", .{}),
        .g_open_rem = try readNamed(a, &file, "workspace_entry.g_open_rem", .{}),
        .g_mix_base = try readNamed(a, &file, "workspace_entry.g_mix_base", .{}),
        .g_mix_pass = try readNamed(a, &file, "workspace_entry.g_mix_pass", .{}),
        .g_mix_rem = try readNamed(a, &file, "workspace_entry.g_mix_rem", .{}),
    };
    var mixers: [loop_cfg.mixer_count]RawMixer = undefined;
    for (adp.mixer_layers, 0..) |lid, m| {
        mixers[m] = .{
            .q_proj = try readNamed(a, &file, "cross_pass_mixers.{d}.q_proj", .{lid}),
            .k_proj = try readNamed(a, &file, "cross_pass_mixers.{d}.k_proj", .{lid}),
            .q_pass_emb = try readNamed(a, &file, "cross_pass_mixers.{d}.q_pass_emb", .{lid}),
            .q_rem_emb = try readNamed(a, &file, "cross_pass_mixers.{d}.q_rem_emb", .{lid}),
            .self_logit_bias = try readNamed(a, &file, "cross_pass_mixers.{d}.self_logit_bias", .{lid}),
            .slot_bias = try readNamed(a, &file, "cross_pass_mixers.{d}.slot_bias", .{lid}),
            .norm_weight = try readNamed(a, &file, "cross_pass_mixers.{d}.norm.weight", .{lid}),
            .mix_a = try readNamed(a, &file, "cross_pass_mixers.{d}.mix_a", .{lid}),
            .mix_b = try readNamed(a, &file, "cross_pass_mixers.{d}.mix_b", .{lid}),
            .g_state_base = try readNamed(a, &file, "cross_pass_mixers.{d}.g_state_base", .{lid}),
            .g_state_pass = try readNamed(a, &file, "cross_pass_mixers.{d}.g_state_pass", .{lid}),
            .g_state_rem = try readNamed(a, &file, "cross_pass_mixers.{d}.g_state_rem", .{lid}),
            .gamma_base = try readNamed(a, &file, "cross_pass_mixers.{d}.gamma_base", .{lid}),
            .gamma_pass = try readNamed(a, &file, "cross_pass_mixers.{d}.gamma_pass", .{lid}),
            .gamma_rem = try readNamed(a, &file, "cross_pass_mixers.{d}.gamma_rem", .{lid}),
        };
    }
    return .{ .arena = arena, .entry = entry, .mixers = mixers, .precision = precision, .digest = digest };
}

fn clampSlot(idx: usize, slots: usize) usize {
    return if (slots == 0) 0 else @min(idx, slots - 1);
}

fn f32Slice(slab: []align(16) u8, r: Range) []f32 {
    const ptr: [*]f32 = @ptrCast(@alignCast(slab[r.offset..].ptr));
    return ptr[0 .. r.bytes / @sizeOf(f32)];
}

fn transposeProj(src: []const f32, dst: []f32, hc: usize, hidden: usize, qdim: usize) void {
    for (0..hc) |h| for (0..hidden) |d| for (0..qdim) |qi| {
        dst[(h * qdim + qi) * hidden + d] = src[(h * hidden + d) * qdim + qi];
    };
}

fn fillPlusOne(src: []const f32, dst: []f32) void {
    @setFloatMode(.strict);
    for (dst, src) |*o, v| o.* = 1.0 + v;
}

const PassInputs = struct {
    q_pass: []const f32,
    q_rem: []const f32,
    slot0_bias: []const f32,
    slot_bias: []const f32,
    ga_base: []const f32,
    ga_pass: []const f32,
    ga_rem: []const f32,
    gb_base: []const f32,
    gb_pass: []const f32,
    gb_rem: []const f32,
};

fn fillPassFold(slab: []align(16) u8, pl: PassLayout, adp: loop_cfg.Adapter, num_passes: usize, p_idx: usize, in: PassInputs) void {
    @setFloatMode(.strict);
    const max_extra = adp.maxExtraPasses();
    const pi = clampSlot(p_idx, max_extra);
    const ri = clampSlot((num_passes - 1) - (p_idx + 1), max_extra);
    const h = adp.hc_count;
    const hq = h * adp.query_dim;
    const s = adp.streamDim();

    const qe = f32Slice(slab, pl.q_emb);
    for (0..hq) |i| qe[i] = in.q_pass[pi * hq + i] + in.q_rem[ri * hq + i];
    const sb = f32Slice(slab, pl.slot_bias);
    for (0..h) |hi| sb[hi] = in.slot0_bias[hi];
    for (1..p_idx + 2) |ci| {
        const src_ci = clampSlot(ci - 1, max_extra);
        for (0..h) |hi| sb[ci * h + hi] = in.slot_bias[src_ci * h + hi];
    }
    const ga = f32Slice(slab, pl.g_a);
    const gb = f32Slice(slab, pl.g_b);
    for (0..s) |i| {
        ga[i] = std.math.tanh(in.ga_base[i] + in.ga_pass[pi * s + i] + in.ga_rem[ri * s + i]);
        gb[i] = std.math.tanh(in.gb_base[i] + in.gb_pass[pi * s + i] + in.gb_rem[ri * s + i]);
    }
}

/// Pre-fold all Loop4-HC weights for `num_passes` into one 16-byte-aligned contiguous FP32 slab.
pub fn fold(a: std.mem.Allocator, adp: loop_cfg.Adapter, num_passes: usize, entry: RawEntry, mixers: []const RawMixer) !struct { layout: SlabLayout, bytes: []align(16) u8 } {
    if (mixers.len != loop_cfg.mixer_count) return error.BadLoopSidecar;
    const layout = try SlabLayout.init(adp, num_passes);
    const buf = try a.alignedAlloc(u8, .@"16", layout.bytes);
    errdefer a.free(buf);
    @memset(buf, 0);

    transposeProj(entry.q_proj, f32Slice(buf, layout.entry.q_proj_t), adp.hc_count, adp.hidden_size, adp.query_dim);
    transposeProj(entry.k_proj, f32Slice(buf, layout.entry.k_proj_t), adp.hc_count, adp.hidden_size, adp.query_dim);
    fillPlusOne(entry.norm_s_weight, f32Slice(buf, layout.entry.norm_s_w1));
    fillPlusOne(entry.norm_a_weight, f32Slice(buf, layout.entry.norm_a_w1));
    @memcpy(f32Slice(buf, layout.entry.down_a), entry.entry_a);
    @memcpy(f32Slice(buf, layout.entry.up_b), entry.entry_b);
    const e_in: PassInputs = .{
        .q_pass = entry.q_pass_emb,
        .q_rem = entry.q_rem_emb,
        .slot0_bias = entry.anchor_logit_bias,
        .slot_bias = entry.slot_bias,
        .ga_base = entry.g_open_base,
        .ga_pass = entry.g_open_pass,
        .ga_rem = entry.g_open_rem,
        .gb_base = entry.g_mix_base,
        .gb_pass = entry.g_mix_pass,
        .gb_rem = entry.g_mix_rem,
    };
    for (0..layout.extra_passes) |p_idx| fillPassFold(buf, layout.entry.passes[p_idx], adp, num_passes, p_idx, e_in);

    for (mixers, layout.mixers) |mx, ml| {
        transposeProj(mx.q_proj, f32Slice(buf, ml.q_proj_t), adp.hc_count, adp.hidden_size, adp.query_dim);
        transposeProj(mx.k_proj, f32Slice(buf, ml.k_proj_t), adp.hc_count, adp.hidden_size, adp.query_dim);
        fillPlusOne(mx.norm_weight, f32Slice(buf, ml.norm_w1));
        @memcpy(f32Slice(buf, ml.down_a), mx.mix_a);
        @memcpy(f32Slice(buf, ml.up_b), mx.mix_b);
        const m_in: PassInputs = .{
            .q_pass = mx.q_pass_emb,
            .q_rem = mx.q_rem_emb,
            .slot0_bias = mx.self_logit_bias,
            .slot_bias = mx.slot_bias,
            .ga_base = mx.g_state_base,
            .ga_pass = mx.g_state_pass,
            .ga_rem = mx.g_state_rem,
            .gb_base = mx.gamma_base,
            .gb_pass = mx.gamma_pass,
            .gb_rem = mx.gamma_rem,
        };
        for (0..layout.extra_passes) |p_idx| fillPassFold(buf, ml.passes[p_idx], adp, num_passes, p_idx, m_in);
    }

    const words: [*]const f32 = @ptrCast(@alignCast(buf.ptr));
    try loop_adp.checkFiniteF32(words[0 .. buf.len / @sizeOf(f32)]);
    return .{ .layout = layout, .bytes = buf };
}

pub fn DeviceWeights(comptime B: type) type {
    return struct {
        const Self = @This();
        buffer: B.Buffer,
        layout: SlabLayout,
        adapter: loop_cfg.Adapter,
        num_passes: usize,
        precision: loop_adp.Precision,
        digest: loop_adp.Digest,

        pub fn fromRaw(a: std.mem.Allocator, b: *B, adp: loop_cfg.Adapter, num_passes: usize, raw: *const HostRaw) !Self {
            const folded = try fold(a, adp, num_passes, raw.entry, &raw.mixers);
            defer a.free(folded.bytes);
            return .{
                .buffer = try b.upload(folded.bytes),
                .layout = folded.layout,
                .adapter = adp,
                .num_passes = num_passes,
                .precision = raw.precision,
                .digest = raw.digest,
            };
        }

        pub fn load(a: std.mem.Allocator, io: std.Io, b: *B, path: []const u8, adp: loop_cfg.Adapter, num_passes: usize) !Self {
            var raw = try loadRaw(a, io, path, adp);
            defer raw.deinit();
            return fromRaw(a, b, adp, num_passes, &raw);
        }

        pub fn deinitDrained(w: *Self, b: *B) void {
            b.release(w.buffer);
            w.* = undefined;
        }
    };
}
