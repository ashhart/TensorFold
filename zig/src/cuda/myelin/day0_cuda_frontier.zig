//! CUDA Day-0 frontier primitives: MLA/DSA, Mamba-2/SSM configs/matchers, multi-stream paged KV, verify hooks.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_streams: u32 = 16;
pub const page_tokens: u32 = 16;
pub const max_verify_rows: u32 = 16;

/// DeepSeek Sparse Attention (DSA) indexer geometry attached to a CUDA Day-0 MLA layer.
pub const DsaConfig = struct {
    index_n_heads: u32,
    index_head_dim: u32,
    index_topk: u32,

    pub fn validate(d: DsaConfig) !void {
        if (d.index_n_heads == 0 or d.index_n_heads > 128) return error.InvalidDsaConfig;
        if (d.index_head_dim < 16 or d.index_head_dim > 256 or d.index_head_dim % 2 != 0) return error.InvalidDsaConfig;
        if (d.index_topk == 0 or d.index_topk > 65536) return error.InvalidDsaConfig;
    }
};

/// Multi-Head Latent Attention (MLA) geometry with optional DSA top-K sparse indexing.
pub const MlaConfig = struct {
    kv_lora_rank: u32,
    q_lora_rank: u32 = 0,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    dsa: ?DsaConfig = null,

    pub fn qkHeadDim(m: MlaConfig) u32 {
        return m.qk_nope_head_dim + m.qk_rope_head_dim;
    }

    pub fn kvLatentDim(m: MlaConfig) u32 {
        return m.kv_lora_rank + m.qk_rope_head_dim;
    }

    pub fn validate(m: MlaConfig) !void {
        if (m.kv_lora_rank == 0 or m.kv_lora_rank > 2048) return error.InvalidMlaConfig;
        if (m.q_lora_rank > 4096) return error.InvalidMlaConfig;
        if (m.qk_nope_head_dim == 0 or m.qk_nope_head_dim > 256) return error.InvalidMlaConfig;
        if (m.qk_rope_head_dim < 2 or m.qk_rope_head_dim > 128 or m.qk_rope_head_dim % 2 != 0) return error.InvalidMlaConfig;
        if (m.qkHeadDim() > 256 or m.v_head_dim == 0 or m.v_head_dim > 256) return error.InvalidMlaConfig;
        if (m.dsa) |d| try d.validate();
    }
};

/// Mamba-2 / structured state-space duality (SSM) geometry for CUDA Day-0.
pub const SsmConfig = struct {
    state_size: u32,
    num_heads: u32,
    head_dim: u32,
    conv_kernel: u32 = 4,
    n_groups: u32 = 1,
    expand: u32 = 2,

    pub fn innerDim(s: SsmConfig) usize {
        return @as(usize, s.num_heads) * s.head_dim;
    }

    pub fn convDim(s: SsmConfig) usize {
        return s.innerDim() + 2 * @as(usize, s.n_groups) * s.state_size;
    }

    pub fn inProjDim(s: SsmConfig) usize {
        return 2 * s.innerDim() + 2 * @as(usize, s.n_groups) * s.state_size + s.num_heads;
    }

    pub fn validate(s: SsmConfig) !void {
        if (s.state_size == 0 or s.state_size > 256) return error.InvalidSsmConfig;
        if (s.num_heads == 0 or s.num_heads > 256) return error.InvalidSsmConfig;
        if (s.head_dim == 0 or s.head_dim > 256) return error.InvalidSsmConfig;
        if (s.conv_kernel < 2 or s.conv_kernel > 8) return error.InvalidSsmConfig;
        if (s.n_groups == 0 or s.n_groups > 64 or s.num_heads % s.n_groups != 0) return error.InvalidSsmConfig;
        if (s.expand == 0 or s.expand > 8) return error.InvalidSsmConfig;
    }
};

fn hasVal(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v != .null;
}

fn needU32(a: Allocator, o: std.json.ObjectMap, key: []const u8, why: *[]const u8) !?u32 {
    const v = o.get(key) orelse {
        why.* = try std.fmt.allocPrint(a, "config.json has no {s}, and Day-0 CUDA assumes no default", .{key});
        return null;
    };
    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) {
        why.* = try std.fmt.allocPrint(a, "Day-0 CUDA implements {s} a positive integer only", .{key});
        return null;
    }
    return @intCast(v.integer);
}

fn stripPrefix(s: []const u8, p: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, s, p)) s[p.len..] else null;
}

/// Parses optional MLA + DSA fields in `config.json`, failing closed on out-of-spec dims.
pub fn parseMla(a: Allocator, tc: std.json.ObjectMap, why: *[]const u8) !?MlaConfig {
    why.* = "";
    const has_mla = hasVal(tc, "kv_lora_rank") or hasVal(tc, "q_lora_rank") or
        hasVal(tc, "qk_nope_head_dim") or hasVal(tc, "qk_rope_head_dim");
    if (!has_mla) return null;

    const kv_rank = try needU32(a, tc, "kv_lora_rank", why) orelse return null;
    const q_rank: u32 = if (hasVal(tc, "q_lora_rank"))
        try needU32(a, tc, "q_lora_rank", why) orelse return null
    else
        0;
    const qk_nope = try needU32(a, tc, "qk_nope_head_dim", why) orelse return null;
    const qk_rope = try needU32(a, tc, "qk_rope_head_dim", why) orelse return null;
    const v_dim: u32 = if (hasVal(tc, "v_head_dim"))
        try needU32(a, tc, "v_head_dim", why) orelse return null
    else
        qk_nope;

    var dsa: ?DsaConfig = null;
    const ih_key: ?[]const u8 = if (hasVal(tc, "index_n_heads"))
        "index_n_heads"
    else if (hasVal(tc, "indexer_heads"))
        "indexer_heads"
    else
        null;
    if (ih_key) |ik| {
        const inh = try needU32(a, tc, ik, why) orelse return null;
        const ihd = try needU32(a, tc, "index_head_dim", why) orelse return null;
        const itk = try needU32(a, tc, "index_topk", why) orelse return null;
        dsa = .{ .index_n_heads = inh, .index_head_dim = ihd, .index_topk = itk };
    }
    const out: MlaConfig = .{
        .kv_lora_rank = kv_rank,
        .q_lora_rank = q_rank,
        .qk_nope_head_dim = qk_nope,
        .qk_rope_head_dim = qk_rope,
        .v_head_dim = v_dim,
        .dsa = dsa,
    };
    out.validate() catch {
        why.* = try std.fmt.allocPrint(a, "Day-0 CUDA MLA/DSA dims out of bounds (kv_lora_rank {d})", .{kv_rank});
        return null;
    };
    return out;
}

/// Parses optional Mamba-2 / SSM fields in `config.json`, failing closed on out-of-spec dims.
pub fn parseSsm(a: Allocator, tc: std.json.ObjectMap, hidden: u32, why: *[]const u8) !?SsmConfig {
    why.* = "";
    const ss_key: ?[]const u8 = if (hasVal(tc, "ssm_state_size"))
        "ssm_state_size"
    else if (hasVal(tc, "mamba_d_state"))
        "mamba_d_state"
    else if (hasVal(tc, "state_size"))
        "state_size"
    else
        null;
    const has_ssm = ss_key != null or hasVal(tc, "mamba_num_heads");
    if (!has_ssm) return null;

    const sk = ss_key orelse {
        why.* = "config.json has no ssm_state_size, and Day-0 CUDA assumes no default";
        return null;
    };
    const state_sz = try needU32(a, tc, sk, why) orelse return null;
    const nh = try needU32(a, tc, "mamba_num_heads", why) orelse return null;
    const expand: u32 = if (hasVal(tc, "mamba_expand"))
        try needU32(a, tc, "mamba_expand", why) orelse return null
    else
        2;
    const inner = @as(u64, hidden) * expand;
    const hdim: u32 = if (hasVal(tc, "mamba_head_dim"))
        try needU32(a, tc, "mamba_head_dim", why) orelse return null
    else if (nh > 0 and inner % nh == 0 and inner / nh <= std.math.maxInt(u32))
        @intCast(inner / nh)
    else {
        why.* = "config.json has no mamba_head_dim, and Day-0 CUDA assumes no default";
        return null;
    };
    const conv_k: u32 = if (hasVal(tc, "mamba_d_conv"))
        try needU32(a, tc, "mamba_d_conv", why) orelse return null
    else if (hasVal(tc, "conv_kernel"))
        try needU32(a, tc, "conv_kernel", why) orelse return null
    else
        4;
    const n_grp: u32 = if (hasVal(tc, "mamba_n_groups"))
        try needU32(a, tc, "mamba_n_groups", why) orelse return null
    else if (hasVal(tc, "n_groups"))
        try needU32(a, tc, "n_groups", why) orelse return null
    else
        1;

    const out: SsmConfig = .{
        .state_size = state_sz,
        .num_heads = nh,
        .head_dim = hdim,
        .conv_kernel = conv_k,
        .n_groups = n_grp,
        .expand = expand,
    };
    out.validate() catch {
        why.* = try std.fmt.allocPrint(a, "Day-0 CUDA Mamba-2/SSM dims out of bounds (state_size {d})", .{state_sz});
        return null;
    };
    return out;
}

/// Validates MLA and optional DSA indexer tensors for a CUDA `.mla_attention` layer.
pub fn matchesMla(
    c: anytype,
    rest: []const u8,
    base: []const u8,
    part: []const u8,
    d: anytype,
    shape: []const usize,
    comptime matchLinearFn: anytype,
    comptime matchVecFn: anytype,
) bool {
    const mla = c.mla orelse return false;
    const h: usize = c.hidden;
    const nh: usize = c.heads;
    const q_tot: usize = nh * mla.qkHeadDim();
    const kv_a_out: usize = mla.kvLatentDim();
    const kv_b_out: usize = nh * (@as(usize, mla.qk_nope_head_dim) + mla.v_head_dim);
    const o_in: usize = nh * mla.v_head_dim;

    if (mla.q_lora_rank > 0) {
        const qr: usize = mla.q_lora_rank;
        if (std.mem.eql(u8, rest, "self_attn.q_a_layernorm.weight")) return matchVecFn(d, shape, qr);
        if (std.mem.eql(u8, base, "self_attn.q_a_proj")) return matchLinearFn(c, qr, h, 0, part, d, shape);
        if (std.mem.eql(u8, base, "self_attn.q_b_proj")) return matchLinearFn(c, q_tot, qr, 0, part, d, shape);
    } else {
        if (std.mem.eql(u8, base, "self_attn.q_proj")) return matchLinearFn(c, q_tot, h, 0, part, d, shape);
    }
    if (std.mem.eql(u8, rest, "self_attn.kv_a_layernorm.weight")) return matchVecFn(d, shape, mla.kv_lora_rank);
    if (std.mem.eql(u8, rest, "self_attn.o_proj.bias")) return matchVecFn(d, shape, h);
    if (std.mem.eql(u8, base, "self_attn.kv_a_proj_with_mqa")) return matchLinearFn(c, kv_a_out, h, 0, part, d, shape);
    if (std.mem.eql(u8, base, "self_attn.kv_b_proj")) return matchLinearFn(c, kv_b_out, mla.kv_lora_rank, 0, part, d, shape);
    if (std.mem.eql(u8, base, "self_attn.o_proj")) return matchLinearFn(c, h, o_in, 0, part, d, shape);

    if (mla.dsa) |dsa| {
        const idx_in: usize = if (mla.q_lora_rank > 0) mla.q_lora_rank else h;
        const idx_q: usize = @as(usize, dsa.index_n_heads) * dsa.index_head_dim;
        if (std.mem.eql(u8, rest, "self_attn.indexer.k_norm.weight") or std.mem.eql(u8, rest, "self_attn.indexer.k_norm.bias")) {
            return matchVecFn(d, shape, dsa.index_head_dim);
        }
        if (std.mem.eql(u8, base, "self_attn.indexer.wq_b")) return matchLinearFn(c, idx_q, idx_in, 0, part, d, shape);
        if (std.mem.eql(u8, base, "self_attn.indexer.wk")) return matchLinearFn(c, dsa.index_head_dim, h, 0, part, d, shape);
        if (std.mem.eql(u8, base, "self_attn.indexer.weights_proj")) return matchLinearFn(c, dsa.index_n_heads, h, 0, part, d, shape);
    }
    return false;
}

/// Validates Mamba-2 / SSM tensors (`mixer.*` or `mamba.*`) for a CUDA `.mamba_ssm` layer.
pub fn matchesSsm(
    c: anytype,
    rest: []const u8,
    base: []const u8,
    part: []const u8,
    d: anytype,
    shape: []const usize,
    comptime matchLinearFn: anytype,
    comptime matchVecFn: anytype,
    comptime isFloatFn: anytype,
) bool {
    const ssm = c.ssm orelse return false;
    const h: usize = c.hidden;
    const sub_rest = stripPrefix(rest, "mixer.") orelse stripPrefix(rest, "mamba.") orelse return false;

    const d_inner = ssm.innerDim();
    const conv_dim = ssm.convDim();
    const in_out = ssm.inProjDim();
    if (std.mem.eql(u8, sub_rest, "A_log") or std.mem.eql(u8, sub_rest, "dt_bias") or std.mem.eql(u8, sub_rest, "D")) {
        return matchVecFn(d, shape, ssm.num_heads);
    }
    if (std.mem.eql(u8, sub_rest, "norm.weight")) return matchVecFn(d, shape, d_inner);
    if (std.mem.eql(u8, sub_rest, "conv1d.bias")) return matchVecFn(d, shape, conv_dim);
    if (std.mem.eql(u8, sub_rest, "conv1d.weight")) {
        if (!isFloatFn(d)) return false;
        if (shape.len == 3 and shape[0] == conv_dim and ((shape[1] == 1 and shape[2] == ssm.conv_kernel) or (shape[1] == ssm.conv_kernel and shape[2] == 1))) return true;
        return shape.len == 2 and shape[0] == conv_dim and shape[1] == ssm.conv_kernel;
    }
    const sub_base = stripPrefix(base, "mixer.") orelse stripPrefix(base, "mamba.") orelse return false;
    if (std.mem.eql(u8, sub_base, "in_proj")) return matchLinearFn(c, in_out, h, 0, part, d, shape);
    if (std.mem.eql(u8, sub_base, "out_proj")) return matchLinearFn(c, h, d_inner, 0, part, d, shape);
    return false;
}

pub const PageLoc = struct { phys_page: u32, page_offset: u32 };

const Slot = struct {
    active: bool = false,
    stream_id: u64 = 0,
    tokens: u32 = 0,
    pages: std.ArrayList(u32) = .empty,
};

/// Multi-stream paged KV slot table for CUDA Day-0 (up to 16 concurrent streams).
pub const CudaPagedSlotTable = struct {
    gpa: Allocator,
    total_pages: u32,
    free_stack: []u32,
    free_count: u32,
    slots: [max_streams]Slot = @splat(.{}),

    pub fn init(gpa: Allocator, total_pages: u32) !CudaPagedSlotTable {
        if (total_pages == 0) return error.InvalidPagePool;
        const stack = try gpa.alloc(u32, total_pages);
        for (0..total_pages) |i| stack[i] = @intCast(total_pages - 1 - i);
        return .{ .gpa = gpa, .total_pages = total_pages, .free_stack = stack, .free_count = total_pages };
    }

    pub fn deinit(self: *CudaPagedSlotTable) void {
        for (&self.slots) |*sl| sl.pages.deinit(self.gpa);
        self.gpa.free(self.free_stack);
    }

    fn pagesFor(tokens: u32) u32 {
        if (tokens == 0) return 0;
        return (tokens - 1) / page_tokens + 1;
    }

    pub fn allocStream(self: *CudaPagedSlotTable, stream_id: u64, initial_tokens: u32) !u32 {
        var free_slot: ?u32 = null;
        for (self.slots, 0..) |sl, i| {
            if (sl.active and sl.stream_id == stream_id) return error.DuplicateStream;
            if (!sl.active and free_slot == null) free_slot = @intCast(i);
        }
        const slot = free_slot orelse return error.MaxStreamsReached;
        const need_p = pagesFor(initial_tokens);
        if (need_p > self.free_count) return error.OutOfPages;
        var sl = &self.slots[slot];
        sl.pages.clearRetainingCapacity();
        try sl.pages.ensureTotalCapacity(self.gpa, need_p);
        for (0..need_p) |_| {
            self.free_count -= 1;
            sl.pages.appendAssumeCapacity(self.free_stack[self.free_count]);
        }
        sl.active = true;
        sl.stream_id = stream_id;
        sl.tokens = initial_tokens;
        return slot;
    }

    pub fn growStream(self: *CudaPagedSlotTable, slot: u32, new_tokens: u32) !void {
        if (slot >= max_streams or !self.slots[slot].active) return error.InvalidStreamSlot;
        var sl = &self.slots[slot];
        if (new_tokens <= sl.tokens) return;
        const need_p = pagesFor(new_tokens);
        const have_p: u32 = @intCast(sl.pages.items.len);
        if (need_p > have_p) {
            const extra = need_p - have_p;
            if (extra > self.free_count) return error.OutOfPages;
            try sl.pages.ensureTotalCapacity(self.gpa, need_p);
            for (0..extra) |_| {
                self.free_count -= 1;
                sl.pages.appendAssumeCapacity(self.free_stack[self.free_count]);
            }
        }
        sl.tokens = new_tokens;
    }

    pub fn truncateStream(self: *CudaPagedSlotTable, slot: u32, new_tokens: u32) void {
        if (slot >= max_streams or !self.slots[slot].active) return;
        var sl = &self.slots[slot];
        if (new_tokens >= sl.tokens) return;
        const keep_p = pagesFor(new_tokens);
        while (sl.pages.items.len > keep_p) {
            self.free_stack[self.free_count] = sl.pages.pop().?;
            self.free_count += 1;
        }
        sl.tokens = new_tokens;
    }

    pub fn releaseStream(self: *CudaPagedSlotTable, slot: u32) void {
        if (slot >= max_streams or !self.slots[slot].active) return;
        var sl = &self.slots[slot];
        while (sl.pages.items.len > 0) {
            self.free_stack[self.free_count] = sl.pages.pop().?;
            self.free_count += 1;
        }
        sl.active = false;
        sl.stream_id = 0;
        sl.tokens = 0;
    }

    pub fn resolve(self: *const CudaPagedSlotTable, slot: u32, pos: u32) ?PageLoc {
        if (slot >= max_streams or !self.slots[slot].active) return null;
        const sl = &self.slots[slot];
        if (pos >= sl.tokens) return null;
        const p_idx = pos / page_tokens;
        if (p_idx >= sl.pages.items.len) return null;
        return .{ .phys_page = sl.pages.items[p_idx], .page_offset = pos % page_tokens };
    }
};

/// Validates speculative verify window bounds (`1 <= rows <= 16`) and computes exact rollback counts.
pub const SpecVerifyPlan = struct {
    pub fn validateRows(rows: usize) !u32 {
        if (rows == 0 or rows > max_verify_rows) return error.InvalidVerifyWindow;
        return @intCast(rows);
    }

    pub fn rollbackPrefix(kept_rows: usize, window_rows: usize, cache_len: *u32) !u32 {
        _ = try validateRows(window_rows);
        if (kept_rows > window_rows) return error.InvalidKeepPath;
        const drop: u32 = @intCast(window_rows - kept_rows);
        if (drop > cache_len.*) return error.InvalidKeepPath;
        cache_len.* -= drop;
        return drop;
    }
};

/// Host BF16 hidden-state tap exported by CUDA Day-0 speculative verify windows (`rows <= 16`).
pub const HiddenTap = struct {
    hidden: u32,
    start_pos: u64 = 0,
    rows: u32 = 0,
    buf: []u16,

    pub fn init(gpa: Allocator, hidden: u32) !HiddenTap {
        const b = try gpa.alloc(u16, @as(usize, max_verify_rows) * hidden);
        @memset(b, 0);
        return .{ .hidden = hidden, .buf = b };
    }

    pub fn deinit(self: *HiddenTap, gpa: Allocator) void {
        gpa.free(self.buf);
    }

    pub fn reset(self: *HiddenTap, start_pos: u64) void {
        self.start_pos = start_pos;
        self.rows = 0;
    }

    pub fn captureRow(self: *HiddenTap, row_idx: u32, src_bf16: []const u16) !void {
        if (row_idx >= max_verify_rows or src_bf16.len < self.hidden) return error.InvalidHiddenTap;
        const off = @as(usize, row_idx) * self.hidden;
        @memcpy(self.buf[off .. off + self.hidden], src_bf16[0..self.hidden]);
        if (row_idx + 1 > self.rows) self.rows = row_idx + 1;
    }
};

/// Headerless clamped CUDA C++ source for MLA RoPE/nope split and DSA top-K sparse index scoring.
pub const mla_dsa_cuda_source: []const u8 =
    \\__device__ __forceinline__ float clamp_f(float x, float lo, float hi) {
    \\    return x < lo ? lo : (x > hi ? hi : x);
    \\}
    \\__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    \\    return __uint_as_float(((unsigned int)h) << 16);
    \\}
    \\__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    \\    unsigned int u = __float_as_uint(f);
    \\    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x0040u);
    \\    u += 0x7FFFu + ((u >> 16) & 1u);
    \\    return (unsigned short)(u >> 16);
    \\}
    \\extern "C" __global__ void day0_mla_rope_split(
    \\    unsigned short* q_buf, unsigned short* k_pe, const float* inv_freq,
    \\    unsigned int heads, unsigned int qk_nope, unsigned int qk_rope, unsigned int pos, float mscale) {
    \\    unsigned int half_r = qk_rope >> 1;
    \\    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int h = blockIdx.y;
    \\    if (d >= half_r || h > heads) return;
    \\    float ang = (float)pos * inv_freq[d];
    \\    float c = cosf(ang) * mscale;
    \\    float s = sinf(ang) * mscale;
    \\    if (h == heads) {
    \\        float x0 = bf16_to_f32(k_pe[d]);
    \\        float x1 = bf16_to_f32(k_pe[d + half_r]);
    \\        k_pe[d] = f32_to_bf16(x0 * c - x1 * s);
    \\        k_pe[d + half_r] = f32_to_bf16(x0 * s + x1 * c);
    \\        return;
    \\    }
    \\    unsigned int off = h * (qk_nope + qk_rope) + qk_nope;
    \\    float x0 = bf16_to_f32(q_buf[off + d]);
    \\    float x1 = bf16_to_f32(q_buf[off + d + half_r]);
    \\    q_buf[off + d] = f32_to_bf16(x0 * c - x1 * s);
    \\    q_buf[off + d + half_r] = f32_to_bf16(x0 * s + x1 * c);
    \\}
    \\extern "C" __global__ void day0_dsa_index_score(
    \\    const unsigned short* q_idx, const unsigned short* k_idx_cache,
    \\    const float* head_w, float* scores,
    \\    unsigned int n_heads, unsigned int head_dim, unsigned int seq_len) {
    \\    unsigned int s = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (s >= seq_len) return;
    \\    const unsigned short* kv = k_idx_cache + (unsigned long long)s * head_dim;
    \\    float total = 0.0f;
    \\    for (unsigned int h = 0; h < n_heads; ++h) {
    \\        const unsigned short* qv = q_idx + (unsigned long long)h * head_dim;
    \\        float dot = 0.0f;
    \\        for (unsigned int d = 0; d < head_dim; ++d) dot += bf16_to_f32(qv[d]) * bf16_to_f32(kv[d]);
    \\        total += head_w[h] * (dot > 0.0f ? dot : 0.0f);
    \\    }
    \\    scores[s] = total;
    \\}
;

/// Headerless clamped CUDA C++ source for Mamba-2/SSM selective scan step.
pub const ssm_mamba2_cuda_source: []const u8 =
    \\__device__ __forceinline__ float clamp_f(float x, float lo, float hi) {
    \\    return x < lo ? lo : (x > hi ? hi : x);
    \\}
    \\__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    \\    return __uint_as_float(((unsigned int)h) << 16);
    \\}
    \\extern "C" __global__ void day0_mamba2_ssd_step(
    \\    const float* xbc_act, const unsigned short* z_gate, const float* dt_in,
    \\    const float* dt_bias, const float* a_log, const float* d_skip,
    \\    float* ssm_state, float* y_out,
    \\    unsigned int num_heads, unsigned int head_dim, unsigned int state_size, unsigned int n_groups) {
    \\    unsigned int p = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int hi = blockIdx.y;
    \\    if (p >= head_dim || hi >= num_heads || n_groups == 0u || num_heads < n_groups) return;
    \\    unsigned int d_inner = num_heads * head_dim;
    \\    unsigned int g = hi / (num_heads / n_groups);
    \\    float dt_raw = dt_in[hi] + dt_bias[hi];
    \\    float dt = (dt_raw > 20.0f) ? dt_raw : ((dt_raw < -20.0f) ? expf(dt_raw) : log1pf(expf(dt_raw)));
    \\    float decay = expf(clamp_f(-expf(a_log[hi]) * dt, -30.0f, 0.0f));
    \\    float x_val = xbc_act[hi * head_dim + p];
    \\    const float* b_vec = xbc_act + d_inner + g * state_size;
    \\    const float* c_vec = xbc_act + d_inner + (n_groups + g) * state_size;
    \\    float* s_row = ssm_state + (unsigned long long)(hi * head_dim + p) * state_size;
    \\    float y = d_skip[hi] * x_val;
    \\    for (unsigned int n = 0; n < state_size; ++n) {
    \\        float hn = decay * s_row[n] + dt * b_vec[n] * x_val;
    \\        s_row[n] = hn;
    \\        y += c_vec[n] * hn;
    \\    }
    \\    float z = bf16_to_f32(z_gate[hi * head_dim + p]);
    \\    float zc = clamp_f(z, -15.0f, 15.0f);
    \\    y_out[hi * head_dim + p] = y * (z / (1.0f + expf(-zc)));
    \\}
;
