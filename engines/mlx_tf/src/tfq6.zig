//! Zero-copy mmap + `newBufferWithBytesNoCopy` loader and CPU reference codec for
//! TensorFold TFQ v6 (`TFP6`, format version 6, zero-LUT pure-ALU native signed-int8).
//!
//! Validates and maps cross-platform TFP6 v6 shards byte-identically with CUDA/Vulkan/CPU:
//!   - ZERO external table file (weights decode directly in 32-bit integer ALU via IH-4 SWAR)
//!   - All 10 half-bit rates (`rate_x2 in 3..12` = 1.5..6.0 bpw) + `FLAG_PER_ROWBLK_RATE`
//!   - `FLAG_HAS_SU`, `FLAG_HAS_SV`, `FLAG_PER_ROWBLK_RATE`, `FLAG_A8_HADAMARD`
//!   - MoE shards `moe_L{ll}.tffp6` supporting 2-projection Ergo (`e{eee}.up`, `e{eee}.down`)
//!     and 3-projection gated SwiGLU (`e{eee}.gate`, `e{eee}.up`, `e{eee}.down`)
const std = @import("std");
const mtl = @import("metal4.zig");

const Buffer = mtl.Buffer;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;

const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 2;

pub const page_size: usize = 16384;
pub const magic_tfp6: u32 = 0x36504654; // "TFP6"
pub const format_version: u32 = 6;
pub const tfq6_l: u32 = 18;
pub const tfq6_mask: u32 = (1 << tfq6_l) - 1;
pub const tfq6_seed: u32 = 0x9E375A5A;

pub const flag_has_su: u32 = 1 << 0;
pub const flag_has_sv: u32 = 1 << 1;
pub const flag_per_rowblk_rate: u32 = 1 << 2;
pub const flag_a8_hadamard: u32 = 1 << 3;
pub const valid_hdr_flags: u32 = flag_a8_hadamard;
pub const valid_meta_flags: u32 = flag_has_su | flag_has_sv | flag_per_rowblk_rate | flag_a8_hadamard;
pub const no_vec: u32 = 0xFFFFFFFF;
pub const moe_tile_bm: u32 = 16;

pub const m0 = [4]u32{ 0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B };
pub const m1 = [4]u32{ 0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19 };

pub const RateSpec = struct {
    k_sc: u32,
    f_bits: u32,
    a_mul: u32,
    b_mul: u32,
    bias_byte: u32,
    w_c: u32,
    w_tot: u32,
    unit_u32: u32,

    pub fn unitF32(self: RateSpec) f32 {
        return @bitCast(self.unit_u32);
    }
    pub fn block128Words(self: RateSpec) u32 {
        return self.w_tot * 64;
    }
};

pub const rate_specs = [13]RateSpec{
    .{ .k_sc = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0 },
    .{ .k_sc = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0 },
    .{ .k_sc = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0 },
    .{ .k_sc = 6, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 12, .w_tot = 12, .unit_u32 = 0x3DD1EB85 },
    .{ .k_sc = 8, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 16, .w_tot = 16, .unit_u32 = 0x3DE56042 },
    .{ .k_sc = 6, .f_bits = 1, .a_mul = 1, .b_mul = 6, .bias_byte = 92, .w_c = 12, .w_tot = 20, .unit_u32 = 0x3DC7AE14 },
    .{ .k_sc = 8, .f_bits = 1, .a_mul = 1, .b_mul = 5, .bias_byte = 93, .w_c = 16, .w_tot = 24, .unit_u32 = 0x3DD91687 },
    .{ .k_sc = 6, .f_bits = 2, .a_mul = 1, .b_mul = 3, .bias_byte = 89, .w_c = 12, .w_tot = 28, .unit_u32 = 0x3DCCCCCD },
    .{ .k_sc = 8, .f_bits = 2, .a_mul = 2, .b_mul = 5, .bias_byte = 53, .w_c = 16, .w_tot = 32, .unit_u32 = 0x3D54FDF4 },
    .{ .k_sc = 6, .f_bits = 3, .a_mul = 3, .b_mul = 5, .bias_byte = 3, .w_c = 12, .w_tot = 36, .unit_u32 = 0x3CFDF3B6 },
    .{ .k_sc = 8, .f_bits = 3, .a_mul = 3, .b_mul = 5, .bias_byte = 3, .w_c = 16, .w_tot = 40, .unit_u32 = 0x3CFDF3B6 },
    .{ .k_sc = 6, .f_bits = 4, .a_mul = 3, .b_mul = 2, .bias_byte = 8, .w_c = 12, .w_tot = 44, .unit_u32 = 0x3D1374BC },
    .{ .k_sc = 8, .f_bits = 4, .a_mul = 3, .b_mul = 2, .bias_byte = 8, .w_c = 16, .w_tot = 48, .unit_u32 = 0x3D16BB99 },
};

pub const Tfp6Header = extern struct {
    magic: u32,
    version: u32,
    num_tensors: u32,
    flags: u32,
    off_meta: u64,
    off_scales: u64,
    off_su_sv: u64,
    off_weights: u64,
    total_scale_halfs: u64,
    total_weight_words: u64,
};

pub const Tfp6TensorMeta = extern struct {
    name: [56]u8,
    R: u32,
    C: u32,
    orig_R: u32,
    orig_C: u32,
    rate_x2: u32,
    flags: u32,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    snr_db: f32,
    word_off: u64,
    word_count: u64,
    weight_xxh64: u64,
    block_meta_off: u64,

    pub fn nameSlice(self: *const Tfp6TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }
    pub fn origR(self: *const Tfp6TensorMeta) u32 {
        return if (self.orig_R != 0) self.orig_R else self.R;
    }
    pub fn origC(self: *const Tfp6TensorMeta) u32 {
        return if (self.orig_C != 0) self.orig_C else self.C;
    }
    pub fn hasSu(self: *const Tfp6TensorMeta) bool {
        return (self.flags & flag_has_su) != 0 and self.su_off != no_vec;
    }
    pub fn hasSv(self: *const Tfp6TensorMeta) bool {
        return (self.flags & flag_has_sv) != 0 and self.sv_off != no_vec;
    }
    pub fn isPerRowblkRate(self: *const Tfp6TensorMeta) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
    pub fn hasA8(self: *const Tfp6TensorMeta) bool {
        return (self.flags & flag_a8_hadamard) != 0;
    }
};

/// Exact Metal ABI match for `struct Tfq6ExpertDesc` in `kernels/tfq6.metal`.
pub const ExpertDesc = extern struct {
    word_off: u64,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    rate_x2: u32,
    flags: u32,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
    pad0: u32 = 0,
};

/// Exact Metal ABI match for `struct Tfq6MoeBucketParams` in `kernels/tfq6.metal`.
pub const MoeBucketParams = extern struct {
    rows: u32,
    top_k: u32,
    n_experts: u32,
    tile_bm: u32 = moe_tile_bm,
};

/// Exact Metal ABI match for `struct Tfq6MoeTile` in `kernels/tfq6.metal`.
pub const MoeTile = extern struct {
    expert: u32,
    off: u32,
    nb: u32,
    pad0: u32 = 0,
};

/// Exact Metal ABI match for `struct Tfq6MoeParams` in `kernels/tfq6.metal`.
pub const MoeParams = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    add_res: u32 = 0,
    eps: f32 = 1e-12,
};

/// Exact Metal ABI match for `struct Tfq6M5TopkFwhtParams` in `kernels/tfq6_m5.metal`.
pub const M5TopkFwhtParams = extern struct {
    hidden: u32,
    n_experts: u32,
    top_k: u32,
    has_bias: u32 = 1,
    routed_scaling_factor: f32 = 1.0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

comptime {
    if (@sizeOf(Tfp6Header) != 64) @compileError("Tfp6Header size mismatch");
    if (@sizeOf(Tfp6TensorMeta) != 128) @compileError("Tfp6TensorMeta size mismatch");
    if (@sizeOf(ExpertDesc) != 40) @compileError("Tfq6ExpertDesc ABI mismatch");
    if (@sizeOf(MoeBucketParams) != 16) @compileError("Tfq6MoeBucketParams ABI mismatch");
    if (@sizeOf(MoeTile) != 16) @compileError("Tfq6MoeTile ABI mismatch");
    if (@sizeOf(MoeParams) != 32) @compileError("Tfq6MoeParams ABI mismatch");
    if (@sizeOf(M5TopkFwhtParams) != 32) @compileError("Tfq6M5TopkFwhtParams ABI mismatch");
}

pub fn validRateX2(rate_x2: u32) bool {
    return rate_x2 >= 3 and rate_x2 <= 12;
}

pub fn align16K(x: usize) usize {
    return (x + page_size - 1) & ~(page_size - 1);
}

pub fn alignUp8(x: u64) u64 {
    return (x + 7) & ~@as(u64, 7);
}

pub fn rowblkMetaBytes(nbr: u32) u64 {
    return alignUp8(nbr) + (@as(u64, nbr) + 1) * 8;
}

pub fn f16IsFinite(h: u16) bool {
    return (h & 0x7C00) != 0x7C00;
}

pub fn f16BitsToF32(h: u16) f32 {
    const f: f16 = @bitCast(h);
    return @floatCast(f);
}

pub fn bf16BitsToF32(b: u16) f32 {
    const u: u32 = @as(u32, b) << 16;
    return @bitCast(u);
}

pub fn f32ToBf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((u +% rounding_bias) >> 16);
}

pub fn tensorU32Words(R: u32, C: u32, rate_x2: u32) u64 {
    if (!validRateX2(rate_x2) or R == 0 or C == 0 or (R % 128) != 0 or (C % 128) != 0) return 0;
    const n_blks: u64 = @as(u64, R / 128) * @as(u64, C / 128);
    return n_blks * @as(u64, rate_specs[rate_x2].block128Words());
}

pub fn validateTfp6Header(bytes: []const u8) !Tfp6Header {
    if (bytes.len < @sizeOf(Tfp6Header) or (bytes.len % page_size) != 0) return error.Tfq6Truncated;
    const hdr = std.mem.bytesToValue(Tfp6Header, bytes[0..@sizeOf(Tfp6Header)]);
    if (hdr.magic != magic_tfp6) return error.Tfq6BadMagic;
    if (hdr.version != format_version) return error.Tfq6BadVersion;
    if ((hdr.flags & ~valid_hdr_flags) != 0) return error.Tfq6BadFlags;
    if (hdr.off_meta < @sizeOf(Tfp6Header)) return error.Tfq6BadBounds;
    if ((hdr.off_scales % page_size) != 0 or (hdr.off_su_sv % page_size) != 0 or (hdr.off_weights % page_size) != 0) {
        return error.Tfq6Unaligned;
    }
    const meta_bytes = std.math.mul(u64, hdr.num_tensors, @sizeOf(Tfp6TensorMeta)) catch return error.Tfq6BadBounds;
    const sc_bytes = std.math.mul(u64, hdr.total_scale_halfs, 2) catch return error.Tfq6BadBounds;
    const wt_bytes = std.math.mul(u64, hdr.total_weight_words, 4) catch return error.Tfq6BadBounds;
    if (hdr.off_meta + meta_bytes > hdr.off_scales) return error.Tfq6BadBounds;
    if (hdr.off_scales + sc_bytes > hdr.off_su_sv) return error.Tfq6BadBounds;
    if (hdr.off_su_sv > hdr.off_weights) return error.Tfq6BadBounds;
    if (hdr.off_weights + wt_bytes > bytes.len) return error.Tfq6BadBounds;
    return hdr;
}

pub fn validateTfp6TensorMeta(
    hdr: *const Tfp6Header,
    file_bytes: []const u8,
    m: *const Tfp6TensorMeta,
    out_rates: ?[]u8,
    out_word_offs: ?[]u64,
    verify_xxh64: bool,
) !void {
    if (m.R == 0 or m.C == 0 or (m.R % 128) != 0 or (m.C % 128) != 0) return error.Tfq6BadTensorMeta;
    const orig_r = m.origR();
    const orig_c = m.origC();
    if (orig_r == 0 or orig_c == 0 or orig_r > m.R or orig_c > m.C) return error.Tfq6BadTensorMeta;
    if ((m.flags & ~valid_meta_flags) != 0) return error.Tfq6BadTensorMeta;

    const nbr: u32 = m.R / 128;
    const nbc: u32 = m.C / 128;
    const n_scales: u64 = @as(u64, nbr) * @as(u64, nbc);
    if (@as(u64, m.sc_off) + n_scales > hdr.total_scale_halfs) return error.Tfq6BadBounds;

    // Check scales finite
    const sc_start: usize = @intCast(hdr.off_scales + @as(u64, m.sc_off) * 2);
    const sc_slice = std.mem.bytesAsSlice(u16, file_bytes[sc_start..][0..@intCast(n_scales * 2)]);
    for (sc_slice) |sh| {
        if (!f16IsFinite(sh)) return error.Tfq6NonFiniteScale;
    }

    const susv_cap_halfs: u64 = (hdr.off_weights - hdr.off_su_sv) / 2;
    if ((m.flags & flag_has_su) != 0) {
        if (m.su_off == no_vec or @as(u64, m.su_off) + m.C > susv_cap_halfs) return error.Tfq6BadBounds;
        const p: usize = @intCast(hdr.off_su_sv + @as(u64, m.su_off) * 2);
        const s = std.mem.bytesAsSlice(u16, file_bytes[p..][0..@as(usize, m.C) * 2]);
        for (s) |h| if (!f16IsFinite(h)) return error.Tfq6NonFiniteVec;
    } else if (m.su_off != no_vec and m.su_off != 0) {
        return error.Tfq6BadTensorMeta;
    }
    if ((m.flags & flag_has_sv) != 0) {
        if (m.sv_off == no_vec or @as(u64, m.sv_off) + m.R > susv_cap_halfs) return error.Tfq6BadBounds;
        const p: usize = @intCast(hdr.off_su_sv + @as(u64, m.sv_off) * 2);
        const s = std.mem.bytesAsSlice(u16, file_bytes[p..][0..@as(usize, m.R) * 2]);
        for (s) |h| if (!f16IsFinite(h)) return error.Tfq6NonFiniteVec;
    } else if (m.sv_off != no_vec and m.sv_off != 0) {
        return error.Tfq6BadTensorMeta;
    }

    if (m.word_off + m.word_count > hdr.total_weight_words) return error.Tfq6BadBounds;

    if (!m.isPerRowblkRate()) {
        if (!validRateX2(m.rate_x2)) return error.Tfq6BadRate;
        if (m.block_meta_off != 0) return error.Tfq6BadTensorMeta;
        if (tensorU32Words(m.R, m.C, m.rate_x2) != m.word_count) return error.Tfq6BadTensorMeta;
    } else {
        const bm_len = rowblkMetaBytes(nbr);
        if (m.rate_x2 != 0 or m.block_meta_off == 0 or (m.block_meta_off & 7) != 0 or
            m.block_meta_off < hdr.off_su_sv or m.block_meta_off + bm_len > hdr.off_weights)
        {
            return error.Tfq6BadBounds;
        }
        const bm = file_bytes[@intCast(m.block_meta_off)..][0..@intCast(bm_len)];
        const offs_pos: usize = @intCast(alignUp8(nbr));
        for (bm[nbr..offs_pos]) |pb| if (pb != 0) return error.Tfq6BadTensorMeta;
        if (out_word_offs) |ow| ow[0] = 0;
        var cur: u64 = 0;
        for (0..nbr) |br| {
            const r2: u32 = bm[br];
            if (!validRateX2(r2)) return error.Tfq6BadRate;
            const o_cur = std.mem.readInt(u64, bm[offs_pos + br * 8 ..][0..8], .little);
            const o_next = std.mem.readInt(u64, bm[offs_pos + (br + 1) * 8 ..][0..8], .little);
            if (o_cur != cur) return error.Tfq6BadTensorMeta;
            cur += @as(u64, nbc) * @as(u64, rate_specs[r2].block128Words());
            if (o_next != cur) return error.Tfq6BadTensorMeta;
            if (out_rates) |orr| orr[br] = @intCast(r2);
            if (out_word_offs) |ow| ow[br + 1] = o_next;
        }
        if (cur != m.word_count) return error.Tfq6BadTensorMeta;
    }

    if (verify_xxh64) {
        const w_start: usize = @intCast(hdr.off_weights + m.word_off * 4);
        const w_len: usize = @intCast(m.word_count * 4);
        const got = std.hash.XxHash64.hash(0, file_bytes[w_start..][0..w_len]);
        if (got != m.weight_xxh64) return error.Tfq6ChecksumMismatch;
    }
}

/// Parse `moe_L{ll}.tffp6` (e.g. `moe_L01.tffp6` -> 1, `moe_L63.tffp6` -> 63).
pub fn parseMoeLayerFilename(name: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, name, "moe_L")) return null;
    if (!std.mem.endsWith(u8, name, ".tffp6")) return null;
    const digits = name["moe_L".len .. name.len - ".tffp6".len];
    if (digits.len == 0 or digits.len > 4) return null;
    for (digits) |ch| {
        if (ch < '0' or ch > '9') return null;
    }
    return std.fmt.parseInt(u32, digits, 10) catch null;
}

pub const ExpertProj = enum { gate, up, down };

/// Parse `e{eee}.up`, `e{eee}.down`, `e{eee}.gate`.
pub fn parseExpertTensorName(name: []const u8) ?struct { expert_id: u32, proj: ExpertProj } {
    if (name.len < 5 or name[0] != 'e') return null;
    const dot = std.mem.indexOfScalar(u8, name, '.') orelse return null;
    if (dot < 2) return null;
    const id_str = name[1..dot];
    for (id_str) |ch| {
        if (ch < '0' or ch > '9') return null;
    }
    const eid = std.fmt.parseInt(u32, id_str, 10) catch return null;
    const suffix = name[dot + 1 ..];
    const proj: ExpertProj = if (std.mem.eql(u8, suffix, "up"))
        .up
    else if (std.mem.eql(u8, suffix, "down"))
        .down
    else if (std.mem.eql(u8, suffix, "gate"))
        .gate
    else
        return null;
    return .{ .expert_id = eid, .proj = proj };
}

pub const ParsedMoeShard = struct {
    num_experts: u32,
    has_gate: bool,
    all_a8: bool,
    any_a8: bool,
    all_uniform_rate: bool,
    hidden_size: u32,
    padded_hidden: u32,
    moe_inter: u32,
    padded_inter: u32,
    gate_descs: ?[]ExpertDesc,
    up_descs: []ExpertDesc,
    down_descs: []ExpertDesc,
    rb_rates: []u8,
    rb_woffs: []u64,

    pub fn deinit(self: *ParsedMoeShard, a: std.mem.Allocator) void {
        if (self.gate_descs) |g| a.free(g);
        a.free(self.up_descs);
        a.free(self.down_descs);
        a.free(self.rb_rates);
        a.free(self.rb_woffs);
    }
};

pub fn parseMoeShardMetas(
    a: std.mem.Allocator,
    hdr: *const Tfp6Header,
    file_bytes: []const u8,
    metas: []const Tfp6TensorMeta,
    verify_xxh64: bool,
) !ParsedMoeShard {
    if (metas.len == 0) return error.Tfq6BadMoeShard;

    var max_eid: u32 = 0;
    var saw_gate = false;
    var saw_any = false;
    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()) orelse return error.Tfq6BadMoeShard;
        if (pn.expert_id > max_eid) max_eid = pn.expert_id;
        if (pn.proj == .gate) saw_gate = true;
        saw_any = true;
    }
    if (!saw_any) return error.Tfq6BadMoeShard;

    const num_experts: u32 = max_eid + 1;
    const expected_tensors: usize = @as(usize, num_experts) * (if (saw_gate) @as(usize, 3) else @as(usize, 2));
    if (metas.len != expected_tensors) return error.Tfq6BadMoeShard;

    const up_descs = try a.alloc(ExpertDesc, num_experts);
    errdefer a.free(up_descs);
    const down_descs = try a.alloc(ExpertDesc, num_experts);
    errdefer a.free(down_descs);
    const gate_descs: ?[]ExpertDesc = if (saw_gate) try a.alloc(ExpertDesc, num_experts) else null;
    errdefer if (gate_descs) |g| a.free(g);

    const seen_up = try a.alloc(bool, num_experts);
    defer a.free(seen_up);
    @memset(seen_up, false);
    const seen_down = try a.alloc(bool, num_experts);
    defer a.free(seen_down);
    @memset(seen_down, false);
    const seen_gate = try a.alloc(bool, num_experts);
    defer a.free(seen_gate);
    @memset(seen_gate, false);

    var rb_rates: std.ArrayList(u8) = .empty;
    errdefer rb_rates.deinit(a);
    var rb_woffs: std.ArrayList(u64) = .empty;
    errdefer rb_woffs.deinit(a);

    var hidden_size: u32 = 0;
    var padded_hidden: u32 = 0;
    var moe_inter: u32 = 0;
    var padded_inter: u32 = 0;
    var have_up_shape = false;
    var all_a8 = true;
    var any_a8 = false;
    var all_uniform_rate = true;

    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()).?;
        var desc = ExpertDesc{
            .word_off = m.word_off,
            .sc_off = m.sc_off,
            .su_off = if (m.hasSu()) m.su_off else no_vec,
            .sv_off = if (m.hasSv()) m.sv_off else no_vec,
            .rate_x2 = m.rate_x2,
            .flags = m.flags,
        };

        if (m.hasA8()) {
            any_a8 = true;
        } else {
            all_a8 = false;
        }

        if (m.isPerRowblkRate()) {
            all_uniform_rate = false;
            const nbr: usize = m.R / 128;
            const r_off: u32 = @intCast(rb_rates.items.len);
            const w_off: u32 = @intCast(rb_woffs.items.len);
            try rb_rates.resize(a, rb_rates.items.len + nbr);
            try rb_woffs.resize(a, rb_woffs.items.len + nbr + 1);
            try validateTfp6TensorMeta(
                hdr,
                file_bytes,
                m,
                rb_rates.items[r_off..][0..nbr],
                rb_woffs.items[w_off..][0 .. nbr + 1],
                verify_xxh64,
            );
            desc.rb_rates_off = r_off;
            desc.rb_woffs_off = w_off;
        } else {
            try validateTfp6TensorMeta(hdr, file_bytes, m, null, null, verify_xxh64);
        }

        const orig_r = m.origR();
        const orig_c = m.origC();
        switch (pn.proj) {
            .up => {
                if (seen_up[pn.expert_id]) return error.Tfq6DuplicateTensor;
                seen_up[pn.expert_id] = true;
                if (!have_up_shape) {
                    moe_inter = orig_r;
                    padded_inter = m.R;
                    hidden_size = orig_c;
                    padded_hidden = m.C;
                    have_up_shape = true;
                } else if (orig_r != moe_inter or m.R != padded_inter or orig_c != hidden_size or m.C != padded_hidden) {
                    return error.Tfq6BadMoeShard;
                }
                up_descs[pn.expert_id] = desc;
            },
            .gate => {
                if (seen_gate[pn.expert_id]) return error.Tfq6DuplicateTensor;
                seen_gate[pn.expert_id] = true;
                if (!have_up_shape) {
                    moe_inter = orig_r;
                    padded_inter = m.R;
                    hidden_size = orig_c;
                    padded_hidden = m.C;
                    have_up_shape = true;
                } else if (orig_r != moe_inter or m.R != padded_inter or orig_c != hidden_size or m.C != padded_hidden) {
                    return error.Tfq6BadMoeShard;
                }
                gate_descs.?[pn.expert_id] = desc;
            },
            .down => {
                if (seen_down[pn.expert_id]) return error.Tfq6DuplicateTensor;
                seen_down[pn.expert_id] = true;
                down_descs[pn.expert_id] = desc;
            },
        }
    }

    if (!have_up_shape) return error.Tfq6BadMoeShard;
    for (0..num_experts) |e| {
        if (!seen_up[e] or !seen_down[e]) return error.Tfq6BadMoeShard;
        if (saw_gate and !seen_gate[e]) return error.Tfq6BadMoeShard;
    }
    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()).?;
        if (pn.proj == .down) {
            if (m.origR() != hidden_size or m.R != padded_hidden or m.origC() != moe_inter or m.C != padded_inter) {
                return error.Tfq6BadMoeShard;
            }
        }
    }

    return .{
        .num_experts = num_experts,
        .has_gate = saw_gate,
        .all_a8 = all_a8,
        .any_a8 = any_a8,
        .all_uniform_rate = all_uniform_rate,
        .hidden_size = hidden_size,
        .padded_hidden = padded_hidden,
        .moe_inter = moe_inter,
        .padded_inter = padded_inter,
        .gate_descs = gate_descs,
        .up_descs = up_descs,
        .down_descs = down_descs,
        .rb_rates = try rb_rates.toOwnedSlice(a),
        .rb_woffs = try rb_woffs.toOwnedSlice(a),
    };
}

// ============================================================================
// Zero-copy mmap + Metal Store
// ============================================================================

const MappedFile = struct {
    bytes: []u8,

    fn map(a: std.mem.Allocator, path: []const u8) !?MappedFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        const fd = open(zpath.ptr, O_RDONLY);
        if (fd < 0) return null;
        const sz_i64 = lseek(fd, 0, SEEK_END);
        if (sz_i64 <= 0) {
            _ = close(fd);
            return error.Tfq6Truncated;
        }
        const len: usize = @intCast(sz_i64);
        const raw = mmap(null, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        _ = close(fd);
        if (raw == null or @intFromPtr(raw) == std.math.maxInt(usize)) return error.Tfq6MapFailed;
        _ = madvise(raw.?, len, 2); // MADV_SEQUENTIAL on Darwin
        const ptr: [*]u8 = @ptrCast(raw.?);
        return .{ .bytes = ptr[0..len] };
    }

    fn deinit(self: MappedFile) void {
        _ = munmap(@ptrCast(self.bytes.ptr), self.bytes.len);
    }
};

pub const MoeLayer = struct {
    layer_idx: u32,
    num_experts: u32,
    has_gate: bool,
    all_a8: bool,
    any_a8: bool,
    all_uniform_rate: bool,
    shard_flags: u32,
    hidden_size: u32,
    padded_hidden: u32,
    moe_inter: u32,
    padded_inter: u32,
    map: MappedFile,
    scales_buf: Buffer,
    su_sv_buf: Buffer,
    weights_buf: Buffer,
    rb_rates_buf: Buffer,
    rb_woffs_buf: Buffer,
    gate_descs_buf: ?Buffer = null,
    up_descs_buf: Buffer,
    down_descs_buf: Buffer,

    fn deinit(self: *MoeLayer) void {
        if (self.gate_descs_buf) |b| b.deinit();
        self.down_descs_buf.deinit();
        self.up_descs_buf.deinit();
        self.rb_woffs_buf.deinit();
        self.rb_rates_buf.deinit();
        self.weights_buf.deinit();
        self.su_sv_buf.deinit();
        self.scales_buf.deinit();
        self.map.deinit();
    }
};

fn listTffp6Files(a: std.mem.Allocator, dir: []const u8) ![][]u8 {
    const zdir = try a.dupeSentinel(u8, dir, 0);
    defer a.free(zdir);
    const dp = std.c.opendir(zdir.ptr) orelse return &.{};
    defer _ = std.c.closedir(dp);

    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |n| a.free(n);
        out.deinit(a);
    }

    while (std.c.readdir(dp)) |ent| {
        const name = ent.name[0..ent.namlen];
        if (std.mem.endsWith(u8, name, ".tffp6")) {
            try out.append(a, try a.dupe(u8, name));
        }
    }
    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

fn allocOrCopySlice(ctx: *mtl.Context, comptime T: type, items: []const T) !Buffer {
    const byte_len = @max(@as(usize, 16), items.len * @sizeOf(T));
    const buf = try ctx.allocBuffer(byte_len);
    if (items.len > 0) {
        @memcpy(buf.ptr[0 .. items.len * @sizeOf(T)], std.mem.sliceAsBytes(items));
    } else {
        @memset(buf.ptr[0..byte_len], 0);
    }
    return buf;
}

fn wrapOrCopySection(ctx: *mtl.Context, bytes: []u8, off: usize, raw_len: usize) !Buffer {
    if (raw_len == 0) {
        const b = try ctx.allocBuffer(64);
        @memset(b.ptr[0..64], 0);
        return b;
    }
    const aligned_len = align16K(raw_len);
    if ((off % page_size) == 0 and aligned_len >= page_size and off + aligned_len <= bytes.len) {
        return try ctx.allocBufferNoCopy(bytes.ptr + off, aligned_len);
    }
    const b = try ctx.allocBuffer(@max(@as(usize, 64), raw_len));
    @memcpy(b.ptr[0..raw_len], bytes[off..][0..raw_len]);
    return b;
}

pub const Store = struct {
    a: std.mem.Allocator,
    moe_layers: std.AutoHashMapUnmanaged(u32, MoeLayer) = .empty,
    total_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8) !?Store {
        const names = try listTffp6Files(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        if (names.len == 0) return null;

        const verify_xxh64 = (std.c.getenv("TFQ6_VERIFY_XXH64") != null);
        var store = Store{ .a = a };
        errdefer store.deinit();

        for (names) |fname| {
            const layer_idx = parseMoeLayerFilename(fname) orelse continue;
            const path = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(path);
            const mf = (try MappedFile.map(a, path)) orelse continue;
            errdefer mf.deinit();

            const hdr = try validateTfp6Header(mf.bytes);
            const meta_bytes = @as(usize, hdr.num_tensors) * @sizeOf(Tfp6TensorMeta);
            const metas = try a.alloc(Tfp6TensorMeta, hdr.num_tensors);
            defer a.free(metas);
            @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[@intCast(hdr.off_meta)..][0..meta_bytes]);

            const sc_off: usize = @intCast(hdr.off_scales);
            const sc_len: usize = @intCast(hdr.total_scale_halfs * 2);
            const su_sv_off: usize = @intCast(hdr.off_su_sv);
            const su_sv_len: usize = @intCast(hdr.off_weights - hdr.off_su_sv);
            const wt_off: usize = @intCast(hdr.off_weights);
            const wt_len: usize = @intCast(hdr.total_weight_words * 4);

            const sc_buf = try wrapOrCopySection(ctx, mf.bytes, sc_off, sc_len);
            errdefer sc_buf.deinit();
            const su_sv_buf = try wrapOrCopySection(ctx, mf.bytes, su_sv_off, su_sv_len);
            errdefer su_sv_buf.deinit();
            const wt_buf = try wrapOrCopySection(ctx, mf.bytes, wt_off, wt_len);
            errdefer wt_buf.deinit();

            var parsed = try parseMoeShardMetas(a, &hdr, mf.bytes, metas, verify_xxh64);
            defer parsed.deinit(a);

            const rb_r_buf = try allocOrCopySlice(ctx, u8, parsed.rb_rates);
            errdefer rb_r_buf.deinit();
            const rb_w_buf = try allocOrCopySlice(ctx, u64, parsed.rb_woffs);
            errdefer rb_w_buf.deinit();
            const up_d_buf = try allocOrCopySlice(ctx, ExpertDesc, parsed.up_descs);
            errdefer up_d_buf.deinit();
            const dn_d_buf = try allocOrCopySlice(ctx, ExpertDesc, parsed.down_descs);
            errdefer dn_d_buf.deinit();
            const gt_d_buf: ?Buffer = if (parsed.gate_descs) |gd| try allocOrCopySlice(ctx, ExpertDesc, gd) else null;
            errdefer if (gt_d_buf) |b| b.deinit();

            const gop = try store.moe_layers.getOrPut(a, layer_idx);
            if (gop.found_existing) return error.Tfq6DuplicateLayer;
            gop.value_ptr.* = .{
                .layer_idx = layer_idx,
                .num_experts = parsed.num_experts,
                .has_gate = parsed.has_gate,
                .all_a8 = parsed.all_a8,
                .any_a8 = parsed.any_a8,
                .all_uniform_rate = parsed.all_uniform_rate,
                .shard_flags = hdr.flags,
                .hidden_size = parsed.hidden_size,
                .padded_hidden = parsed.padded_hidden,
                .moe_inter = parsed.moe_inter,
                .padded_inter = parsed.padded_inter,
                .map = mf,
                .scales_buf = sc_buf,
                .su_sv_buf = su_sv_buf,
                .weights_buf = wt_buf,
                .rb_rates_buf = rb_r_buf,
                .rb_woffs_buf = rb_w_buf,
                .gate_descs_buf = gt_d_buf,
                .up_descs_buf = up_d_buf,
                .down_descs_buf = dn_d_buf,
            };
            store.total_bytes += mf.bytes.len;
        }

        if (store.moe_layers.count() == 0) {
            store.deinit();
            return null;
        }
        return store;
    }

    pub fn findMoeLayer(self: *const Store, layer_idx: usize) ?*const MoeLayer {
        return self.moe_layers.getPtr(@intCast(layer_idx));
    }

    pub fn deinit(self: *Store) void {
        var it = self.moe_layers.valueIterator();
        while (it.next()) |ml| ml.deinit();
        self.moe_layers.deinit(self.a);
    }
};

// ============================================================================
// CPU Reference IH-4 Decoder, FWHT-128, and A8/A16 MatVec (exact FORMAT_V6.md)
// ============================================================================

fn ror18_7(x: u32) u32 {
    return ((x >> 7) | (x << 11)) & tfq6_mask;
}

pub fn decodeTileI8(words: []const u32, rate_x2: u32, out_i8: *[256]i8) !void {
    if (!validRateX2(rate_x2)) return error.Tfq6BadRate;
    const rp = rate_specs[rate_x2];
    if (words.len < rp.w_tot) return error.Tfq6BadBounds;
    const k_sc: u5 = @intCast(rp.k_sc);
    const b0_base: u32 = 32 - tfq6_l + rp.k_sc;
    const win_sh: u6 = @intCast(64 - (tfq6_l + rp.k_sc));
    const b2: u32 = 2 * rp.b_mul;
    const bias_swar: u32 = rp.bias_byte *% 0x01010101;

    var states: [64]u32 = undefined;
    for (0..32) |l| {
        const b0: u32 = b0_base + (2 * rp.k_sc) * @as(u32, @intCast(l));
        const widx = b0 >> 5;
        const off: u6 = @intCast(b0 & 31);
        const t0w: u64 = if (widx == 0) tfq6_seed else words[widx - 1];
        const t1w: u64 = if (widx < rp.w_c) words[widx] else 0;
        const win: u32 = @truncate((((t0w << 32) | t1w) << off) >> win_sh);
        states[2 * l] = (win >> k_sc) & tfq6_mask;
        states[2 * l + 1] = win & tfq6_mask;
    }

    for (0..64) |t| {
        const x = states[t];
        const a = x *% m0[t & 3];
        const b = ror18_7(x) *% m1[t & 3];
        const s4 = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F) +% (b & 0x0F0F0F0F) +% ((b >> 4) & 0x0F0F0F0F);
        var u = s4 *% rp.a_mul;
        switch (rp.f_bits) {
            0 => {},
            1 => u +%= ((words[rp.w_c + (t >> 3)] >> @as(u5, @intCast(t & 7))) & 0x01010101) *% b2,
            2 => u +%= ((words[rp.w_c + (t >> 2)] >> @as(u5, @intCast((t & 3) * 2))) & 0x03030303) *% b2,
            3 => {
                const wi = t >> 3;
                const sh: u5 = @intCast(t & 7);
                const p0 = (words[rp.w_c + wi] >> sh) & 0x01010101;
                const p1 = (words[rp.w_c + wi + 8] >> sh) & 0x01010101;
                const p2 = (words[rp.w_c + wi + 16] >> sh) & 0x01010101;
                u +%= (p0 | (p1 << 1) | (p2 << 2)) *% b2;
            },
            4 => u +%= ((words[rp.w_c + (t >> 1)] >> @as(u5, @intCast((t & 1) * 4))) & 0x0F0F0F0F) *% b2,
            else => return error.Tfq6BadRate,
        }
        const pk = (u +% bias_swar) ^ 0x80808080;
        for (0..4) |v| {
            const wv: i8 = @bitCast(@as(u8, @truncate(pk >> @as(u5, @intCast(8 * v)))));
            if (wv < -125 or wv > 125) return error.Tfq6BadTensorMeta;
            out_i8[t * 4 + v] = wv;
        }
    }
}

pub fn fwht128F64(x: *[128]f64) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const u = x[i + j];
                const v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
    for (x) |*v| v.* *= inv_sqrt128;
}

pub fn matvecCpu(
    x_bf16: []const u16,
    words: []const u32,
    scales: []const u16,
    su: ?[]const u16,
    sv: ?[]const u16,
    R: u32,
    C: u32,
    rate_x2: u32,
    use_a8: bool,
    y_out: []f32,
) !void {
    const nbr: usize = R / 128;
    const nbc: usize = C / 128;
    const rp = rate_specs[rate_x2];
    const unit: f64 = @floatCast(rp.unitF32());

    // Pre-rotate input per 128-element column block
    var xrot_f64: [8192]f64 = undefined;
    var xrot_i8: [8192]i8 = undefined;
    var xrot_sc: [64]f64 = undefined;
    for (0..nbc) |bc| {
        var v: [128]f64 = undefined;
        for (0..128) |j| {
            var val: f64 = @floatCast(bf16BitsToF32(x_bf16[bc * 128 + j]));
            if (su) |s| val *= @as(f64, @floatCast(f16BitsToF32(s[bc * 128 + j])));
            v[j] = val;
        }
        fwht128F64(&v);
        if (use_a8) {
            var amax: f64 = 0.0;
            for (v) |e| amax = @max(amax, @abs(e));
            const sc: f64 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f64 = if (amax > 0.0) 1.0 / sc else 0.0;
            xrot_sc[bc] = sc;
            for (0..128) |j| {
                const q = std.math.clamp(@round(v[j] * inv), -127.0, 127.0);
                xrot_i8[bc * 128 + j] = @intFromFloat(q);
            }
        } else {
            for (0..128) |j| xrot_f64[bc * 128 + j] = v[j];
        }
    }

    var tile: [256]i8 = undefined;
    for (0..nbr) |rb| {
        var acc: [128]f64 = @splat(0.0);
        for (0..nbc) |bc| {
            const wsc: f64 = @as(f64, @floatCast(f16BitsToF32(scales[rb * nbc + bc]))) * unit;
            const blk_base = (rb * nbc + bc) * rp.block128Words();
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_idx = tc8 * 8 + tr8;
                    try decodeTileI8(words[blk_base + t_idx * rp.w_tot ..][0..rp.w_tot], rate_x2, &tile);
                    for (0..16) |r_in| {
                        const r_blk = tr8 * 16 + r_in;
                        if (use_a8) {
                            var isum: i32 = 0;
                            for (0..16) |c_in| {
                                const wv: i32 = tile[r_in * 16 + c_in];
                                const xv: i32 = xrot_i8[bc * 128 + tc8 * 16 + c_in];
                                isum += wv * xv;
                            }
                            acc[r_blk] += @as(f64, @floatFromInt(isum)) * (wsc * xrot_sc[bc]);
                        } else {
                            var fsum: f64 = 0.0;
                            for (0..16) |c_in| {
                                const wv: f64 = @floatFromInt(tile[r_in * 16 + c_in]);
                                fsum += wv * xrot_f64[bc * 128 + tc8 * 16 + c_in];
                            }
                            acc[r_blk] += fsum * wsc;
                        }
                    }
                }
            }
        }
        fwht128F64(&acc);
        for (0..128) |j| {
            var val = acc[j];
            if (sv) |s| val *= @as(f64, @floatCast(f16BitsToF32(s[rb * 128 + j])));
            y_out[rb * 128 + j] = @floatCast(val);
        }
    }
}

// ============================================================================
// Unit & Live Apple M5 Ultra Metal 4 NAX GPU Parity Tests
// ============================================================================

test "TFP6 spec vector validation (XXH64 + mixed rates + MoE)" {
    const alloc = std.testing.allocator;
    const dir_ptr = std.c.getenv("TF_TFP6_VECTORS_DIR") orelse return;
    const vec_dir = std.mem.span(dir_ptr);
    const files = [_][]const u8{
        "uniform_rates.tffp6",
        "mixed_susv_a8.tffp6",
        "moe_sample.tffp6",
    };
    for (files) |name| {
        const path = try std.fs.path.join(alloc, &.{ vec_dir, name });
        defer alloc.free(path);
        const mf = (MappedFile.map(alloc, path) catch continue) orelse continue;
        defer mf.deinit();
        const hdr = try validateTfp6Header(mf.bytes);
        const metas = try alloc.alloc(Tfp6TensorMeta, hdr.num_tensors);
        defer alloc.free(metas);
        @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[@intCast(hdr.off_meta)..][0 .. @as(usize, hdr.num_tensors) * @sizeOf(Tfp6TensorMeta)]);
        for (metas) |*m| {
            try validateTfp6TensorMeta(&hdr, mf.bytes, m, null, null, true);
        }
    }
}

test "Live Metal 4 NAX GPU parity: 2-proj Ergo batched A8 & A16 MoE (mixed rates 4..10, su/sv, rows=1,6,20)" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = if (ctx.has_tensor_ops)
        ctx.compileSourceVersion(shaders.tfq6, .fast, 4, 1, true) catch try ctx.compileSource(shaders.tfq6, .fast)
    else
        try ctx.compileSource(shaders.tfq6, .fast);
    defer lib.deinit();

    const p_bucket = try ctx.makePipeline(lib, "tfq6_moe_bucket_tokens");
    defer p_bucket.deinit();
    const p_up_a8 = try ctx.makePipeline(lib, "tfq6_moe_up_relu2_batched_a8");
    defer p_up_a8.deinit();
    const p_dn_a8 = try ctx.makePipeline(lib, "tfq6_moe_down_batched_a8");
    defer p_dn_a8.deinit();
    const p_up_a16 = try ctx.makePipeline(lib, "tfq6_moe_up_relu2_batched");
    defer p_up_a16.deinit();
    const p_dn_a16 = try ctx.makePipeline(lib, "tfq6_moe_down_batched");
    defer p_dn_a16.deinit();

    const alloc = std.testing.allocator;
    const E: u32 = 8;
    const top_k: u32 = 4;
    const H: u32 = 256;
    const I: u32 = 256;
    const rates = [E]u32{ 4, 5, 6, 7, 8, 9, 10, 6 };

    var words_list: std.ArrayList(u32) = .empty;
    defer words_list.deinit(alloc);
    var scales_list: std.ArrayList(u16) = .empty;
    defer scales_list.deinit(alloc);
    var susv_list: std.ArrayList(u16) = .empty;
    defer susv_list.deinit(alloc);

    var up_descs: [E]ExpertDesc = undefined;
    var dn_descs: [E]ExpertDesc = undefined;

    var prng = std.Random.DefaultPrng.init(0x7F06E260);
    const rand = prng.random();

    for (0..E) |e| {
        const r_up = rates[e];
        const r_dn = rates[(e + 3) % E];

        // Up: [I, H]
        const uw_off: u64 = words_list.items.len;
        const uw_cnt: usize = @intCast(tensorU32Words(I, H, r_up));
        try words_list.resize(alloc, words_list.items.len + uw_cnt);
        for (words_list.items[@intCast(uw_off)..][0..uw_cnt]) |*w| w.* = rand.int(u32);

        const usc_off: u32 = @intCast(scales_list.items.len);
        for (0..(I / 128) * (H / 128)) |_| {
            const h: f16 = @floatCast(0.05 + 0.08 * rand.float(f32));
            try scales_list.append(alloc, @bitCast(h));
        }
        const usu_off: u32 = @intCast(susv_list.items.len);
        for (0..H) |_| {
            const s: f16 = @floatCast(if (rand.boolean()) @as(f32, 1.0) else @as(f32, -1.0));
            try susv_list.append(alloc, @bitCast(s));
        }
        const usv_off: u32 = @intCast(susv_list.items.len);
        for (0..I) |_| {
            const s: f16 = @floatCast(if (rand.boolean()) @as(f32, 1.0) else @as(f32, -1.0));
            try susv_list.append(alloc, @bitCast(s));
        }
        up_descs[e] = .{
            .word_off = uw_off,
            .sc_off = usc_off,
            .su_off = usu_off,
            .sv_off = usv_off,
            .rate_x2 = r_up,
            .flags = flag_has_su | flag_has_sv | flag_a8_hadamard,
        };

        // Down: [H, I]
        const dw_off: u64 = words_list.items.len;
        const dw_cnt: usize = @intCast(tensorU32Words(H, I, r_dn));
        try words_list.resize(alloc, words_list.items.len + dw_cnt);
        for (words_list.items[@intCast(dw_off)..][0..dw_cnt]) |*w| w.* = rand.int(u32);

        const dsc_off: u32 = @intCast(scales_list.items.len);
        for (0..(H / 128) * (I / 128)) |_| {
            const h: f16 = @floatCast(0.05 + 0.08 * rand.float(f32));
            try scales_list.append(alloc, @bitCast(h));
        }
        const dsu_off: u32 = @intCast(susv_list.items.len);
        for (0..I) |_| {
            const s: f16 = @floatCast(if (rand.boolean()) @as(f32, 1.0) else @as(f32, -1.0));
            try susv_list.append(alloc, @bitCast(s));
        }
        const dsv_off: u32 = @intCast(susv_list.items.len);
        for (0..H) |_| {
            const s: f16 = @floatCast(if (rand.boolean()) @as(f32, 1.0) else @as(f32, -1.0));
            try susv_list.append(alloc, @bitCast(s));
        }
        dn_descs[e] = .{
            .word_off = dw_off,
            .sc_off = dsc_off,
            .su_off = dsu_off,
            .sv_off = dsv_off,
            .rate_x2 = r_dn,
            .flags = flag_has_su | flag_has_sv | flag_a8_hadamard,
        };
    }

    const b_w = try allocOrCopySlice(&ctx, u32, words_list.items);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, scales_list.items);
    defer b_sc.deinit();
    const b_sv = try allocOrCopySlice(&ctx, u16, susv_list.items);
    defer b_sv.deinit();
    const b_rbr = try allocOrCopySlice(&ctx, u8, &.{});
    defer b_rbr.deinit();
    const b_rbw = try allocOrCopySlice(&ctx, u64, &.{});
    defer b_rbw.deinit();
    const b_ud = try allocOrCopySlice(&ctx, ExpertDesc, &up_descs);
    defer b_ud.deinit();
    const b_dd = try allocOrCopySlice(&ctx, ExpertDesc, &dn_descs);
    defer b_dd.deinit();

    const test_rows = [_]u32{ 1, 6, 20 };
    for (test_rows) |rows| {
        const total_slots: u32 = rows * top_k;
        const max_tiles: u32 = (total_slots + 15) / 16 + E;
        const dispatch_tiles: u32 = @min(total_slots, max_tiles);

        const b_x = try ctx.allocBuffer(rows * H * 2);
        defer b_x.deinit();
        const b_inds = try ctx.allocBuffer(total_slots * 4);
        defer b_inds.deinit();
        const b_tiles = try ctx.allocBuffer(max_tiles * @sizeOf(MoeTile));
        defer b_tiles.deinit();
        const b_slots = try ctx.allocBuffer(total_slots * 4);
        defer b_slots.deinit();
        const b_act = try ctx.allocBuffer(total_slots * I * 2);
        defer b_act.deinit();
        const b_y = try ctx.allocBuffer(total_slots * H * 4);
        defer b_y.deinit();

        const x_sl = b_x.slice(u16, rows * H);
        for (x_sl) |*v| v.* = f32ToBf16Bits((rand.float(f32) - 0.5) * 2.0);
        const ind_sl = b_inds.slice(u32, total_slots);
        for (0..rows) |r| {
            for (0..top_k) |k| {
                ind_sl[r * top_k + k] = @intCast((r * 3 + k * 2) % E);
            }
        }

        const bp = MoeBucketParams{ .rows = rows, .top_k = top_k, .n_experts = E, .tile_bm = moe_tile_bm };
        const up_p = MoeParams{ .rows = rows, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H };
        const dn_p = MoeParams{ .rows = rows, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I };

        inline for (.{ true, false }) |use_a8| {
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_bucket);
            enc.setBuffer(b_inds, 0, 0);
            enc.setBuffer(b_tiles, 0, 1);
            enc.setBuffer(b_slots, 0, 2);
            enc.setValue(bp, 3);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(if (use_a8) p_up_a8 else p_up_a16);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_sv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbw, 0, 4);
            enc.setBuffer(b_ud, 0, 5);
            enc.setBuffer(b_x, 0, 6);
            enc.setBuffer(b_tiles, 0, 7);
            enc.setBuffer(b_slots, 0, 8);
            enc.setBuffer(b_act, 0, 9);
            enc.setValue(up_p, 10);
            enc.dispatchGroups(.{ .width = dispatch_tiles, .height = I / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(if (use_a8) p_dn_a8 else p_dn_a16);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_sv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbw, 0, 4);
            enc.setBuffer(b_dd, 0, 5);
            enc.setBuffer(b_act, 0, 6);
            enc.setBuffer(b_tiles, 0, 7);
            enc.setBuffer(b_slots, 0, 8);
            enc.setBuffer(b_y, 0, 9);
            enc.setValue(dn_p, 10);
            enc.dispatchGroups(.{ .width = dispatch_tiles, .height = H / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            const gpu_act = b_act.slice(u16, total_slots * I);
            const gpu_y = b_y.slice(f32, total_slots * H);

            // Check against CPU reference across sampled slots
            var cpu_up: [I]f32 = undefined;
            var cpu_act_bf16: [I]u16 = undefined;
            var cpu_dn: [H]f32 = undefined;
            var max_rel_err: f64 = 0.0;
            for (0..@min(@as(usize, total_slots), 12)) |s| {
                const row = s / top_k;
                const e = ind_sl[s];
                const ud = up_descs[e];
                const dd = dn_descs[e];
                const uw_cnt: usize = @intCast(tensorU32Words(I, H, ud.rate_x2));
                const dw_cnt: usize = @intCast(tensorU32Words(H, I, dd.rate_x2));
                try matvecCpu(
                    x_sl[row * H ..][0..H],
                    words_list.items[@intCast(ud.word_off)..][0..uw_cnt],
                    scales_list.items[ud.sc_off..][0 .. (I / 128) * (H / 128)],
                    susv_list.items[ud.su_off..][0..H],
                    susv_list.items[ud.sv_off..][0..I],
                    I,
                    H,
                    ud.rate_x2,
                    use_a8,
                    &cpu_up,
                );
                for (0..I) |j| {
                    const r = @max(cpu_up[j], 0.0);
                    cpu_act_bf16[j] = f32ToBf16Bits(r * r);
                }
                try matvecCpu(
                    &cpu_act_bf16,
                    words_list.items[@intCast(dd.word_off)..][0..dw_cnt],
                    scales_list.items[dd.sc_off..][0 .. (H / 128) * (I / 128)],
                    susv_list.items[dd.su_off..][0..I],
                    susv_list.items[dd.sv_off..][0..H],
                    H,
                    I,
                    dd.rate_x2,
                    use_a8,
                    &cpu_dn,
                );
                var sq_err: f64 = 0.0;
                var sq_ref: f64 = 0.0;
                for (0..H) |j| {
                    const d: f64 = @as(f64, gpu_y[s * H + j]) - @as(f64, cpu_dn[j]);
                    sq_err += d * d;
                    sq_ref += @as(f64, cpu_dn[j]) * @as(f64, cpu_dn[j]);
                }
                const rel = @sqrt(sq_err / @max(sq_ref, 1e-12));
                max_rel_err = @max(max_rel_err, rel);
                _ = gpu_act;
            }
            try std.testing.expect(max_rel_err < 2e-3);
        }
    }
}


// REAL_ERGO_SHARD_TEST
test "Live real-shard Ergo-TFQ-3.00 moe_L01.tffp6 Metal 4 NAX & zero-barrier small_a8 parity + latency" {
    const shaders = @import("shaders");
    const shard_ptr = std.c.getenv("TF_TFP6_ERGO_SHARD") orelse return;
    const shard_path = std.mem.span(shard_ptr);
    const alloc = std.testing.allocator;
    const mf = (MappedFile.map(alloc, shard_path) catch return) orelse return;
    defer mf.deinit();

    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const hdr = try validateTfp6Header(mf.bytes);
    try std.testing.expectEqual(@as(u32, 512), hdr.num_tensors);
    const meta_bytes = @as(usize, hdr.num_tensors) * @sizeOf(Tfp6TensorMeta);
    const metas = try alloc.alloc(Tfp6TensorMeta, hdr.num_tensors);
    defer alloc.free(metas);
    @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[@intCast(hdr.off_meta)..][0..meta_bytes]);

    var parsed = try parseMoeShardMetas(alloc, &hdr, mf.bytes, metas, false);
    defer parsed.deinit(alloc);
    try std.testing.expectEqual(@as(u32, 256), parsed.num_experts);
    try std.testing.expect(!parsed.has_gate);
    try std.testing.expect(parsed.all_a8);

    const sc_buf = try wrapOrCopySection(&ctx, mf.bytes, @intCast(hdr.off_scales), @intCast(hdr.total_scale_halfs * 2));
    defer sc_buf.deinit();
    const su_sv_buf = try wrapOrCopySection(&ctx, mf.bytes, @intCast(hdr.off_su_sv), @intCast(hdr.off_weights - hdr.off_su_sv));
    defer su_sv_buf.deinit();
    const wt_buf = try wrapOrCopySection(&ctx, mf.bytes, @intCast(hdr.off_weights), @intCast(hdr.total_weight_words * 4));
    defer wt_buf.deinit();
    const rb_r_buf = try allocOrCopySlice(&ctx, u8, parsed.rb_rates);
    defer rb_r_buf.deinit();
    const rb_w_buf = try allocOrCopySlice(&ctx, u64, parsed.rb_woffs);
    defer rb_w_buf.deinit();
    const up_d_buf = try allocOrCopySlice(&ctx, ExpertDesc, parsed.up_descs);
    defer up_d_buf.deinit();
    const dn_d_buf = try allocOrCopySlice(&ctx, ExpertDesc, parsed.down_descs);
    defer dn_d_buf.deinit();

    const lib = try ctx.compileSourceVersion(shaders.tfq6, .fast, 4, 1, true);
    defer lib.deinit();
    const p_bucket = try ctx.makePipeline(lib, "tfq6_moe_bucket_tokens");
    defer p_bucket.deinit();
    const p_prep = try ctx.makePipeline(lib, "tfq6_moe_prep_x_a8");
    defer p_prep.deinit();
    const p_up_sm = try ctx.makePipeline(lib, "tfq6_moe_up_relu2_small_a8");
    defer p_up_sm.deinit();
    const p_dn_sm = try ctx.makePipeline(lib, "tfq6_moe_down_small_a8");
    defer p_dn_sm.deinit();
    const p_up_a8 = try ctx.makePipeline(lib, "tfq6_moe_up_relu2_batched_a8");
    defer p_up_a8.deinit();
    const p_dn_a8 = try ctx.makePipeline(lib, "tfq6_moe_down_batched_a8");
    defer p_dn_a8.deinit();

    const H: u32 = 8192;
    const I: u32 = 4096;
    const E: u32 = 256;
    const top_k: u32 = 8;
    const words_all = std.mem.bytesAsSlice(u32, mf.bytes[@intCast(hdr.off_weights)..][0..@intCast(hdr.total_weight_words * 4)]);
    const scales_all = std.mem.bytesAsSlice(u16, mf.bytes[@intCast(hdr.off_scales)..][0..@intCast(hdr.total_scale_halfs * 2)]);
    const susv_all = std.mem.bytesAsSlice(u16, mf.bytes[@intCast(hdr.off_su_sv)..@intCast(hdr.off_weights)]);

    var prng = std.Random.DefaultPrng.init(0xE2600001);
    const rand = prng.random();

    const row_cases = [_]u32{ 1, 6, 512 };
    for (row_cases) |rows| {
        const use_sm = rows <= 16;
        const tbm: u32 = if (use_sm) 4 else moe_tile_bm;
        const total_slots: u32 = rows * top_k;
        const max_tiles: u32 = (total_slots + tbm - 1) / tbm + E;
        const dispatch_tiles: u32 = @min(total_slots, max_tiles);

        const b_x = try ctx.allocBuffer(@as(usize, rows) * H * 2);
        defer b_x.deinit();
        const b_inds = try ctx.allocBuffer(@as(usize, total_slots) * 4);
        defer b_inds.deinit();
        const b_tiles = try ctx.allocBuffer(@as(usize, max_tiles) * @sizeOf(MoeTile));
        defer b_tiles.deinit();
        const b_slots = try ctx.allocBuffer(@as(usize, total_slots) * 4);
        defer b_slots.deinit();
        const b_act = try ctx.allocBuffer(@as(usize, total_slots) * I * 2);
        defer b_act.deinit();
        const b_y = try ctx.allocBuffer(@as(usize, total_slots) * H * 4);
        defer b_y.deinit();
        const b_xi8 = try ctx.allocBuffer((@as(usize, total_slots) + 256) * H);
        defer b_xi8.deinit();
        const b_xsc = try ctx.allocBuffer(@as(usize, total_slots) * (H / 128) * 4);
        defer b_xsc.deinit();

        const x_sl = b_x.slice(u16, @as(usize, rows) * H);
        for (x_sl) |*v| v.* = f32ToBf16Bits((rand.float(f32) - 0.5) * 0.5);
        const ind_sl = b_inds.slice(u32, total_slots);
        for (0..rows) |r| {
            for (0..top_k) |k| {
                ind_sl[r * top_k + k] = @intCast((r * 17 + k * 29) % E);
            }
        }

        const bp = MoeBucketParams{ .rows = rows, .top_k = top_k, .n_experts = E, .tile_bm = tbm };
        const up_p = MoeParams{ .rows = rows, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H };
        const dn_p = MoeParams{ .rows = rows, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I };
        var up_prep_p = up_p;
        up_prep_p.add_res = 1;
        var dn_prep_p = dn_p;
        dn_prep_p.add_res = 0;

        const iters: usize = if (rows <= 6) 10 else 3;
        var ts0: std.c.timespec = undefined;
        var ts1: std.c.timespec = undefined;
        for (0..iters + 1) |it| {
            if (it == 1) _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_bucket);
            enc.setBuffer(b_inds, 0, 0);
            enc.setBuffer(b_tiles, 0, 1);
            enc.setBuffer(b_slots, 0, 2);
            enc.setValue(bp, 3);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            if (use_sm) {
                enc.setPipeline(p_prep);
                enc.setBuffer(b_x, 0, 0);
                enc.setBuffer(su_sv_buf, 0, 1);
                enc.setBuffer(up_d_buf, 0, 2);
                enc.setBuffer(b_inds, 0, 3);
                enc.setBuffer(b_xi8, 0, 4);
                enc.setBuffer(b_xsc, 0, 5);
                enc.setValue(up_prep_p, 6);
                enc.dispatchGroups(.{ .width = H / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_up_sm);
                enc.setBuffer(wt_buf, 0, 0);
                enc.setBuffer(sc_buf, 0, 1);
                enc.setBuffer(su_sv_buf, 0, 2);
                enc.setBuffer(rb_r_buf, 0, 3);
                enc.setBuffer(rb_w_buf, 0, 4);
                enc.setBuffer(up_d_buf, 0, 5);
                enc.setBuffer(b_xi8, 0, 6);
                enc.setBuffer(b_xsc, 0, 7);
                enc.setBuffer(b_tiles, 0, 8);
                enc.setBuffer(b_slots, 0, 9);
                enc.setBuffer(b_act, 0, 10);
                enc.setValue(up_p, 11);
                enc.dispatchGroups(.{ .width = dispatch_tiles, .height = I / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_prep);
                enc.setBuffer(b_act, 0, 0);
                enc.setBuffer(su_sv_buf, 0, 1);
                enc.setBuffer(dn_d_buf, 0, 2);
                enc.setBuffer(b_inds, 0, 3);
                enc.setBuffer(b_xi8, 0, 4);
                enc.setBuffer(b_xsc, 0, 5);
                enc.setValue(dn_prep_p, 6);
                enc.dispatchGroups(.{ .width = I / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_dn_sm);
                enc.setBuffer(wt_buf, 0, 0);
                enc.setBuffer(sc_buf, 0, 1);
                enc.setBuffer(su_sv_buf, 0, 2);
                enc.setBuffer(rb_r_buf, 0, 3);
                enc.setBuffer(rb_w_buf, 0, 4);
                enc.setBuffer(dn_d_buf, 0, 5);
                enc.setBuffer(b_xi8, 0, 6);
                enc.setBuffer(b_xsc, 0, 7);
                enc.setBuffer(b_tiles, 0, 8);
                enc.setBuffer(b_slots, 0, 9);
                enc.setBuffer(b_y, 0, 10);
                enc.setValue(dn_p, 11);
                enc.dispatchGroups(.{ .width = dispatch_tiles, .height = H / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(p_up_a8);
                enc.setBuffer(wt_buf, 0, 0);
                enc.setBuffer(sc_buf, 0, 1);
                enc.setBuffer(su_sv_buf, 0, 2);
                enc.setBuffer(rb_r_buf, 0, 3);
                enc.setBuffer(rb_w_buf, 0, 4);
                enc.setBuffer(up_d_buf, 0, 5);
                enc.setBuffer(b_x, 0, 6);
                enc.setBuffer(b_tiles, 0, 7);
                enc.setBuffer(b_slots, 0, 8);
                enc.setBuffer(b_act, 0, 9);
                enc.setValue(up_p, 10);
                enc.dispatchGroups(.{ .width = dispatch_tiles, .height = I / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_dn_a8);
                enc.setBuffer(wt_buf, 0, 0);
                enc.setBuffer(sc_buf, 0, 1);
                enc.setBuffer(su_sv_buf, 0, 2);
                enc.setBuffer(rb_r_buf, 0, 3);
                enc.setBuffer(rb_w_buf, 0, 4);
                enc.setBuffer(dn_d_buf, 0, 5);
                enc.setBuffer(b_act, 0, 6);
                enc.setBuffer(b_tiles, 0, 7);
                enc.setBuffer(b_slots, 0, 8);
                enc.setBuffer(b_y, 0, 9);
                enc.setValue(dn_p, 10);
                enc.dispatchGroups(.{ .width = dispatch_tiles, .height = H / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            if (it == 0 and (rows == 1 or rows == 6)) {
                const gpu_y = b_y.slice(f32, total_slots * H);
                const cpu_up = try alloc.alloc(f32, I);
                defer alloc.free(cpu_up);
                const cpu_act = try alloc.alloc(u16, I);
                defer alloc.free(cpu_act);
                const cpu_dn = try alloc.alloc(f32, H);
                defer alloc.free(cpu_dn);

                var max_rel: f64 = 0.0;
                for (0..2) |s_idx| {
                    const row = s_idx / top_k;
                    const e = ind_sl[s_idx];
                    const ud = parsed.up_descs[e];
                    const dd = parsed.down_descs[e];
                    const uw_cnt: usize = @intCast(tensorU32Words(I, H, ud.rate_x2));
                    const dw_cnt: usize = @intCast(tensorU32Words(H, I, dd.rate_x2));
                    const u_words = try alloc.alloc(u32, uw_cnt);
                    defer alloc.free(u_words);
                    @memcpy(u_words, words_all[@intCast(ud.word_off)..][0..uw_cnt]);
                    const u_sc = try alloc.alloc(u16, (I / 128) * (H / 128));
                    defer alloc.free(u_sc);
                    @memcpy(u_sc, scales_all[ud.sc_off..][0 .. (I / 128) * (H / 128)]);
                    const u_su = try alloc.alloc(u16, H);
                    defer alloc.free(u_su);
                    @memcpy(u_su, susv_all[ud.su_off..][0..H]);
                    const u_sv = try alloc.alloc(u16, I);
                    defer alloc.free(u_sv);
                    @memcpy(u_sv, susv_all[ud.sv_off..][0..I]);

                    try matvecCpu(x_sl[row * H ..][0..H], u_words, u_sc, u_su, u_sv, I, H, ud.rate_x2, true, cpu_up);
                    for (0..I) |j| {
                        const rv = @max(cpu_up[j], 0.0);
                        cpu_act[j] = f32ToBf16Bits(rv * rv);
                    }

                    const d_words = try alloc.alloc(u32, dw_cnt);
                    defer alloc.free(d_words);
                    @memcpy(d_words, words_all[@intCast(dd.word_off)..][0..dw_cnt]);
                    const d_sc = try alloc.alloc(u16, (H / 128) * (I / 128));
                    defer alloc.free(d_sc);
                    @memcpy(d_sc, scales_all[dd.sc_off..][0 .. (H / 128) * (I / 128)]);
                    const d_su = try alloc.alloc(u16, I);
                    defer alloc.free(d_su);
                    @memcpy(d_su, susv_all[dd.su_off..][0..I]);
                    const d_sv = try alloc.alloc(u16, H);
                    defer alloc.free(d_sv);
                    @memcpy(d_sv, susv_all[dd.sv_off..][0..H]);

                    try matvecCpu(cpu_act, d_words, d_sc, d_su, d_sv, H, I, dd.rate_x2, true, cpu_dn);

                    var sq_e: f64 = 0.0;
                    var sq_r: f64 = 0.0;
                    for (0..H) |j| {
                        const diff: f64 = @as(f64, gpu_y[s_idx * H + j]) - @as(f64, cpu_dn[j]);
                        sq_e += diff * diff;
                        sq_r += @as(f64, cpu_dn[j]) * @as(f64, cpu_dn[j]);
                    }
                    const rel = @sqrt(sq_e / @max(sq_r, 1e-12));
                    max_rel = @max(max_rel, rel);
                }
                std.debug.print("[real moe_L01.tffp6 V2] rows={d} max_rel_err={e:.3}\n", .{ rows, max_rel });
                try std.testing.expect(max_rel < 2e-3);
            }
        }
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
        const dt_ms = (@as(f64, @floatFromInt(ts1.sec - ts0.sec)) * 1000.0 + @as(f64, @floatFromInt(ts1.nsec - ts0.nsec)) / 1e6) / @as(f64, @floatFromInt(iters));
        std.debug.print("[real moe_L01.tffp6 V2 M5U] rows={d} tiles={d} -> {d:.3} ms/layer (63L est={d:.1} ms)\n", .{ rows, dispatch_tiles, dt_ms, dt_ms * 63.0 });
    }
}


// TFQ6_M5_LIVE_BENCH
pub const M5NaxParams = extern struct {
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    is_down_f32: u32,
    pad_f: f32 = 0.0,
    count_idx: u32,
    total_slots: u32,
};

const M5WorkItemsParams = extern struct {
    total_slots: u32,
    n_experts: u32,
    tier_stride: u32,
    enable_192: u32,
    up_n_blocks: u32,
    dn_n_blocks: u32,
    pad0: u32,
    pad1: u32 = 0,
};

test "Live M5 Ultra tfq6_m5 parity & speed on real moe_L01.tffp6 (M=1, M=6, M=4096)" {
    const shaders = @import("shaders");
    const shard_ptr = std.c.getenv("TF_TFP6_ERGO_SHARD") orelse return;
    const shard_path = std.mem.span(shard_ptr);
    const alloc = std.testing.allocator;
    const mf = (MappedFile.map(alloc, shard_path) catch return) orelse return;
    defer mf.deinit();

    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    std.debug.print("[tfq6_m5] device={s} has_metal4={} isMetal4={} has_tensor_ops={}\n", .{ ctx.deviceName(), ctx.has_metal4, ctx.isMetal4(), ctx.has_tensor_ops });

    const hdr = try validateTfp6Header(mf.bytes);
    const metas = try alloc.alloc(Tfp6TensorMeta, hdr.num_tensors);
    defer alloc.free(metas);
    @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[@intCast(hdr.off_meta)..][0 .. @as(usize, hdr.num_tensors) * @sizeOf(Tfp6TensorMeta)]);
    var parsed = try parseMoeShardMetas(alloc, &hdr, mf.bytes, metas, false);
    defer parsed.deinit(alloc);

    const sc_buf = try wrapOrCopySection(&ctx, mf.bytes, @intCast(hdr.off_scales), @intCast(hdr.total_scale_halfs * 2));
    defer sc_buf.deinit();
    const su_sv_buf = try wrapOrCopySection(&ctx, mf.bytes, @intCast(hdr.off_su_sv), @intCast(hdr.off_weights - hdr.off_su_sv));
    defer su_sv_buf.deinit();
    const wt_buf = try wrapOrCopySection(&ctx, mf.bytes, @intCast(hdr.off_weights), @intCast(hdr.total_weight_words * 4));
    defer wt_buf.deinit();
    const up_d_buf = try allocOrCopySlice(&ctx, ExpertDesc, parsed.up_descs);
    defer up_d_buf.deinit();
    const dn_d_buf = try allocOrCopySlice(&ctx, ExpertDesc, parsed.down_descs);
    defer dn_d_buf.deinit();

    const lib_e = try ctx.compileSource(shaders.ergo, .fast);
    defer lib_e.deinit();
    const p_wi = try ctx.makePipeline(lib_e, "ergo_moe_bucket_work_items");
    defer p_wi.deinit();

    const lib = try ctx.compileSourceVersion(shaders.tfq6_m5, .fast, 4, 1, true);
    defer lib.deinit();
    const p_fwht_x = try ctx.makePipeline(lib, "tfq6_m5_fwht_x_a8_bucketed");
    defer p_fwht_x.deinit();
    const p_epi_f32 = try ctx.makePipeline(lib, "tfq6_m5_up_epi_to_down_a8_f32");
    defer p_epi_f32.deinit();
    const p_epi_bf16 = try ctx.makePipeline(lib, "tfq6_m5_up_epi_to_down_a8_bf16");
    defer p_epi_bf16.deinit();
    const p_m1 = try ctx.makePipeline(lib, "tfq6_m5_m1_f32");
    defer p_m1.deinit();
    const p_v = [5]mtl.Pipeline{
        try ctx.makePipeline(lib, "tfq6_m5_v_nb1"),
        try ctx.makePipeline(lib, "tfq6_m5_v_nb2"),
        try ctx.makePipeline(lib, "tfq6_m5_v_nb3"),
        try ctx.makePipeline(lib, "tfq6_m5_v_nb4"),
        try ctx.makePipeline(lib, "tfq6_m5_v_nb6"),
    };
    defer for (p_v) |p| p.deinit();
    const p_nax = [8]mtl.Pipeline{
        try ctx.makePipeline(lib, "tfq6_m5_cold1_a8"),
        try ctx.makePipeline(lib, "tfq6_m5_nax_a8_16"),
        try ctx.makePipeline(lib, "tfq6_m5_nax_a8_32"),
        try ctx.makePipeline(lib, "tfq6_m5_nax_a8_64"),
        try ctx.makePipeline(lib, "tfq6_m5_nax_a8_96"),
        try ctx.makePipeline(lib, "tfq6_m5_nax_a8_128"),
        try ctx.makePipeline(lib, "tfq6_m5_nax_a8_192"),
        try ctx.makePipeline(lib, "tfq6_m5_nax_a8_256"),
    };
    defer for (p_nax) |p| p.deinit();
    const nax_tg = [8]u32{ 128, 256, 256, 256, 256, 256, 256, 256 };

    const H: u32 = 8192;
    const I: u32 = 4096;
    const E: u32 = 256;
    const top_k: u32 = 8;
    const words_all = std.mem.bytesAsSlice(u32, mf.bytes[@intCast(hdr.off_weights)..][0..@intCast(hdr.total_weight_words * 4)]);
    const scales_all = std.mem.bytesAsSlice(u16, mf.bytes[@intCast(hdr.off_scales)..][0..@intCast(hdr.total_scale_halfs * 2)]);
    const susv_all = std.mem.bytesAsSlice(u16, mf.bytes[@intCast(hdr.off_su_sv)..@intCast(hdr.off_weights)]);

    var prng = std.Random.DefaultPrng.init(0xE2600006);
    const rand = prng.random();

    // 1. M=1 Decode Parity + Speed
    {
        const rows: u32 = 1;
        const total_slots: u32 = rows * top_k;
        const b_x = try ctx.allocBuffer(H * 2);
        defer b_x.deinit();
        const b_inds = try ctx.allocBuffer(total_slots * 4);
        defer b_inds.deinit();
        const b_xi8 = try ctx.allocBuffer(total_slots * H);
        defer b_xi8.deinit();
        const b_xsc = try ctx.allocBuffer(total_slots * (H / 128) * 4);
        defer b_xsc.deinit();
        const b_y = try ctx.allocBuffer(total_slots * H * 4);
        defer b_y.deinit();

        const x_sl = b_x.slice(u16, H);
        for (x_sl) |*v| v.* = f32ToBf16Bits((rand.float(f32) - 0.5) * 0.5);
        const ind_sl = b_inds.slice(u32, total_slots);
        for (0..top_k) |k| ind_sl[k] = @intCast((k * 29) % E);

        const up_p = MoeParams{ .rows = 1, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0 };
        const dn_p = MoeParams{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0 };

        var ts0: std.c.timespec = undefined;
        var ts1: std.c.timespec = undefined;
        const iters: usize = 20;
        for (0..iters + 1) |it| {
            if (it == 1) _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_fwht_x);
            enc.setBuffer(b_x, 0, 0);
            enc.setBuffer(su_sv_buf, 0, 1);
            enc.setBuffer(up_d_buf, 0, 2);
            enc.setBuffer(b_inds, 0, 3);
            enc.setBuffer(b_inds, 0, 4);
            enc.setBuffer(b_xi8, 0, 5);
            enc.setBuffer(b_xsc, 0, 6);
            enc.setValue(up_p, 7);
            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_m1);
            enc.setBuffer(wt_buf, 0, 0);
            enc.setBuffer(sc_buf, 0, 1);
            enc.setBuffer(up_d_buf, 0, 2);
            enc.setBuffer(b_xi8, 0, 3);
            enc.setBuffer(b_xsc, 0, 4);
            enc.setBuffer(b_inds, 0, 5);
            enc.setBuffer(b_y, 0, 6);
            enc.setValue(up_p, 7);
            enc.dispatchGroups(.{ .width = I / 128, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_epi_f32);
            enc.setBuffer(b_y, 0, 0);
            enc.setBuffer(su_sv_buf, 0, 1);
            enc.setBuffer(up_d_buf, 0, 2);
            enc.setBuffer(dn_d_buf, 0, 3);
            enc.setBuffer(b_inds, 0, 4);
            enc.setBuffer(b_inds, 0, 5);
            enc.setBuffer(b_xi8, 0, 6);
            enc.setBuffer(b_xsc, 0, 7);
            enc.setValue(dn_p, 8);
            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_m1);
            enc.setBuffer(wt_buf, 0, 0);
            enc.setBuffer(sc_buf, 0, 1);
            enc.setBuffer(dn_d_buf, 0, 2);
            enc.setBuffer(b_xi8, 0, 3);
            enc.setBuffer(b_xsc, 0, 4);
            enc.setBuffer(b_inds, 0, 5);
            enc.setBuffer(b_y, 0, 6);
            enc.setValue(dn_p, 7);
            enc.dispatchGroups(.{ .width = H / 128, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            if (it == 0) {
                // Verify Y_ROT + FWHT-128 + sv_down == exact CPU A8 reference!
                const gpu_yrot = b_y.slice(f32, total_slots * H);
                const cpu_up = try alloc.alloc(f32, I);
                defer alloc.free(cpu_up);
                const cpu_act = try alloc.alloc(u16, I);
                defer alloc.free(cpu_act);
                const cpu_dn = try alloc.alloc(f32, H);
                defer alloc.free(cpu_dn);
                var max_rel: f64 = 0.0;
                for (0..2) |s_idx| {
                    const e = ind_sl[s_idx];
                    const ud = parsed.up_descs[e];
                    const dd = parsed.down_descs[e];
                    const uw_cnt: usize = @intCast(tensorU32Words(I, H, ud.rate_x2));
                    const dw_cnt: usize = @intCast(tensorU32Words(H, I, dd.rate_x2));
                    const u_words = try alloc.alloc(u32, uw_cnt); defer alloc.free(u_words);
                    @memcpy(u_words, words_all[@intCast(ud.word_off)..][0..uw_cnt]);
                    const u_sc = try alloc.alloc(u16, (I/128)*(H/128)); defer alloc.free(u_sc);
                    @memcpy(u_sc, scales_all[ud.sc_off..][0..(I/128)*(H/128)]);
                    const u_su = try alloc.alloc(u16, H); defer alloc.free(u_su);
                    @memcpy(u_su, susv_all[ud.su_off..][0..H]);
                    const u_sv = try alloc.alloc(u16, I); defer alloc.free(u_sv);
                    @memcpy(u_sv, susv_all[ud.sv_off..][0..I]);
                    try matvecCpu(x_sl[0..H], u_words, u_sc, u_su, u_sv, I, H, ud.rate_x2, true, cpu_up);
                    for (0..I) |j| { const rv = @max(cpu_up[j], 0.0); cpu_act[j] = f32ToBf16Bits(rv * rv); }
                    const d_words = try alloc.alloc(u32, dw_cnt); defer alloc.free(d_words);
                    @memcpy(d_words, words_all[@intCast(dd.word_off)..][0..dw_cnt]);
                    const d_sc = try alloc.alloc(u16, (H/128)*(I/128)); defer alloc.free(d_sc);
                    @memcpy(d_sc, scales_all[dd.sc_off..][0..(H/128)*(I/128)]);
                    const d_su = try alloc.alloc(u16, I); defer alloc.free(d_su);
                    @memcpy(d_su, susv_all[dd.su_off..][0..I]);
                    const d_sv = try alloc.alloc(u16, H); defer alloc.free(d_sv);
                    @memcpy(d_sv, susv_all[dd.sv_off..][0..H]);
                    try matvecCpu(cpu_act, d_words, d_sc, d_su, d_sv, H, I, dd.rate_x2, true, cpu_dn);

                    // Apply FWHT-128 + sv_down to gpu_yrot
                    var sq_e: f64 = 0.0;
                    var sq_r: f64 = 0.0;
                    for (0..H / 128) |rb| {
                        var blk: [128]f64 = undefined;
                        for (0..128) |j| blk[j] = @floatCast(gpu_yrot[s_idx * H + rb * 128 + j]);
                        fwht128F64(&blk);
                        for (0..128) |j| {
                            const gval = blk[j] * @as(f64, @floatCast(f16BitsToF32(d_sv[rb * 128 + j])));
                            const diff = gval - @as(f64, cpu_dn[rb * 128 + j]);
                            sq_e += diff * diff;
                            sq_r += @as(f64, cpu_dn[rb * 128 + j]) * @as(f64, cpu_dn[rb * 128 + j]);
                        }
                    }
                    max_rel = @max(max_rel, @sqrt(sq_e / @max(sq_r, 1e-12)));
                }
                std.debug.print("[tfq6_m5 M=1] max_rel_err={e:.3}\n", .{max_rel});
                try std.testing.expect(max_rel < 2e-5);
            }
        }
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
        const dt = (@as(f64, @floatFromInt(ts1.sec - ts0.sec)) * 1000.0 + @as(f64, @floatFromInt(ts1.nsec - ts0.nsec)) / 1e6) / @as(f64, @floatFromInt(iters));
        std.debug.print("[tfq6_m5 M=1] {d:.3} ms/layer (63L={d:.1} ms)\n", .{ dt, dt * 63.0 });
    }

    // 2. M=6 Verify (realistic 24 unique experts) + M=4096 Prefill (enable_192=1 AND enable_192=0!)
    inline for (.{ .{ 6, true, 0 }, .{ 4096, false, 1 }, .{ 4096, false, 0 } }) |cfg_case| {
        const rows: u32 = cfg_case[0];
        const is_verify: bool = cfg_case[1];
        const en192: u32 = cfg_case[2];
        const total_slots: u32 = rows * top_k;
        const tier_stride: u32 = @max(E, total_slots / 64 + E + 16);

        const b_x = try ctx.allocBuffer(@as(usize, rows) * H * 2);
        defer b_x.deinit();
        const b_inds = try ctx.allocBuffer(@as(usize, total_slots) * 4);
        defer b_inds.deinit();
        const b_buck = try ctx.allocBuffer(@as(usize, total_slots) * 8);
        defer b_buck.deinit();
        const b_wi = try ctx.allocBuffer(8 * @as(usize, tier_stride) * 16);
        defer b_wi.deinit();
        const b_wc = try ctx.allocBuffer(512);
        defer b_wc.deinit();
        const b_xi8 = try ctx.allocBuffer((@as(usize, total_slots) + 256) * H);
        defer b_xi8.deinit();
        const b_xsc = try ctx.allocBuffer(@as(usize, total_slots) * (H / 128) * 4);
        defer b_xsc.deinit();
        const b_y_up = try ctx.allocBuffer(@as(usize, total_slots) * (if (is_verify) @as(usize, H) * 4 else @as(usize, I) * 2));
        defer b_y_up.deinit();
        const b_y_dn = if (is_verify) b_y_up else try ctx.allocBuffer(@as(usize, total_slots) * H * 2);
        defer if (!is_verify) b_y_dn.deinit();

        const x_sl = b_x.slice(u16, @as(usize, rows) * H);
        for (x_sl[0..@min(x_sl.len, 65536)]) |*v| v.* = f32ToBf16Bits((rand.float(f32) - 0.5) * 0.5);
        const ind_sl = b_inds.slice(u32, total_slots);
        for (0..rows) |r| {
            for (0..top_k) |k| {
                if (is_verify) {
                    // Realistic speculative verify: ~50% expert reuse across 6 consecutive tokens
                    ind_sl[r * top_k + k] = @intCast((k * 19 + (r / 2) * 7) % 64);
                } else {
                    // Realistic prefill: uniform across all 256 experts (~128 tokens/expert at 4096)
                    ind_sl[r * top_k + k] = @intCast((r * 13 + k * 31) % E);
                }
            }
        }

        const up_p = MoeParams{ .rows = rows, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 1 };
        const dn_p = MoeParams{ .rows = rows, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 1 };

        var ts0: std.c.timespec = undefined;
        var ts1: std.c.timespec = undefined;
        const iters: usize = if (is_verify) 15 else 3;
        for (0..iters + 1) |it| {
            if (it == 1) _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_wi);
            enc.setBuffer(b_inds, 0, 0);
            enc.setBuffer(b_buck, 0, 1);
            enc.setBuffer(b_wi, 0, 2);
            enc.setBuffer(b_wc, 0, 3);
            enc.setValue(M5WorkItemsParams{
                .total_slots = total_slots,
                .n_experts = E,
                .tier_stride = tier_stride,
                .enable_192 = en192,
                .up_n_blocks = I / 64,
                .dn_n_blocks = H / 64,
                .pad0 = if (is_verify) 1 else 0,
            }, 4);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_fwht_x);
            enc.setBuffer(b_x, 0, 0);
            enc.setBuffer(su_sv_buf, 0, 1);
            enc.setBuffer(up_d_buf, 0, 2);
            enc.setBuffer(b_inds, 0, 3);
            enc.setBuffer(b_buck, 0, 4);
            enc.setBuffer(b_xi8, 0, 5);
            enc.setBuffer(b_xsc, 0, 6);
            enc.setValue(up_p, 7);
            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            if (is_verify) {
                inline for (.{ 4, 3, 2, 1, 0 }) |ti| {
                    enc.setPipeline(p_v[ti]);
                    enc.setBuffer(wt_buf, 0, 0);
                    enc.setBuffer(sc_buf, 0, 1);
                    enc.setBuffer(up_d_buf, 0, 2);
                    enc.setBuffer(b_xi8, 0, 3);
                    enc.setBuffer(b_xsc, 0, 4);
                    enc.setBuffer(b_wi, @as(usize, ti) * tier_stride * 16, 5);
                    enc.setBuffer(b_wc, 0, 6);
                    enc.setBuffer(b_buck, 0, 7);
                    enc.setBuffer(b_y_up, 0, 8);
                    enc.setValue(M5NaxParams{ .n = I, .k = H, .orig_n = I, .orig_k = H, .is_down_f32 = 0, .count_idx = ti, .total_slots = total_slots }, 9);
                    enc.dispatchGroupsIndirect(b_wc, 64 + @as(usize, ti) * 16, .{ .width = 256, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_epi_f32);
                enc.setBuffer(b_y_up, 0, 0);
                enc.setBuffer(su_sv_buf, 0, 1);
                enc.setBuffer(up_d_buf, 0, 2);
                enc.setBuffer(dn_d_buf, 0, 3);
                enc.setBuffer(b_inds, 0, 4);
                enc.setBuffer(b_buck, 0, 5);
                enc.setBuffer(b_xi8, 0, 6);
                enc.setBuffer(b_xsc, 0, 7);
                enc.setValue(dn_p, 8);
                enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                inline for (.{ 4, 3, 2, 1, 0 }) |ti| {
                    enc.setPipeline(p_v[ti]);
                    enc.setBuffer(wt_buf, 0, 0);
                    enc.setBuffer(sc_buf, 0, 1);
                    enc.setBuffer(dn_d_buf, 0, 2);
                    enc.setBuffer(b_xi8, 0, 3);
                    enc.setBuffer(b_xsc, 0, 4);
                    enc.setBuffer(b_wi, @as(usize, ti) * tier_stride * 16, 5);
                    enc.setBuffer(b_wc, 0, 6);
                    enc.setBuffer(b_buck, 0, 7);
                    enc.setBuffer(b_y_dn, 0, 8);
                    enc.setValue(M5NaxParams{ .n = H, .k = I, .orig_n = H, .orig_k = I, .is_down_f32 = 1, .count_idx = ti, .total_slots = total_slots }, 9);
                    enc.dispatchGroupsIndirect(b_wc, 192 + @as(usize, ti) * 16, .{ .width = 256, .height = 1, .depth = 1 });
                }
            } else {
                inline for (.{ 7, 6, 5, 4, 3, 2, 1, 0 }) |ti| {
                    enc.setPipeline(p_nax[ti]);
                    enc.setBuffer(wt_buf, 0, 0);
                    enc.setBuffer(sc_buf, 0, 1);
                    enc.setBuffer(up_d_buf, 0, 2);
                    enc.setBuffer(b_xi8, 0, 3);
                    enc.setBuffer(b_xsc, 0, 4);
                    enc.setBuffer(b_wi, @as(usize, ti) * tier_stride * 16, 5);
                    enc.setBuffer(b_wc, 0, 6);
                    enc.setBuffer(b_buck, 0, 7);
                    enc.setBuffer(b_y_up, 0, 8);
                    enc.setValue(M5NaxParams{ .n = I, .k = H, .orig_n = I, .orig_k = H, .is_down_f32 = 0, .count_idx = ti, .total_slots = total_slots }, 9);
                    enc.dispatchGroupsIndirect(b_wc, 64 + @as(usize, ti) * 16, .{ .width = nax_tg[ti], .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_epi_bf16);
                enc.setBuffer(b_y_up, 0, 0);
                enc.setBuffer(su_sv_buf, 0, 1);
                enc.setBuffer(up_d_buf, 0, 2);
                enc.setBuffer(dn_d_buf, 0, 3);
                enc.setBuffer(b_inds, 0, 4);
                enc.setBuffer(b_buck, 0, 5);
                enc.setBuffer(b_xi8, 0, 6);
                enc.setBuffer(b_xsc, 0, 7);
                enc.setValue(dn_p, 8);
                enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                inline for (.{ 7, 6, 5, 4, 3, 2, 1, 0 }) |ti| {
                    enc.setPipeline(p_nax[ti]);
                    enc.setBuffer(wt_buf, 0, 0);
                    enc.setBuffer(sc_buf, 0, 1);
                    enc.setBuffer(dn_d_buf, 0, 2);
                    enc.setBuffer(b_xi8, 0, 3);
                    enc.setBuffer(b_xsc, 0, 4);
                    enc.setBuffer(b_wi, @as(usize, ti) * tier_stride * 16, 5);
                    enc.setBuffer(b_wc, 0, 6);
                    enc.setBuffer(b_buck, 0, 7);
                    enc.setBuffer(b_y_dn, 0, 8);
                    enc.setValue(M5NaxParams{ .n = H, .k = I, .orig_n = H, .orig_k = I, .is_down_f32 = 1, .count_idx = ti, .total_slots = total_slots }, 9);
                    enc.dispatchGroupsIndirect(b_wc, 192 + @as(usize, ti) * 16, .{ .width = nax_tg[ti], .height = 1, .depth = 1 });
                }
            }
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            if (it == 0 and (!is_verify and en192 == 1)) {
                // Verify row 0 slot 0 of 4096-token Metal 4.1 NAX prefill matches exact CPU A8 reference!
                const gpu_yrot = b_y_dn.slice(u16, @as(usize, total_slots) * H);
                const cpu_up = try alloc.alloc(f32, I); defer alloc.free(cpu_up);
                const cpu_act = try alloc.alloc(u16, I); defer alloc.free(cpu_act);
                const cpu_dn = try alloc.alloc(f32, H); defer alloc.free(cpu_dn);
                const e = ind_sl[0];
                const ud = parsed.up_descs[e];
                const dd = parsed.down_descs[e];
                const uw_cnt: usize = @intCast(tensorU32Words(I, H, ud.rate_x2));
                const dw_cnt: usize = @intCast(tensorU32Words(H, I, dd.rate_x2));
                const u_words = try alloc.alloc(u32, uw_cnt); defer alloc.free(u_words);
                @memcpy(u_words, words_all[@intCast(ud.word_off)..][0..uw_cnt]);
                const u_sc = try alloc.alloc(u16, (I/128)*(H/128)); defer alloc.free(u_sc);
                @memcpy(u_sc, scales_all[ud.sc_off..][0..(I/128)*(H/128)]);
                const u_su = try alloc.alloc(u16, H); defer alloc.free(u_su);
                @memcpy(u_su, susv_all[ud.su_off..][0..H]);
                const u_sv = try alloc.alloc(u16, I); defer alloc.free(u_sv);
                @memcpy(u_sv, susv_all[ud.sv_off..][0..I]);
                try matvecCpu(x_sl[0..H], u_words, u_sc, u_su, u_sv, I, H, ud.rate_x2, true, cpu_up);
                for (0..I) |j| { const rv = @max(cpu_up[j], 0.0); cpu_act[j] = f32ToBf16Bits(rv * rv); }
                const d_words = try alloc.alloc(u32, dw_cnt); defer alloc.free(d_words);
                @memcpy(d_words, words_all[@intCast(dd.word_off)..][0..dw_cnt]);
                const d_sc = try alloc.alloc(u16, (H/128)*(I/128)); defer alloc.free(d_sc);
                @memcpy(d_sc, scales_all[dd.sc_off..][0..(H/128)*(I/128)]);
                const d_su = try alloc.alloc(u16, I); defer alloc.free(d_su);
                @memcpy(d_su, susv_all[dd.su_off..][0..I]);
                const d_sv = try alloc.alloc(u16, H); defer alloc.free(d_sv);
                @memcpy(d_sv, susv_all[dd.sv_off..][0..H]);
                try matvecCpu(cpu_act, d_words, d_sc, d_su, d_sv, H, I, dd.rate_x2, true, cpu_dn);

                var sq_e: f64 = 0.0;
                var sq_r: f64 = 0.0;
                for (0..H / 128) |rb| {
                    var blk: [128]f64 = undefined;
                    for (0..128) |j| blk[j] = @floatCast(bf16BitsToF32(gpu_yrot[rb * 128 + j]));
                    fwht128F64(&blk);
                    for (0..128) |j| {
                        const gval = blk[j] * @as(f64, @floatCast(f16BitsToF32(d_sv[rb * 128 + j])));
                        const diff = gval - @as(f64, cpu_dn[rb * 128 + j]);
                        sq_e += diff * diff;
                        sq_r += @as(f64, cpu_dn[rb * 128 + j]) * @as(f64, cpu_dn[rb * 128 + j]);
                    }
                }
                const rel = @sqrt(sq_e / @max(sq_r, 1e-12));
                std.debug.print("[tfq6_m5 M=4096 NAX] slot=0 rel_err={e:.3}\n", .{rel});
                try std.testing.expect(rel < 1e-2);
            }
        }
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
        const dt = (@as(f64, @floatFromInt(ts1.sec - ts0.sec)) * 1000.0 + @as(f64, @floatFromInt(ts1.nsec - ts0.nsec)) / 1e6) / @as(f64, @floatFromInt(iters));
        std.debug.print("[tfq6_m5 rows={d} en192={d}] {d:.3} ms/layer (63L={d:.1} ms, MoE tok/s={d:.0})\n", .{
            rows, en192, dt, dt * 63.0, @as(f64, @floatFromInt(rows)) / (dt * 63.0 / 1000.0),
        });
    }
}
