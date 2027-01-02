//! Pure-Zig MongrelKV types, configuration, diagnostics, and verbatim BF16 helpers.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const c = @import("c_abi.zig");

pub const max_page_bytes: usize = 256 * 1024 * 1024;
pub const max_manifest_bytes: usize = 4 * 1024 * 1024;
pub const max_inline_bytes_default: usize = 32 * 1024 * 1024;
pub const max_hmac_key_bytes: usize = 65536;

pub const Format = enum {
    mkkv,
    mhsp,
    chsp,

    pub fn name(self: Format) []const u8 {
        return switch (self) {
            .mkkv => "MKKV",
            .mhsp => "MHSP",
            .chsp => "CHSP",
        };
    }
};

pub const EngineArch = enum {
    none,
    gemma4,
    qwen4,
    nemotron,

    pub fn supports(self: EngineArch, fmt: Format) bool {
        return switch (self) {
            .gemma4 => fmt == .mkkv,
            .qwen4 => fmt == .mhsp,
            .nemotron => fmt == .chsp,
            .none => false,
        };
    }

    pub fn name(self: EngineArch) []const u8 {
        return switch (self) {
            .none => "unsupported",
            .gemma4 => "gemma4",
            .qwen4 => "qwen4",
            .nemotron => "nemotron",
        };
    }

    pub fn supportsLossless(self: EngineArch) bool {
        return self == .gemma4;
    }

    pub fn formatName(self: EngineArch) []const u8 {
        return switch (self) {
            .gemma4 => "mkkv",
            .none, .qwen4, .nemotron => "",
        };
    }

    pub fn isHybrid(self: EngineArch) bool {
        _ = self;
        return false;
    }
};

pub const Config = struct {
    allowed_dirs: []const []const u8 = &.{},
    hmac_key_file: ?[]const u8 = null,
    base_fingerprint_file: ?[]const u8 = null,
    allow_inline: bool = false,
    max_page_bytes: usize = max_page_bytes,
    max_inline_bytes: usize = max_inline_bytes_default,
    runtime_oscar_rv_folded: ?bool = null,
    require_system_prompt_sha256: bool = false,
    expected_system_prompt_sha256: ?[]const u8 = null,
    require_base_fingerprint: bool = false,
    expected_vo_basis_sha256: ?[]const u8 = null,
    hmac_key_raw: ?[]const u8 = null,
    /// Opt-in content-addressed immutable path cache (default false: always confined-read + hash per request).
    immutable_page_cache: bool = false,
    digest_cache_max_entries: usize = 512,
    digest_cache_max_bytes: usize = 64 * 1024 * 1024,
    immutable_cache_max_entries: usize = 256,
    immutable_cache_max_bytes: usize = 64 * 1024 * 1024,
    hydrated_cache_max_bytes: usize = 256 * 1024 * 1024,
    hydrated_cache_max_entries: usize = 16,
    /// Pre-resolved policy fields (populated by startup `RuntimeCache` to avoid per-request file I/O).
    cached_hmac_key: ?[]const u8 = null,
    cached_base_fingerprint: ?BaseFingerprint = null,

    pub fn enabled(self: Config) bool {
        return self.allowed_dirs.len > 0 or self.allow_inline;
    }

    pub fn hasPolicyFlags(self: Config) bool {
        return self.hmac_key_file != null or
            self.hmac_key_raw != null or
            self.base_fingerprint_file != null or
            self.runtime_oscar_rv_folded != null or
            self.require_system_prompt_sha256 or
            self.expected_system_prompt_sha256 != null or
            self.require_base_fingerprint or
            self.expected_vo_basis_sha256 != null or
            self.immutable_page_cache;
    }
};

pub const RequestSpec = struct {
    page_path: ?[]const u8 = null,
    page_b64: ?[]const u8 = null,
    manifest_path: ?[]const u8 = null,
    base_fingerprint_path: ?[]const u8 = null,
    pos_offset: u32 = 0,
    tenant_id: []const u8 = "",
    expected_sha256_hex: ?[]const u8 = null,
    expected_crc32: ?u32 = null,
    expected_system_prompt_sha256: ?[]const u8 = null,
    effective_system_prompt: ?[]const u8 = null,
    expected_base_fingerprint_hex: ?[]const u8 = null,
    expected_is_oscar_rv_folded: ?bool = null,
    expected_model_fp: ?[32]u8 = null,
    expected_tokenizer_fp: ?[32]u8 = null,
    expected_adapter_fp: ?[32]u8 = null,
    prefix_tokens: []const u32 = &.{},
};

pub const BaseFingerprint = struct {
    schema_len: usize = 0,
    schema_buf: [64]u8 = @splat(0),
    vo_basis_sha256: [64]u8 = @splat(0),
    is_oscar_rv_folded: bool = false,

    pub fn schema(self: *const BaseFingerprint) []const u8 {
        return self.schema_buf[0..self.schema_len];
    }
};

pub const ManifestSummary = struct {
    has_content_hash: bool = false,
    content_hash: [64]u8 = @splat(0),
    has_checksum: bool = false,
    checksum: [64]u8 = @splat(0),
    has_system_prompt_sha256: bool = false,
    system_prompt_sha256: [64]u8 = @splat(0),
    has_manifest_hmac_hex: bool = false,
    manifest_hmac_hex: [64]u8 = @splat(0),
    captured_token_origin: u32 = 0,
    has_base_fingerprint: bool = false,
    vo_basis_sha256: [64]u8 = @splat(0),
    is_oscar_rv_folded: bool = false,
};

pub const MkkvLayer = struct {
    layer_id: u32,
    head_dim: u32,
    is_global: bool,
    quant: c.mk_mkkv_quant_t,
    /// Zero-copy views into `MkkvPage.raw_wire` (populated by lazy wire decoder).
    k_wire: []const u8 = &.{},
    v_wire: []const u8 = &.{},
    k_scales_f16: []const u8 = &.{},
    v_scales_f16: []const u8 = &.{},
    /// Optional FP32 storage (empty on wire-backed loads; populated by synthetic tests/callers).
    k_f32: []f32 = &.{},
    v_f32: []f32 = &.{},
};

pub const MkkvPage = struct {
    version: u32 = 0,
    scope: c.mk_mkkv_scope_t = 0,
    n_kv_heads: u32 = 0,
    n_tokens: u32 = 0,
    captured_token_origin: u32 = 0,
    has_local_swa_layers: bool = false,
    is_sparse_global_only: bool = false,
    verified_wire_finite: bool = false,
    /// When true, `raw_wire` was allocated by canonical C `<mongrelkv.h>` (`mk_free`), avoiding double `gpa.dupe`.
    raw_wire_c_owned: bool = false,
    raw_wire: []u8 = &.{},
    layers: []MkkvLayer = &.{},

    pub fn deinit(self: *MkkvPage, gpa: Allocator) void {
        for (self.layers) |l| {
            if (l.k_f32.len > 0) gpa.free(l.k_f32);
            if (l.v_f32.len > 0) gpa.free(l.v_f32);
        }
        if (self.layers.len > 0) gpa.free(self.layers);
        if (self.raw_wire.len > 0) {
            if (self.raw_wire_c_owned) {
                if (comptime @import("mongrelkv_build").enabled) c.mk_free(self.raw_wire.ptr);
            } else gpa.free(self.raw_wire);
        }
        self.* = .{};
    }
};

pub const MhspLayer = struct {
    row: c.mk_mhsp_layer_row_t,
    k_bytes: []u8 = &.{},
    v_bytes: []u8 = &.{},
    indexer_ring: []f32 = &.{},
    indexer_pooled_keys: []f32 = &.{},
    gdn_conv_state: []f32 = &.{},
    gdn_state: []f32 = &.{},

    pub fn deinit(self: *MhspLayer, gpa: Allocator) void {
        if (self.k_bytes.len > 0) gpa.free(self.k_bytes);
        if (self.v_bytes.len > 0) gpa.free(self.v_bytes);
        if (self.indexer_ring.len > 0) gpa.free(self.indexer_ring);
        if (self.indexer_pooled_keys.len > 0) gpa.free(self.indexer_pooled_keys);
        if (self.gdn_conv_state.len > 0) gpa.free(self.gdn_conv_state);
        if (self.gdn_state.len > 0) gpa.free(self.gdn_state);
        self.* = undefined;
    }
};

pub const MhspPage = struct {
    envelope: c.mk_hybrid_envelope_t = .{},
    header: c.mk_mhsp_header_t = .{},
    verified_finite: bool = false,
    /// When set, layer/tensor slices borrow directly from this C-owned page (zero per-layer `gpa.dupe`).
    c_owned_page: ?c.mk_mhsp_page_t = null,
    layers: []MhspLayer = &.{},
    ple_conv: []f32 = &.{},
    tok_hist: []i32 = &.{},
    last_h_nextn: []f32 = &.{},

    pub fn deinit(self: *MhspPage, gpa: Allocator) void {
        if (self.c_owned_page) |*cp| {
            if (self.layers.len > 0) gpa.free(self.layers);
            if (comptime @import("mongrelkv_build").enabled) c.mk_mhsp_page_free(cp);
        } else {
            for (self.layers) |*l| l.deinit(gpa);
            if (self.layers.len > 0) gpa.free(self.layers);
            if (self.ple_conv.len > 0) gpa.free(self.ple_conv);
            if (self.tok_hist.len > 0) gpa.free(self.tok_hist);
            if (self.last_h_nextn.len > 0) gpa.free(self.last_h_nextn);
        }
        self.* = .{};
    }
};

pub const ChspMambaLayer = struct {
    ssm_state: []f32 = &.{},
    conv_state: []f32 = &.{},

    pub fn deinit(self: *ChspMambaLayer, gpa: Allocator) void {
        if (self.ssm_state.len > 0) gpa.free(self.ssm_state);
        if (self.conv_state.len > 0) gpa.free(self.conv_state);
        self.* = .{};
    }
};

pub const ChspAttnLayer = struct {
    k_bytes: []u8 = &.{},
    v_bytes: []u8 = &.{},

    pub fn deinit(self: *ChspAttnLayer, gpa: Allocator) void {
        if (self.k_bytes.len > 0) gpa.free(self.k_bytes);
        if (self.v_bytes.len > 0) gpa.free(self.v_bytes);
        self.* = .{};
    }
};

pub const ChspPage = struct {
    envelope: c.mk_hybrid_envelope_t = .{},
    header: c.mk_chsp_header_t = .{},
    verified_finite: bool = false,
    /// When set, layer/tensor slices borrow directly from this C-owned page (zero per-layer `gpa.dupe`).
    c_owned_page: ?c.mk_chsp_page_t = null,
    position_contract: []u8 = &.{},
    layer_pattern: []u8 = &.{},
    mamba_layers: []ChspMambaLayer = &.{},
    attn_layers: []ChspAttnLayer = &.{},
    last_hidden: []f32 = &.{},

    pub fn deinit(self: *ChspPage, gpa: Allocator) void {
        if (self.c_owned_page) |*cp| {
            if (self.mamba_layers.len > 0) gpa.free(self.mamba_layers);
            if (self.attn_layers.len > 0) gpa.free(self.attn_layers);
            if (comptime @import("mongrelkv_build").enabled) c.mk_chsp_page_free(cp);
        } else {
            if (self.position_contract.len > 0) gpa.free(self.position_contract);
            if (self.layer_pattern.len > 0) gpa.free(self.layer_pattern);
            for (self.mamba_layers) |*l| l.deinit(gpa);
            if (self.mamba_layers.len > 0) gpa.free(self.mamba_layers);
            for (self.attn_layers) |*l| l.deinit(gpa);
            if (self.attn_layers.len > 0) gpa.free(self.attn_layers);
            if (self.last_hidden.len > 0) gpa.free(self.last_hidden);
        }
        self.* = .{};
    }
};

pub const Payload = union(Format) {
    mkkv: MkkvPage,
    mhsp: MhspPage,
    chsp: ChspPage,
};

/// Lightweight zero-dequant metadata parsed from MKKV, MHSP, or CHSP wire bytes (zero FP32 tensor expansion).
pub const PageMetadata = struct {
    format: Format,
    n_tokens: u32 = 0,
    n_layers: u32 = 0,
    n_kv_heads: u32 = 0,
    mkkv_version: u32 = 0,
    mkkv_scope: c.mk_mkkv_scope_t = 0,
    has_local_swa_layers: bool = false,
    is_sparse_global_only: bool = false,
    has_hybrid_envelope: bool = false,
    envelope_model_fp: [32]u8 = @splat(0),
    envelope_tokenizer_fp: [32]u8 = @splat(0),
    envelope_adapter_fp: [32]u8 = @splat(0),
    envelope_prefix_sha: [32]u8 = @splat(0),
    /// Compact little-endian i32 bytes (`4 B/tok`, F5) for MHSP `tok_hist`; empty for MKKV/CHSP.
    mhsp_tok_hist_le32: []u8 = &.{},

    pub fn deinit(self: *PageMetadata, gpa: Allocator) void {
        if (self.mhsp_tok_hist_le32.len > 0) gpa.free(self.mhsp_tok_hist_le32);
        self.* = undefined;
    }
};

/// Issue 4 overlap plan for complete pure-attention MKKV pages against locally resident prefix tokens.
pub const MkkvOverlapKind = enum {
    already_covered,
    tail_prefill_only,
    full_load,
    partial_slice,
};

pub const MkkvOverlapPlan = struct {
    kind: MkkvOverlapKind,
    /// Start token index within the MKKV page `[0, n_tokens)`.
    src_token_start: u32 = 0,
    /// Destination KV token position (`pos_offset + src_token_start`).
    dst_token_start: u32 = 0,
    /// Number of tokens to inject from the MKKV page (`0` for `already_covered` / `tail_prefill_only`).
    load_tokens: u32 = 0,
    /// End token position (`pos_offset + n_tokens`).
    end_token: u32 = 0,
    /// Exact RoPE position shift (`pos_offset - captured_token_origin`, NEVER double-shifted by `src_token_start`).
    delta_pos: i64 = 0,
};

pub const StagedPage = struct {
    format: Format,
    payload: Payload,
    crc32: u32 = 0,
    page_sha256: [64]u8 = @splat(0),
    pos_offset: u32 = 0,
    captured_token_origin: u32 = 0,
    n_tokens: u32 = 0,
    is_sparse_global_only: bool = false,
    cache_salt: [74]u8 = @splat(0),
    manifest: ?ManifestSummary = null,
    /// True when admission served from metadata/immutable/digest cache without materializing CPU tensors.
    metadata_only: bool = false,
    /// Optional raw wire bytes retained for zero-extra-disk-read fallback when GPU hydrated cache misses.
    deferred_raw: []u8 = &.{},
    deferred_raw_c_owned: bool = false,
    /// Confined source path for lazy reload when `deferred_raw` is empty (immutable hit + GPU miss).
    deferred_source_dir: []u8 = &.{},
    deferred_source_path: []u8 = &.{},

    pub fn deinit(self: *StagedPage, gpa: Allocator) void {
        switch (self.payload) {
            .mkkv => |*p| p.deinit(gpa),
            .mhsp => |*p| p.deinit(gpa),
            .chsp => |*p| p.deinit(gpa),
        }
        if (self.deferred_raw.len > 0) {
            if (self.deferred_raw_c_owned) {
                if (comptime @import("mongrelkv_build").enabled) c.mk_free(self.deferred_raw.ptr);
            } else gpa.free(self.deferred_raw);
        }
        if (self.deferred_source_dir.len > 0) gpa.free(self.deferred_source_dir);
        if (self.deferred_source_path.len > 0) gpa.free(self.deferred_source_path);
        self.deferred_raw = &.{};
        self.deferred_source_dir = &.{};
        self.deferred_source_path = &.{};
    }

    pub fn saltSlice(self: *const StagedPage) []const u8 {
        return &self.cache_salt;
    }

    /// Move any C-allocated wire buffers into `arena` and `mk_free` them so arena teardown leaks zero C heap.
    pub fn adoptIntoArena(self: *StagedPage, arena: Allocator) Error!void {
        if (comptime !@import("mongrelkv_build").enabled) return;
        switch (self.payload) {
            .mkkv => |*p| {
                if (p.raw_wire_c_owned and p.raw_wire.len > 0) {
                    const old_base = @intFromPtr(p.raw_wire.ptr);
                    const old_end = old_base + p.raw_wire.len;
                    for (p.layers) |l| {
                        for ([_][]const u8{ l.k_wire, l.v_wire, l.k_scales_f16, l.v_scales_f16 }) |sl| {
                            if (sl.len == 0) continue;
                            const ptr_addr = @intFromPtr(sl.ptr);
                            if (ptr_addr < old_base or ptr_addr > old_end or sl.len > old_end - ptr_addr) {
                                return error.WireInvalid;
                            }
                        }
                    }
                    const dup = try arena.dupe(u8, p.raw_wire);
                    for (p.layers) |*l| {
                        for ([_]*[]const u8{ &l.k_wire, &l.v_wire, &l.k_scales_f16, &l.v_scales_f16 }) |sl| {
                            if (sl.*.len == 0) continue;
                            const ptr_addr = @intFromPtr(sl.*.ptr);
                            sl.* = dup[ptr_addr - old_base ..][0..sl.*.len];
                        }
                    }
                    c.mk_free(p.raw_wire.ptr);
                    p.raw_wire = dup;
                    p.raw_wire_c_owned = false;
                }
            },
            .mhsp, .chsp => {},
        }
        if (self.deferred_raw_c_owned and self.deferred_raw.len > 0) {
            const dup = try arena.dupe(u8, self.deferred_raw);
            c.mk_free(self.deferred_raw.ptr);
            self.deferred_raw = dup;
            self.deferred_raw_c_owned = false;
        }
    }
};

pub const Error = error{
    Disabled,
    InvalidRequest,
    SecurityViolation,
    SizeLimit,
    IntegrityMismatch,
    ManifestInvalid,
    HmacFailed,
    ProvenanceMismatch,
    WireInvalid,
    UnsupportedQuantization,
    RopeForbidden,
    UnsupportedArchitecture,
    GeometryMismatch,
    NumericInvalid,
    OutOfMemory,
};

pub const Diag = struct {
    buf: [320]u8 = @splat(0),
    len: usize = 0,

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const res = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..self.buf.len];
        self.len = res.len;
    }

    pub fn text(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }
};

pub fn fail(diag: ?*Diag, err: Error, comptime fmt: []const u8, args: anytype) Error {
    if (diag) |d| d.set(fmt, args);
    return err;
}

pub fn hasNul(s: []const u8) bool {
    return std.mem.indexOfScalar(u8, s, 0) != null;
}

pub fn normalizeHex64(raw: []const u8, out: *[64]u8) bool {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len != 64) return false;
    for (trimmed, 0..) |ch, i| {
        if (ch >= '0' and ch <= '9') {
            out[i] = ch;
        } else if (ch >= 'a' and ch <= 'f') {
            out[i] = ch;
        } else if (ch >= 'A' and ch <= 'F') {
            out[i] = ch - 'A' + 'a';
        } else {
            return false;
        }
    }
    return true;
}

pub fn splitParentAndName(path: []const u8) struct { dir: []const u8, name: []const u8 } {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| {
        if (idx == 0) return .{ .dir = "/", .name = path[1..] };
        return .{ .dir = path[0..idx], .name = path[idx + 1 ..] };
    }
    return .{ .dir = "", .name = path };
}

/// Finite FP32 -> BF16 round-to-nearest-even matching CUDA `__float2bfloat16_rn` (rejects NaN/Inf/overflow).
pub fn f32ToBf16Finite(x: f32) Error!u16 {
    if (!std.math.isFinite(x)) return error.NumericInvalid;
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% (0x7FFF +% lsb);
    const bf: u16 = @truncate(rounded >> 16);
    if ((bf & 0x7F80) == 0x7F80) return error.NumericInvalid;
    return bf;
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

const stage_types = @import("stage_types.zig");
const stage_targets = @import("stage_targets.zig");
pub const Gemma4Spec = stage_types.Gemma4Spec;
pub const Gemma4LayerBf16 = stage_types.Gemma4LayerBf16;
pub const Gemma4LayerTarget = stage_targets.Gemma4LayerTarget;
pub const Gemma4Validated = stage_targets.Gemma4Validated;
pub const Gemma4StagedHydration = stage_types.Gemma4StagedHydration;
pub const Qwen4Spec = stage_types.Qwen4Spec;
pub const Qwen4GdnPack = stage_types.Qwen4GdnPack;
pub const Qwen4QsaPack = stage_types.Qwen4QsaPack;
pub const Qwen4GdnTarget = stage_targets.Qwen4GdnTarget;
pub const Qwen4QsaTarget = stage_targets.Qwen4QsaTarget;
pub const Qwen4StageTargets = stage_targets.Qwen4StageTargets;
pub const Qwen4StagedHydration = stage_types.Qwen4StagedHydration;
pub const NemotronLayerKind = stage_types.NemotronLayerKind;
pub const NemotronSpec = stage_types.NemotronSpec;
pub const NemotronStagedHydration = stage_types.NemotronStagedHydration;
pub const NemotronStageTargets = stage_targets.NemotronStageTargets;
