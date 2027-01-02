//! Direct C11 ABI bindings for canonical <mongrelkv.h> (layout-verified via _Static_assert in mongrelkv_codec.c).
const std = @import("std");

pub const MK_FINGERPRINT_BYTES: usize = 32;
pub const MK_SHA256_BYTES: usize = 32;
pub const MK_CACHE_SALT_BUF_LEN: usize = 75;
pub const MK_MKKV_VERSION_V1: u16 = 1;
pub const MK_MKKV_VERSION_V2: u16 = 2;
pub const MK_MKKV_QUANT_MIXED_V2: u8 = 0xFF;
pub const MK_MKKV_HEADER_BYTES: usize = 20;
pub const MK_MKKV_V1_LAYER_DESC_BYTES: usize = 22;
pub const MK_MKKV_V2_LAYER_DESC_BYTES: usize = 24;
pub const MK_MKKV_GROUP_SIZE: u16 = 32;
pub const MK_MHSP_INDEXER_RING_ENTRIES: usize = 64;
pub const MK_MHSP_PRESENCE_KV: u8 = 0x01;
pub const MK_MHSP_PRESENCE_INDEXER: u8 = 0x02;
pub const MK_MHSP_PRESENCE_GDN: u8 = 0x04;
pub const MK_MHSP_PRESENCE_CONV: u8 = 0x08;
pub const MK_MHSP_LAYER_TYPE_GDN: u8 = 1;
pub const MK_MHSP_LAYER_TYPE_QSA: u8 = 2;

pub const mk_status_t = c_int;
pub const MK_OK: mk_status_t = 0;
pub const MK_ERR_INVALID_ARG: mk_status_t = -1;
pub const MK_ERR_BAD_HEADER: mk_status_t = -7;
pub const MK_ERR_SIZE_LIMIT: mk_status_t = -9;
pub const MK_ERR_CRC_MISMATCH: mk_status_t = -12;
pub const MK_ERR_DIGEST_MISMATCH: mk_status_t = -13;
pub const MK_ERR_HMAC_MISMATCH: mk_status_t = -14;
pub const MK_ERR_SECURITY: mk_status_t = -15;
pub const MK_ERR_IO: mk_status_t = -16;
pub const MK_ERR_ALLOC: mk_status_t = -17;
pub const MK_ERR_UNSUPPORTED: mk_status_t = -19;

pub const mk_format_t = c_int;
pub const MK_FORMAT_UNKNOWN: mk_format_t = 0;
pub const MK_FORMAT_MKKV: mk_format_t = 1;
pub const MK_FORMAT_MHSP: mk_format_t = 2;
pub const MK_FORMAT_CHSP: mk_format_t = 3;

pub const mk_mkkv_scope_t = c_int;
pub const MK_SCOPE_FULL_0_23: mk_mkkv_scope_t = 0;
pub const MK_SCOPE_FA_5_11_17_23: mk_mkkv_scope_t = 4;
pub const MK_SCOPE_FA_PLUS_22: mk_mkkv_scope_t = 5;
pub const MK_SCOPE_TOP_11_23: mk_mkkv_scope_t = 7;
pub const MK_SCOPE_GENERIC_GLOBAL: mk_mkkv_scope_t = 8;
pub const MK_MKKV_MAX_GENERIC_LAYERS: usize = 64;

pub const mk_mkkv_quant_t = c_int;
pub const MK_MKKV_QUANT_BF16: mk_mkkv_quant_t = 0;
pub const MK_MKKV_QUANT_INT8_G32: mk_mkkv_quant_t = 1;
pub const MK_MKKV_QUANT_INT4_G32: mk_mkkv_quant_t = 2;

pub const mk_hybrid_recurrent_quant_t = c_int;
pub const MK_RECURRENT_FP32: mk_hybrid_recurrent_quant_t = 0;
pub const MK_RECURRENT_INT8_G32: mk_hybrid_recurrent_quant_t = 1;
pub const MK_RECURRENT_BF16: mk_hybrid_recurrent_quant_t = 2;

pub const mk_rope_style_t = c_int;
pub const MK_ROPE_PROPORTIONAL: mk_rope_style_t = 0;
pub const MK_ROPE_NEOX: mk_rope_style_t = 1;
pub const MK_ROPE_NORM: mk_rope_style_t = 2;
pub const MK_ROPE_NONE: mk_rope_style_t = 3;

pub const mk_sha256_ctx_t = extern struct {
    state: [8]u32 = @splat(0),
    total_bits: u64 = 0,
    buf: [64]u8 = @splat(0),
    buf_len: usize = 0,
};

pub const mk_mkkv_layer_view_t = extern struct {
    layer_id: u16 = 0,
    head_dim: u16 = 0,
    is_global: u8 = 0,
    quant: mk_mkkv_quant_t = 0,
    k_data: ?[*]const u8 = null,
    k_data_len: usize = 0,
    v_data: ?[*]const u8 = null,
    v_data_len: usize = 0,
    k_scales_f16: ?[*]const u8 = null,
    k_scales_len: usize = 0,
    v_scales_f16: ?[*]const u8 = null,
    v_scales_len: usize = 0,
};

pub const mk_mkkv_page_t = extern struct {
    version: u16 = 0,
    scope: mk_mkkv_scope_t = 0,
    page_quant: mk_mkkv_quant_t = 0,
    group_size: u16 = 0,
    n_kv_heads: u16 = 0,
    n_tokens: u32 = 0,
    n_layers: u16 = 0,
    is_mixed_v2: u8 = 0,
    layers: ?[*]mk_mkkv_layer_view_t = null,
};

pub const mk_mkkv_layer_input_t = extern struct {
    layer_id: u16 = 0,
    head_dim: u16 = 0,
    is_global: u8 = 0,
    quant: mk_mkkv_quant_t = 0,
    k_f32: ?[*]const f32 = null,
    v_f32: ?[*]const f32 = null,
};

pub const mk_hybrid_envelope_t = extern struct {
    magic: [4]u8 = @splat(0),
    version: u16 = 0,
    flags: u16 = 0,
    header_bytes: u32 = 0,
    payload_bytes: u32 = 0,
    n_pos: u32 = 0,
    tmax: u32 = 0,
    model_fingerprint: [MK_FINGERPRINT_BYTES]u8 = @splat(0),
    tokenizer_fingerprint: [MK_FINGERPRINT_BYTES]u8 = @splat(0),
    adapter_fingerprint: [MK_FINGERPRINT_BYTES]u8 = @splat(0),
    prefix_token_sha256: [MK_FINGERPRINT_BYTES]u8 = @splat(0),
    recurrent_quant: mk_hybrid_recurrent_quant_t = 0,
};

pub const mk_mhsp_header_t = extern struct {
    hidden: u32 = 0,
    n_layers: u32 = 0,
    n_qsa: u32 = 0,
    n_gdn: u32 = 0,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    idx_hd: u32 = 0,
    idx_kpool: u32 = 0,
    ple_index: u32 = 0,
    hc: u32 = 0,
    gdn_nk: u32 = 0,
    gdn_nv: u32 = 0,
    gdn_dk: u32 = 0,
    gdn_dv: u32 = 0,
    gdn_dconv: u32 = 0,
    ple_conv_k: u32 = 0,
    ple_ngram: u32 = 0,
    vocab: u32 = 0,
    kv_type: u8 = 0,
    has_mtp: u8 = 0,
    enable_thinking: u8 = 0,
    reserved: u8 = 0,
};

pub const mk_mhsp_layer_row_t = extern struct {
    layer_id: u16 = 0,
    layer_type: u8 = 0,
    presence: u8 = 0,
    pool_stride: u32 = 0,
    n_pool: u32 = 0,
    reserved: u32 = 0,
};

pub const mk_mhsp_layer_t = extern struct {
    row: mk_mhsp_layer_row_t = .{},
    k_bytes: ?[*]u8 = null,
    v_bytes: ?[*]u8 = null,
    kv_bytes_len: usize = 0,
    indexer_ring: ?[*]f32 = null,
    indexer_ring_len: usize = 0,
    indexer_pooled_keys: ?[*]f32 = null,
    indexer_pooled_len: usize = 0,
    gdn_conv_state: ?[*]f32 = null,
    gdn_conv_len: usize = 0,
    gdn_state: ?[*]f32 = null,
    gdn_state_len: usize = 0,
};

pub const mk_mhsp_page_t = extern struct {
    envelope: mk_hybrid_envelope_t = .{},
    header: mk_mhsp_header_t = .{},
    layers: ?[*]mk_mhsp_layer_t = null,
    n_layer_rows: usize = 0,
    ple_conv: ?[*]f32 = null,
    ple_conv_len: usize = 0,
    tok_hist: ?[*]i32 = null,
    tok_hist_len: usize = 0,
    last_h_nextn: ?[*]f32 = null,
    last_h_nextn_len: usize = 0,
};

pub const mk_chsp_header_t = extern struct {
    hidden: u32 = 0,
    n_mamba: u32 = 0,
    n_attn: u32 = 0,
    n_heads: u32 = 0,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    rope_dim: u32 = 0,
    ssm_conv_kernel: u32 = 0,
    ssm_inner_size: u32 = 0,
    ssm_n_groups: u32 = 0,
    ssm_state_size: u32 = 0,
    ssm_n_heads: u32 = 0,
    ssm_head_dim: u32 = 0,
    kv_type: u8 = 0,
    last_hidden_valid: u8 = 0,
    position_contract: ?[*]u8 = null,
    position_contract_len: u16 = 0,
    layer_pattern: ?[*]u8 = null,
    layer_pattern_len: u16 = 0,
};

pub const mk_chsp_mamba_layer_t = extern struct {
    conv_state: ?[*]f32 = null,
    conv_len: usize = 0,
    ssm_state: ?[*]f32 = null,
    ssm_len: usize = 0,
};

pub const mk_chsp_attn_layer_t = extern struct {
    k_bytes: ?[*]u8 = null,
    v_bytes: ?[*]u8 = null,
    kv_bytes_len: usize = 0,
};

pub const mk_chsp_page_t = extern struct {
    envelope: mk_hybrid_envelope_t = .{},
    header: mk_chsp_header_t = .{},
    mamba_layers: ?[*]mk_chsp_mamba_layer_t = null,
    n_mamba_layers: usize = 0,
    attn_layers: ?[*]mk_chsp_attn_layer_t = null,
    n_attn_layers: usize = 0,
    last_hidden: ?[*]f32 = null,
    last_hidden_len: usize = 0,
};

pub const mk_rope_params_t = extern struct {
    style: mk_rope_style_t = 0,
    head_dim: usize = 0,
    rope_dim: usize = 0,
    rope_base: f64 = 0.0,
    freq_scale: f64 = 1.0,
    has_k_norm_after_rope: c_int = 0,
    ext_factor: f64 = 0.0,
    freq_factors: ?[*]const f64 = null,
    freq_factors_len: usize = 0,
};

pub const mk_str_t = extern struct {
    ptr: ?[*]u8 = null,
    len: usize = 0,
};

pub const mk_u64_pair_t = extern struct {
    first: u64 = 0,
    second: u64 = 0,
};

pub const mk_chunk_span_t = extern struct {
    id: mk_str_t = .{},
    start: u32 = 0,
    end: u32 = 0,
};

pub const mk_ordered_revision_t = extern struct {
    memory_id: i64 = 0,
    revision_id: i64 = 0,
    lineage_id: i64 = 0,
    content_hash: mk_str_t = .{},
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
    repo_id: i64 = 0,
};

pub const mk_base_fingerprint_t = extern struct {
    has_schema: c_int = 0,
    schema: mk_str_t = .{},
    has_base_model_name_or_path: c_int = 0,
    base_model_name_or_path: mk_str_t = .{},
    has_vo_basis_sha256: c_int = 0,
    vo_basis_sha256: mk_str_t = .{},
    has_is_oscar_rv_folded: c_int = 0,
    is_oscar_rv_folded: u8 = 0,
    has_rotation_kind: c_int = 0,
    rotation_kind: mk_str_t = .{},
    has_rotation_layers: c_int = 0,
    rotation_layers: ?[*]u32 = null,
    rotation_layers_len: usize = 0,
    has_rotation_sha256: c_int = 0,
    rotation_sha256: mk_str_t = .{},
};

pub const mk_manifest_t = extern struct {
    memory_id: i64 = 0,
    revision_id: i64 = 0,
    has_parent_id: c_int = 0,
    parent_id: i64 = 0,
    lineage_id: i64 = 0,
    principal_scope: [2]i64 = .{ 0, 0 },
    policy_generation: u64 = 0,
    transaction_generation: u64 = 0,
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
    content_hash: mk_str_t = .{},
    source_byte_ranges: ?[*]mk_u64_pair_t = null,
    source_byte_ranges_len: usize = 0,
    tokenizer_fingerprint: mk_str_t = .{},
    token_ids: ?[*]u32 = null,
    token_ids_len: usize = 0,
    byte_token_map: ?[*]mk_u64_pair_t = null,
    byte_token_map_len: usize = 0,
    embedder_fingerprint: mk_str_t = .{},
    representation_kind: mk_str_t = .{},
    model_fingerprint: mk_str_t = .{},
    has_adapter_fingerprint: c_int = 0,
    adapter_fingerprint: mk_str_t = .{},
    layer_set: ?[*]u16 = null,
    layer_set_len: usize = 0,
    shape: ?[*]u64 = null,
    shape_len: usize = 0,
    dtype: mk_str_t = .{},
    quantization: mk_str_t = .{},
    position_contract: mk_str_t = .{},
    payload_reference: mk_str_t = .{},
    checksum: mk_str_t = .{},
    has_manifest_hmac_hex: c_int = 0,
    manifest_hmac_hex: mk_str_t = .{},
    has_manifest_schema: c_int = 0,
    manifest_schema: u32 = 0,
    ordered_revisions: ?[*]mk_ordered_revision_t = null,
    ordered_revisions_len: usize = 0,
    has_prefix_token_sha256: c_int = 0,
    prefix_token_sha256: mk_str_t = .{},
    has_n_pos: c_int = 0,
    n_pos: u32 = 0,
    has_tmax: c_int = 0,
    tmax: u32 = 0,
    has_enable_thinking: c_int = 0,
    enable_thinking: u8 = 0,
    has_separator: c_int = 0,
    separator: mk_str_t = .{},
    has_family: c_int = 0,
    family: mk_str_t = .{},
    has_question_sha256: c_int = 0,
    question_sha256: mk_str_t = .{},
    has_system_prompt_sha256: c_int = 0,
    system_prompt_sha256: mk_str_t = .{},
    chunk_spans: ?[*]mk_chunk_span_t = null,
    chunk_spans_len: usize = 0,
    has_rank0_chunk_id: c_int = 0,
    rank0_chunk_id: mk_str_t = .{},
    chunk_layout_unknown: u8 = 0,
    constituent_memory_ids: ?[*]i64 = null,
    constituent_memory_ids_len: usize = 0,
    has_captured_token_origin: c_int = 0,
    captured_token_origin: u32 = 0,
    has_base_fingerprint: c_int = 0,
    base_fingerprint: mk_base_fingerprint_t = .{},
};

pub const mk_bundle_policy_t = extern struct {
    check_crc32: c_int = 0,
    expected_crc32: u32 = 0,
    expected_page_sha256: ?[*:0]const u8 = null,
    hmac_key: ?[*]const u8 = null,
    hmac_key_len: usize = 0,
    require_manifest: c_int = 0,
    require_checksum: c_int = 0,
    require_system_prompt_sha256: c_int = 0,
    expected_system_prompt_sha256: ?[*:0]const u8 = null,
    require_base_fingerprint: c_int = 0,
    expected_vo_basis_sha256: ?[*:0]const u8 = null,
    check_is_oscar_rv_folded: c_int = 0,
    expected_is_oscar_rv_folded: c_int = 0,
    expected_model_fingerprint: ?[*:0]const u8 = null,
    expected_tokenizer_fingerprint: ?[*:0]const u8 = null,
    expected_adapter_fingerprint: ?[*:0]const u8 = null,
    expected_prefix_token_sha256: ?[*:0]const u8 = null,
    is_hybrid_page: c_int = 0,
    check_principal_scope: c_int = 0,
    expected_principal_scope: [2]i64 = .{ 0, 0 },
    check_min_policy_generation: c_int = 0,
    min_policy_generation: u64 = 0,
    check_min_transaction_generation: c_int = 0,
    min_transaction_generation: u64 = 0,
    check_valid_ts: c_int = 0,
    current_unix_ts: i64 = 0,
};

pub const mk_confined_bundle_t = extern struct {
    page_bytes: ?[*]u8 = null,
    page_len: usize = 0,
    manifest_json: ?[*]u8 = null,
    manifest_len: usize = 0,
    has_manifest: c_int = 0,
    raw_bytes: ?[*]u8 = null,
    raw_len: usize = 0,
    has_raw: c_int = 0,
};

pub extern fn mk_status_str(st: mk_status_t) [*:0]const u8;
pub extern fn mk_detect_format(data: ?[*]const u8, len: usize) mk_format_t;
pub extern fn mk_free(ptr: ?*anyopaque) void;
pub extern fn mk_crc32(data: ?[*]const u8, len: usize) u32;
pub extern fn mk_sha256_init(ctx: *mk_sha256_ctx_t) void;
pub extern fn mk_sha256_update(ctx: *mk_sha256_ctx_t, data: ?[*]const u8, len: usize) void;
pub extern fn mk_sha256_final(ctx: *mk_sha256_ctx_t, out_digest: *[MK_SHA256_BYTES]u8) void;
pub extern fn mk_sha256(data: ?[*]const u8, len: usize, out_digest: *[MK_SHA256_BYTES]u8) void;
pub extern fn mk_hex_encode(bytes: [*]const u8, len: usize, out_hex: [*]u8) void;
pub extern fn mk_base_fingerprint_parse(json: ?[*]const u8, len: usize, require_schema: c_int, out: *mk_base_fingerprint_t) mk_status_t;
pub extern fn mk_base_fingerprint_free(fp: *mk_base_fingerprint_t) void;
pub extern fn mk_manifest_parse(json: ?[*]const u8, len: usize, out: *mk_manifest_t) mk_status_t;
pub extern fn mk_manifest_free(manifest: *mk_manifest_t) void;
pub extern fn mk_manifest_canonical_signing_json(manifest: *const mk_manifest_t, out_json: *?[*]u8, out_len: *usize) mk_status_t;
pub extern fn mk_verify_manifest_json_hmac(manifest_json: ?[*]const u8, manifest_len: usize, key: ?[*]const u8, key_len: usize) mk_status_t;
pub extern fn mk_verify_manifest_bundle(page_bytes: ?[*]const u8, page_len: usize, manifest_json: ?[*]const u8, manifest_len: usize, raw_bytes: ?[*]const u8, raw_len: usize, has_raw_sidecar: c_int, policy: *const mk_bundle_policy_t, out_manifest: *mk_manifest_t) mk_status_t;
pub extern fn mk_derive_cache_salt(tenant_id: [*:0]const u8, pos_offset: u32, system_prompt_sha256: [*:0]const u8, base_fingerprint_hex: [*:0]const u8, page_sha256s: ?[*]const [*:0]const u8, n_pages: usize, out_salt: *[MK_CACHE_SALT_BUF_LEN]u8) mk_status_t;
pub extern fn mk_escape_standard_cache_salt(raw_salt: [*:0]const u8, out_buf: [*]u8, out_cap: usize, out_len: *usize) mk_status_t;
pub extern fn mk_ct_eq(a: ?*const anyopaque, b: ?*const anyopaque, len: usize) c_int;
pub extern fn mk_ct_eq_hex32(hex_a: [*:0]const u8, hex_b: [*:0]const u8) c_int;
pub extern fn mk_combined_page_checksum(raw: ?[*]const u8, raw_len: usize, page: ?[*]const u8, page_len: usize, out_digest: *[MK_SHA256_BYTES]u8) mk_status_t;
pub extern fn mk_mkkv_is_global_layer(layer_id: u16) c_int;
pub extern fn mk_mkkv_scope_layers(scope: mk_mkkv_scope_t, out_layers: *?[*]const u16, out_count: *usize) mk_status_t;
pub extern fn mk_mkkv_parse(data: ?[*]const u8, len: usize, strict_bolt_geometry: c_int, out: *mk_mkkv_page_t) mk_status_t;
pub extern fn mk_mkkv_page_free(page: *mk_mkkv_page_t) void;
pub extern fn mk_mkkv_dequantize_layer(page: *const mk_mkkv_page_t, layer_idx: usize, out_k: [*]f32, out_v: [*]f32, out_elems: usize) mk_status_t;
pub extern fn mk_mkkv_encode_v1(scope: mk_mkkv_scope_t, quant: mk_mkkv_quant_t, n_tokens: u32, n_kv_heads: u16, layers: [*]const mk_mkkv_layer_input_t, n_layers: usize, strict_bolt_geometry: c_int, out_bytes: *?[*]u8, out_len: *usize) mk_status_t;
pub extern fn mk_mkkv_encode_v2(scope: mk_mkkv_scope_t, n_tokens: u32, n_kv_heads: u16, layers: [*]const mk_mkkv_layer_input_t, n_layers: usize, strict_bolt_geometry: c_int, out_bytes: *?[*]u8, out_len: *usize) mk_status_t;
pub extern fn mk_hybrid_envelope_decode(data: ?[*]const u8, len: usize, out: *mk_hybrid_envelope_t) mk_status_t;
pub extern fn mk_hybrid_envelope_verify_fingerprints(env: *const mk_hybrid_envelope_t, expected_model: ?[*]const u8, expected_tokenizer: ?[*]const u8, expected_adapter: ?[*]const u8) mk_status_t;
pub extern fn mk_hybrid_kv_dequantize(data: ?[*]const u8, data_len: usize, kv_type: u8, n_pos: u32, n_kv_heads: u32, head_dim: u32, out_f32: [*]f32, out_elems: usize) mk_status_t;
pub extern fn mk_mhsp_decode(data: ?[*]const u8, len: usize, out: *mk_mhsp_page_t) mk_status_t;
pub extern fn mk_mhsp_encode(page: *const mk_mhsp_page_t, quant: mk_hybrid_recurrent_quant_t, out_bytes: *?[*]u8, out_len: *usize) mk_status_t;
pub extern fn mk_mhsp_page_free(page: *mk_mhsp_page_t) void;
pub extern fn mk_chsp_decode(data: ?[*]const u8, len: usize, out: *mk_chsp_page_t) mk_status_t;
pub extern fn mk_chsp_encode(page: *const mk_chsp_page_t, quant: mk_hybrid_recurrent_quant_t, out_bytes: *?[*]u8, out_len: *usize) mk_status_t;
pub extern fn mk_chsp_page_free(page: *mk_chsp_page_t) void;
pub extern fn mk_rope_rebase_keys_f32(keys: [*]f32, n_vecs: usize, delta_pos: i64, params: *const mk_rope_params_t) mk_status_t;
pub extern fn mk_read_file_confined(allowed_dir: [*:0]const u8, req_path: [*:0]const u8, max_bytes: usize, out_data: *?[*]u8, out_len: *usize) mk_status_t;
pub extern fn mk_read_confined_bundle(allowed_dir: [*:0]const u8, req_path: [*:0]const u8, max_page_bytes: usize, out: *mk_confined_bundle_t) mk_status_t;
pub extern fn mk_confined_bundle_free(bundle: *mk_confined_bundle_t) void;
pub extern fn mk_tf_read_secret_file(path: [*:0]const u8, max_bytes: usize, out_data: *?[*]u8, out_len: *usize) mk_status_t;
pub extern fn mk_tf_check_dir_nofollow(path: [*:0]const u8) mk_status_t;
pub extern fn mk_tf_is_regular_nofollow(path: [*:0]const u8) c_int;
pub extern fn mk_tf_abi_sizes(out_sizes: *[15]usize) void;
pub extern fn mk_tf_mhsp_decode_metadata(
    data: ?[*]const u8,
    len: usize,
    out_env: *mk_hybrid_envelope_t,
    out_hdr: *mk_mhsp_header_t,
    out_n_rows: *usize,
    out_tok_hist_offset: *usize,
    out_tok_hist_bytes: *usize,
) mk_status_t;
pub extern fn mk_tf_chsp_decode_metadata(
    data: ?[*]const u8,
    len: usize,
    out_env: *mk_hybrid_envelope_t,
    out_hdr: *mk_chsp_header_t,
) mk_status_t;
