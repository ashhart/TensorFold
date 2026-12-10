//! Validate the pinned capture and replay sparse attention for the QSA comparison.
const std = @import("std");
const cuda = @import("cuda");

const attention_heads = 24;
const attention_kv_heads = 2;
const attention_head_dim = 256;
const attention_page_tokens = 128;
const attention_id_width = 2052;
const attention_one_smem: u32 = (16 + 32) * (attention_head_dim + 8) * 2 + 16 * (32 + 8) * 2;

const Pg = extern struct {
    pt: u64,
    ps: i64,
    ptok: c_int,
};

const TopkDispatch = struct {
    backend: []const u8 = "unknown",
    rows: usize = 0,
    logits_width: usize = 0,
    row_offset: usize = 0,
};

const FixtureHashes = struct {
    query: []const u8,
    pooled: []const u8,
    scores: []const u8,
    blocks: []const u8,
    ids: []const u8,
    expanded: []const u8,
    nk: []const u8,
    sparse: []const u8,
    page_table: []const u8,
    visible: []const u8,
    position: []const u8,
};

const AttentionFixtureHashes = struct {
    attn_query: []const u8,
    attn_key_cache: []const u8,
    attn_value_cache: []const u8,
    attn_page_table: []const u8,
};

pub const Case = struct {
    name: []const u8,
    rows: usize,
    pos0: i32,
    nb: usize,
    idw: usize,
    qsa: bool = false,
    context_tokens: usize = 0,
    page_size: usize = 0,
    token_topk: usize = 0,
    compress_ratio: usize = 0,
    valid_candidates: usize = 0,
    cutoff_score: ?f32 = null,
    cutoff_is_nan: bool = false,
    cutoff_ties: usize = 0,
    selected_cutoff_ties: usize = 0,
    cutoff_margin: ?f32 = null,
    finite_cutoff_score: ?f32 = null,
    finite_cutoff_margin: ?f32 = null,
    nonfinite_candidate_count: usize = 0,
    nan_query: bool = false,
    nan_pooled_key: bool = false,
    selected_block_sha256: []const u8 = "",
    expanded_token_ids_sha256: []const u8 = "",
    case_kind: []const u8 = "single_prefill",
    batch_id: []const u8 = "",
    batch_request_count: usize = 1,
    batch_rows: usize = 1,
    request_id: usize = 0,
    row_in_request: usize = 0,
    decode_query_len: usize = 0,
    producer_arm: ?[]const u8 = null,
    topk_dispatch: TopkDispatch = .{},
    fixture_sha256: ?FixtureHashes = null,
    attention_fixture_sha256: ?AttentionFixtureHashes = null,
};

const BatchCoverage = struct {
    id: []const u8,
    path: []const u8,
    seq_lens: []usize,
    query_lens: []usize,
    request_history_sha256: [][]const u8,
};

const ProducerFileHash = struct {
    name: []const u8,
    sha256: []const u8,
};

const ProducerMetric = struct {
    elements: usize,
    exact_byte_matches: usize,
    max_code_distance: usize,
    max_abs_value_error: f64,
    within_pinned_test_bound: bool,
};

const ProducerComparison = struct {
    path: []const u8,
    seq_len: usize,
    query_len: usize,
    history_len: usize,
    compress_ratio: usize,
    compressed_page: usize,
    head_dim: usize,
    index_heads: usize,
    same_projection_input: bool,
    same_norm_weights: bool,
    same_positions: bool,
    same_raw_history: bool,
    raw_bf16_cache_exact: bool,
    query_bytes: ProducerMetric,
    pooled_key_bytes: ProducerMetric,
    files: []ProducerFileHash,
};

const ProducerSourceHash = struct {
    path: []const u8,
    sha256: []const u8,
};

const CompiledExtension = struct {
    module: []const u8,
    path: []const u8,
    sha256: []const u8,
};

const AttentionGeometry = struct {
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
};

pub const ReferenceManifest = struct {
    reference_repository: []const u8,
    reference_revision: []const u8,
    reference_file: []const u8,
    reference_file_sha256: []const u8,
    qsa_dtype: []const u8,
    scaling: []const u8,
    token_topk: usize,
    compress_ratio: usize,
    page_size: usize,
    bf16_exhaustive_encodings: usize,
    bf16_exhaustive_sha256: []const u8,
    fp8_exhaustive_sha256: []const u8,
    torch_version: []const u8,
    vllm_version: []const u8,
    triton_version: []const u8,
    torch_cuda_version: []const u8,
    nvidia_driver_version: []const u8,
    compiled_extension: CompiledExtension,
    producer_source_sha256: []ProducerSourceHash,
    producer_comparison: ProducerComparison,
    attention_geometry: AttentionGeometry,
    gpu: []const u8,
    compute_capability: []const u8,
    topk_backends_observed: [][]const u8,
    cases: []Case,
    batch_coverage: []BatchCoverage,
};

const reference_revision = "94e26dd3dd7d6363b524c96521c78feb501bdc61";
const reference_file = "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py";
const reference_file_sha256 = "2c34883a6396bac0238f6308196854b653eadab8bbebbe7dd2d558e30d065cbb";
const producer_sources = [_]ProducerSourceHash{
    .{ .path = "vllm/models/qwen4_exp/nvidia/indexer_qsa.py", .sha256 = "23a39cc4ee463bd3441e4343d9a0933ab1a81ac5a3f5a5af80f5b084f70d8fef" },
    .{ .path = "vllm/models/qwen4_exp/nvidia/ops/qsa.py", .sha256 = "fd147fc639074cd4062200add4f694327d029bb2b9e560ff0491c735776ae636" },
    .{ .path = "vllm/models/qwen4_exp/nvidia/ops/qsa_pre_indexer.py", .sha256 = "8af0b1979e5896569d3a4c11b0708013f1f93bb4c5cb1d98dafdd7fb52c64b70" },
    .{ .path = "vllm/models/qwen4_exp/common/qsa_cache.py", .sha256 = "c6651a0cf27e2ffb23b90eafe21e044df5609ce976f52ebffa7a4fbea688fc04" },
    .{ .path = "tests/models/qwen4_exp/test_qsa_pre_indexer.py", .sha256 = "642bd7839214d8d9c8955f7136416834cb07970f8d19cebd6150e5ed98d869cf" },
};

fn verifySha256(bytes: []const u8, expected: []const u8) !void {
    if (expected.len != 64) return error.BadFixtureHash;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const actual = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, &actual, expected)) return error.BadFixtureHash;
}

pub fn validateReferenceManifest(manifest: ReferenceManifest) !void {
    if (!std.mem.eql(u8, manifest.reference_repository, "https://github.com/vllm-project/vllm") or
        !std.mem.eql(u8, manifest.reference_revision, reference_revision) or
        !std.mem.eql(u8, manifest.reference_file, reference_file) or
        !std.mem.eql(u8, manifest.reference_file_sha256, reference_file_sha256) or
        !std.mem.eql(u8, manifest.qsa_dtype, "float8_e4m3fn") or
        !std.mem.eql(u8, manifest.scaling, "unit") or
        manifest.token_topk != 2048 or manifest.compress_ratio != 4 or manifest.page_size != 128 or
        manifest.attention_geometry.query_heads != attention_heads or
        manifest.attention_geometry.kv_heads != attention_kv_heads or
        manifest.attention_geometry.head_dim != attention_head_dim or
        manifest.bf16_exhaustive_encodings != 65_536 or manifest.cases.len != 29 or manifest.batch_coverage.len != 3 or
        manifest.producer_source_sha256.len != producer_sources.len or
        !std.mem.eql(u8, manifest.compiled_extension.module, "vllm._C_stable_libtorch") or
        manifest.nvidia_driver_version.len == 0 or manifest.compiled_extension.path.len == 0 or manifest.gpu.len == 0 or
        manifest.compute_capability.len == 0 or manifest.torch_version.len == 0 or
        manifest.vllm_version.len == 0 or manifest.triton_version.len == 0 or
        manifest.torch_cuda_version.len == 0 or manifest.topk_backends_observed.len == 0)
    {
        return error.UntrustedReferenceManifest;
    }
    for (producer_sources, manifest.producer_source_sha256) |expected, actual| {
        if (!std.mem.eql(u8, actual.path, expected.path) or !std.mem.eql(u8, actual.sha256, expected.sha256))
            return error.UntrustedProducerSource;
    }
    if (manifest.compiled_extension.sha256.len != 64) return error.BadExtensionProvenance;
    const producer = manifest.producer_comparison;
    if (producer.seq_len != 2055 or producer.query_len != 37 or producer.history_len != 12 or
        producer.compress_ratio != 4 or producer.compressed_page != 4 or
        producer.head_dim != 128 or producer.index_heads != 4) return error.BadProducerComparison;
    const producer_query_elements = producer.query_len * producer.index_heads * producer.head_dim;
    const producer_candidates = producer.seq_len / producer.compress_ratio;
    const producer_compressed_blocks = (producer_candidates + producer.compressed_page - 1) / producer.compressed_page;
    const producer_pooled_elements = producer_compressed_blocks * producer.compressed_page * producer.head_dim;
    if (!std.mem.eql(u8, producer.path, "pinned_qwen4_qsa_fused_and_unfused_pre_indexer") or
        producer.seq_len != 2055 or producer.query_len != 37 or producer.history_len != 12 or
        producer.compress_ratio != 4 or producer.compressed_page != 4 or
        producer.head_dim != 128 or producer.index_heads != 4 or
        !producer.same_projection_input or !producer.same_norm_weights or !producer.same_positions or
        !producer.same_raw_history or !producer.raw_bf16_cache_exact or
        producer.query_bytes.elements != producer_query_elements or
        producer.pooled_key_bytes.elements != producer_pooled_elements or
        !producer.query_bytes.within_pinned_test_bound or !producer.pooled_key_bytes.within_pinned_test_bound or
        producer.files.len != 12)
    {
        return error.BadProducerComparison;
    }
    const producer_file_names = [_][]const u8{
        "producer.projected_qk",            "producer.q_weight",                  "producer.k_weight",          "producer.positions",
        "producer.raw_history_input_fused", "producer.raw_history_input_unfused", "producer.raw_history_fused", "producer.raw_history_unfused",
        "producer.query_fused",             "producer.query_unfused",             "producer.pooled_fused",      "producer.pooled_unfused",
    };
    for (producer_file_names, producer.files) |expected, file| {
        if (!std.mem.eql(u8, file.name, expected) or file.sha256.len != 64) return error.BadProducerFileHash;
    }
    for (manifest.topk_backends_observed) |backend| {
        if (!std.mem.eql(u8, backend, "persistent_topk") and !std.mem.eql(u8, backend, "cooperative_topk"))
            return error.BadTopkProvenance;
    }
    const contexts = [_]usize{ 2053, 2053, 16_384, 65_536, 131_072, 262_144, 1_048_576, 2053, 2053, 2052, 2054, 2055, 2055 };
    for (manifest.cases, contexts, 0..) |c, context, i| {
        var expected_name_buf: [16]u8 = undefined;
        const expected_name = try std.fmt.bufPrint(&expected_name_buf, "case{d}", .{i});
        const candidates = context / 4;
        const expected_nb = (((context + 3) / 4 + 63) / 64) * 64;
        if (!std.mem.eql(u8, c.name, expected_name) or !c.qsa or c.fixture_sha256 == null or
            c.rows != 1 or c.context_tokens != context or c.pos0 != @as(i32, @intCast(context - 1)) or
            c.nb != expected_nb or c.idw != 2052 or c.valid_candidates != candidates or
            c.page_size != 128 or c.token_topk != 2048 or c.compress_ratio != 4 or
            !std.mem.eql(u8, c.case_kind, "single_prefill") or c.batch_rows != 1 or c.batch_request_count != 1 or
            c.topk_dispatch.rows != c.batch_rows or c.topk_dispatch.logits_width != c.nb or
            (!std.mem.eql(u8, c.topk_dispatch.backend, "persistent_topk") and !std.mem.eql(u8, c.topk_dispatch.backend, "cooperative_topk")) or
            (i == 11 and (c.producer_arm == null or !std.mem.eql(u8, c.producer_arm.?, "fused"))) or
            (i == 12 and (c.producer_arm == null or !std.mem.eql(u8, c.producer_arm.?, "unfused"))) or
            (i < 11 and c.producer_arm != null) or
            c.nan_query != (i == 7) or c.nan_pooled_key != (i == 8) or
            (context <= 2055) != (c.attention_fixture_sha256 != null))
        {
            return error.BadReferenceCase;
        }
        const hashes = c.fixture_sha256.?;
        if (!std.mem.eql(u8, c.selected_block_sha256, hashes.blocks) or
            !std.mem.eql(u8, c.expanded_token_ids_sha256, hashes.expanded))
        {
            return error.BadReferenceCase;
        }
        if (i == 0 and (c.cutoff_margin == null or c.cutoff_margin.? != 0)) return error.BadTieFixture;
        if (i == 1 and
            (c.cutoff_margin == null or c.cutoff_margin.? <= 0 or c.cutoff_margin.? > 0.5))
        {
            return error.BadNearTieFixture;
        }
    }

    const expected_batches = [_]struct {
        id: []const u8,
        path: []const u8,
        seq_lens: []const usize,
        query_lens: []const usize,
    }{
        .{ .id = "multi-prefill-boundary", .path = "prefill", .seq_lens = &.{ 2052, 2055 }, .query_lens = &.{ 3, 2 } },
        .{ .id = "multi-request-decode-boundary", .path = "decode", .seq_lens = &.{ 2050, 2051, 2052 }, .query_lens = &.{ 1, 1, 1 } },
        .{ .id = "uniform-speculative-mixed", .path = "decode", .seq_lens = &.{ 2052, 2055 }, .query_lens = &.{ 4, 4 } },
    };
    var case_at: usize = 13;
    for (expected_batches, manifest.batch_coverage) |expected, actual| {
        if (!std.mem.eql(u8, actual.id, expected.id) or !std.mem.eql(u8, actual.path, expected.path) or
            !std.mem.eql(usize, actual.seq_lens, expected.seq_lens) or
            !std.mem.eql(usize, actual.query_lens, expected.query_lens)) return error.BadBatchCoverage;
        const requests = expected.seq_lens.len;
        if (actual.request_history_sha256.len != requests) return error.BadBatchHistoryHashes;
        for (actual.request_history_sha256, 0..) |hash, i| {
            if (hash.len != 64) return error.BadBatchHistoryHash;
            for (actual.request_history_sha256[0..i]) |previous| {
                if (std.mem.eql(u8, hash, previous)) return error.DuplicateRequestHistory;
            }
        }
        const batch_rows = blk: {
            var n: usize = 0;
            for (expected.query_lens) |len| n += len;
            break :blk n;
        };
        var max_seq: usize = 0;
        for (expected.seq_lens) |n| max_seq = @max(max_seq, n);
        const candidates_max = (max_seq + 3) / 4;
        const expected_nb = if (std.mem.eql(u8, expected.path, "prefill"))
            ((candidates_max + 63) / 64) * 64
        else
            ((candidates_max + 127) / 128) * 128;
        var seen = try std.heap.page_allocator.alloc(bool, batch_rows);
        defer std.heap.page_allocator.free(seen);
        @memset(seen, false);
        const final_pool_hashes = try std.heap.page_allocator.alloc(?[]const u8, requests);
        defer std.heap.page_allocator.free(final_pool_hashes);
        @memset(final_pool_hashes, null);
        var group_rows: usize = 0;
        while (case_at < manifest.cases.len and std.mem.eql(u8, manifest.cases[case_at].batch_id, expected.id)) : (case_at += 1) {
            const c = manifest.cases[case_at];
            if (!c.qsa or c.rows != 1 or c.fixture_sha256 == null or c.batch_rows != batch_rows or
                c.batch_request_count != requests or c.request_id >= requests or
                c.row_in_request >= expected.query_lens[c.request_id] or c.pos0 < 0 or
                c.context_tokens != @as(usize, @intCast(c.pos0)) + 1 or c.valid_candidates != c.context_tokens / 4 or
                c.nb != expected_nb or c.idw != 2052 or c.page_size != 128 or
                c.token_topk != 2048 or c.compress_ratio != 4 or
                c.topk_dispatch.rows == 0 or c.topk_dispatch.rows > batch_rows or
                c.topk_dispatch.logits_width != c.nb or
                (!std.mem.eql(u8, c.topk_dispatch.backend, "persistent_topk") and
                    !std.mem.eql(u8, c.topk_dispatch.backend, "cooperative_topk")) or
                c.attention_fixture_sha256 == null or
                !std.mem.eql(u8, c.case_kind, expected.path)) return error.BadBatchCase;
            const qlen = expected.query_lens[c.request_id];
            const first_pos = expected.seq_lens[c.request_id] - qlen;
            if (@as(usize, @intCast(c.pos0)) != first_pos + c.row_in_request) return error.BadBatchPosition;
            if (std.mem.eql(u8, expected.path, "decode")) {
                if (c.decode_query_len != expected.query_lens[0]) return error.BadSpeculativeDecode;
            } else if (c.decode_query_len != 0) return error.BadPrefillDecodeLength;
            const flat_row = blk: {
                var row: usize = 0;
                for (expected.query_lens[0..c.request_id]) |len| row += len;
                break :blk row + c.row_in_request;
            };
            if (seen[flat_row]) return error.DuplicateBatchRow;
            seen[flat_row] = true;
            if (c.row_in_request + 1 == expected.query_lens[c.request_id])
                final_pool_hashes[c.request_id] = c.fixture_sha256.?.pooled;
            group_rows += 1;
        }
        if (group_rows != batch_rows) return error.IncompleteBatchCoverage;
        for (final_pool_hashes, actual.request_history_sha256) |hash, expected_hash| {
            if (hash == null or !std.mem.eql(u8, hash.?, expected_hash)) return error.BatchHistoryFixtureMismatch;
        }
    }
    if (case_at != manifest.cases.len) return error.UnexpectedBatchCases;
}

fn verifyFixtureFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    name: []const u8,
    ext: []const u8,
    expected_sha256: []const u8,
) !void {
    const path = try std.fmt.allocPrint(gpa, "{s}/{s}.{s}", .{ dir, name, ext });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 30));
    defer gpa.free(bytes);
    try verifySha256(bytes, expected_sha256);
}

pub fn writeFixtureFile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, ext: []const u8, data: []const u8) !void {
    var fixture_dir = if (std.fs.path.isAbsolute(dir))
        try std.Io.Dir.openDirAbsolute(io, dir, .{})
    else
        try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer fixture_dir.close(io);
    const path = try std.fmt.allocPrint(gpa, "{s}.{s}", .{ name, ext });
    defer gpa.free(path);
    try fixture_dir.writeFile(io, .{ .sub_path = path, .data = data });
}

/// The dense selector does not write IDs: the attention path consumes every visible token in logical order.
pub fn denseLogicalIds(gpa: std.mem.Allocator, idw: usize, token_count: usize) ![]u8 {
    if (token_count > idw) return error.BadDenseSelectionWidth;
    const ids = try gpa.alloc(u8, idw * 4);
    for (0..idw) |i| {
        const value: i32 = if (i < token_count) @intCast(i) else -1;
        std.mem.writeInt(i32, ids[i * 4 ..][0..4], value, .little);
    }
    return ids;
}

pub fn runTensorFoldAttention(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    driver: *cuda.Driver,
    stream: cuda.Stream,
    function: cuda.Function,
    c: Case,
    hashes: AttentionFixtureHashes,
    arm_name: []const u8,
    ids: []const u8,
    nk: []const u8,
    sparse: []const u8,
) !void {
    const pages = (c.context_tokens + attention_page_tokens - 1) / attention_page_tokens;
    const query_bytes = attention_heads * attention_head_dim * 2;
    const cache_bytes = pages * attention_page_tokens * attention_kv_heads * attention_head_dim * 2;
    const query = try readAll(gpa, io, dir, c.name, "attn_query", query_bytes, hashes.attn_query);
    defer gpa.free(query);
    const key_cache = try readAll(gpa, io, dir, c.name, "attn_key_cache", cache_bytes, hashes.attn_key_cache);
    defer gpa.free(key_cache);
    const value_cache = try readAll(gpa, io, dir, c.name, "attn_value_cache", cache_bytes, hashes.attn_value_cache);
    defer gpa.free(value_cache);
    const page_table = try readAll(gpa, io, dir, c.name, "attn_page_table", pages * 4, hashes.attn_page_table);
    defer gpa.free(page_table);
    if (ids.len != attention_id_width * 4 or nk.len != 4 or sparse.len != 4) return error.BadAttentionArm;

    var q_b = try cuda.DeviceBuffer.fromHost(driver, query);
    defer q_b.free();
    var k_b = try cuda.DeviceBuffer.fromHost(driver, key_cache);
    defer k_b.free();
    var v_b = try cuda.DeviceBuffer.fromHost(driver, value_cache);
    defer v_b.free();
    var pages_b = try cuda.DeviceBuffer.fromHost(driver, page_table);
    defer pages_b.free();
    var ids_b = try cuda.DeviceBuffer.fromHost(driver, ids);
    defer ids_b.free();
    var nk_b = try cuda.DeviceBuffer.fromHost(driver, nk);
    defer nk_b.free();
    var sparse_b = try cuda.DeviceBuffer.fromHost(driver, sparse);
    defer sparse_b.free();
    var pos_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.asBytes(&c.pos0));
    defer pos_b.free();
    var out_b = try cuda.DeviceBuffer.alloc(driver, query_bytes);
    defer out_b.free();

    var launch_args: cuda.Args = .{};
    launch_args.add(q_b.ptr);
    launch_args.add(k_b.ptr);
    launch_args.add(v_b.ptr);
    launch_args.add(pos_b.ptr);
    launch_args.add(out_b.ptr);
    launch_args.add(ids_b.ptr);
    launch_args.add(nk_b.ptr);
    launch_args.add(sparse_b.ptr);
    launch_args.add(@as(c_int, attention_heads));
    launch_args.add(@as(c_int, attention_kv_heads));
    launch_args.add(@as(c_int, attention_heads / attention_kv_heads));
    launch_args.add(@as(c_int, 512));
    launch_args.add(@as(f32, 0.0625));
    launch_args.add(@as(c_int, attention_id_width));
    launch_args.add(@as(c_int, 1));
    launch_args.add(Pg{
        .pt = pages_b.ptr,
        .ps = attention_page_tokens * attention_kv_heads * attention_head_dim,
        .ptok = attention_page_tokens,
    });
    try cuda.launch.launch(function, .{
        .grid = .{ .x = 1, .y = attention_kv_heads, .z = 1 },
        .block = .{ .x = 128 },
        .shared = attention_one_smem,
    }, stream, &launch_args);
    try stream.synchronize();

    const output = try gpa.alloc(u8, query_bytes);
    defer gpa.free(output);
    try out_b.download(0, output);
    const extension = try std.fmt.allocPrint(gpa, "tf_attn_{s}.bf16", .{arm_name});
    defer gpa.free(extension);
    try writeFixtureFile(gpa, io, dir, c.name, extension, output);
}

pub fn verifyReferenceFixtures(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, manifest: ReferenceManifest) !void {
    const files = [_][]const u8{
        "query", "pooled", "scores", "blocks", "ids", "expanded", "nk", "sparse", "page_table", "visible", "position",
    };
    for (manifest.cases) |c| {
        const hashes = c.fixture_sha256.?;
        const expected = [_][]const u8{
            hashes.query, hashes.pooled, hashes.scores,     hashes.blocks,  hashes.ids,      hashes.expanded,
            hashes.nk,    hashes.sparse, hashes.page_table, hashes.visible, hashes.position,
        };
        for (files, expected) |ext, digest| try verifyFixtureFile(gpa, io, dir, c.name, ext, digest);
        if (c.attention_fixture_sha256) |attention| {
            try verifyFixtureFile(gpa, io, dir, c.name, "attn_query", attention.attn_query);
            try verifyFixtureFile(gpa, io, dir, c.name, "attn_key_cache", attention.attn_key_cache);
            try verifyFixtureFile(gpa, io, dir, c.name, "attn_value_cache", attention.attn_value_cache);
            try verifyFixtureFile(gpa, io, dir, c.name, "attn_page_table", attention.attn_page_table);
        }
    }
    for (manifest.producer_comparison.files) |file| {
        try verifyFixtureFile(gpa, io, dir, file.name, "bin", file.sha256);
    }
    try verifyProducerFixtureLinks(gpa, io, dir, manifest);
}

pub fn readAll(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, ext: []const u8, len: usize, expected_sha256: ?[]const u8) ![]u8 {
    const path = try std.fmt.allocPrint(gpa, "{s}/{s}.{s}", .{ dir, name, ext });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 30));
    errdefer gpa.free(bytes);
    if (bytes.len != len) return error.BadFixture;
    if (expected_sha256) |expected| try verifySha256(bytes, expected);
    return bytes;
}

fn readProducerArtifact(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, files: []const ProducerFileHash) ![]u8 {
    for (files) |file| {
        if (std.mem.eql(u8, file.name, name)) {
            const path = try std.fmt.allocPrint(gpa, "{s}/{s}.bin", .{ dir, name });
            defer gpa.free(path);
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 30));
            errdefer gpa.free(bytes);
            try verifySha256(bytes, file.sha256);
            return bytes;
        }
    }
    return error.MissingProducerArtifact;
}

fn verifyProducerFixtureLinks(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, manifest: ReferenceManifest) !void {
    const producer = manifest.producer_comparison;
    const candidates = producer.seq_len / producer.compress_ratio;
    const pooled_start = (producer.seq_len - producer.query_len) / producer.compress_ratio;
    const compressed_blocks = (candidates + producer.compressed_page - 1) / producer.compressed_page;
    const row_bytes = producer.head_dim;
    const query_row_bytes = producer.index_heads * producer.head_dim;

    const fused_query = try readProducerArtifact(gpa, io, dir, "producer.query_fused", producer.files);
    defer gpa.free(fused_query);
    const unfused_query = try readProducerArtifact(gpa, io, dir, "producer.query_unfused", producer.files);
    defer gpa.free(unfused_query);
    if (fused_query.len != producer.query_len * query_row_bytes or unfused_query.len != fused_query.len)
        return error.BadProducerQueryLength;

    const fused_pooled = try readProducerArtifact(gpa, io, dir, "producer.pooled_fused", producer.files);
    defer gpa.free(fused_pooled);
    const unfused_pooled = try readProducerArtifact(gpa, io, dir, "producer.pooled_unfused", producer.files);
    defer gpa.free(unfused_pooled);
    const pooled_bytes = compressed_blocks * producer.compressed_page * row_bytes;
    if (fused_pooled.len != pooled_bytes or unfused_pooled.len != pooled_bytes) return error.BadProducerPooledLength;

    var fused_case: ?Case = null;
    var unfused_case: ?Case = null;
    for (manifest.cases) |c| if (c.producer_arm) |arm| {
        if (std.mem.eql(u8, arm, "fused")) fused_case = c;
        if (std.mem.eql(u8, arm, "unfused")) unfused_case = c;
    };
    const fused = fused_case orelse return error.MissingFusedProducerCase;
    const unfused = unfused_case orelse return error.MissingUnfusedProducerCase;
    const fused_hashes = fused.fixture_sha256 orelse return error.MissingProducerFixtureHashes;
    const unfused_hashes = unfused.fixture_sha256 orelse return error.MissingProducerFixtureHashes;

    const fused_case_query = try readAll(gpa, io, dir, fused.name, "query", query_row_bytes, fused_hashes.query);
    defer gpa.free(fused_case_query);
    const unfused_case_query = try readAll(gpa, io, dir, unfused.name, "query", query_row_bytes, unfused_hashes.query);
    defer gpa.free(unfused_case_query);
    const last_query_at = (producer.query_len - 1) * query_row_bytes;
    if (!std.mem.eql(u8, fused_case_query, fused_query[last_query_at..][0..query_row_bytes]) or
        !std.mem.eql(u8, unfused_case_query, unfused_query[last_query_at..][0..query_row_bytes]))
        return error.ProducerQueryFixtureMismatch;

    const case_pooled_bytes = candidates * row_bytes;
    const fused_case_pooled = try readAll(gpa, io, dir, fused.name, "pooled", case_pooled_bytes, fused_hashes.pooled);
    defer gpa.free(fused_case_pooled);
    const unfused_case_pooled = try readAll(gpa, io, dir, unfused.name, "pooled", case_pooled_bytes, unfused_hashes.pooled);
    defer gpa.free(unfused_case_pooled);
    for (pooled_start..candidates) |row| {
        // Producer buffers follow physical pages in reverse order.
        const physical_page = compressed_blocks - 1 - row / producer.compressed_page;
        const physical_at = (physical_page * producer.compressed_page + row % producer.compressed_page) * row_bytes;
        const logical_at = row * row_bytes;
        if (!std.mem.eql(u8, fused_case_pooled[logical_at..][0..row_bytes], fused_pooled[physical_at..][0..row_bytes]) or
            !std.mem.eql(u8, unfused_case_pooled[logical_at..][0..row_bytes], unfused_pooled[physical_at..][0..row_bytes]))
            return error.ProducerPooledFixtureMismatch;
    }

    const initial_fused = try readProducerArtifact(gpa, io, dir, "producer.raw_history_input_fused", producer.files);
    defer gpa.free(initial_fused);
    const initial_unfused = try readProducerArtifact(gpa, io, dir, "producer.raw_history_input_unfused", producer.files);
    defer gpa.free(initial_unfused);
    const final_fused = try readProducerArtifact(gpa, io, dir, "producer.raw_history_fused", producer.files);
    defer gpa.free(final_fused);
    const final_unfused = try readProducerArtifact(gpa, io, dir, "producer.raw_history_unfused", producer.files);
    defer gpa.free(final_unfused);
    if (!std.mem.eql(u8, initial_fused, initial_unfused) or !std.mem.eql(u8, final_fused, final_unfused))
        return error.RawBf16ProducerBytesDiffer;
}
