//! Real GGUF CPU hibernation runner: freeze, kill-safe thaw, O(1) COW multi-branch fork, and control proof.
const std = @import("std");
const gguf = @import("../gguf.zig");
const fwd = @import("../gguf_forward.zig");
const format = @import("format.zig");
const cow = @import("cow_fork.zig");
const sampler = @import("sampler.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Canonical SHA-256 over a little-endian u32 token ID sequence.
pub fn hashTokenIds(tokens: []const u32) [32]u8 {
    var h = Sha256.init(.{});
    var buf: [4]u8 = undefined;
    for (tokens) |tok| {
        std.mem.writeInt(u32, &buf, tok, .little);
        h.update(&buf);
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return digest;
}

/// Loaded GGUF model, embedded tokenizer, and pinned checkpoint/contract digests.
pub const LoadedRuntime = struct {
    gpa: Allocator,
    model: *fwd.Model,
    tok: gguf.tokenizer_codec.Tokenizer,
    model_digest: [32]u8,
    contract_digest: [32]u8,

    pub fn open(gpa: Allocator, io: std.Io, path: []const u8, pa: Allocator, problem: *[]const u8) !LoadedRuntime {
        const model = try fwd.Model.open(gpa, io, path, pa, problem);
        errdefer model.deinit();
        const tok = gguf.tokenizer_codec.Tokenizer.fromDocument(gpa, &model.file.document) catch |err| {
            problem.* = try std.fmt.allocPrint(pa, "failed to load GGUF tokenizer ({s})", .{@errorName(err)});
            return error.TokenizerLoadFailed;
        };
        return .{
            .gpa = gpa,
            .model = model,
            .tok = tok,
            .model_digest = model.modelDigest(),
            .contract_digest = model.contractDigest(),
        };
    }

    pub fn deinit(self: *LoadedRuntime) void {
        self.tok.deinit();
        self.model.deinit();
        self.* = undefined;
    }

    pub fn encodePrompt(self: *const LoadedRuntime, a: Allocator, text: []const u8, add_special: bool) ![]u32 {
        return self.tok.encode(a, text, add_special);
    }

    pub fn decodeTokens(self: *const LoadedRuntime, a: Allocator, ids: []const u32) ![]u8 {
        return self.tok.decode(a, ids, false);
    }
};

/// Packs active `[0..cache.len)` K and V slices across all layers into canonical little-endian f32 bytes.
pub fn packKvBytes(gpa: Allocator, cache: *const fwd.KvCache) Allocator.Error![]u8 {
    const row_elems = cache.len * cache.kv_dim;
    const total_bytes = cache.layers * 2 * row_elems * 4;
    const out = try gpa.alloc(u8, total_bytes);
    var off: usize = 0;
    for (0..cache.layers) |l| {
        const k_base = cache.slot(l, 0);
        for (cache.k[k_base .. k_base + row_elems]) |val| {
            std.mem.writeInt(u32, out[off..][0..4], @bitCast(val), .little);
            off += 4;
        }
        const v_base = cache.slot(l, 0);
        for (cache.v[v_base .. v_base + row_elems]) |val| {
            std.mem.writeInt(u32, out[off..][0..4], @bitCast(val), .little);
            off += 4;
        }
    }
    return out;
}

/// Packs the last-step logit vector into canonical little-endian f32 bytes.
pub fn packLogitsBytes(gpa: Allocator, logits: []const f32, vocab_size: usize) Allocator.Error![]u8 {
    const n = @min(logits.len, vocab_size);
    const out = try gpa.alloc(u8, n * 4);
    for (0..n) |i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(logits[i]), .little);
    return out;
}

/// Restores canonical little-endian f32 KV and logit bytes bit-exactly into an initialized `KvCache`.
pub fn unpackKvCache(cache: *fwd.KvCache, kv_bytes: []const u8, logits_bytes: []const u8, seq_len: usize) !void {
    if (seq_len > cache.capacity) return error.CapacityTooSmall;
    const row_elems = seq_len * cache.kv_dim;
    const want_kv = cache.layers * 2 * row_elems * 4;
    if (kv_bytes.len != want_kv) return error.InvalidKvBytes;
    var off: usize = 0;
    for (0..cache.layers) |l| {
        const k_base = cache.slot(l, 0);
        for (cache.k[k_base .. k_base + row_elems]) |*dst| {
            dst.* = @bitCast(std.mem.readInt(u32, kv_bytes[off..][0..4], .little));
            off += 4;
        }
        const v_base = cache.slot(l, 0);
        for (cache.v[v_base .. v_base + row_elems]) |*dst| {
            dst.* = @bitCast(std.mem.readInt(u32, kv_bytes[off..][0..4], .little));
            off += 4;
        }
    }
    if (logits_bytes.len > 0) {
        const n = logits_bytes.len / 4;
        if (n > cache.logits.len or logits_bytes.len % 4 != 0) return error.InvalidLogitsBytes;
        for (0..n) |i| cache.logits[i] = @bitCast(std.mem.readInt(u32, logits_bytes[i * 4 ..][0..4], .little));
    }
    cache.len = seq_len;
}

pub const FreezeOptions = struct {
    prompt_tokens: []const u32,
    prefix_steps: u32,
    sampling: format.SamplingState = .{},
    tool_state_json: []const u8 = "",
    recurrent_bytes: []const u8 = "",
    branch_id: u32 = 0,
    parent_state_sha256: [32]u8 = @splat(0),
};

pub const FreezeOutput = struct {
    gpa: Allocator,
    freeze_res: format.FreezeResult,
    prompt_hash: [32]u8,
    prefix_tokens: []u32,
    all_tokens: []u32,
    freeze_us: u64,

    pub fn deinit(self: *FreezeOutput) void {
        self.gpa.free(self.all_tokens);
        self.gpa.free(self.prefix_tokens);
        self.freeze_res.deinit();
        self.* = undefined;
    }
};

/// Prefills `prompt_tokens`, generates `prefix_steps` tokens mid-stream, and freezes full state into `.tfsnap`.
pub fn runFreeze(gpa: Allocator, io: std.Io, rt: *const LoadedRuntime, opts: FreezeOptions) !FreezeOutput {
    if (opts.prompt_tokens.len == 0) return error.EmptyPrompt;
    const cfg = rt.model.info();
    const total_seq = opts.prompt_tokens.len + opts.prefix_steps;
    if (total_seq > cfg.context_length) return error.ContextExceeded;

    var cache = try fwd.KvCache.init(gpa, cfg, total_seq + 1);
    defer cache.deinit();
    var scratch = try fwd.Scratch.init(gpa, cfg, total_seq + 1);
    defer scratch.deinit();

    for (opts.prompt_tokens, 0..) |tok, i| {
        const need_logits = (i + 1 == opts.prompt_tokens.len);
        try fwd.stepToken(rt.model, &cache, &scratch, tok, need_logits);
    }

    const prefix_tokens = try gpa.alloc(u32, opts.prefix_steps);
    errdefer gpa.free(prefix_tokens);
    var all_tokens: std.ArrayList(u32) = .empty;
    errdefer all_tokens.deinit(gpa);
    try all_tokens.appendSlice(gpa, opts.prompt_tokens);

    var sampling = opts.sampling;
    for (0..opts.prefix_steps) |step| {
        const next = try sampler.drawToken(gpa, cache.logits, cfg.vocab_size, sampling, cache.len);
        prefix_tokens[step] = next;
        try all_tokens.append(gpa, next);
        try fwd.stepToken(rt.model, &cache, &scratch, next, true);
        sampling.rng_step = cache.len;
    }
    sampling.rng_step = cache.len;

    const freeze_start = std.Io.Clock.awake.now(io);
    const kv_bytes = try packKvBytes(gpa, &cache);
    defer gpa.free(kv_bytes);
    const logits_bytes = try packLogitsBytes(gpa, cache.logits, cfg.vocab_size);
    defer gpa.free(logits_bytes);

    var freeze_res = try format.freeze(gpa, .{
        .backend = .cpu_gguf_f32,
        .kv_layout = .f32_split16,
        .model_digest = rt.model_digest,
        .contract_digest = rt.contract_digest,
        .parent_state_sha256 = opts.parent_state_sha256,
        .branch_id = opts.branch_id,
        .layers = cfg.layers,
        .kv_heads = cfg.kv_heads,
        .head_dim = cfg.head_dim,
        .seq_len = @intCast(cache.len),
        .prompt_len = @intCast(opts.prompt_tokens.len),
        .vocab_size = cfg.vocab_size,
        .sampling = sampling,
        .tokens = all_tokens.items,
        .tool_state_json = opts.tool_state_json,
        .recurrent_bytes = opts.recurrent_bytes,
        .kv_bytes = kv_bytes,
        .logits_bytes = logits_bytes,
    });
    errdefer freeze_res.deinit();
    const freeze_ns = freeze_start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    const freeze_us: u64 = @intCast(@max(0, @divTrunc(freeze_ns, 1000)));

    return .{
        .gpa = gpa,
        .freeze_res = freeze_res,
        .prompt_hash = hashTokenIds(opts.prompt_tokens),
        .prefix_tokens = prefix_tokens,
        .all_tokens = try all_tokens.toOwnedSlice(gpa),
        .freeze_us = freeze_us,
    };
}

pub const ThawOptions = struct {
    steps: u32,
    extra_tokens: []const u32 = &.{},
    branch_id: u32 = 0,
    save_branch_tfsnap: bool = false,
};

pub const ThawOutput = struct {
    gpa: Allocator,
    header: format.Header,
    file_sha256: [32]u8,
    prompt_hash: [32]u8,
    input_hash: [32]u8,
    continuation_tokens: []u32,
    continuation_hash: [32]u8,
    tool_state_json: []u8,
    thaw_us: u64,
    branch_tfsnap: ?format.FreezeResult = null,

    pub fn deinit(self: *ThawOutput) void {
        if (self.branch_tfsnap) |*b| b.deinit();
        self.gpa.free(self.tool_state_json);
        self.gpa.free(self.continuation_tokens);
        self.* = undefined;
    }
};

/// Thaws `.tfsnap` into a fresh KV cache, optionally steps follow-up tokens, and generates `steps` exact tokens.
pub fn runThaw(gpa: Allocator, io: std.Io, rt: *const LoadedRuntime, tfsnap_bytes: []const u8, opts: ThawOptions) !ThawOutput {
    const cfg = rt.model.info();
    const thaw_start = std.Io.Clock.awake.now(io);
    var thawed = try format.thaw(gpa, tfsnap_bytes, rt.model_digest, rt.contract_digest);
    defer thawed.deinit();

    const total_seq: usize = @as(usize, thawed.header.seq_len) + opts.extra_tokens.len + opts.steps;
    if (total_seq > cfg.context_length) return error.ContextExceeded;

    var cache = try fwd.KvCache.init(gpa, cfg, total_seq + 1);
    defer cache.deinit();
    try unpackKvCache(&cache, thawed.kv_bytes, thawed.logits_bytes, thawed.header.seq_len);
    const thaw_ns = thaw_start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    const thaw_us: u64 = @intCast(@max(0, @divTrunc(thaw_ns, 1000)));

    var scratch = try fwd.Scratch.init(gpa, cfg, total_seq + 1);
    defer scratch.deinit();

    var all_tokens: std.ArrayList(u32) = .empty;
    defer all_tokens.deinit(gpa);
    try all_tokens.appendSlice(gpa, thawed.tokens);

    for (opts.extra_tokens, 0..) |tok, i| {
        const need_logits = (i + 1 == opts.extra_tokens.len);
        try fwd.stepToken(rt.model, &cache, &scratch, tok, need_logits);
        try all_tokens.append(gpa, tok);
    }

    const cont = try gpa.alloc(u32, opts.steps);
    errdefer gpa.free(cont);
    var sampling = thawed.header.sampling;
    for (0..opts.steps) |step| {
        const next = try sampler.drawToken(gpa, cache.logits, cfg.vocab_size, sampling, cache.len);
        cont[step] = next;
        try all_tokens.append(gpa, next);
        const need_logits = (step + 1 < opts.steps) or opts.save_branch_tfsnap;
        try fwd.stepToken(rt.model, &cache, &scratch, next, need_logits);
        sampling.rng_step = cache.len;
    }

    var branch_snap: ?format.FreezeResult = null;
    errdefer if (branch_snap) |*b| b.deinit();
    if (opts.save_branch_tfsnap) {
        const kv_bytes = try packKvBytes(gpa, &cache);
        defer gpa.free(kv_bytes);
        const logits_bytes = try packLogitsBytes(gpa, cache.logits, cfg.vocab_size);
        defer gpa.free(logits_bytes);
        branch_snap = try format.freeze(gpa, .{
            .backend = .cpu_gguf_f32,
            .kv_layout = .f32_split16,
            .model_digest = rt.model_digest,
            .contract_digest = rt.contract_digest,
            .parent_state_sha256 = thawed.header.state_sha256,
            .branch_id = opts.branch_id,
            .layers = cfg.layers,
            .kv_heads = cfg.kv_heads,
            .head_dim = cfg.head_dim,
            .seq_len = @intCast(cache.len),
            .prompt_len = thawed.header.prompt_len,
            .vocab_size = cfg.vocab_size,
            .sampling = sampling,
            .tokens = all_tokens.items,
            .tool_state_json = thawed.tool_state_json,
            .recurrent_bytes = thawed.recurrent_bytes,
            .kv_bytes = kv_bytes,
            .logits_bytes = logits_bytes,
        });
    }

    const prompt_slice = thawed.tokens[0..@min(thawed.tokens.len, thawed.header.prompt_len)];
    var input_tokens: std.ArrayList(u32) = .empty;
    defer input_tokens.deinit(gpa);
    try input_tokens.appendSlice(gpa, prompt_slice);
    try input_tokens.appendSlice(gpa, opts.extra_tokens);
    return .{
        .gpa = gpa,
        .header = thawed.header,
        .file_sha256 = thawed.file_sha256,
        .prompt_hash = hashTokenIds(prompt_slice),
        .input_hash = hashTokenIds(input_tokens.items),
        .continuation_tokens = cont,
        .continuation_hash = hashTokenIds(cont),
        .tool_state_json = try gpa.dupe(u8, thawed.tool_state_json),
        .thaw_us = thaw_us,
        .branch_tfsnap = branch_snap,
    };
}

pub const ForkBranchResult = struct {
    branch_id: u32,
    shared_prefix_pages: usize,
    continuation_tokens: []u32,
    continuation_hash: [32]u8,
    fork_us: u64,
};

pub const ForkBatchOutput = struct {
    gpa: Allocator,
    header: format.Header,
    file_sha256: [32]u8,
    prompt_hash: [32]u8,
    root_thaw_us: u64,
    shared_prefix_pages: usize,
    branches: []ForkBranchResult,

    pub fn deinit(self: *ForkBatchOutput) void {
        for (self.branches) |b| self.gpa.free(b.continuation_tokens);
        self.gpa.free(self.branches);
        self.* = undefined;
    }
};

/// Thaws one `.tfsnap` into a shared COW page pool and forks N independent exact branches in O(1) prefix copies.
pub fn runForkBatch(
    gpa: Allocator,
    io: std.Io,
    rt: *const LoadedRuntime,
    tfsnap_bytes: []const u8,
    branch_extra_tokens: []const []const u32,
    steps: u32,
) !ForkBatchOutput {
    const cfg = rt.model.info();
    const thaw_start = std.Io.Clock.awake.now(io);
    var thawed = try format.thaw(gpa, tfsnap_bytes, rt.model_digest, rt.contract_digest);
    defer thawed.deinit();

    var pool = cow.CowPagePool.init(gpa, 65536);
    defer pool.deinit();
    var root_session = try cow.CowSession.initFromThawed(gpa, &pool, &thawed);
    defer root_session.deinit();
    const thaw_ns = thaw_start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    const root_thaw_us: u64 = @intCast(@max(0, @divTrunc(thaw_ns, 1000)));
    const prefix_pages = root_session.kv_pages.items.len;

    const results = try gpa.alloc(ForkBranchResult, branch_extra_tokens.len);
    var made: usize = 0;
    errdefer {
        for (results[0..made]) |r| gpa.free(r.continuation_tokens);
        gpa.free(results);
    }

    for (branch_extra_tokens, 0..) |extra, idx| {
        const branch_id: u32 = @intCast(idx + 1);
        const fstart = std.Io.Clock.awake.now(io);
        var child = try root_session.fork(branch_id);
        defer child.deinit();
        const shared = root_session.sharedPagesWith(&child);
        const fns = fstart.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
        const fork_us: u64 = @intCast(@max(0, @divTrunc(fns, 1000)));

        const total_seq: usize = @as(usize, thawed.header.seq_len) + extra.len + steps;
        if (total_seq > cfg.context_length) return error.ContextExceeded;
        var cache = try fwd.KvCache.init(gpa, cfg, total_seq + 1);
        defer cache.deinit();
        const kv_mat = try child.materializeKv(gpa);
        defer gpa.free(kv_mat);
        try unpackKvCache(&cache, kv_mat, child.logits_bytes, thawed.header.seq_len);

        var scratch = try fwd.Scratch.init(gpa, cfg, total_seq + 1);
        defer scratch.deinit();
        for (extra, 0..) |tok, i| {
            try fwd.stepToken(rt.model, &cache, &scratch, tok, i + 1 == extra.len);
        }

        const cont = try gpa.alloc(u32, steps);
        errdefer gpa.free(cont);
        const sampling = thawed.header.sampling;
        for (0..steps) |s| {
            const next = try sampler.drawToken(gpa, cache.logits, cfg.vocab_size, sampling, cache.len);
            cont[s] = next;
            if (s + 1 < steps) try fwd.stepToken(rt.model, &cache, &scratch, next, true);
        }
        results[idx] = .{
            .branch_id = branch_id,
            .shared_prefix_pages = shared,
            .continuation_tokens = cont,
            .continuation_hash = hashTokenIds(cont),
            .fork_us = fork_us,
        };
        made += 1;
    }

    const prompt_slice = thawed.tokens[0..@min(thawed.tokens.len, thawed.header.prompt_len)];
    return .{
        .gpa = gpa,
        .header = thawed.header,
        .file_sha256 = thawed.file_sha256,
        .prompt_hash = hashTokenIds(prompt_slice),
        .root_thaw_us = root_thaw_us,
        .shared_prefix_pages = prefix_pages,
        .branches = results,
    };
}

pub const ControlOutput = struct {
    gpa: Allocator,
    prompt_hash: [32]u8,
    prefix_tokens: []u32,
    continuation_tokens: []u32,
    continuation_hash: [32]u8,

    pub fn deinit(self: *ControlOutput) void {
        self.gpa.free(self.continuation_tokens);
        self.gpa.free(self.prefix_tokens);
        self.* = undefined;
    }
};

/// Uninterrupted single-process control run for direct bit-for-bit proof against freeze/kill/thaw and fork.
pub fn runControl(
    gpa: Allocator,
    rt: *const LoadedRuntime,
    prompt_tokens: []const u32,
    prefix_steps: u32,
    extra_tokens: []const u32,
    steps: u32,
    sampling: format.SamplingState,
) !ControlOutput {
    if (prompt_tokens.len == 0) return error.EmptyPrompt;
    const cfg = rt.model.info();
    const total_seq = prompt_tokens.len + prefix_steps + extra_tokens.len + steps;
    if (total_seq > cfg.context_length) return error.ContextExceeded;

    var cache = try fwd.KvCache.init(gpa, cfg, total_seq + 1);
    defer cache.deinit();
    var scratch = try fwd.Scratch.init(gpa, cfg, total_seq + 1);
    defer scratch.deinit();

    for (prompt_tokens, 0..) |tok, i| {
        try fwd.stepToken(rt.model, &cache, &scratch, tok, i + 1 == prompt_tokens.len);
    }

    const prefix = try gpa.alloc(u32, prefix_steps);
    errdefer gpa.free(prefix);
    for (0..prefix_steps) |s| {
        const next = try sampler.drawToken(gpa, cache.logits, cfg.vocab_size, sampling, cache.len);
        prefix[s] = next;
        const need_logits = (s + 1 < prefix_steps) or (extra_tokens.len == 0 and steps > 0);
        try fwd.stepToken(rt.model, &cache, &scratch, next, need_logits);
    }

    for (extra_tokens, 0..) |tok, i| {
        try fwd.stepToken(rt.model, &cache, &scratch, tok, i + 1 == extra_tokens.len);
    }

    const cont = try gpa.alloc(u32, steps);
    errdefer gpa.free(cont);
    for (0..steps) |s| {
        const next = try sampler.drawToken(gpa, cache.logits, cfg.vocab_size, sampling, cache.len);
        cont[s] = next;
        if (s + 1 < steps) try fwd.stepToken(rt.model, &cache, &scratch, next, true);
    }

    return .{
        .gpa = gpa,
        .prompt_hash = hashTokenIds(prompt_tokens),
        .prefix_tokens = prefix,
        .continuation_tokens = cont,
        .continuation_hash = hashTokenIds(cont),
    };
}

/// Resolves a served GGUF path while rejecting client overrides unless admin-authorized.
pub fn resolveServedModelPath(
    served_dir: []const u8,
    requested_override: ?[]const u8,
    allow_override: bool,
) error{ ModelPathOverrideDenied, UnsupportedModel }![]const u8 {
    if (requested_override) |override| {
        if (!allow_override) return error.ModelPathOverrideDenied;
        if (override.len == 0 or !gguf.admit.isGgufPath(override)) return error.UnsupportedModel;
        return override;
    }
    if (served_dir.len == 0 or !gguf.admit.isGgufPath(served_dir)) return error.UnsupportedModel;
    return served_dir;
}
