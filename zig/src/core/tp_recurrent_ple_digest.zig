//! Deterministic per-rank SHA-256 verification for TP recurrent states (GDN/SSM) and PLE rows across rollback.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const env_mod = @import("sys").tp_recurrent_ple_digest;

pub const env_name = env_mod.env_name;
pub const invalid_refusal = env_mod.invalid_refusal;
pub const live_refusal = env_mod.live_refusal;
pub const parseEnv = env_mod.parse;
pub const liveRefusal = env_mod.liveRefusal;
pub const liveRefusalProcess = env_mod.liveRefusalProcess;

pub const max_world: u32 = 4;
pub const Digest = [Sha256.digest_length]u8;

pub const Error = error{
    RecurrentDigestMismatch,
    MissingRecurrentReference,
    PleDigestMismatch,
    RollbackDigestMismatch,
    RankDigestCountMismatch,
    NonFiniteStateDigest,
    InvalidWorldSize,
    InvalidRankId,
    DuplicateRankDigest,
    BoundaryMismatch,
    StepMismatch,
    LayerShapeMismatch,
    MissingSnapshot,
    InvalidRollbackTarget,
};

pub const Boundary = enum(u8) {
    prefill = 1,
    decode = 2,
    speculative_verify = 3,
    rollback = 4,
};

pub const StateDType = enum(u8) {
    f32 = 1,
    bf16 = 2,
    f16 = 3,

    pub fn byteSize(self: StateDType) usize {
        return switch (self) {
            .f32 => 4,
            .bf16, .f16 => 2,
        };
    }
};

pub const RecurrentKind = enum(u8) {
    gdn = 1,
    ssm = 2,
};

pub const Layout = enum(u8) {
    replicated = 1,
    head_sharded = 2,
};

/// One recurrent layer's raw conv tap buffer and recurrent state buffer on one TP rank.
pub const RecurrentLayerView = struct {
    layer_index: u32,
    kind: RecurrentKind,
    conv_dtype: StateDType,
    state_dtype: StateDType,
    conv_bytes: []const u8,
    state_bytes: []const u8,
};

/// One per-layer-embedding (PLE) row for a layer and token position on one TP rank.
pub const PleRowView = struct {
    layer_index: u32,
    token_pos: u64,
    dtype: StateDType,
    row_bytes: []const u8,
};

/// Input views for one TP rank at a single prefill, decode, speculative verify, or rollback boundary.
pub const RankStateInput = struct {
    rank: u32,
    recurrent: []const RecurrentLayerView,
    ple: []const PleRowView,
};

/// Immutable bit-exact SHA-256 digest receipt for one TP rank at one boundary.
pub const RankDigest = struct {
    world: u32,
    rank: u32,
    boundary: Boundary,
    step: u64,
    accepted_tokens: u32,
    recurrent_layers: u32,
    ple_rows: u32,
    recurrent_digest: Digest,
    ple_digest: Digest,
    combined_digest: Digest,
};

/// Saved per-rank digest snapshot captured before drafting or at an accepted speculative prefix.
pub const Snapshot = struct {
    world: u32,
    step: u64,
    accepted_tokens: u32,
    layout: Layout,
    ranks: [max_world]RankDigest = undefined,

    pub fn slice(self: *const Snapshot) []const RankDigest {
        return self.ranks[0..self.world];
    }
};

/// Validates that `world` is a supported TP rank count (2 or 4).
pub fn validateWorld(world: u32) Error!void {
    if (world != 2 and world != 4) return error.InvalidWorldSize;
}

/// Checks every element in `bytes` for IEEE finiteness without modifying or canonicalizing any bit pattern.
pub fn validateFiniteSlice(dtype: StateDType, bytes: []const u8) Error!void {
    const elem = dtype.byteSize();
    if (bytes.len == 0 or (bytes.len % elem) != 0) return error.LayerShapeMismatch;
    var off: usize = 0;
    while (off < bytes.len) : (off += elem) {
        switch (dtype) {
            .f32 => {
                const bits = std.mem.readInt(u32, bytes[off..][0..4], .little);
                if ((bits & 0x7f80_0000) == 0x7f80_0000) return error.NonFiniteStateDigest;
            },
            .bf16 => {
                const bits = std.mem.readInt(u16, bytes[off..][0..2], .little);
                if ((bits & 0x7f80) == 0x7f80) return error.NonFiniteStateDigest;
            },
            .f16 => {
                const bits = std.mem.readInt(u16, bytes[off..][0..2], .little);
                if ((bits & 0x7c00) == 0x7c00) return error.NonFiniteStateDigest;
            },
        }
    }
}

fn hashInt(h: *Sha256, comptime T: type, value: T) void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, value, .little);
    h.update(&buf);
}

/// Computes the domain-separated bit-exact SHA-256 digest over all recurrent conv+state slices for one rank.
pub fn hashRecurrentLayers(layers: []const RecurrentLayerView, hashed_bytes: ?*u64) Error!Digest {
    var h = Sha256.init(.{});
    h.update("tf-tp-recurrent-v1\x00");
    hashInt(&h, u32, @intCast(layers.len));
    for (layers) |layer| {
        try validateFiniteSlice(layer.conv_dtype, layer.conv_bytes);
        try validateFiniteSlice(layer.state_dtype, layer.state_bytes);
        hashInt(&h, u32, layer.layer_index);
        hashInt(&h, u8, @backingInt(layer.kind));
        hashInt(&h, u8, @backingInt(layer.conv_dtype));
        hashInt(&h, u64, layer.conv_bytes.len);
        h.update(layer.conv_bytes);
        hashInt(&h, u8, @backingInt(layer.state_dtype));
        hashInt(&h, u64, layer.state_bytes.len);
        h.update(layer.state_bytes);
        if (hashed_bytes) |counter| counter.* += layer.conv_bytes.len + layer.state_bytes.len;
    }
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

/// Computes the domain-separated bit-exact SHA-256 digest over all PLE rows for one rank.
pub fn hashPleRows(rows: []const PleRowView, hashed_bytes: ?*u64) Error!Digest {
    var h = Sha256.init(.{});
    h.update("tf-tp-ple-v1\x00");
    hashInt(&h, u32, @intCast(rows.len));
    for (rows) |row| {
        try validateFiniteSlice(row.dtype, row.row_bytes);
        hashInt(&h, u32, row.layer_index);
        hashInt(&h, u64, row.token_pos);
        hashInt(&h, u8, @backingInt(row.dtype));
        hashInt(&h, u64, row.row_bytes.len);
        h.update(row.row_bytes);
        if (hashed_bytes) |counter| counter.* += row.row_bytes.len;
    }
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

fn combineDigests(
    world: u32,
    boundary: Boundary,
    step: u64,
    accepted_tokens: u32,
    recurrent: Digest,
    ple: Digest,
) Digest {
    var h = Sha256.init(.{});
    h.update("tf-tp-combined-v1\x00");
    hashInt(&h, u32, world);
    hashInt(&h, u8, @backingInt(boundary));
    hashInt(&h, u64, step);
    hashInt(&h, u32, accepted_tokens);
    h.update(&recurrent);
    h.update(&ple);
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

/// Computes one TP rank's full recurrent + PLE digest receipt at a verified execution boundary.
pub fn computeRankDigest(
    world: u32,
    boundary: Boundary,
    step: u64,
    accepted_tokens: u32,
    input: RankStateInput,
    hashed_bytes: ?*u64,
) Error!RankDigest {
    try validateWorld(world);
    if (input.rank >= world) return error.InvalidRankId;
    const rec = try hashRecurrentLayers(input.recurrent, hashed_bytes);
    const ple = try hashPleRows(input.ple, hashed_bytes);
    const combined = combineDigests(world, boundary, step, accepted_tokens, rec, ple);
    return .{
        .world = world,
        .rank = input.rank,
        .boundary = boundary,
        .step = step,
        .accepted_tokens = accepted_tokens,
        .recurrent_layers = @intCast(input.recurrent.len),
        .ple_rows = @intCast(input.ple.len),
        .recurrent_digest = rec,
        .ple_digest = ple,
        .combined_digest = combined,
    };
}

/// Arranges rank digests by rank index, ensuring every rank 0..world-1 appears exactly once.
fn orderRanks(
    digests: []const RankDigest,
    world: u32,
    boundary: Boundary,
    step: u64,
) Error![max_world]RankDigest {
    try validateWorld(world);
    if (digests.len != world) return error.RankDigestCountMismatch;
    var ordered: [max_world]RankDigest = undefined;
    var seen: [max_world]bool = @splat(false);
    for (digests) |d| {
        if (d.world != world) return error.RankDigestCountMismatch;
        if (d.rank >= world) return error.InvalidRankId;
        if (seen[d.rank]) return error.DuplicateRankDigest;
        if (d.boundary != boundary) return error.BoundaryMismatch;
        if (d.step != step) return error.StepMismatch;
        seen[d.rank] = true;
        ordered[d.rank] = d;
    }
    return ordered;
}

fn validateRankReceipts(
    ordered: *const [max_world]RankDigest,
    world: u32,
    layout: Layout,
    expected_recurrent_shards: ?[]const Digest,
    require_sharded_ref: bool,
) Error!void {
    const ref = ordered[0];
    if (layout == .head_sharded and require_sharded_ref and expected_recurrent_shards == null) {
        return error.MissingRecurrentReference;
    }
    if (expected_recurrent_shards) |shards| {
        if (shards.len != world) return error.RankDigestCountMismatch;
    }
    for (0..world) |r| {
        const cur = ordered[r];
        if (cur.accepted_tokens != ref.accepted_tokens) return error.StepMismatch;
        if (cur.recurrent_layers != ref.recurrent_layers or cur.ple_rows != ref.ple_rows) {
            return error.LayerShapeMismatch;
        }
        const expected_combined = combineDigests(
            cur.world,
            cur.boundary,
            cur.step,
            cur.accepted_tokens,
            cur.recurrent_digest,
            cur.ple_digest,
        );
        if (!std.mem.eql(u8, &cur.combined_digest, &expected_combined)) {
            return error.RecurrentDigestMismatch;
        }
        switch (layout) {
            .replicated => {
                if (!std.mem.eql(u8, &cur.recurrent_digest, &ref.recurrent_digest)) {
                    return error.RecurrentDigestMismatch;
                }
            },
            .head_sharded => {
                if (expected_recurrent_shards) |shards| {
                    if (!std.mem.eql(u8, &cur.recurrent_digest, &shards[r])) {
                        return error.RecurrentDigestMismatch;
                    }
                }
            },
        }
        if (!std.mem.eql(u8, &cur.ple_digest, &ref.ple_digest)) {
            return error.PleDigestMismatch;
        }
    }
}

/// Verifies rank-to-rank parity across all TP ranks at `boundary` and `step`, returning a canonical Snapshot.
pub fn verifyRankParity(
    digests: []const RankDigest,
    world: u32,
    layout: Layout,
    boundary: Boundary,
    step: u64,
    expected_recurrent_shards: ?[]const Digest,
) Error!Snapshot {
    const ordered = try orderRanks(digests, world, boundary, step);
    try validateRankReceipts(&ordered, world, layout, expected_recurrent_shards, true);
    return .{
        .world = world,
        .step = step,
        .accepted_tokens = ordered[0].accepted_tokens,
        .layout = layout,
        .ranks = ordered,
    };
}

/// Captures a canonical rollback-baseline Snapshot without requiring a head-sharded recurrent reference oracle.
pub fn captureRankSnapshot(
    digests: []const RankDigest,
    world: u32,
    layout: Layout,
    boundary: Boundary,
    step: u64,
) Error!Snapshot {
    const ordered = try orderRanks(digests, world, boundary, step);
    try validateRankReceipts(&ordered, world, layout, null, false);
    return .{
        .world = world,
        .step = step,
        .accepted_tokens = ordered[0].accepted_tokens,
        .layout = layout,
        .ranks = ordered,
    };
}

/// Verifies that post-rollback per-rank digests match `target` bit-for-bit on every rank.
pub fn verifyRollbackParity(
    target: Snapshot,
    post_rollback: []const RankDigest,
    expected_step: u64,
) Error!Snapshot {
    validateWorld(target.world) catch return error.InvalidRollbackTarget;
    if (target.step != expected_step) return error.InvalidRollbackTarget;
    for (0..target.world) |r| {
        const want = target.ranks[r];
        if (want.world != target.world or want.rank != r or want.step != target.step or
            want.accepted_tokens != target.accepted_tokens)
        {
            return error.InvalidRollbackTarget;
        }
        const want_combined = combineDigests(
            want.world,
            want.boundary,
            want.step,
            want.accepted_tokens,
            want.recurrent_digest,
            want.ple_digest,
        );
        if (!std.mem.eql(u8, &want.combined_digest, &want_combined)) {
            return error.InvalidRollbackTarget;
        }
    }
    const ordered = try orderRanks(post_rollback, target.world, .rollback, expected_step);
    for (0..target.world) |r| {
        const want = target.ranks[r];
        const got = ordered[r];
        if (got.accepted_tokens != target.accepted_tokens or got.accepted_tokens != want.accepted_tokens) {
            return error.RollbackDigestMismatch;
        }
        if (got.recurrent_layers != want.recurrent_layers or got.ple_rows != want.ple_rows) {
            return error.RollbackDigestMismatch;
        }
        const expected_combined = combineDigests(
            got.world,
            got.boundary,
            got.step,
            got.accepted_tokens,
            got.recurrent_digest,
            got.ple_digest,
        );
        if (!std.mem.eql(u8, &got.combined_digest, &expected_combined)) {
            return error.RollbackDigestMismatch;
        }
        if (!std.mem.eql(u8, &got.recurrent_digest, &want.recurrent_digest) or
            !std.mem.eql(u8, &got.ple_digest, &want.ple_digest))
        {
            return error.RollbackDigestMismatch;
        }
    }
    return .{
        .world = target.world,
        .step = expected_step,
        .accepted_tokens = target.accepted_tokens,
        .layout = target.layout,
        .ranks = ordered,
    };
}

/// Zero-overhead opt-in verifier tracking prefill, decode, speculative verify, and rollback checkpoints.
pub const Verifier = struct {
    enabled: bool = false,
    world: u32 = 2,
    layout: Layout = .replicated,
    pre_draft_snapshot: ?Snapshot = null,
    checkpoints_verified: u64 = 0,
    rollbacks_verified: u64 = 0,
    bytes_hashed: u64 = 0,

    pub fn init(enabled: bool, world: u32, layout: Layout) Error!Verifier {
        if (enabled) try validateWorld(world);
        return .{ .enabled = enabled, .world = world, .layout = layout };
    }

    /// Computes digests for `inputs` and verifies rank parity; returns null with zero work when disabled.
    pub fn checkBoundary(
        self: *Verifier,
        boundary: Boundary,
        step: u64,
        accepted_tokens: u32,
        inputs: []const RankStateInput,
        expected_recurrent_shards: ?[]const Digest,
    ) Error!?Snapshot {
        if (!self.enabled) return null;
        if (inputs.len != self.world) return error.RankDigestCountMismatch;
        var digests: [max_world]RankDigest = undefined;
        for (inputs, 0..) |input, i| {
            digests[i] = try computeRankDigest(self.world, boundary, step, accepted_tokens, input, &self.bytes_hashed);
        }
        const snap = try verifyRankParity(
            digests[0..self.world],
            self.world,
            self.layout,
            boundary,
            step,
            expected_recurrent_shards,
        );
        self.checkpoints_verified += 1;
        return snap;
    }

    /// Captures the pre-draft snapshot with full parity verification before speculative tokens mutate state.
    pub fn capturePreDraft(
        self: *Verifier,
        boundary: Boundary,
        step: u64,
        inputs: []const RankStateInput,
        expected_recurrent_shards: ?[]const Digest,
    ) Error!?Snapshot {
        if (!self.enabled) return null;
        const snap = (try self.checkBoundary(boundary, step, 0, inputs, expected_recurrent_shards)).?;
        self.pre_draft_snapshot = snap;
        return snap;
    }

    /// Captures a rollback-baseline snapshot without counting it as verified recurrent shard parity.
    pub fn captureSnapshot(
        self: *Verifier,
        boundary: Boundary,
        step: u64,
        accepted_tokens: u32,
        inputs: []const RankStateInput,
    ) Error!?Snapshot {
        if (!self.enabled) return null;
        if (inputs.len != self.world) return error.RankDigestCountMismatch;
        var digests: [max_world]RankDigest = undefined;
        for (inputs, 0..) |input, i| {
            digests[i] = try computeRankDigest(self.world, boundary, step, accepted_tokens, input, &self.bytes_hashed);
        }
        return try captureRankSnapshot(digests[0..self.world], self.world, self.layout, boundary, step);
    }

    /// Stores an uncounted pre-draft snapshot for later rollback equality when no shard reference oracle is supplied.
    pub fn capturePreDraftSnapshot(
        self: *Verifier,
        boundary: Boundary,
        step: u64,
        inputs: []const RankStateInput,
    ) Error!?Snapshot {
        if (!self.enabled) return null;
        const snap = (try self.captureSnapshot(boundary, step, 0, inputs)).?;
        self.pre_draft_snapshot = snap;
        return snap;
    }

    /// Verifies full speculative rollback against the stored pre-draft snapshot across all ranks.
    pub fn verifyFullRollback(self: *Verifier, step: u64, inputs: []const RankStateInput) Error!?Snapshot {
        if (!self.enabled) return null;
        const target = self.pre_draft_snapshot orelse return error.MissingSnapshot;
        const snap = try self.verifyRollbackAgainst(target, step, 0, inputs);
        self.pre_draft_snapshot = null;
        return snap;
    }

    /// Verifies partial or full rollback against an explicit accepted-prefix snapshot across all ranks.
    pub fn verifyRollbackAgainst(
        self: *Verifier,
        target: Snapshot,
        step: u64,
        accepted_tokens: u32,
        inputs: []const RankStateInput,
    ) Error!?Snapshot {
        if (!self.enabled) return null;
        if (inputs.len != self.world) return error.RankDigestCountMismatch;
        var digests: [max_world]RankDigest = undefined;
        for (inputs, 0..) |input, i| {
            digests[i] = try computeRankDigest(self.world, .rollback, step, accepted_tokens, input, &self.bytes_hashed);
        }
        const snap = try verifyRollbackParity(target, digests[0..self.world], step);
        self.rollbacks_verified += 1;
        return snap;
    }

    pub fn commitSpeculative(self: *Verifier) void {
        self.pre_draft_snapshot = null;
    }
};
