//! Atomic per-(hw_sig, model_sha) persistence for `VerifyWidthBandit` under ~/.local/state/tensorfold/spec-bandit/.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;
const bandit = @import("bandit.zig");

/// Default relative directory under `$HOME` holding persisted verify-width bandit state files.
pub const default_rel_state_dir = ".local/state/tensorfold/spec-bandit";

/// Fixed 8-byte wire magic identifying TensorFold verify-width bandit state blobs.
pub const wire_magic: [8]u8 = "TFSBND01".*;

/// Current on-disk wire format version; mismatched versions trigger clean re-measurement.
pub const wire_version: u32 = 1;

const key_domain = "tf.spec-bandit.state.v1\x00";
const arm_wire_bytes: usize = bandit.feature_count * 4 + 4 + 8 + 8 + 8 + 2 + 2;
const header_wire_bytes: usize = 8 + 4 + 32 + 32 + 8 + 8 + 1 + 1 + 2;
const digest_wire_bytes: usize = Sha256.digest_length;

/// Exact fixed wire byte length of a serialized `PersistedBanditState` record.
pub const state_wire_bytes: usize = header_wire_bytes + bandit.max_arms * arm_wire_bytes + digest_wire_bytes;

/// Canonical 64-hex + `.sbs` filename length for one `(hw_sig, model_sha)` pair.
pub const state_filename_len: usize = 64 + 4;

pub const StoreError = error{
    MissingStateRoot,
    InvalidStatePath,
    OutOfMemory,
};

/// Verified on-disk snapshot of learned verify-width bandit state bound to `(hw_sig, model_sha, abi)`.
pub const PersistedBanditState = struct {
    hw_sig: [32]u8,
    model_sha: [32]u8,
    binary_abi_tag: u64,
    native_floor_mtps: u64,
    max_k: u8,
    promoted_k: u8,
    arms: [bandit.max_arms]bandit.ArmState,

    /// Extracts a persistable snapshot from a live `VerifyWidthBandit`.
    pub fn fromBandit(
        b: *const bandit.VerifyWidthBandit,
        hw_sig: [32]u8,
        model_sha: [32]u8,
        binary_abi_tag: u64,
    ) PersistedBanditState {
        return .{
            .hw_sig = hw_sig,
            .model_sha = model_sha,
            .binary_abi_tag = binary_abi_tag,
            .native_floor_mtps = b.native_floor_mtps,
            .max_k = b.cfg.max_k,
            .promoted_k = b.promoted_k,
            .arms = b.arms,
        };
    }

    /// Loads persisted weights into `b` and enters startup verification against `native_floor_mtps`.
    pub fn applyToBandit(self: *const PersistedBanditState, b: *bandit.VerifyWidthBandit) void {
        b.arms = self.arms;
        b.beginStartupVerify(self.native_floor_mtps, self.promoted_k);
    }
};

/// Result of verifying and loading a persisted bandit state file from disk.
pub const LoadOutcome = union(enum) {
    loaded: PersistedBanditState,
    missing,
    corrupt,
    stale_key,
};

/// Resolves the state directory from caller-supplied `home_dir` or `xdg_state_home` cleanly.
pub fn resolveStateDir(
    allocator: Allocator,
    home_dir: ?[]const u8,
    xdg_state_home: ?[]const u8,
) StoreError![]u8 {
    if (xdg_state_home) |xdg| {
        if (xdg.len > 0) {
            if (std.mem.indexOfScalar(u8, xdg, 0) != null) return error.InvalidStatePath;
            return std.fs.path.join(allocator, &.{ xdg, "tensorfold", "spec-bandit" });
        }
    }
    const home = home_dir orelse return error.MissingStateRoot;
    if (home.len == 0 or std.mem.indexOfScalar(u8, home, 0) != null) return error.InvalidStatePath;
    return std.fs.path.join(allocator, &.{ home, default_rel_state_dir });
}

/// Computes the deterministic portable `<64-hex>.sbs` filename for `(hw_sig, model_sha)`.
pub fn stateFileName(hw_sig: [32]u8, model_sha: [32]u8) [state_filename_len]u8 {
    var h = Sha256.init(.{});
    h.update(key_domain);
    h.update(&hw_sig);
    h.update(&model_sha);
    const digest = h.finalResult();
    var out: [state_filename_len]u8 = undefined;
    const hex = std.fmt.bytesToHex(digest, .lower);
    @memcpy(out[0..64], &hex);
    @memcpy(out[64..68], ".sbs");
    return out;
}

/// Encodes `state` into a fixed-size SHA-256-sealed binary wire buffer.
pub fn encodeState(state: *const PersistedBanditState) [state_wire_bytes]u8 {
    var buf: [state_wire_bytes]u8 = @splat(0);
    var pos: usize = 0;
    @memcpy(buf[pos .. pos + 8], &wire_magic);
    pos += 8;
    std.mem.writeInt(u32, buf[pos..][0..4], wire_version, .little);
    pos += 4;
    @memcpy(buf[pos .. pos + 32], &state.hw_sig);
    pos += 32;
    @memcpy(buf[pos .. pos + 32], &state.model_sha);
    pos += 32;
    std.mem.writeInt(u64, buf[pos..][0..8], state.binary_abi_tag, .little);
    pos += 8;
    std.mem.writeInt(u64, buf[pos..][0..8], state.native_floor_mtps, .little);
    pos += 8;
    buf[pos] = state.max_k;
    buf[pos + 1] = state.promoted_k;
    pos += 4;

    for (state.arms) |arm| {
        for (arm.weights) |w| {
            std.mem.writeInt(i32, buf[pos..][0..4], w, .little);
            pos += 4;
        }
        std.mem.writeInt(i32, buf[pos..][0..4], arm.bias_q12, .little);
        pos += 4;
        std.mem.writeInt(u64, buf[pos..][0..8], arm.eff_pulls_q12, .little);
        pos += 8;
        std.mem.writeInt(i64, buf[pos..][0..8], arm.eff_reward_q12, .little);
        pos += 8;
        std.mem.writeInt(u64, buf[pos..][0..8], arm.total_pulls, .little);
        pos += 8;
        std.mem.writeInt(u16, buf[pos..][0..2], arm.ewma_accept_bps, .little);
        pos += 4;
    }

    var hash = Sha256.init(.{});
    hash.update(buf[0..pos]);
    const digest = hash.finalResult();
    @memcpy(buf[pos .. pos + digest_wire_bytes], &digest);
    return buf;
}

/// Verifies integrity digest, wire version, and `(hw_sig, model_sha, binary_abi_tag)` match.
pub fn decodeStateVerified(
    bytes: []const u8,
    expected_hw_sig: [32]u8,
    expected_model_sha: [32]u8,
    expected_abi_tag: u64,
) LoadOutcome {
    if (bytes.len != state_wire_bytes) return .corrupt;
    if (!std.mem.eql(u8, bytes[0..8], &wire_magic)) return .corrupt;
    const payload_len = state_wire_bytes - digest_wire_bytes;
    var hash = Sha256.init(.{});
    hash.update(bytes[0..payload_len]);
    const actual_digest = hash.finalResult();
    if (!std.mem.eql(u8, &actual_digest, bytes[payload_len..state_wire_bytes])) return .corrupt;

    const ver = std.mem.readInt(u32, bytes[8..12], .little);
    if (ver != wire_version) return .stale_key;

    const hw_sig: [32]u8 = bytes[12..44].*;
    const model_sha: [32]u8 = bytes[44..76].*;
    const abi_tag = std.mem.readInt(u64, bytes[76..84], .little);
    if (!std.mem.eql(u8, &hw_sig, &expected_hw_sig) or
        !std.mem.eql(u8, &model_sha, &expected_model_sha) or
        abi_tag != expected_abi_tag)
    {
        return .stale_key;
    }

    const native_floor = std.mem.readInt(u64, bytes[84..92], .little);
    const max_k = bytes[92];
    const promoted_k = bytes[93];
    if (max_k > bandit.max_supported_k or promoted_k > max_k) return .corrupt;
    if (bytes[94] != 0 or bytes[95] != 0) return .corrupt;

    var arms: [bandit.max_arms]bandit.ArmState = @splat(.{});
    var pos: usize = header_wire_bytes;
    for (&arms) |*arm| {
        for (&arm.weights) |*w| {
            w.* = std.mem.readInt(i32, bytes[pos..][0..4], .little);
            pos += 4;
        }
        arm.bias_q12 = std.mem.readInt(i32, bytes[pos..][0..4], .little);
        pos += 4;
        arm.eff_pulls_q12 = std.mem.readInt(u64, bytes[pos..][0..8], .little);
        pos += 8;
        arm.eff_reward_q12 = std.mem.readInt(i64, bytes[pos..][0..8], .little);
        pos += 8;
        arm.total_pulls = std.mem.readInt(u64, bytes[pos..][0..8], .little);
        pos += 8;
        arm.ewma_accept_bps = std.mem.readInt(u16, bytes[pos..][0..2], .little);
        if (arm.ewma_accept_bps > 10_000 or bytes[pos + 2] != 0 or bytes[pos + 3] != 0) return .corrupt;
        pos += 4;
    }

    return .{ .loaded = .{
        .hw_sig = hw_sig,
        .model_sha = model_sha,
        .binary_abi_tag = abi_tag,
        .native_floor_mtps = native_floor,
        .max_k = max_k,
        .promoted_k = promoted_k,
        .arms = arms,
    } };
}

var atomic_tmp_seq: std.atomic.Value(u64) = .init(1);

/// Maximum exclusive-create retry attempts when staging an atomic state file.
pub const max_staging_attempts: usize = 64;

/// Optional staging filename generator used by collision and symlink refusal tests.
pub const StagingNameHook = *const fn (attempt: usize, buf: *[64]u8) []const u8;

fn generateStagingName(io: Io, buf: *[64]u8) []const u8 {
    var entropy: [16]u8 = undefined;
    io.random(&entropy);
    const seq = atomic_tmp_seq.fetchAdd(1, .monotonic);
    var seq_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &seq_bytes, seq, .little);
    for (0..8) |i| entropy[8 + i] ^= seq_bytes[i];
    const hex = std.fmt.bytesToHex(entropy, .lower);
    return std.fmt.bufPrint(buf, ".sbs-{s}.tmp", .{&hex}) catch unreachable;
}

/// Atomically persists `state` into `dir_path/<hash>.sbs` via exclusive random temp, `sync`, `rename`.
pub fn saveAtomic(io: Io, dir_path: []const u8, state: *const PersistedBanditState) !void {
    return saveAtomicWithHook(io, dir_path, state, null);
}

/// Atomic save accepting an optional staging-name hook for deterministic collision/symlink tests.
pub fn saveAtomicWithHook(
    io: Io,
    dir_path: []const u8,
    state: *const PersistedBanditState,
    name_hook: ?StagingNameHook,
) !void {
    try Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const final_name = stateFileName(state.hw_sig, state.model_sha);
    var tmp_buf: [64]u8 = undefined;
    var tmp_name: []const u8 = &.{};
    var staged_file: ?Io.File = null;

    for (0..max_staging_attempts) |attempt| {
        const cand = if (name_hook) |hook| hook(attempt, &tmp_buf) else generateStagingName(io, &tmp_buf);
        const created = dir.createFile(io, cand, .{ .exclusive = true, .truncate = true }) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return err,
        };
        tmp_name = cand;
        staged_file = created;
        break;
    }
    const file = staged_file orelse return error.PathAlreadyExists;

    var cleanup_tmp = true;
    defer if (cleanup_tmp) dir.deleteFile(io, tmp_name) catch {};

    const encoded = encodeState(state);
    {
        defer file.close(io);
        try file.writePositionalAll(io, &encoded, 0);
        try file.sync(io);
    }
    try dir.rename(tmp_name, dir, &final_name, io);
    cleanup_tmp = false;
}

/// Loads and verifies a persisted bandit state file without following symlinks.
pub fn loadVerified(
    io: Io,
    dir_path: []const u8,
    hw_sig: [32]u8,
    model_sha: [32]u8,
    binary_abi_tag: u64,
) LoadOutcome {
    var dir = Io.Dir.cwd().openDir(io, dir_path, .{}) catch return .missing;
    defer dir.close(io);

    const fname = stateFileName(hw_sig, model_sha);
    const st = dir.statFile(io, &fname, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => return .missing,
        else => return .corrupt,
    };
    if (st.kind != .file or st.size != state_wire_bytes) return .corrupt;

    const file = if (builtin.os.tag == .windows or builtin.os.tag == .wasi)
        dir.openFile(io, &fname, .{
            .allow_directory = false,
            .follow_symlinks = false,
            .resolve_beneath = true,
        }) catch return .corrupt
    else
        dir.openFile(io, &fname, .{
            .allow_directory = false,
            .follow_symlinks = false,
        }) catch return .corrupt;
    defer file.close(io);

    var raw: [state_wire_bytes]u8 = undefined;
    const got = file.readPositionalAll(io, &raw, 0) catch return .corrupt;
    if (got != state_wire_bytes) return .corrupt;
    return decodeStateVerified(&raw, hw_sig, model_sha, binary_abi_tag);
}
