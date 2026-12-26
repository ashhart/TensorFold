//! What a rollout leaves behind: a digest of the trunk, and one of each branch that names the branch it came from.
const std = @import("std");
const lanes = @import("lanes");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [32]u8;

/// SHA-256 of ids in decimal joined by commas, as an answer's `token_sha256` is. A copy goes on from its place.
pub const Ids = struct {
    h: Sha256 = .init(.{}),
    n: u32 = 0,

    pub fn add(d: *Ids, ids: []const u32) void {
        var text: [16]u8 = undefined;
        for (ids) |id| {
            d.h.update(std.fmt.bufPrint(&text, "{s}{d}", .{ if (d.n == 0) "" else ",", id }) catch unreachable);
            d.n += 1;
        }
    }

    pub fn digest(d: Ids) Digest {
        var h = d.h;
        return h.finalResult();
    }

    pub fn of(ids: []const u32) Digest {
        var d: Ids = .{};
        d.add(ids);
        return d.digest();
    }
};

/// How a branch ended; the numbers are part of its receipt.
pub const Finish = enum(u8) {
    stop = 1,
    length = 2,
    /// The caller dropped it: it keeps its place in the tree and its receipt holds no tokens.
    pruned = 4,
};

/// What every branch of one tree shares beside its prompt.
pub const Spec = struct {
    /// The model's digest and its engine's, as the caller names them and as a `.tfsnap` file of the trunk does.
    model: Digest,
    contract: Digest,
    /// The other settings that choose tokens (penalties, stops, a grammar, adapters), digested by the caller.
    settings: Digest = @splat(0),
    /// Null: every branch decodes greedily.
    sampling: ?lanes.Sampling,
    /// The most tokens one branch draws.
    max_new: u32,
};

/// The trunk's receipt: the first branches name it as what they came from.
pub fn trunk(s: Spec, prompt: Ids) Digest {
    var f: Fields = .of("trunk");
    f.digest(s.model);
    f.digest(s.contract);
    f.digest(s.settings);
    f.int(u8, @intFromBool(s.sampling != null));
    if (s.sampling) |x| {
        f.int(u64, x.seed);
        f.int(u64, @bitCast(x.temperature));
        f.int(u32, x.top_k);
        f.int(u64, @bitCast(x.top_p));
        f.int(u64, @bitCast(x.min_p));
    }
    f.int(u32, s.max_new);
    f.text(prompt.digest(), prompt.n);
    return f.h.finalResult();
}

/// One ended branch: all its receipt covers. The seed is 0 in a greedy tree, where none is used.
pub const Branch = struct {
    /// The receipt of the branch it came from, or of the trunk.
    parent: Digest,
    index: u32,
    seed: u64,
    prompt: Digest,
    prompt_len: u32,
    output: Digest,
    output_len: u32,
    finish: Finish,

    pub fn receipt(b: Branch) Digest {
        var f: Fields = .of("branch");
        f.digest(b.parent);
        f.int(u32, b.index);
        f.int(u64, b.seed);
        f.text(b.prompt, b.prompt_len);
        f.text(b.output, b.output_len);
        f.int(u8, @backingInt(b.finish));
        return f.h.finalResult();
    }
};

/// The whole tree's digest: its trunk, and the `count` ended branches under `root` (merkle.zig) in path order.
pub fn head(trunk_receipt: Digest, count: u32, root: Digest) Digest {
    var f: Fields = .of("tree");
    f.digest(trunk_receipt);
    f.int(u32, count);
    f.digest(root);
    return f.h.finalResult();
}

/// The bytes a receipt hashes: what it is, then its fields in one order, each of one size.
const Fields = struct {
    h: Sha256,

    fn of(comptime what: []const u8) Fields {
        var f: Fields = .{ .h = .init(.{}) };
        f.h.update("tensorfold rollout " ++ what ++ " v1\n");
        return f;
    }

    fn digest(f: *Fields, d: Digest) void {
        f.h.update(&d);
    }

    fn int(f: *Fields, comptime T: type, v: T) void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        f.h.update(&b);
    }

    fn text(f: *Fields, d: Digest, len: u32) void {
        f.digest(d);
        f.int(u32, len);
    }
};
