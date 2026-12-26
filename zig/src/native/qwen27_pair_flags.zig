//! The flags a pair refuses: `qwen27_served` maps `Options` through `refuseOptions`, so only these words answer.

/// A drafter needs no refusal here: rank 0 drafts, rank 1 replays, and `refuseSerial` gates the serial loop.
pub fn refuse(cache_gib: bool, learn: bool, vision: bool, why: *[]const u8) !void {
    if (cache_gib) {
        why.* = "--prompt-cache-gib does not run on a pair: each Mac keeps its own halves of the slots' states";
        return error.PairNoCache;
    }
    if (learn) {
        why.* = "--learn does not run on a pair: each Mac learns its own halves of the slots' states";
        return error.PairNoLearn;
    }
    if (vision) {
        why.* = "--vision does not run on a pair: rank 1 replays rank 0's token ids, so an image prompt would run different rows on the two ranks";
        return error.PairNoVision;
    }
}

/// A pair serves one greedy stream: its slot's states are two Macs' halves, and each round crosses the seam alone.
pub fn refuseStreams(pair: bool, slots: u32, why: *[]const u8) !void {
    if (!pair or slots == 1) return;
    why.* = "--speed-up serves one greedy stream: pass --parallel 1";
    return error.PairOneStream;
}

/// TF_QWEN27_LANES=0's serial draft loop sends rank 1 no rounds: a drafted pair refuses it rather than wait on rank 1.
pub fn refuseSerial(pair: bool, drafting: bool, serial: bool, why: *[]const u8) !void {
    if (!(pair and drafting and serial)) return;
    why.* = "TF_QWEN27_LANES=0 does not run on a pair with --drafter: its serial draft loop sends rank 1 no rounds, so rank 0 would wait at its first seam; unset it";
    return error.PairSerialDraft;
}

/// The flags `qwen27_served.Options` carries, mapped onto `refuse`'s booleans: `open` and `attach` both pass theirs.
pub fn refuseOptions(pair: bool, o: anytype, bound_drafter: bool, why: *[]const u8) !void {
    if (!pair) return;
    _ = bound_drafter; // rank 0 drafts and rank 1 replays; `refuseSerial` keeps the serial loop off a drafted pair
    if (@hasField(@TypeOf(o), "rope_yarn") and o.rope_yarn != null) {
        why.* = "--rope-yarn does not run on a pair: serve on one Mac, or without --rope-yarn";
        return error.PairNoRopeYarn;
    }
    return refuse(o.cache_gib != null, o.learn != null, o.vision != null or o.images != null, why);
}

/// The policy line a pair's `/health` shows; one Mac's is empty, which `/health` leaves out, as on main.
pub fn healthPolicy(pair: bool) []const u8 {
    return if (pair) "speed-up mode: a two-Mac pair, rank 0 answers greedy requests only" else "";
}

/// The host's `Info` with a pair's policy line: `attach` passes its own through, so one Mac's comes back unchanged.
pub fn withPolicy(info: anytype, pair: bool) @TypeOf(info) {
    if (!pair) return info;
    var out = info;
    out.policy = healthPolicy(true);
    return out;
}

/// The pair's own refusal words; served's `words` falls through to null for every other error.
pub fn word(err: anyerror) ?[]const u8 {
    return switch (err) {
        // the prompt gate is the engine's own; these are its words when the host refuses
        error.PromptTooLong => "the prompt and max_tokens do not fit this server's --context",
        // rank 1 replays rank 0's rounds and owns no request (qwen27_lanes.prefillFn refuses first)
        error.FollowsPeer => "speed-up mode: this Mac runs rank 0's requests; send requests to rank 0",
        // a pair's token is the head seam's pick: a sampled or grammar-constrained row is refused at prefill
        error.PairGreedyOnly => "speed-up mode: a pair answers greedy only; send the request with sampling and grammar off",
        else => null,
    };
}

/// The host's request-refusal hook: same words, the ignored context pointer kept for the engine's call shape.
pub fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return word(err);
}
