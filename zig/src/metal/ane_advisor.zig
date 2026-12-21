//! Off-GPU-bus ANE advisory acquire/release seqlock page; target verifier retains 100% authority.
const std = @import("std");

/// Cache-line alignment isolating writer, reader, payload, and telemetry lines against false sharing.
pub const cache_line_bytes: usize = 64;

/// Magic tag identifying valid ANE advisory payloads (`"TFAN"`).
pub const advice_magic: u32 = 0x5446_414E;

/// Wire version for `AdvicePayload`.
pub const advice_version: u16 = 1;

/// Bit flags carried on `AdvicePayload.flags`.
pub const flag_valid: u8 = 1 << 0;
pub const flag_kv_spill_hint: u8 = 1 << 1;
pub const flag_caution_low_margin: u8 = 1 << 2;

/// Fixed-width 48-byte advisory record written off the GPU bus and read via acquire/release seqlock.
pub const AdvicePayload = extern struct {
    magic: u32 = advice_magic,
    version: u16 = advice_version,
    advised_k: u8 = 0,
    flags: u8 = flag_valid,
    confidence_bps: u16 = 0,
    max_k_hint: u8 = 16,
    reserved: u8 = 0,
    advised_spill_blocks: u32 = 0,
    context_epoch: u64 = 0,
    issued_ns: u64 = 0,
    expiry_ns: u64 = 0,
    checksum: u32 = 0,
    pad0: u32 = 0,

    comptime {
        std.debug.assert(@sizeOf(AdvicePayload) == 48);
        std.debug.assert(@alignOf(AdvicePayload) == 8);
    }

    /// Computes deterministic FNV-1a 32-bit integrity checksum over all non-checksum payload bytes.
    pub fn computeChecksum(self: AdvicePayload) u32 {
        var copy = self;
        copy.checksum = 0;
        copy.pad0 = 0;
        const bytes = std.mem.asBytes(&copy);
        var h: u32 = 0x811c_9dc5;
        for (bytes[0..40]) |b| {
            h ^= b;
            h *%= 0x0100_0193;
        }
        return h;
    }

    /// Returns a sealed copy with canonical magic, version, zeroed padding, and checksum populated.
    pub fn sealed(self: AdvicePayload) AdvicePayload {
        var out = self;
        out.magic = advice_magic;
        out.version = advice_version;
        out.reserved = 0;
        out.pad0 = 0;
        out.checksum = out.computeChecksum();
        return out;
    }
};

/// Fixed-width 32-byte decode telemetry snapshot published to the optional off-bus ANE advisor.
pub const TelemetrySnapshot = extern struct {
    context_epoch: u64 = 0,
    context_len: u32 = 0,
    active_streams: u16 = 1,
    accept_rate_bps: u16 = 0,
    logit_margin_milli: i32 = 0,
    entropy_milli: u32 = 0,
    latency_drift_bps: i32 = 0,
    flags: u32 = 0,

    comptime {
        std.debug.assert(@sizeOf(TelemetrySnapshot) == 32);
        std.debug.assert(@alignOf(TelemetrySnapshot) == 8);
    }
};

/// Outcome of a single non-blocking `pollAdviceNonBlocking` read on the decode critical path.
pub const PollResult = union(enum) {
    ready: AdvicePayload,
    missing,
    torn,
    stale,
    epoch_mismatch,
    corrupt,
};

/// Outcome of reading the reverse decode-to-advisor telemetry seqlock.
pub const TelemetryPollResult = union(enum) {
    ready: TelemetrySnapshot,
    missing,
    torn,
};

/// Target-verifier-authoritative draft width result after folding optional ANE advisory hints.
pub const VerifierSteering = struct {
    effective_k: u8,
    used_advice: bool,
    kv_spill_blocks_hint: u32,
    verifier_retains_authority: bool = true,
};

const advice_words = @sizeOf(AdvicePayload) / @sizeOf(u64);
const telemetry_words = @sizeOf(TelemetrySnapshot) / @sizeOf(u64);

/// Cache-line-aligned acquire/release seqlock shared page between decode and an optional ANE tile.
pub const SeqlockPage = struct {
    write_seq: std.atomic.Value(u64) align(cache_line_bytes) = .init(0),
    read_seq: std.atomic.Value(u64) align(cache_line_bytes) = .init(0),
    payload_words: [advice_words]std.atomic.Value(u64) align(cache_line_bytes) = @splat(.init(0)),
    telemetry_seq: std.atomic.Value(u64) align(cache_line_bytes) = .init(0),
    telemetry_words: [telemetry_words]std.atomic.Value(u64) align(cache_line_bytes) = @splat(.init(0)),

    comptime {
        std.debug.assert(@alignOf(SeqlockPage) == cache_line_bytes);
        std.debug.assert(@offsetOf(SeqlockPage, "write_seq") % cache_line_bytes == 0);
        std.debug.assert(@offsetOf(SeqlockPage, "read_seq") % cache_line_bytes == 0);
        std.debug.assert(@offsetOf(SeqlockPage, "payload_words") % cache_line_bytes == 0);
        std.debug.assert(@offsetOf(SeqlockPage, "telemetry_seq") % cache_line_bytes == 0);
        std.debug.assert(@offsetOf(SeqlockPage, "telemetry_words") % cache_line_bytes == 0);
        std.debug.assert(@offsetOf(SeqlockPage, "read_seq") != @offsetOf(SeqlockPage, "write_seq"));
    }

    fn packWords(comptime T: type, comptime n: usize, value: T) [n]u64 {
        var words: [n]u64 = undefined;
        @memcpy(std.mem.sliceAsBytes(&words), std.mem.asBytes(&value));
        return words;
    }

    fn unpackWords(comptime T: type, comptime n: usize, words: [n]u64) T {
        var value: T = undefined;
        @memcpy(std.mem.asBytes(&value), std.mem.sliceAsBytes(&words));
        return value;
    }

    /// Publishes one expiry-stamped advisory payload using odd-begin / even-commit release sequence.
    pub fn publishAdvice(self: *SeqlockPage, advice: AdvicePayload) u64 {
        const sealed = advice.sealed();
        const words = packWords(AdvicePayload, advice_words, sealed);
        const seq0 = self.write_seq.load(.monotonic);
        // Odd sequence signals an in-flight write; release stores below prevent hoisting above seq0+1.
        self.write_seq.store(seq0 +% 1, .release);
        for (words, 0..) |w, i| {
            self.payload_words[i].store(w, .release);
        }
        const seq_done = seq0 +% 2;
        self.write_seq.store(seq_done, .release);
        return seq_done;
    }

    /// Non-blocking single-shot poll ignoring missing, torn, stale, mismatched, or corrupt advice.
    pub fn pollAdviceNonBlocking(self: *SeqlockPage, now_ns: u64, expected_epoch: u64) PollResult {
        return self.pollAdviceWithHook(now_ns, expected_epoch, null, null);
    }

    /// Internal test seam allowing deterministic mid-read write injection without sleeping.
    pub fn pollAdviceWithHook(
        self: *SeqlockPage,
        now_ns: u64,
        expected_epoch: u64,
        mid_read_hook: ?*const fn (?*anyopaque) void,
        hook_ctx: ?*anyopaque,
    ) PollResult {
        const s1 = self.write_seq.load(.acquire);
        if (s1 == 0) return .missing;
        if ((s1 & 1) != 0) return .torn;

        var words: [advice_words]u64 = undefined;
        for (0..advice_words) |i| {
            if (i == advice_words / 2) {
                if (mid_read_hook) |hook| hook(hook_ctx);
            }
            words[i] = self.payload_words[i].load(.acquire);
        }

        const s2 = self.write_seq.load(.acquire);
        if (s1 != s2) return .torn;

        const payload = unpackWords(AdvicePayload, advice_words, words);
        if (payload.magic != advice_magic or payload.version != advice_version or
            payload.reserved != 0 or payload.pad0 != 0 or
            (payload.flags & flag_valid) == 0 or
            payload.checksum != payload.computeChecksum())
        {
            return .corrupt;
        }
        if (payload.context_epoch != expected_epoch) return .epoch_mismatch;
        if (payload.expiry_ns < payload.issued_ns or now_ns > payload.expiry_ns) return .stale;

        self.read_seq.store(s2, .release);
        return .{ .ready = payload };
    }

    /// Returns the last committed sequence accepted cleanly by the decode reader.
    pub fn lastAcceptedSeq(self: *const SeqlockPage) u64 {
        return self.read_seq.load(.acquire);
    }

    /// Publishes decode-loop telemetry off-bus for the optional ANE advisor worker to sample.
    pub fn publishTelemetry(self: *SeqlockPage, snap: TelemetrySnapshot) u64 {
        const words = packWords(TelemetrySnapshot, telemetry_words, snap);
        const seq0 = self.telemetry_seq.load(.monotonic);
        self.telemetry_seq.store(seq0 +% 1, .release);
        for (words, 0..) |w, i| {
            self.telemetry_words[i].store(w, .release);
        }
        const seq_done = seq0 +% 2;
        self.telemetry_seq.store(seq_done, .release);
        return seq_done;
    }

    /// Non-blocking sample of the latest decode telemetry snapshot for the ANE advisor side.
    pub fn pollTelemetryNonBlocking(self: *const SeqlockPage) TelemetryPollResult {
        const s1 = self.telemetry_seq.load(.acquire);
        if (s1 == 0) return .missing;
        if ((s1 & 1) != 0) return .torn;

        var words: [telemetry_words]u64 = undefined;
        for (0..telemetry_words) |i| {
            words[i] = self.telemetry_words[i].load(.acquire);
        }
        const s2 = self.telemetry_seq.load(.acquire);
        if (s1 != s2) return .torn;
        return .{ .ready = unpackWords(TelemetrySnapshot, telemetry_words, words) };
    }

    /// Begins an uncommitted odd write sequence for deterministic torn-read unit tests.
    pub fn beginWriteForTest(self: *SeqlockPage) u64 {
        const s = self.write_seq.load(.monotonic);
        self.write_seq.store(s +% 1, .release);
        return s +% 1;
    }

    /// Finishes an odd write sequence opened by `beginWriteForTest`.
    pub fn finishWriteForTest(self: *SeqlockPage) u64 {
        const s = self.write_seq.load(.monotonic);
        self.write_seq.store(s +% 1, .release);
        return s +% 1;
    }
};

/// Applies optional ANE advice while keeping 100% verification and veto authority on the target.
pub fn applyAdvisoryWidth(
    poll: PollResult,
    fallback_k: u8,
    verifier_max_k: u8,
    verifier_force_native: bool,
    repetition_loop_veto: bool,
) VerifierSteering {
    if (verifier_force_native or repetition_loop_veto or verifier_max_k == 0) {
        return .{
            .effective_k = 0,
            .used_advice = false,
            .kv_spill_blocks_hint = 0,
            .verifier_retains_authority = true,
        };
    }
    const safe_fallback = @min(fallback_k, verifier_max_k);
    switch (poll) {
        .ready => |advice| {
            const bounded_cap = @min(verifier_max_k, advice.max_k_hint);
            const steered_k = @min(advice.advised_k, bounded_cap);
            const spill = if ((advice.flags & flag_kv_spill_hint) != 0) advice.advised_spill_blocks else 0;
            return .{
                .effective_k = steered_k,
                .used_advice = true,
                .kv_spill_blocks_hint = spill,
                .verifier_retains_authority = true,
            };
        },
        .missing, .torn, .stale, .epoch_mismatch, .corrupt => {
            return .{
                .effective_k = safe_fallback,
                .used_advice = false,
                .kv_spill_blocks_hint = 0,
                .verifier_retains_authority = true,
            };
        },
    }
}

test {
    _ = @import("ane_advisor_test.zig");
}
