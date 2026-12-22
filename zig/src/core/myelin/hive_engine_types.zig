//! Pure-Zig Myelin Hive orchestrator engine with injected store, client, verifier and clock vtables.
const std = @import("std");

pub const max_genome_id_bytes: usize = 64;
pub const max_recent_verifications: usize = 16;
pub const max_last_error_bytes: usize = 128;
pub const max_registry_url_bytes: usize = 512;
pub const max_model_key_bytes: usize = 128;
pub const max_sync_candidates: usize = 64;
pub const thermal_window_ms: i64 = 60_000;
pub const idle_cadence_min_s: f64 = 2.0;
pub const idle_cadence_max_s: f64 = 600.0;
pub const thermal_budget_min_ms_per_min: f64 = 200.0;
pub const thermal_budget_max_ms_per_min: f64 = 60_000.0;
pub const default_idle_cadence_s: f64 = 30.0;
pub const default_thermal_budget_ms_per_min: f64 = 1_500.0;
pub const backoff_base_s: u64 = 1;
pub const backoff_max_s: u64 = 600;

pub const EngineError = error{
    HiveDisabled,
    HiveBusy,
    ConfigChanged,
    OutOfMemory,
    PublishDisabled,
    VerifyDisabled,
    InvalidGenomeId,
    SignatureInvalid,
    DigestInvalid,
    BenchmarkFailed,
    NotBitExact,
    InvalidGain,
    InvalidElapsed,
    ThermalBudgetExhausted,
    ClientFailure,
    StoreFailure,
    NotVerified,
};

pub const Config = struct {
    enabled: bool = false,
    publish_enabled: bool = false,
    verify_enabled: bool = true,
    idle_cadence_s: f64 = default_idle_cadence_s,
    thermal_budget_ms_per_min: f64 = default_thermal_budget_ms_per_min,
    registry_url: []const u8 = "",
    model_key: []const u8 = "",
};

pub const BenchmarkResult = struct {
    bit_exact: bool = false,
    gain_pct: f64 = 0,
    elapsed_ms: f64 = 0,
};

pub const VerificationOutcome = enum { verified, refused_signature, refused_exactness, refused_gain, refused_error };

pub const VerificationRecord = struct {
    ts_ms: i64 = 0,
    genome_id_buf: [max_genome_id_bytes]u8 = @splat(0),
    genome_id_len: u8 = 0,
    outcome: VerificationOutcome = .refused_error,
    bit_exact: bool = false,
    gain_pct: f64 = 0,
    elapsed_ms: f64 = 0,

    pub fn genomeId(self: *const VerificationRecord) []const u8 {
        return self.genome_id_buf[0..self.genome_id_len];
    }
};

pub const SkipReason = enum { none, busy, cadence, thermal, verify_disabled };

pub const TickResult = struct {
    ran: bool = false,
    skipped: SkipReason = .none,
    pulled: u32 = 0,
    verified: u32 = 0,
    voted: u32 = 0,
    promoted: u32 = 0,
    published: u32 = 0,
    throttled: bool = false,
    budget_used_ms: f64 = 0,
};

pub const SyncResult = TickResult;

pub const StatusSnapshot = struct {
    for_owner: bool = false,
    enabled: bool = false,
    publish_enabled: bool = false,
    verify_enabled: bool = true,
    idle_cadence_s: f64 = 0,
    thermal_budget_ms_per_min: f64 = 0,
    spent_ms_this_window: f64 = 0,
    consecutive_failures: u32 = 0,
    next_backoff_s: u64 = 0,
    ticks: u64 = 0,
    syncs: u64 = 0,
    verifications: u64 = 0,
    votes: u64 = 0,
    promotions: u64 = 0,
    publications: u64 = 0,
    last_error_buf: [max_last_error_bytes]u8 = @splat(0),
    last_error_len: u16 = 0,
    registry_url_buf: [max_registry_url_bytes]u8 = @splat(0),
    registry_url_len: u16 = 0,
    model_key_buf: [max_model_key_bytes]u8 = @splat(0),
    model_key_len: u16 = 0,
    recent: [max_recent_verifications]VerificationRecord = undefined,
    recent_len: u8 = 0,

    pub fn lastError(self: *const StatusSnapshot) []const u8 {
        return self.last_error_buf[0..self.last_error_len];
    }

    pub fn registryUrl(self: *const StatusSnapshot) []const u8 {
        return self.registry_url_buf[0..self.registry_url_len];
    }

    pub fn modelKey(self: *const StatusSnapshot) []const u8 {
        return self.model_key_buf[0..self.model_key_len];
    }

    pub fn recentVerifications(self: *const StatusSnapshot) []const VerificationRecord {
        return self.recent[0..self.recent_len];
    }
};

pub const StoreVTable = struct {
    ctx: ?*anyopaque = null,
    promote_fn: *const fn (?*anyopaque, []const u8, f64) EngineError!void,

    pub fn promote(self: StoreVTable, genome_id: []const u8, gain_pct: f64) EngineError!void {
        return self.promote_fn(self.ctx, genome_id, gain_pct);
    }
};

pub const ClientVTable = struct {
    ctx: ?*anyopaque = null,
    next_candidate_fn: *const fn (?*anyopaque, *[max_genome_id_bytes]u8, *u8) EngineError!bool,
    vote_fn: *const fn (?*anyopaque, []const u8, f64) EngineError!void,
    publish_fn: *const fn (?*anyopaque, []const u8) EngineError!void,

    pub fn nextCandidate(self: ClientVTable, out_buf: *[max_genome_id_bytes]u8, out_len: *u8) EngineError!bool {
        return self.next_candidate_fn(self.ctx, out_buf, out_len);
    }

    pub fn vote(self: ClientVTable, genome_id: []const u8, gain_pct: f64) EngineError!void {
        return self.vote_fn(self.ctx, genome_id, gain_pct);
    }

    pub fn publish(self: ClientVTable, genome_id: []const u8) EngineError!void {
        return self.publish_fn(self.ctx, genome_id);
    }
};

pub const VerifierVTable = struct {
    ctx: ?*anyopaque = null,
    verify_signature_fn: *const fn (?*anyopaque, []const u8) EngineError!void,
    benchmark_fn: *const fn (?*anyopaque, []const u8) EngineError!BenchmarkResult,

    pub fn verifySignature(self: VerifierVTable, genome_id: []const u8) EngineError!void {
        return self.verify_signature_fn(self.ctx, genome_id);
    }

    pub fn benchmark(self: VerifierVTable, genome_id: []const u8) EngineError!BenchmarkResult {
        return self.benchmark_fn(self.ctx, genome_id);
    }
};

pub const ClockVTable = struct {
    ctx: ?*anyopaque = null,
    now_ms_fn: *const fn (?*anyopaque) i64,

    pub fn nowMs(self: ClockVTable) i64 {
        return self.now_ms_fn(self.ctx);
    }
};

pub fn copySlice(dst: []u8, src: []const u8) usize {
    const n = @min(dst.len, src.len);
    std.mem.copyForwards(u8, dst[0..n], src[0..n]);
    @memset(dst[n..], 0);
    return n;
}

pub fn clampCadence(value: f64) f64 {
    if (std.math.isNan(value)) return default_idle_cadence_s;
    return std.math.clamp(value, idle_cadence_min_s, idle_cadence_max_s);
}

pub fn clampThermal(value: f64) f64 {
    if (std.math.isNan(value)) return default_thermal_budget_ms_per_min;
    return std.math.clamp(value, thermal_budget_min_ms_per_min, thermal_budget_max_ms_per_min);
}

pub fn validGenomeId(genome_id: []const u8) bool {
    if (genome_id.len == 0 or genome_id.len > max_genome_id_bytes) return false;
    for (genome_id) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') continue;
        return false;
    }
    return true;
}

pub fn backoffSeconds(failures: u32) u64 {
    if (failures >= 10) return backoff_max_s;
    const scaled = backoff_base_s << @intCast(failures);
    return @min(scaled, backoff_max_s);
}

pub fn recordOf(genome_id: []const u8, ts_ms: i64, outcome: VerificationOutcome, bit_exact: bool, gain_pct: f64, elapsed_ms: f64) VerificationRecord {
    var rec = VerificationRecord{
        .ts_ms = ts_ms,
        .outcome = outcome,
        .bit_exact = bit_exact,
        .gain_pct = gain_pct,
        .elapsed_ms = elapsed_ms,
    };
    const n = @min(genome_id.len, max_genome_id_bytes);
    @memcpy(rec.genome_id_buf[0..n], genome_id[0..n]);
    rec.genome_id_len = @intCast(n);
    return rec;
}
