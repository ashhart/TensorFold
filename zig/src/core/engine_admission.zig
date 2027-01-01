//! How an engine admits a request beside its running streams: a fit check, or a byte budget it promises from.
const kv_ledger = @import("kv_ledger.zig");

pub const Admit = struct {
    ctx: *anyopaque,
    fits: *const fn (ctx: *anyopaque, prompt: u32, max_tokens: u32) bool,
    /// Request-aware admission for families whose reusable state changes the pages they must allocate.
    request_fits: ?*const fn (ctx: *anyopaque, request: *const @import("engine_request.zig").Request) bool = null,
    /// The owner classes a request's pages need (kv_ledger.classes.Need); null: the family is not class-aware.
    need: ?*const fn (ctx: *anyopaque, prompt: u32, max_tokens: u32) kv_ledger.classes.Need = null,
    /// Request-aware class need; falls back to `need` for existing families.
    request_need: ?*const fn (ctx: *anyopaque, request: *const @import("engine_request.zig").Request) kv_ledger.classes.Need = null,
    /// Why a request can never fit (past the window or a stream's table), else null: refused before any pass or rank.
    refuse: ?*const fn (ctx: *anyopaque, prompt: u32, max_tokens: u32) ?[]const u8 = null,
    /// Request-aware refusal; falls back to `refuse` for existing families.
    request_refuse: ?*const fn (ctx: *anyopaque, request: *const @import("engine_request.zig").Request) ?[]const u8 = null,
    /// Resolve a family-specific prefix-cache policy once, before admission, and carry it into the stream.
    resolve_prefix: ?*const fn (ctx: *anyopaque, request: *const @import("engine_request.zig").Request) bool = null,
};

/// The bytes the lane host may promise at once, and what one request's caches cost at most (core/kv_ledger.zig).
pub const Ledger = struct {
    ctx: *anyopaque,
    total: u64,
    cost: *const fn (ctx: *anyopaque, prompt: u32, max_tokens: u32) u64,
    standing: kv_ledger.Standing = .{}, // streams paid at load, in `total`: the engine's own sequence (#1943)
};
