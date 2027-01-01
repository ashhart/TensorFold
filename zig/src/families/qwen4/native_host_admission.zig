//! Host callbacks for Qwen4 shared-pool admission and prefix reservations.
const std = @import("std");
const admission = @import("native_admission.zig");
pub fn pagedPrefixRefusal(paged: bool, cache_bytes: u64, confidential_keep_seconds: u32) ?[]const u8 {
    if (paged and cache_bytes > 0 and confidential_keep_seconds > 0)
        return "TF_QWEN4_KV_PAGES prefix caching does not support --confidential-keep-seconds";
    return null;
}
pub fn Callbacks(comptime Self: type, comptime Api: type, comptime Prefix: type) type {
    return struct {
        pub fn requestNeedLegacy(ctx: *anyopaque, prompt: u32, max_tokens: u32) Api.kv_ledger.classes.Need {
            const h: *Self = @ptrCast(@alignCast(ctx));
            const pages = h.e.?.pages orelse return .{ .one = .{ .n = std.math.maxInt(usize) } };
            const tokens = @as(u64, prompt) + max_tokens;
            return .{ .one = .{ .n = pages.pool_layout.pages(tokens) } };
        }
        pub fn requestFitsLegacy(ctx: *anyopaque, prompt: u32, max_tokens: u32) bool {
            const h: *Self = @ptrCast(@alignCast(ctx));
            const e = h.e orelse return false;
            const pages = e.pages orelse return true;
            const tokens = @as(u64, prompt) + max_tokens;
            return pages.pool.fits(pages.pool_layout.pages(tokens));
        }
        pub fn requestRefuseLegacy(ctx: *anyopaque, prompt: u32, max_tokens: u32) ?[]const u8 {
            const h: *Self = @ptrCast(@alignCast(ctx));
            const e = h.e orelse return "Qwen4 engine is not ready";
            const pages = e.pages orelse return null;
            const tokens = @as(u64, prompt) + max_tokens;
            if (tokens > e.o.capacity) return "the prompt and reply exceed --context";
            const state_pages = e.plan.state_run_pages * e.o.streams;
            const token_capacity = pages.pool.total() -| state_pages;
            if (admission.requestExceedsCapacity(pages.pool_layout, tokens, token_capacity)) return "the prompt and reply exceed the admitted Qwen4 page capacity";
            return null;
        }
        fn prefixAdmission(h: *Self, request: *const Api.Request) Prefix.Admission {
            const prefix = h.adapter.prefix orelse return .{};
            return prefix.admission(request);
        }
        pub fn requestNeed(ctx: *anyopaque, request: *const Api.Request) Api.kv_ledger.classes.Need {
            const h: *Self = @ptrCast(@alignCast(ctx));
            const pages = h.e.?.pages orelse return .{ .one = .{ .n = std.math.maxInt(usize) } };
            const tokens = @as(u64, @intCast(request.prompt.len)) + request.max_tokens;
            return .{ .one = .{ .n = admission.requestPagesAfterPrefix(pages.pool_layout, tokens, prefixAdmission(h, request).reusable) } };
        }
        pub fn resolvePrefixPolicy(_: *anyopaque, request: *const Api.Request) bool {
            return @import("prefix_store.zig").resolveRequestPolicy(request);
        }
        pub fn requestFits(ctx: *anyopaque, request: *const Api.Request) bool {
            const h: *Self = @ptrCast(@alignCast(ctx));
            const e = h.e orelse return false;
            const pages = e.pages orelse return true;
            const tokens = @as(u64, @intCast(request.prompt.len)) + request.max_tokens;
            const prefix = prefixAdmission(h, request);
            const need = admission.requestPagesForFit(pages.pool_layout, tokens, prefix.reusable, prefix.reclaimable_prefix);
            return pages.pool.fits(need);
        }
        pub fn requestRefuse(ctx: *anyopaque, request: *const Api.Request) ?[]const u8 {
            const h: *Self = @ptrCast(@alignCast(ctx));
            const e = h.e orelse return "Qwen4 engine is not ready";
            const pages = e.pages orelse return null;
            const tokens = @as(u64, @intCast(request.prompt.len)) + request.max_tokens;
            if (tokens > e.o.capacity) return "the prompt and reply exceed --context";
            const state_pages = e.plan.state_run_pages * e.o.streams;
            const token_capacity = pages.pool.total() -| state_pages;
            if (admission.requestExceedsCapacity(pages.pool_layout, tokens, token_capacity)) return "the prompt and reply exceed the admitted Qwen4 page capacity";
            return null;
        }
    };
}
