//! Page-aligned inward-shrinking munlock and MADV_FREE_REUSABLE/MADV_DONTNEED tail residency eviction.
const std = @import("std");
const builtin = @import("builtin");

/// Apple Darwin <sys/mman.h> MADV_FREE_REUSABLE: marks unwired anonymous pages reusable by the OS.
pub const darwin_madv_free_reusable: u32 = 7;

/// Apple Darwin <sys/mman.h> MADV_FREE_REUSE: hints the OS that reusable pages will be written again.
pub const darwin_madv_free_reuse: u32 = 8;

/// POSIX MADV_DONTNEED (4 on both Linux and macOS).
pub const posix_madv_dontneed: u32 = 4;

/// Target OS family controlling which madvise value and content-safety guard apply.
pub const OsKind = enum {
    macos,
    linux,
    other,
};

/// Content-safety contract declared by the caller before any VM eviction advice is issued.
pub const ContentPolicy = enum {
    discard_evicted,
    preserve_contents,
    clean_file_backed,
};

/// Parameters describing a residency slab, its protected hot prefix and the evicted tail range.
pub const TailRequest = struct {
    base: usize,
    total_len: usize,
    hot_len: usize,
    tail_offset: usize,
    tail_len: usize,
    page_size: usize,
    unlock: bool = true,
    policy: ContentPolicy = .discard_evicted,
};

/// Exact interior page-aligned range strictly contained within the requested evicted tail.
pub const PageRange = struct {
    start: usize = 0,
    len: usize = 0,
    pages: usize = 0,
    skipped_prefix_bytes: usize = 0,
    skipped_suffix_bytes: usize = 0,
};

/// Outcome classification of one tail release attempt.
pub const ReleaseStatus = enum {
    released,
    unlocked_only,
    empty_noop,
    sub_page_noop,
    already_released,
    unsupported_os,
};

/// Deterministic receipt returned by every tail eviction call for telemetry and testing.
pub const ReleaseReceipt = struct {
    aligned_start: usize = 0,
    aligned_len: usize = 0,
    pages_released: usize = 0,
    skipped_prefix_bytes: usize = 0,
    skipped_suffix_bytes: usize = 0,
    unlocked: bool = false,
    advised: bool = false,
    advice: ?u32 = null,
    policy_guarded: bool = false,
    status: ReleaseStatus = .empty_noop,
};

/// Typed errors for malformed bounds, hot-prefix overlap, invalid alignment or OS syscall failures.
pub const Error = error{
    InvalidPageSize,
    NullBase,
    RangeOverflow,
    TailOutOfBounds,
    OverlapsHotPrefix,
    InvalidRange,
    OutOfMemory,
    PermissionDenied,
    MunlockFailed,
    MadviseFailed,
};

/// Resolves the OS madvise code for `(os, policy)`, returning null when non-destructive guard blocks advice.
pub fn adviceFor(os: OsKind, policy: ContentPolicy) ?u32 {
    return switch (os) {
        .macos => switch (policy) {
            .discard_evicted => darwin_madv_free_reusable,
            .preserve_contents => null,
            .clean_file_backed => posix_madv_dontneed,
        },
        .linux => switch (policy) {
            .discard_evicted => posix_madv_dontneed,
            .preserve_contents => null,
            .clean_file_backed => posix_madv_dontneed,
        },
        .other => null,
    };
}

fn alignUpChecked(addr: usize, page_size: usize) ?usize {
    const mask = page_size - 1;
    const rem = addr & mask;
    if (rem == 0) return addr;
    return std.math.add(usize, addr, page_size - rem) catch null;
}

/// Validates slab bounds and shrinks `[tail_start, tail_end)` inward to whole pages only.
pub fn planTailRange(req: TailRequest) Error!PageRange {
    if (req.page_size == 0 or !std.math.isPowerOfTwo(req.page_size)) return error.InvalidPageSize;
    if (req.base == 0 and (req.total_len > 0 or req.tail_len > 0)) return error.NullBase;
    const slab_end = std.math.add(usize, req.base, req.total_len) catch return error.RangeOverflow;
    _ = slab_end;
    if (req.hot_len > req.total_len) return error.TailOutOfBounds;
    if (req.tail_offset > req.total_len) return error.TailOutOfBounds;
    if (req.tail_len > req.total_len - req.tail_offset) return error.TailOutOfBounds;
    if (req.tail_offset < req.hot_len) return error.OverlapsHotPrefix;
    if (req.tail_len == 0) return .{};
    const tail_start = req.base + req.tail_offset;
    const tail_end = tail_start + req.tail_len;
    const aligned_start = alignUpChecked(tail_start, req.page_size) orelse {
        return .{ .skipped_prefix_bytes = req.tail_len };
    };
    const aligned_end = tail_end & ~(req.page_size - 1);
    if (aligned_start >= aligned_end) {
        return .{ .skipped_prefix_bytes = req.tail_len };
    }
    const aligned_len = aligned_end - aligned_start;
    return .{
        .start = aligned_start,
        .len = aligned_len,
        .pages = aligned_len / req.page_size,
        .skipped_prefix_bytes = aligned_start - tail_start,
        .skipped_suffix_bytes = tail_end - aligned_end,
    };
}

/// Stateless page-aligned tail evictor parameterized by OS VM operations for deterministic host testing.
pub fn EvictorFor(comptime Ops: type) type {
    return struct {
        /// Validates, shrinks inward to whole tail pages, runs munlock first, then policy-checked madvise.
        pub fn releaseTail(req: TailRequest) Error!ReleaseReceipt {
            const plan = try planTailRange(req);
            if (req.tail_len == 0) {
                return .{ .status = .empty_noop };
            }
            if (plan.len == 0) {
                return .{
                    .skipped_prefix_bytes = plan.skipped_prefix_bytes,
                    .skipped_suffix_bytes = plan.skipped_suffix_bytes,
                    .status = .sub_page_noop,
                };
            }
            if (Ops.os_kind == .other) {
                return .{
                    .aligned_start = plan.start,
                    .aligned_len = 0,
                    .pages_released = 0,
                    .skipped_prefix_bytes = plan.skipped_prefix_bytes,
                    .skipped_suffix_bytes = plan.skipped_suffix_bytes,
                    .status = .unsupported_os,
                };
            }
            var unlocked = false;
            if (req.unlock) {
                try Ops.munlock(plan.start, plan.len);
                unlocked = true;
            }
            const maybe_advice = adviceFor(Ops.os_kind, req.policy);
            var advised = false;
            if (maybe_advice) |advice| {
                try Ops.madvise(plan.start, plan.len, advice);
                advised = true;
            }
            const guarded = req.policy == .preserve_contents and maybe_advice == null;
            return .{
                .aligned_start = plan.start,
                .aligned_len = plan.len,
                .pages_released = plan.pages,
                .skipped_prefix_bytes = plan.skipped_prefix_bytes,
                .skipped_suffix_bytes = plan.skipped_suffix_bytes,
                .unlocked = unlocked,
                .advised = advised,
                .advice = maybe_advice,
                .policy_guarded = guarded,
                .status = if (advised) .released else .unlocked_only,
            };
        }
    };
}

/// Stateful idempotent tail residency tracker preventing duplicate syscalls across repeated evictions.
pub fn TailResidencyFor(comptime Ops: type) type {
    return struct {
        const Self = @This();
        const Evictor = EvictorFor(Ops);

        base: usize,
        total_len: usize,
        page_size: usize,
        released_from: usize,
        total_pages_released: usize = 0,
        release_calls: usize = 0,

        /// Initializes a tracker over `[base, base + total_len)` with zero tail pages released yet.
        pub fn init(base: usize, total_len: usize, page_size: usize) Error!Self {
            if (page_size == 0 or !std.math.isPowerOfTwo(page_size)) return error.InvalidPageSize;
            if (base == 0 and total_len > 0) return error.NullBase;
            _ = std.math.add(usize, base, total_len) catch return error.RangeOverflow;
            return .{
                .base = base,
                .total_len = total_len,
                .page_size = page_size,
                .released_from = total_len,
            };
        }

        /// Evicts only the unreleased page-aligned delta above `hot_len`; repeated calls are idempotent.
        pub fn evictAfter(self: *Self, hot_len: usize, policy: ContentPolicy, unlock: bool) Error!ReleaseReceipt {
            if (hot_len > self.total_len) return error.TailOutOfBounds;
            if (hot_len == self.total_len) return .{ .status = .empty_noop };
            if (hot_len >= self.released_from) {
                return .{
                    .aligned_start = self.base + self.released_from,
                    .status = .already_released,
                };
            }
            const delta_len = self.released_from - hot_len;
            const plan = try planTailRange(.{
                .base = self.base,
                .total_len = self.total_len,
                .hot_len = hot_len,
                .tail_offset = hot_len,
                .tail_len = delta_len,
                .page_size = self.page_size,
                .unlock = unlock,
                .policy = policy,
            });
            if (plan.len == 0) {
                const already = self.released_from < self.total_len and (self.base + self.released_from) % self.page_size == 0;
                return .{
                    .aligned_start = if (already) self.base + self.released_from else 0,
                    .skipped_prefix_bytes = plan.skipped_prefix_bytes,
                    .status = if (already) .already_released else .sub_page_noop,
                };
            }
            const receipt = try Evictor.releaseTail(.{
                .base = self.base,
                .total_len = self.total_len,
                .hot_len = hot_len,
                .tail_offset = hot_len,
                .tail_len = delta_len,
                .page_size = self.page_size,
                .unlock = unlock,
                .policy = policy,
            });
            if (receipt.pages_released > 0) {
                self.released_from = receipt.aligned_start - self.base;
                self.total_pages_released += receipt.pages_released;
                self.release_calls += 1;
            }
            return receipt;
        }

        /// Advances the live watermark when the hot prefix grows back into previously evicted pages.
        pub fn reclaimTo(self: *Self, new_hot_len: usize) Error!void {
            if (new_hot_len > self.total_len) return error.TailOutOfBounds;
            if (new_hot_len <= self.released_from) return;
            const old_from = self.released_from;
            const target_addr = self.base + new_hot_len;
            const aligned_addr = alignUpChecked(target_addr, self.page_size) orelse (self.base + self.total_len);
            const next_from = @min(self.total_len, aligned_addr - self.base);
            if (Ops.os_kind == .macos and @hasDecl(Ops, "adviseReuse")) {
                const reuse_start = self.base + old_from;
                const reuse_end = self.base + next_from;
                if (reuse_start < reuse_end and (reuse_start % self.page_size) == 0 and (reuse_end % self.page_size) == 0) {
                    try Ops.adviseReuse(reuse_start, reuse_end - reuse_start);
                }
            }
            self.released_from = next_from;
        }
    };
}

const posix_munlock = struct {
    extern "c" fn munlock(addr: *const anyopaque, len: usize) c_int;
};

fn mapSyscallError(rc: c_int, fallback: Error) Error {
    return switch (std.posix.errno(rc)) {
        .NOMEM => error.OutOfMemory,
        .INVAL => error.InvalidRange,
        .PERM, .ACCES => error.PermissionDenied,
        else => fallback,
    };
}

/// Live OS VM operations using libc munlock and madvise on macOS and Linux, no-op on Windows.
pub const PosixOps = struct {
    pub const os_kind: OsKind = if (builtin.os.tag.isDarwin())
        .macos
    else if (builtin.os.tag == .linux)
        .linux
    else
        .other;

    pub fn pageSize() usize {
        return std.heap.pageSize();
    }

    pub fn munlock(addr: usize, len: usize) Error!void {
        if (comptime os_kind == .other) return;
        const rc = posix_munlock.munlock(@ptrFromInt(addr), len);
        if (rc != 0) return mapSyscallError(rc, error.MunlockFailed);
    }

    pub fn madvise(addr: usize, len: usize, advice: u32) Error!void {
        if (comptime os_kind == .other) return;
        const rc = std.c.madvise(@ptrFromInt(addr), len, advice);
        if (rc != 0) return mapSyscallError(rc, error.MadviseFailed);
    }

    pub fn adviseReuse(addr: usize, len: usize) Error!void {
        if (comptime os_kind != .macos) return;
        const rc = std.c.madvise(@ptrFromInt(addr), len, darwin_madv_free_reuse);
        if (rc != 0) return mapSyscallError(rc, error.MadviseFailed);
    }
};

/// Live host stateless tail evictor over PosixOps.
pub const HostEvictor = EvictorFor(PosixOps);

/// Live host idempotent tail residency tracker over PosixOps.
pub const HostTailResidency = TailResidencyFor(PosixOps);
