//! Thread-scoped decoded image limits shared across every picture module instance in a process.

pub const Limits = struct {
    side: u64,
    pixels: u64,
    side_set: bool = false,
    pixels_set: bool = false,

    /// Returns the explicit side limit when set, otherwise `default_side`.
    pub fn resolveSide(l: Limits, default_side: u64) u64 {
        return if (l.side_set) l.side else default_side;
    }

    /// Returns the explicit pixel limit when set, otherwise `default_pixels`.
    pub fn resolvePixels(l: Limits, default_pixels: u64) u64 {
        return if (l.pixels_set) l.pixels else default_pixels;
    }
};

threadlocal var active: ?Limits = null;

pub const Scope = struct {
    previous: ?Limits,

    pub fn deinit(s: Scope) void {
        active = s.previous;
    }
};

/// Installs `limits` on the current thread until `Scope.deinit` restores the previous value.
pub fn enter(limits: Limits) Scope {
    const prev = active;
    active = limits;
    return .{ .previous = prev };
}

/// Active thread-scoped limits, or null when the caller's default limits apply.
pub fn current() ?Limits {
    return active;
}
