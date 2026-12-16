//! TF_KV_SCHED_FUZZ_GUARD: its registry row and the startup gate every live serving entry point shares.
const environment = @import("environment.zig");
const Rule = environment.Rule;

pub const name = "TF_KV_SCHED_FUZZ_GUARD";

pub const rules = [_]Rule{
    .{ .name = "TF_KV_SCHED_FUZZ_GUARD", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 (default, off) or 1 (the paged KV schedule guard; refused until live serving is wired)" },
};

/// False when off (unset or "0"), true for "1"; blank or any other text is malformed.
pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return ((try environment.parse(name, raw)) orelse 0) == 1;
}

pub const malformed = name ++ ": expected 0 or 1";
pub const unwired = name ++ ": the paged KV schedule guard is not wired into live serving yet, so this build " ++
    "refuses it; unset it or set 0";

/// An entry point's verdict before any model or device work: null keeps the default path, untouched.
pub fn refusal(raw: ?[]const u8) ?[]const u8 {
    return if (enabled(raw) catch return malformed) unwired else null;
}

/// Process-environment verdict for direct native openers before any family, checkpoint, or device work.
pub fn processRefusal() ?[]const u8 {
    return refusal(environment.rawText(name));
}

/// Sets `problem` and returns true when the process environment enables or malforms TF_KV_SCHED_FUZZ_GUARD.
pub fn refuse(problem: *[]const u8) bool {
    if (processRefusal()) |why| {
        problem.* = why;
        return true;
    }
    return false;
}
