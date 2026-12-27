//! Native Flash Next residency options at the Metal admission boundary.
pub fn refuse(o: anytype, problem: *[]const u8) bool {
    if (o.fsrRefusal("metal")) |why| {
        problem.* = why;
        return true;
    }
    return false;
}

/// What stopped `--horizon-kv`, in the words of its flags; null for any other failure.
pub fn horizonProblem(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.HorizonNeedsQwen435B => "--horizon-kv serves Qwen4-35B-A3B without an MTP head only: serve this checkpoint without it",
        error.HorizonOpen => "--horizon-kv: the folder is missing or is a link, or this server can't make and open files in it",
        error.HorizonFolder => "--horizon-kv: the folder belongs to another user, or others may write in it: chmod go-w it, or name another",
        error.HorizonUnlink => "--horizon-kv: a file this server made in the folder kept a name, or another program moved, changed or copied it (the log names it): name another",
        error.HorizonClone => "--horizon-kv: the folder is not on an APFS volume, or a file in it could not be cloned: name another",
        error.HorizonRead, error.HorizonWrite => "--horizon-kv: a test block did not come back from the folder as it was written",
        error.HorizonOneSession => "--horizon-kv serves through shared rounds, and only one conversation fits in memory: a smaller --context, --horizon-window or --prompt-cache-gib",
        error.HorizonUnsupported => "--horizon-kv: this server's sessions cannot page (FLASHNEXT_SLOT_CONTEXTS and a paired Mac are not served with it)",
        else => null,
    };
}

pub fn apply(o: anytype, value: anytype) @TypeOf(value) {
    var choice = value;
    choice.settings.ssd_experts = if (o.ssd_experts_gib) |g| @as(u64, @intFromFloat(g * (1 << 30))) else null;
    choice.settings.ple_on_ssd = o.ple_on_ssd;
    choice.settings.fsr_trace = o.fsr_trace;
    if (o.horizon_kv) |dir| {
        choice.settings.horizon = .{ .dir = dir };
        if (o.horizon_window) |n| choice.settings.horizon.?.window = n;
    }
    return choice;
}
