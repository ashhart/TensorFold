const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_INDEXED_SUFFIX", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_ADAPTIVE_DEPTH", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_ENTROPY_DRAFT_GOV", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_SHARED_VERIFY_MEASURED_RATE", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_EDIT_CACHE", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_SUFFIX_VOTE", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_SERVE_AUTOTUNE", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_EDIT_COPY_DRAFT", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0)" },
};

pub fn cases(comptime Case: type) []const Case {
    return &([_]Case{
        .{ .name = "TF_INDEXED_SUFFIX", .raw = "0", .n = 0 },
        .{ .name = "TF_INDEXED_SUFFIX", .raw = "1", .n = 1 },
        .{ .name = "TF_ADAPTIVE_DEPTH", .raw = "0", .n = 0 },
        .{ .name = "TF_ADAPTIVE_DEPTH", .raw = "1", .n = 1 },
        .{ .name = "TF_ENTROPY_DRAFT_GOV", .raw = "0", .n = 0 },
        .{ .name = "TF_ENTROPY_DRAFT_GOV", .raw = "1", .n = 1 },
        .{ .name = "TF_SHARED_VERIFY_MEASURED_RATE", .raw = "0", .n = 0 },
        .{ .name = "TF_SHARED_VERIFY_MEASURED_RATE", .raw = "1", .n = 1 },
        .{ .name = "TF_EDIT_CACHE", .raw = "0", .n = 0 },
        .{ .name = "TF_EDIT_CACHE", .raw = "1", .n = 1 },
        .{ .name = "TF_SUFFIX_VOTE", .raw = "0", .n = 0 },
        .{ .name = "TF_SUFFIX_VOTE", .raw = "1", .n = 1 },
        .{ .name = "TF_PACKED_PREFILL", .raw = "0", .n = 0 },
        .{ .name = "TF_PACKED_PREFILL", .raw = "1", .n = 1 },
        .{ .name = "TF_SERVE_AUTOTUNE", .raw = "0", .n = 0 },
        .{ .name = "TF_SERVE_AUTOTUNE", .raw = "1", .n = 1 },
        .{ .name = "TF_EDIT_COPY_DRAFT", .raw = "0", .n = 0 },
        .{ .name = "TF_EDIT_COPY_DRAFT", .raw = "1", .n = 1 },
    } ++ @import("environment_safe_rules.zig").cases(Case));
}
