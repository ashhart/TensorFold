//! Strict remote-prefill settings, separate from the main environment table.
const std = @import("std");

pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_PRODUCE_HELD_GIB", .scope = .cuda, .kind = .u64, .min = 1, .max = 1024, .forms = "whole GiB from 1 to 1024 of hand-off exports held at once (default 32)" },
            .{ .name = "TF_DSV41_HANDOFF_DUMP", .scope = .cuda, .kind = .path, .forms = "a directory path without control characters, where a DeepSeek-V4.1 producer writes each hand-off export" },
            .{ .name = "TF_DSV41_PRODUCE_LINK", .scope = .cuda, .kind = .path, .forms = "an mcdma-rpcd listen link name (1 to 20 of A-Z a-z 0-9 _ -) on which a follower rank exports its share of a KV_SPLIT hand-off" },
            .{ .name = "TF_PREFILL_MIN", .scope = .metal, .kind = .u64, .forms = "a whole prompt-token count (default 4096)" },
            .{ .name = "TF_PREFILL_CHUNK", .scope = .metal, .kind = .u64, .min = 16, .forms = "a positive multiple of 16 prompt tokens (default 512)" },
            .{ .name = "TF_PREFILL_KEEP", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1)" },
            .{ .name = "TF_PREFILL_AHEAD", .scope = .metal, .kind = .u64, .min = 1, .forms = "a whole number of fills ahead from 1 (default 4)" },
            .{ .name = "TF_PREFILL_API_KEY_FILE", .scope = .metal, .kind = .path, .forms = "a path to a file only its owner can read, holding the GB10 server's API key" },
            .{ .name = "TF_PREFILL_TIMEOUT_S", .scope = .metal, .kind = .u64, .min = 1, .max = std.time.s_per_day, .forms = "whole seconds from 1 to 86400 (default 60 and 1 per 400 tokens sent)" },
        };
    };
}

pub fn validCases(comptime Case: type) @TypeOf(ValidCases(Case).all) {
    return ValidCases(Case).all;
}

fn ValidCases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_PREFILL_MIN", .raw = "0", .n = 0 },
            .{ .name = "TF_PREFILL_MIN", .raw = "4096", .n = 4096 },
            .{ .name = "TF_PREFILL_CHUNK", .raw = "16", .n = 16 },
            .{ .name = "TF_PREFILL_CHUNK", .raw = "512", .n = 512 },
            .{ .name = "TF_PREFILL_KEEP", .raw = "1", .n = 1 },
            .{ .name = "TF_PREFILL_AHEAD", .raw = "1", .n = 1 },
            .{ .name = "TF_PREFILL_TIMEOUT_S", .raw = "86400", .n = 86400 },
            .{ .name = "TF_PREFILL_API_KEY_FILE", .raw = "/example/fixture/prefill.key", .n = 0 },
            .{ .name = "TF_PRODUCE_HELD_GIB", .raw = "32", .n = 32 },
            .{ .name = "TF_DSV41_HANDOFF_DUMP", .raw = "/tmp/handoff exports", .n = 0 },
            .{ .name = "TF_DSV41_PRODUCE_LINK", .raw = "tfkv2", .n = 0 },
        };
    };
}
