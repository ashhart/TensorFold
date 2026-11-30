//! The external drafter's registry rows: the audit, probe and fixture settings its readers read.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_DRAFT_STATS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 logs the external drafter's offer/keep counters a round)" },
    .{ .name = "TF_DRAFT_DEBUG", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 logs the external drafter's per-round decisions)" },
    .{ .name = "TF_ROUND_PROFILE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 prints the drafted round's phase timings a round)" },
    .{ .name = "TF_HOLD_PROFILE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 prints the drafter hold's phase timings a hold)" },
    .{ .name = "TF_TAP_DEBUG", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 dumps the first absorbed tap rows for the drafter probe)" },
    .{
        .name = "TF_TAP_DIAG",
        .scope = .cuda,
        .kind = .flag,
        .forms = "0 or 1 (default 0; prints the chunk-taps battery's fake-recorder reach)",
    },
    .{ .name = "TF_STAGE_DUMP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 dumps the staged frame conditioning at the first staged rounds)" },
    .{ .name = "TF_SURGERY_DUMP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 dumps the drafter head's surgery buffers once)" },
    .{ .name = "TF_BODY_GATE_DUMP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 dumps the body fixture gate's A/B inputs and outputs)" },
    .{ .name = "TF_RING_POISON", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 poisons the tap ring's free slots for the ring probe)" },
    .{ .name = "TF_WORDS_DUMP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 dumps the target's staged words buffer once)" },
    .{ .name = "TF_DRAFT_F32ACC", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 runs the drafter module staging's width-mate accumulator face)" },
    .{ .name = "TF_LILICORR_DEVICE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 runs the lilicorr hold's score chain on the device)" },
    .{ .name = "TF_LILICORR_FIXTURE", .scope = .cuda, .kind = .path, .forms = "the golden fixture directory's path without control characters" },
    .{ .name = "TF_BODY_FIXTURE", .scope = .cuda, .kind = .path, .forms = "the body fixture directory's path without control characters" },
};
