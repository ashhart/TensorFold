//! GLM-5.3-Flash's Metal verify-window log and knock-out profile settings.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "GLM_WINDOWS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1: GLM-5.3-Flash logs each verify window and drafted round; default 0)" },
    .{ .name = "GLM_PROFILE_ROWS", .scope = .metal, .kind = .word_set, .words = &.{ "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16" }, .split = ",", .forms = "comma-separated window row counts from 1 to 16 (GLM-5.3-Flash's depth-0 knock-out profile; default 1)" },
    .{ .name = "GLM_PROFILE_AT", .scope = .metal, .kind = .u32, .forms = "a whole prompt position from 0 to 4294967295 (GLM-5.3-Flash's profiled prompt chunk, cut to the prompt's last token; default 0)" },
    .{ .name = "GLM_PROFILE_TAPE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1: GLM-5.3-Flash's per-launch prompt profile replays the chunk's recorded routes and key lists; default 0)" },
};
