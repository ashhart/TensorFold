//! Default-off bridge loader controls and valid forms for the shared environment census.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_HF_FALLBACK", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 opts unsupported architectures into the experimental Hugging Face bridge)" },
            .{ .name = "TF_HF_FALLBACK_PYTHON", .scope = .common, .kind = .path, .blank_default = false, .forms = "Python executable path or PATH name without arguments or shell expansion (default python3)" },
        };
    };
}

pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_HF_FALLBACK", .raw = "0", .n = 0 },
            .{ .name = "TF_HF_FALLBACK", .raw = "1", .n = 1 },
            .{ .name = "TF_HF_FALLBACK_PYTHON", .raw = "/usr/bin/python3", .n = 0 },
        };
    };
}
