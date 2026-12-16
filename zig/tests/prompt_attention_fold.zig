//! Llama's prompt attention: its loader's WINDOW 0 and RING 0 fold the shared text to its old full-attention kernel.
const std = @import("std");

const shared_path = "zig/kernels/metal/core/prompt_attention_nax.metal";
const loader_path = "zig/src/families/llama/contracts.zig";
const sources_path = "zig/kernels/metal/sources.zig";

/// The mask line: at WINDOW 0 its window term drops, leaving Llama's old `col > row`.
const mask_line = "const bool out = col > row || (WINDOW && col < row - WINDOW + 1);";

/// Every code line that may name WINDOW or RING: each guarded, so 0 gives Llama's old expression.
const guarded = [_][]const u8{
    "const int lo = WINDOW ? max(0, first_pos - WINDOW + 1) : 0;",
    "const int slot = RING ? kpos % RING : kpos;",
    mask_line,
    "const device bfloat* vblk = vc + long(RING ? kp % RING : kp) * LD;",
};

fn identifier(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
}

fn word(text: []const u8, name: []const u8) bool {
    var start: usize = 0;
    while (std.mem.indexOfPos(u8, text, start, name)) |at| {
        const end = at + name.len;
        if ((at == 0 or !identifier(text[at - 1])) and (end == text.len or !identifier(text[end]))) return true;
        start = at + 1;
    }
    return false;
}

/// Whether every code line naming WINDOW or RING is one of the guarded lines, the mask line among them.
fn folds(text: []const u8) bool {
    var mask = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "//")) continue;
        if (!word(line, "WINDOW") and !word(line, "RING")) continue;
        const known = for (guarded) |g| {
            if (std.mem.eql(u8, line, g)) break true;
        } else false;
        if (!known) return false;
        if (std.mem.eql(u8, line, mask_line)) mask = true;
    }
    return mask;
}

fn read(a: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(4 << 20));
}

test "prompt attention fold: Llama's loader defines WINDOW 0 and RING 0 over the shared text, every use guarded" {
    const a = std.testing.allocator;
    const shared = try read(a, shared_path);
    defer a.free(shared);
    try std.testing.expect(folds(shared));
    const loader = try read(a, loader_path);
    defer a.free(loader);
    const at = std.mem.indexOf(u8, loader, "pub fn attentionSourceHeads(") orelse return error.NoLoader;
    const end = std.mem.indexOfPos(u8, loader, at, "\n}\n") orelse return error.NoLoader;
    try std.testing.expect(std.mem.indexOf(u8, loader[at..end], "#define WINDOW 0\\n#define RING 0\\n") != null);
    const sources = try read(a, sources_path);
    defer a.free(sources);
    try std.testing.expect(std.mem.indexOf(u8, sources, "const prompt_attention_nax = @embedFile(\"core/prompt_attention_nax.metal\");") != null);
    try std.testing.expect(std.mem.indexOf(u8, sources, "pub const llama_attention_nax = \"#define TF_PROMPT_ATTENTION ll_prompt_attention\\n\" ++ prompt_attention_nax;") != null);
}

test "control: an unguarded window term or a missing mask line breaks the fold" {
    const a = std.testing.allocator;
    const shared = try read(a, shared_path);
    defer a.free(shared);
    const bare = try std.mem.replaceOwned(u8, a, shared, "(WINDOW && col", "(col");
    defer a.free(bare);
    try std.testing.expect(!folds(bare));
    const unmasked = try std.mem.replaceOwned(u8, a, shared, mask_line, "const bool out = col > row;");
    defer a.free(unmasked);
    try std.testing.expect(!folds(unmasked));
}

const sink_guarded = [_][]const u8{
    "const device bfloat* SINKS [[buffer(5)]],",
    "const float sink = float(SINKS[qh]) * kLog2e;",
    "float t = fast::exp2(sink - top[j]);",
};

const runtime_guarded = [_][]const u8{
    "constant int4& P [[buffer(4)]],",
    "const int R = P.x, p0 = P.y, window = P.z, ring = P.w;",
    "for (int kb = max(0, first_pos - (window - 1)) / BKT; kb <= last_pos / BKT; kb++) {",
    "const device bfloat* kblk = kc + long(kpos % ring) * LD;",
    "s[i][e] = col > row || col < row - (window - 1) ? kMasked : s[i][e] * (SCALE * kLog2e);",
    "const device bfloat* vblk = vc + long(kp % ring) * LD;",
};

fn inList(list: []const []const u8, line: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, line, item)) return true;
    return false;
}

/// Verifies TF_SINKS and TF_RUNTIME_WINDOW guards wrap every sink, int4, window, and ring line.
fn guardedVariants(text: []const u8) bool {
    var sinks_depth: usize = 0;
    var rt_depth: usize = 0;
    var sink_hits: usize = 0;
    var rt_hits: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "//")) continue;
        if (std.mem.eql(u8, line, "#ifdef TF_SINKS")) {
            sinks_depth += 1;
            continue;
        }
        if (std.mem.eql(u8, line, "#ifdef TF_RUNTIME_WINDOW")) {
            rt_depth += 1;
            continue;
        }
        if (std.mem.eql(u8, line, "#else")) {
            if (sinks_depth > 0) sinks_depth -= 1;
            if (rt_depth > 0) rt_depth -= 1;
            continue;
        }
        if (std.mem.eql(u8, line, "#endif")) {
            if (sinks_depth > 0) sinks_depth -= 1;
            if (rt_depth > 0) rt_depth -= 1;
            continue;
        }
        if (word(line, "SINKS") or word(line, "sink")) {
            if (sinks_depth == 0 or !inList(&sink_guarded, line)) return false;
            sink_hits += 1;
        }
        if (word(line, "window") or word(line, "ring") or word(line, "int4")) {
            if (rt_depth == 0 or !inList(&runtime_guarded, line)) return false;
            rt_hits += 1;
        }
    }
    return sink_hits == sink_guarded.len and rt_hits == runtime_guarded.len;
}

test "prompt attention fold: flint and ricursive reuse core prompt_attention_nax with guarded variants" {
    const a = std.testing.allocator;
    const shared = try read(a, shared_path);
    defer a.free(shared);
    try std.testing.expect(guardedVariants(shared));
    const sources = try read(a, sources_path);
    defer a.free(sources);
    try std.testing.expect(std.mem.indexOf(u8, sources, "pub const flint_attention_nax = \"#define TF_PROMPT_ATTENTION fl_prompt_attention\\n#define TF_SINKS 1\\n\" ++ prompt_attention_nax;") != null);
    try std.testing.expect(std.mem.indexOf(u8, sources, "pub const ricursive_attention_nax = \"#define TF_PROMPT_ATTENTION rc_prompt_attention\\n#define TF_RUNTIME_WINDOW 1\\n\" ++ prompt_attention_nax;") != null);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, "zig/kernels/metal/flint/attention_nax.metal", .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, "zig/kernels/metal/ricursive/attention_nax.metal", .{}));
}

test "control: unguarded TF_SINKS or TF_RUNTIME_WINDOW lines fail the variant guard check" {
    const a = std.testing.allocator;
    const shared = try read(a, shared_path);
    defer a.free(shared);
    const bare_sink = try std.mem.replaceOwned(u8, a, shared, "#ifdef TF_SINKS\n  const float sink = float(SINKS[qh]) * kLog2e;\n#endif", "  const float sink = float(SINKS[qh]) * kLog2e;");
    defer a.free(bare_sink);
    try std.testing.expect(!guardedVariants(bare_sink));
    const bare_rt = try std.mem.replaceOwned(u8, a, shared, "#ifdef TF_RUNTIME_WINDOW\n  const int R = P.x, p0 = P.y, window = P.z, ring = P.w;", "  const int R = P.x, p0 = P.y, window = P.z, ring = P.w;");
    defer a.free(bare_rt);
    try std.testing.expect(!guardedVariants(bare_rt));
}
