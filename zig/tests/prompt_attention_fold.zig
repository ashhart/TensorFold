//! Prompt attention fold tests: Llama's WINDOW/RING 0 fold and guarded family variants over core/prompt_attention_nax.
const std = @import("std");

const shared_path = "zig/kernels/metal/core/prompt_attention_nax.metal";
const loader_path = "zig/src/families/llama/contracts.zig";
const sources_path = "zig/kernels/metal/sources.zig";
const gemma_path = "zig/kernels/metal/gemma4/prompt_attention.metal";
const minimax_path = "zig/kernels/metal/minimax_m3/attention_nax.metal";

/// The mask line: at WINDOW 0 its window term drops, leaving Llama's old `col > row`.
const mask_line = "const bool out = col > row || (WINDOW && col < row - WINDOW + 1);";

/// Every code line outside TF_HEAD_MAJOR that may name WINDOW or RING: each guarded, so 0 gives Llama's old expression.
const guarded = [_][]const u8{
    "const int lo = WINDOW ? max(0, first_pos - WINDOW + 1) : 0;",
    "const int slot = RING ? kpos % RING : kpos;",
    mask_line,
    "const device bfloat* vblk = vc + long(RING ? kp % RING : kp) * LD;",
};

/// Lines inside TF_HEAD_MAJOR that may name WINDOW (Gemma 4 sliding window and image-block HI upper bound).
const gemma_window_guarded = [_][]const u8{
    "const int first_pos = p0 + r0, last_pos = WINDOW ? HI[r0 + q_rows - 1] : p0 + r0 + q_rows - 1; // the tile's last key",
    "const int hi = WINDOW && local < q_rows ? HI[r0 + local] : row;",
    "const bool out = col > hi || (WINDOW && col <= row - WINDOW);",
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

const Branch = enum { none, sinks, runtime_window, block_bitmap, head_major, other };

const Stack = struct {
    items: [16]Branch = undefined,
    len: usize = 0,

    fn push(s: *Stack, b: Branch) void {
        s.items[s.len] = b;
        s.len += 1;
    }

    fn setTop(s: *Stack, b: Branch) void {
        if (s.len > 0) s.items[s.len - 1] = b;
    }

    fn pop(s: *Stack) void {
        if (s.len > 0) s.len -= 1;
    }

    fn has(s: *const Stack, b: Branch) bool {
        for (s.items[0..s.len]) |item| if (item == b) return true;
        return false;
    }
};

fn directiveBranch(line: []const u8) ?Branch {
    if (std.mem.eql(u8, line, "#ifdef TF_SINKS")) return .sinks;
    if (std.mem.eql(u8, line, "#ifdef TF_RUNTIME_WINDOW")) return .runtime_window;
    if (std.mem.eql(u8, line, "#ifdef TF_BLOCK_BITMAP")) return .block_bitmap;
    if (std.mem.eql(u8, line, "#ifdef TF_HEAD_MAJOR")) return .head_major;
    if (std.mem.startsWith(u8, line, "#ifdef ") or std.mem.startsWith(u8, line, "#ifndef ") or std.mem.startsWith(u8, line, "#if ")) return .other;
    return null;
}

fn elifBranch(line: []const u8) ?Branch {
    if (std.mem.eql(u8, line, "#elif defined(TF_BLOCK_BITMAP)")) return .block_bitmap;
    if (std.mem.eql(u8, line, "#elif defined(TF_HEAD_MAJOR)")) return .head_major;
    if (std.mem.eql(u8, line, "#elif defined(TF_RUNTIME_WINDOW)")) return .runtime_window;
    if (std.mem.eql(u8, line, "#elif defined(TF_SINKS)")) return .sinks;
    if (std.mem.startsWith(u8, line, "#elif ")) return .other;
    return null;
}

/// Whether every code line naming WINDOW or RING is one of the guarded lines, the mask line among them.
fn folds(text: []const u8) bool {
    var mask = false;
    var stack: Stack = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "//")) continue;
        if (directiveBranch(line)) |b| {
            stack.push(b);
            continue;
        }
        if (elifBranch(line)) |b| {
            stack.setTop(b);
            continue;
        }
        if (std.mem.eql(u8, line, "#else")) {
            stack.setTop(.other);
            continue;
        }
        if (std.mem.eql(u8, line, "#endif")) {
            stack.pop();
            continue;
        }
        if (!word(line, "WINDOW") and !word(line, "RING")) continue;
        if (stack.has(.head_major)) {
            if (!inList(&gemma_window_guarded, line)) return false;
            continue;
        }
        if (!inList(&guarded, line)) return false;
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

const block_bitmap_guarded = [_][]const u8{
    "const device uint* SEL [[buffer(5)]],",
    "const int t_rows = min(RT / G, R - r0); // positions in the tile",
    "const int first_pos = p0 + r0, last_pos = p0 + r0 + t_rows - 1; // the tile's last key",
    "const device uint* sel = SEL + long(r0) * KVH * WORDS + kv * WORDS;",
    "for (int r = 0; r < t_rows; r++) any = any || ((sel[long(r) * KVH * WORDS + ib / 32] >> (ib % 32)) & 1u);",
    "bool kept[4];",
    "kept[j] = rl < t_rows && ((sel[long(rl) * KVH * WORDS + ib / 32] >> (ib % 32)) & 1u);",
    "const bool out = !kept[2 * (i >> 1) + (e >> 2)] || col > row;",
    "if (h < t_rows) frag_put_in(acc[i], o + h * qs, DH, 0, 16 * (i & 3), home, 16, 64);",
};

const head_major_guarded = [_][]const u8{
    "constant constexpr int LD = DH;",
    "constant int3& P [[buffer(4)]],",
    "const device int* HI [[buffer(5)]],",
    "const int R = P.x, p0 = P.y, cap = P.z;",
    "const device bfloat* kc = K + long(kv) * cap * DH;",
    "const device bfloat* vc = V + long(kv) * cap * DH + int(sg) * 64;",
    "const int first_pos = p0 + r0, last_pos = WINDOW ? HI[r0 + q_rows - 1] : p0 + r0 + q_rows - 1; // the tile's last key",
    "const int hi = WINDOW && local < q_rows ? HI[r0 + local] : row;",
    "s[i][e] = out ? kMasked : s[i][e] * kLog2e;",
    "inv[j] = t > 0.0f ? 1.0f / t : 0.0f;",
};

fn inList(list: []const []const u8, line: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, line, item)) return true;
    return false;
}

/// Verifies TF_SINKS, TF_RUNTIME_WINDOW, TF_BLOCK_BITMAP, and TF_HEAD_MAJOR wrap all variant-specific lines.
fn guardedVariants(text: []const u8) bool {
    var stack: Stack = .{};
    var sink_hits: usize = 0;
    var rt_hits: usize = 0;
    var bm_hits: usize = 0;
    var hm_hits: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "//")) continue;
        if (directiveBranch(line)) |b| {
            stack.push(b);
            continue;
        }
        if (elifBranch(line)) |b| {
            stack.setTop(b);
            continue;
        }
        if (std.mem.eql(u8, line, "#else")) {
            stack.setTop(.other);
            continue;
        }
        if (std.mem.eql(u8, line, "#endif")) {
            stack.pop();
            continue;
        }
        if (word(line, "SINKS") or word(line, "sink")) {
            if (!stack.has(.sinks) or !inList(&sink_guarded, line)) return false;
            sink_hits += 1;
        }
        if (word(line, "window") or word(line, "ring") or word(line, "int4")) {
            if (!stack.has(.runtime_window) or !inList(&runtime_guarded, line)) return false;
            rt_hits += 1;
        }
        if (word(line, "SEL") or word(line, "sel") or word(line, "WORDS") or word(line, "kept") or word(line, "t_rows")) {
            if (!stack.has(.block_bitmap) or !inList(&block_bitmap_guarded, line)) return false;
            bm_hits += 1;
        }
        const bare_log2e = word(line, "kLog2e") and !std.mem.startsWith(u8, line, "constant constexpr ") and !word(line, "SCALE") and !word(line, "sink");
        const head_major_ld = std.mem.eql(u8, line, "constant constexpr int LD = DH;");
        if (head_major_ld or word(line, "HI") or word(line, "cap") or word(line, "int3") or bare_log2e or std.mem.indexOf(u8, line, "t > 0.0f") != null) {
            if (!stack.has(.head_major) or !inList(&head_major_guarded, line)) return false;
            hm_hits += 1;
        }
    }
    return sink_hits == sink_guarded.len and rt_hits == runtime_guarded.len and bm_hits == block_bitmap_guarded.len and hm_hits == head_major_guarded.len;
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

test "prompt attention fold: minimax and gemma4 reuse core prompt_attention_nax with guarded variants" {
    const a = std.testing.allocator;
    const shared = try read(a, shared_path);
    defer a.free(shared);
    try std.testing.expect(guardedVariants(shared));
    const sources = try read(a, sources_path);
    defer a.free(sources);
    try std.testing.expect(std.mem.indexOf(u8, sources, "pub const minimax_m3_attention_nax = \"#define TF_PROMPT_ATTENTION mm_prompt_attention\\n#define TF_BLOCK_BITMAP 1\\n\" ++ prompt_attention_nax;") != null);
    try std.testing.expect(std.mem.indexOf(u8, sources, "pub const gemma4_prompt_attention = \"#define TF_PROMPT_ATTENTION gemma_prompt_attention\\n#define TF_HEAD_MAJOR 1\\n\" ++ prompt_attention_nax ++ \"\\n\" ++ @embedFile(\"gemma4/prompt_attention.metal\");") != null);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, minimax_path, .{}));
    const gemma = try read(a, gemma_path);
    defer a.free(gemma);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "gemma_decode_attention") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "gemma_prompt_attention(") == null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "prob_frag(") == null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "prob_put(") == null);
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

test "control: unguarded TF_BLOCK_BITMAP or TF_HEAD_MAJOR lines fail the variant guard check" {
    const a = std.testing.allocator;
    const shared = try read(a, shared_path);
    defer a.free(shared);
    const bare_bm = try std.mem.replaceOwned(u8, a, shared, "#elif defined(TF_BLOCK_BITMAP)\n                                    const device uint* SEL [[buffer(5)]],", "#elif defined(TF_OTHER)\n#endif\n                                    const device uint* SEL [[buffer(5)]],");
    defer a.free(bare_bm);
    try std.testing.expect(!guardedVariants(bare_bm));
    const bare_hm = try std.mem.replaceOwned(u8, a, shared, "#ifdef TF_HEAD_MAJOR\n    inv[j] = t > 0.0f ? 1.0f / t : 0.0f;\n#else", "    inv[j] = t > 0.0f ? 1.0f / t : 0.0f;\n#ifdef TF_HEAD_MAJOR\n#else");
    defer a.free(bare_hm);
    try std.testing.expect(!guardedVariants(bare_hm));
}
