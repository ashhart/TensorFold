//! Host tests for the startup card and the too-big answer: exact text, honest badge, safe names, no model or GPU.
const std = @import("std");
const boot = @import("boot_card.zig");
const t = std.testing;
const GiB = boot.GiB;

/// Nothing in effect that could change a result.
const untouched: boot.Exactness = .{ .changes = &.{}, .unverified = &.{} };

/// A zero-flag serve of a cached 4-bit checkpoint on a Mac, its defaults read from generation_config.json.
const mac: boot.Card = .{
    .model = .{ .name = "TensorFold/Qwen3.8-27B-MLX-4bit", .family = "Qwen3.8", .format = "4-bit, group 64" },
    .machine = .{ .chip = "Apple M3 Ultra", .memory = 512 * GiB, .unified = true },
    .window = .{ .kv = .bf16, .context = 262_144, .trained = 262_144, .sized = true, .streams = 4, .cache = 96 * GiB, .cache_on_disk = true },
    .sampling = .{
        .set = .{ .temperature = 0.6, .top_p = 0.95, .top_k = 20 },
        .from = .{ .file = true },
        .thinking_off = .{ .temperature = 0.7, .top_p = 0.8, .top_k = 20, .presence_penalty = 1.5 },
    },
    .drafts = .{ .drafter = .{ .kind = "DFlash2", .name = "z-lab/Qwen3.8-27B-DFlash2" }, .copies = true },
    .exactness = untouched,
    .url = "http://127.0.0.1:8080/v1",
    .loaded_ms = 3_240,
};

/// Two GPUs, a model that names nothing but its own window, and an engine that cut the window to fit.
const pair: boot.Card = .{
    .model = .{ .name = "org/new-model" },
    .machine = .{ .chip = "NVIDIA RTX PRO 6000 Blackwell", .memory = 191 * GiB + GiB / 2, .gpus = 2 },
    .window = .{ .kv = .bf16, .context = 65_536, .trained = 262_144, .sized = true },
    .drafts = .{ .copies = true },
    .exactness = untouched,
    .url = "http://127.0.0.1:8080/v1",
};

const big: boot.TooBig = .{
    .model = "Qwen/Qwen3.8-27B",
    .context = 262_144,
    .need = 58 * GiB + 1,
    .room = 49 * GiB - 1,
    .shorter = .{ .context = 65_536 },
    .variants = &.{
        .{ .repo = "TensorFold/Qwen3.8-27B-MLX-4bit", .format = "MLX 4-bit", .need = 20 * GiB, .context = 262_144 },
        .{ .repo = "example/Qwen3.8-27B-8bit", .format = "MLX 8-bit", .need = 31 * GiB, .context = 131_072 },
        .{ .repo = "example/Qwen3.8-27B-FP8", .format = "FP8", .need = 49 * GiB, .context = 262_144 },
        .{ .repo = "qwen/qwen3.8-27b", .format = "BF16", .need = 40 * GiB, .context = 4_096 },
    },
};

fn shown(buf: []u8, value: anytype, style: boot.Style) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try value.write(&w, style);
    return w.buffered();
}

/// Line `n` of the card, counted from 0.
fn lineOf(text: []const u8, n: usize) []const u8 {
    var it = std.mem.splitScalar(u8, text, '\n');
    for (0..n) |_| _ = it.next();
    return it.next().?;
}

/// The text with every color code removed.
fn uncolored(buf: []u8, text: []const u8) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    var i: usize = 0;
    while (i < text.len) {
        if (std.mem.startsWith(u8, text[i..], "\x1b[")) {
            i = std.mem.indexOfScalarPos(u8, text, i, 'm').? + 1;
            continue;
        }
        w.writeByte(text[i]) catch unreachable;
        i += 1;
    }
    return w.buffered();
}

test "boot card: a zero-flag serve reads as five plain lines" {
    var buf: [1024]u8 = undefined;
    const want =
        \\  model     TensorFold/Qwen3.8-27B-MLX-4bit · Qwen3.8, 4-bit, group 64
        \\  machine   Apple M3 Ultra, 512 GiB unified · context 262,144 · 4 streams · KV bf16, 96 GiB prompt cache + SSD
        \\  sampling  temperature 0.6, top_p 0.95, top_k 20, from generation_config.json · thinking off: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5
        \\  drafts    DFlash2 (z-lab/Qwen3.8-27B-DFlash2) + copies · exact, 0-ULP
        \\  ready     http://127.0.0.1:8080/v1 · loaded in 3.2 s
        \\
    ;
    try t.expectEqualStrings(want, try shown(&buf, mac, .plain));
}

test "boot card: a cut window, two GPUs and a model without defaults are said in so many words" {
    var buf: [1024]u8 = undefined;
    const want =
        \\  model     org/new-model
        \\  machine   2 x NVIDIA RTX PRO 6000 Blackwell, 191.5 GiB · context 65,536 of 262,144, sized to memory · 1 stream · KV bf16
        \\  sampling  greedy: no defaults are set
        \\  drafts    copies only · exact, 0-ULP
        \\  ready     http://127.0.0.1:8080/v1
        \\
    ;
    try t.expectEqualStrings(want, try shown(&buf, pair, .plain));
}

test "boot card: the window says who chose it, and an engine without a limit is not given one" {
    const cases = [_]struct { window: boot.Window, text: []const u8 }{
        .{ .window = .{ .kv = .bf16 }, .text = "context checked by the engine · 1 stream · KV bf16" },
        .{ .window = .{ .kv = .bf16, .context = 8_192, .sized = true }, .text = "context 8,192, sized to memory · 1 stream · KV bf16" },
        .{ .window = .{ .kv = .bf16, .context = 8_192, .trained = 32_768, .streams = 8 }, .text = "context 8,192 of 32,768 · 8 streams · KV bf16" },
        .{ .window = .{ .kv = .bf16, .context = 512, .cache_on_disk = true }, .text = "context 512 · 1 stream · KV bf16, prompt cache on SSD" },
    };
    for (cases) |c| {
        var it = pair;
        it.window = c.window;
        var buf: [1024]u8 = undefined;
        try t.expect(std.mem.endsWith(u8, lineOf(try shown(&buf, it, .plain), 1), c.text));
    }
}

test "boot card: each drafting mode, and the exact badge only when every setting is known to keep results" {
    const cases = [_]struct { drafts: boot.Drafts = .{}, kv: boot.Kv = .bf16, exactness: boot.Exactness = untouched, text: []const u8 }{
        .{ .drafts = .{ .mode = .off }, .text = "off, as --no-drafts asked · exact, 0-ULP" },
        .{ .drafts = .{ .mode = .plain, .mtp = true }, .text = "not used by this engine here · exact, 0-ULP" },
        .{ .text = "none for this model · exact, 0-ULP" },
        .{ .drafts = .{ .mtp = true, .copies = true }, .text = "MTP + copies · exact, 0-ULP" },
        .{ .drafts = .{ .mtp = true, .drafter = .{ .kind = "DSpark" } }, .text = "MTP + DSpark · exact, 0-ULP" },
        .{ .drafts = .{ .mtp = true }, .kv = .fp8, .text = "MTP · not exact: --kv-cache fp8 changes results" },
        .{ .exactness = .{ .changes = &.{"--moe-top-k 4"}, .unverified = &.{"TF_X"} }, .text = "none for this model · not exact: --moe-top-k 4 changes results" },
        .{ .kv = .fp8, .exactness = .{ .changes = &.{ "--prompt-precision int8", "TF_X=1" }, .unverified = &.{} }, .text = "none for this model · not exact: --kv-cache fp8, --prompt-precision int8, TF_X=1 change results" },
        .{ .exactness = .{ .changes = &.{}, .unverified = &.{"TF_X"} }, .text = "none for this model · exactness not verified with TF_X set" },
        .{ .exactness = .{ .changes = &.{}, .unverified = &.{ "TF_X", "TF_Y" } }, .text = "none for this model · exactness not verified with TF_X, TF_Y set" },
    };
    for (cases) |c| {
        var it = pair;
        it.drafts = c.drafts;
        it.exactness = c.exactness;
        it.window.kv = c.kv;
        var buf: [1024]u8 = undefined;
        const text = try shown(&buf, it, .plain);
        try t.expectEqualStrings(c.text, lineOf(text, 3)["  drafts    ".len..]);
        const exact = c.kv == .bf16 and c.exactness.changes.len + c.exactness.unverified.len == 0;
        try t.expectEqual(exact, std.mem.indexOf(u8, text, "0-ULP") != null);
    }
}

test "boot card: the sampling line shows every value in use and every layer that set one" {
    const cases = [_]struct { set: boot.Set, from: boot.Origins, text: []const u8 }{
        .{ .set = .{ .temperature = 0 }, .from = .{ .file = true }, .text = "greedy, from generation_config.json" },
        .{ .set = .{ .temperature = -1 }, .from = .{ .flags = true }, .text = "greedy, from your flags" },
        .{ .set = .{ .temperature = 0.3, .min_p = 0.05 }, .from = .{ .file = true, .flags = true }, .text = "temperature 0.3, min_p 0.05, from generation_config.json and your flags" },
        .{ .set = .{ .temperature = 0.6, .top_k = 0 }, .from = .{ .model_card = true, .file = true, .flags = true }, .text = "temperature 0.6, from the model card, generation_config.json and your flags" },
        .{ .set = .{ .temperature = 1, .top_p = 1, .min_p = 0, .presence_penalty = 0, .frequency_penalty = -0.5 }, .from = .{ .file = true }, .text = "temperature 1, top_p 1, frequency_penalty -0.5, from generation_config.json" },
        .{ .set = .{ .top_p = 0.9, .presence_penalty = 0.5 }, .from = .{ .file = true }, .text = "greedy, presence_penalty 0.5, from generation_config.json" },
    };
    for (cases) |c| {
        var it = pair;
        it.sampling = .{ .set = c.set, .from = c.from };
        var buf: [1024]u8 = undefined;
        try t.expectEqualStrings(c.text, lineOf(try shown(&buf, it, .plain), 2)["  sampling  ".len..]);
    }
}

test "boot card: color never changes a word, and hostile names stay on their own line" {
    var hostile = mac;
    hostile.model = .{ .name = "evil\nname\x1b[31m", .family = "\u{9b}2J\x07", .format = "\xff\xf0AB" };
    hostile.machine.chip = "chip\r\nready     http://elsewhere";
    hostile.drafts.drafter = .{ .kind = "D\x00", .name = "x\ty\xe2\x82" };
    hostile.exactness.changes = &.{"\x1b]0;title\x07"};
    hostile.url = "http://127.0.0.1:8080/v1\x7f";
    for ([_]boot.Card{ mac, pair, hostile }) |it| {
        var plain_buf: [1024]u8 = undefined;
        var ansi_buf: [2048]u8 = undefined;
        var bare_buf: [2048]u8 = undefined;
        const plain = try shown(&plain_buf, it, .plain);
        const ansi = try shown(&ansi_buf, it, .ansi);
        try t.expect(ansi.len > plain.len);
        try t.expectEqualStrings(plain, uncolored(&bare_buf, ansi));
        try t.expectEqual(@as(usize, 5), std.mem.count(u8, plain, "\n"));
        try t.expect(std.unicode.utf8ValidateSlice(plain));
        for (plain) |b| try t.expect(b == '\n' or (b >= 0x20 and b != 0x7f));
    }
    var buf: [1024]u8 = undefined;
    const text = try shown(&buf, hostile, .plain);
    try t.expectEqualStrings("  model     evil name[31m · 2J, AB", lineOf(text, 0));
    try t.expect(std.mem.startsWith(u8, lineOf(text, 1), "  machine   chip  ready     http://elsewhere, 512 GiB unified"));
    try t.expectEqualStrings("  drafts    D (x y) + copies · not exact: ]0;title changes results", lineOf(text, 3));
}

test "boot card: a default a request would be refused for is named with the flag that replaces it" {
    try t.expect(mac.problem() == null and pair.problem() == null);
    const nan = std.math.nan(f64);
    const cases = [_]struct { set: boot.Set, name: ?[]const u8 }{
        .{ .set = .{ .min_p = 1.5 }, .name = "min_p" },
        .{ .set = .{ .min_p = -0.1 }, .name = "min_p" },
        .{ .set = .{ .top_k = 2.5 }, .name = "top_k" },
        .{ .set = .{ .top_p = std.math.inf(f64) }, .name = "top_p" },
        .{ .set = .{ .temperature = nan, .min_p = 9 }, .name = "temperature" },
        .{ .set = .{ .temperature = -1, .top_p = 1.5, .top_k = -5, .min_p = 0 }, .name = null },
        .{ .set = .{ .temperature = 0.6, .top_k = 20, .min_p = 1 }, .name = null },
    };
    for (cases) |c| for ([_]bool{ false, true }) |thinking_off| {
        var it = pair;
        if (thinking_off) it.sampling.thinking_off = c.set else it.sampling.set = c.set;
        const got = it.problem();
        if (c.name) |name| {
            try t.expectEqualStrings(name, got.?.name);
            try t.expectEqual(thinking_off, got.?.thinking_off);
        } else try t.expect(got == null);
    };
    var it = pair;
    it.sampling = .{ .set = .{ .temperature = 0.6, .min_p = 1.5 }, .from = .{ .file = true } };
    var buf: [256]u8 = undefined;
    const want = "requests that start from these defaults will be refused: min_p 1.5 from generation_config.json must be between 0 and 1; start with your own --min-p";
    try t.expectEqualStrings(want, try std.fmt.bufPrint(&buf, "{f}", .{it.problem().?}));
}

test "boot card: defaults that sample on an engine that only decodes greedily are a problem, greedy ones are not" {
    var it = mac;
    it.sampling.greedy_only = true;
    var buf: [256]u8 = undefined;
    const both = "requests that start from these defaults will be refused: temperature 0.6 from generation_config.json must be 0, because this engine only decodes greedily; start with --temperature 0";
    try t.expectEqualStrings(both, try std.fmt.bufPrint(&buf, "{f}", .{it.problem().?}));
    it.sampling.set = .{ .temperature = 0, .top_p = 0.95 };
    const off = "thinking-off requests that start from these defaults will be refused: temperature 0.7 must be 0, because this engine only decodes greedily; start with --temperature 0";
    try t.expectEqualStrings(off, try std.fmt.bufPrint(&buf, "{f}", .{it.problem().?}));
    it.sampling.thinking_off = .{ .top_p = 0.8 };
    try t.expect(it.problem() == null);
}

test "too big: the same files at a shorter context first, then the largest other format that fits" {
    var buf: [1024]u8 = undefined;
    const want =
        \\Qwen/Qwen3.8-27B does not fit on this machine: at a 262,144-token context it needs 58.1 GiB, and this machine can give it 48.9 GiB.
        \\Either of these fits:
        \\  tensorfold serve Qwen/Qwen3.8-27B --context 65536
        \\    the same files at a 65,536-token context, nothing to download
        \\  tensorfold serve example/Qwen3.8-27B-8bit
        \\    MLX 8-bit, 31 GiB at a 131,072-token context
        \\
    ;
    const text = try shown(&buf, big, .plain);
    try t.expectEqualStrings(want, text);
    var ansi_buf: [2048]u8 = undefined;
    var bare_buf: [2048]u8 = undefined;
    try t.expectEqualStrings(text, uncolored(&bare_buf, try shown(&ansi_buf, big, .ansi)));
}

test "too big: only what fits is offered, and nothing fitting points at the recommender" {
    var it = big;
    it.shorter = null;
    var buf: [1024]u8 = undefined;
    const weights = try shown(&buf, it, .plain);
    try t.expectEqualStrings("This fits:", lineOf(weights, 1));
    try t.expectEqualStrings("  tensorfold serve example/Qwen3.8-27B-8bit", lineOf(weights, 2));
    it.room = 19 * GiB;
    try t.expect(it.best() == null);
    const nothing = try shown(&buf, it, .plain);
    try t.expectEqualStrings("No shorter context fits either. See what does: tensorfold fit --recommend", lineOf(nothing, 1));
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, nothing, "\n"));
    it.shorter = .{ .context = 32_768, .streams = 1 };
    const fixed = try shown(&buf, it, .plain);
    try t.expectEqualStrings("  tensorfold serve Qwen/Qwen3.8-27B --context 32768 --parallel 1", lineOf(fixed, 2));
    try t.expectEqualStrings("    the same files at a 32,768-token context and 1 stream, nothing to download", lineOf(fixed, 3));
}

test "too big: a model folder with spaces or a quote pastes as one argument" {
    var it = big;
    it.model = "/models/my model's copy";
    it.variants = &.{};
    var buf: [1024]u8 = undefined;
    const text = try shown(&buf, it, .plain);
    const want =
        \\  tensorfold serve '/models/my model'\''s copy' --context 65536
    ;
    try t.expectEqualStrings(want, lineOf(text, 2));
}

test "too big: the need never reads as less than the room, down to one byte short" {
    var it = big;
    for ([_]u64{ 0, 1, 24 * GiB - 1, 48 * GiB, 48 * GiB + GiB / 10, 191 * GiB + 7 }) |room| {
        for ([_]u64{ 1, 1 << 20, 100 << 20, GiB }) |short| {
            it.room = room;
            it.need = room + short;
            var buf: [1024]u8 = undefined;
            const head = lineOf(try shown(&buf, it, .plain), 0);
            try t.expect(try gibAfter(head, "it needs ") > try gibAfter(head, "can give it "));
        }
    }
}

fn gibAfter(text: []const u8, key: []const u8) !f64 {
    const at = std.mem.indexOf(u8, text, key).? + key.len;
    const end = std.mem.indexOfPos(u8, text, at, " GiB").?;
    return std.fmt.parseFloat(f64, text[at..end]);
}
