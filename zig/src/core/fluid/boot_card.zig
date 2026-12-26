//! The five startup lines of `tensorfold serve MODEL`, and the plain answer when the model does not fit.
const std = @import("std");
const Writer = std.Io.Writer;

pub const GiB: u64 = 1 << 30;

/// `ansi` colors a terminal and `plain` suits pipes and tests; both write the same words.
pub const Style = enum { plain, ansi };

/// The name requests use, then what the checkpoint itself says it is.
pub const Model = struct { name: []const u8, family: []const u8 = "", format: []const u8 = "" };

/// `memory` is what a model loads into: a Mac's unified memory, or every GPU's own added together.
pub const Machine = struct { chip: []const u8, memory: u64 = 0, unified: bool = false, gpus: u32 = 1 };

/// `fp8` is the precision-altering cache, so a card with it never shows the exact badge.
pub const Kv = enum { bf16, fp8 };

pub const Window = struct {
    kv: Kv, // no default, as in `Exactness`
    context: u32 = 0, // 0: the engine checks prompts itself
    trained: u32 = 0, // the checkpoint's own window; 0: it names none
    sized: bool = false, // the engine chose the window to fit this machine
    streams: u32 = 1,
    cache: u64 = 0, // the prompt cache's bytes in memory
    cache_on_disk: bool = false,
};

/// Sampling defaults as the server merged them; null fields were set by no layer.
pub const Set = struct {
    temperature: ?f64 = null,
    top_p: ?f64 = null,
    top_k: ?f64 = null,
    min_p: ?f64 = null,
    presence_penalty: ?f64 = null,
    frequency_penalty: ?f64 = null,

    /// `greedy` (no temperature above 0, as the server reads it) or what it samples with; penalties act on either.
    pub fn format(s: Set, w: *Writer) Writer.Error!void {
        const t = s.temperature orelse 0;
        if (t > 0) {
            try w.print("temperature {d}", .{t});
            if (s.top_p) |p| try w.print(", top_p {d}", .{p});
            if (s.top_k) |k| if (k > 0) try w.print(", top_k {d}", .{k});
            if (s.min_p) |p| if (p > 0) try w.print(", min_p {d}", .{p});
        } else try w.writeAll("greedy");
        if (s.presence_penalty) |p| if (p != 0) try w.print(", presence_penalty {d}", .{p});
        if (s.frequency_penalty) |p| if (p != 0) try w.print(", frequency_penalty {d}", .{p});
    }
};

/// The layers that set at least one default, lowest first; a flag replaces the file, and the file the model card.
pub const Origins = packed struct(u3) {
    model_card: bool = false,
    file: bool = false, // generation_config.json
    flags: bool = false,

    pub fn any(o: Origins) bool {
        return @as(u3, @bitCast(o)) != 0;
    }

    pub fn format(o: Origins, w: *Writer) Writer.Error!void {
        const names = [_]struct { bool, []const u8 }{
            .{ o.model_card, "the model card" },
            .{ o.file, "generation_config.json" },
            .{ o.flags, "your flags" },
        };
        var left: u32 = 0;
        for (names) |n| left += @intFromBool(n[0]);
        for (names) |n| if (n[0]) {
            left -= 1;
            try w.print("{s}{s}", .{ n[1], if (left == 0) "" else if (left == 1) " and " else ", " });
        };
    }
};

/// `from` names the layers behind `set`; `thinking_off` is what thinking-off chats start from instead.
pub const Sampling = struct {
    set: Set = .{},
    from: Origins = .{},
    thinking_off: ?Set = null,
    greedy_only: bool = false, // the engine refuses every request that samples
};

pub const Drafter = struct { kind: []const u8, name: []const u8 = "" };

pub const Drafts = struct {
    mode: enum { on, off, plain } = .on, // off: --no-drafts; plain: this engine decodes plain here
    mtp: bool = false,
    copies: bool = false,
    drafter: ?Drafter = null,
};

/// What the exact badge rests on. Nothing here has a default: a fact left out must never earn the badge.
pub const Exactness = struct {
    changes: []const []const u8, // each setting in effect that changes results, besides an FP8 KV cache
    unverified: []const []const u8, // each other setting in effect that is not known to leave them alone
};

/// A default the server refuses: every request that starts from its set fails until a flag replaces it.
pub const Problem = struct {
    name: []const u8,
    value: f64,
    rule: []const u8,
    fix: []const u8,
    from: Origins = .{},
    thinking_off: bool = false,

    pub fn format(p: Problem, w: *Writer) Writer.Error!void {
        const who = if (p.thinking_off) "thinking-off requests" else "requests";
        try w.print("{s} that start from these defaults will be refused: {s} {d}", .{ who, p.name, p.value });
        if (p.from.any()) try w.print(" from {f}", .{p.from});
        try w.print(" must be {s}; start with {s}", .{ p.rule, p.fix });
    }
};

/// What `serve` settled on without being told; `write` shows it once the server listens.
pub const Card = struct {
    model: Model,
    machine: Machine,
    window: Window,
    sampling: Sampling = .{},
    drafts: Drafts = .{},
    exactness: Exactness,
    url: []const u8,
    loaded_ms: u64 = 0,

    /// Always five lines in this order; names from files and flags are cleaned, so none can add a line or a color.
    pub fn write(c: Card, w: *Writer, style: Style) Writer.Error!void {
        try c.modelLine(w, style);
        try c.machineLine(w, style);
        try c.samplingLine(w, style);
        try c.draftsLine(w, style);
        try c.readyLine(w, style);
    }

    /// The first default the server's own checks refuse, in either sampling set; null when it takes them all.
    pub fn problem(c: Card) ?Problem {
        const s = c.sampling;
        for ([_]?Set{ s.set, s.thinking_off }, [_]bool{ false, true }) |maybe, off| if (maybe) |set| {
            const from: Origins = if (off) .{} else s.from;
            inline for (comptime std.enums.values(Field)) |f| if (@field(set, @tagName(f))) |v| if (!f.accepts(v)) {
                return .{ .name = @tagName(f), .value = v, .rule = f.rule(), .fix = f.fix(), .from = from, .thinking_off = off };
            };
            const t = set.temperature orelse 0;
            if (s.greedy_only and t > 0) {
                const rule = "0, because this engine only decodes greedily";
                return .{ .name = "temperature", .value = t, .rule = rule, .fix = "--temperature 0", .from = from, .thinking_off = off };
            }
        };
        return null;
    }

    fn modelLine(c: Card, w: *Writer, style: Style) Writer.Error!void {
        var l = try Line.open(w, style, "model");
        try l.next();
        try paint(w, style, .bold, "{f}", .{clean(c.model.name)});
        const both = c.model.family.len > 0 and c.model.format.len > 0;
        if (c.model.family.len + c.model.format.len > 0) {
            try l.next();
            try w.print("{f}{s}{f}", .{ clean(c.model.family), if (both) ", " else "", clean(c.model.format) });
        }
        try l.close();
    }

    fn machineLine(c: Card, w: *Writer, style: Style) Writer.Error!void {
        const m = c.machine;
        const v = c.window;
        var l = try Line.open(w, style, "machine");
        try l.next();
        if (m.gpus > 1) try w.print("{d} x ", .{m.gpus});
        try w.print("{f}", .{clean(if (m.chip.len > 0) m.chip else "this machine")});
        if (m.memory > 0) try w.print(", {f}{s}", .{ Gib{ .bytes = m.memory }, if (m.unified) " unified" else "" });
        try l.next();
        if (v.context == 0) {
            try w.writeAll("context checked by the engine");
        } else {
            const cut = v.trained > v.context;
            try w.print("context {f}", .{Count{ .n = v.context }});
            if (cut) try w.print(" of {f}", .{Count{ .n = v.trained }});
            if (v.sized and (cut or v.trained == 0)) try w.writeAll(", sized to memory");
        }
        try l.next();
        try w.print("{d} stream{s}", .{ v.streams, if (v.streams == 1) "" else "s" });
        try l.next();
        try w.print("KV {s}", .{@tagName(v.kv)});
        if (v.cache > 0) {
            try w.print(", {f} prompt cache{s}", .{ Gib{ .bytes = v.cache }, if (v.cache_on_disk) " + SSD" else "" });
        } else if (v.cache_on_disk) try w.writeAll(", prompt cache on SSD");
        try l.close();
    }

    fn samplingLine(c: Card, w: *Writer, style: Style) Writer.Error!void {
        const s = c.sampling;
        var l = try Line.open(w, style, "sampling");
        try l.next();
        try w.print("{f}", .{s.set});
        if (s.from.any()) try w.print(", from {f}", .{s.from}) else if (s.set.temperature == null) try w.writeAll(": no defaults are set");
        if (s.thinking_off) |t| {
            try l.next();
            try w.print("thinking off: {f}", .{t});
        }
        try l.close();
    }

    fn draftsLine(c: Card, w: *Writer, style: Style) Writer.Error!void {
        const d = c.drafts;
        var l = try Line.open(w, style, "drafts");
        try l.next();
        switch (d.mode) {
            .off => try w.writeAll("off, as --no-drafts asked"),
            .plain => try w.writeAll("not used by this engine here"),
            .on => {
                const head = d.mtp or d.drafter != null;
                if (d.mtp) try w.writeAll("MTP");
                if (d.drafter) |x| {
                    if (d.mtp) try w.writeAll(" + ");
                    try w.print("{f}", .{clean(x.kind)});
                    if (x.name.len > 0) try w.print(" ({f})", .{clean(x.name)});
                }
                if (d.copies) try w.writeAll(if (head) " + copies" else "copies only");
                if (!head and !d.copies) try w.writeAll("none for this model");
            },
        }
        try l.next();
        try c.badge(w, style);
        try l.close();
    }

    /// Exact only when every setting in effect is known to leave results alone; otherwise it names the others.
    fn badge(c: Card, w: *Writer, style: Style) Writer.Error!void {
        const fp8 = c.window.kv == .fp8;
        const e = c.exactness;
        if (fp8 or e.changes.len > 0) {
            try paint(w, style, .warn, "not exact", .{});
            try w.writeAll(if (!fp8) ": " else if (e.changes.len > 0) ": --kv-cache fp8, " else ": --kv-cache fp8");
            try list(w, e.changes);
            return w.writeAll(if (e.changes.len + @intFromBool(fp8) > 1) " change results" else " changes results");
        }
        if (e.unverified.len == 0) return paint(w, style, .good, "exact, 0-ULP", .{});
        try paint(w, style, .warn, "exactness not verified", .{});
        try w.writeAll(" with ");
        try list(w, e.unverified);
        try w.writeAll(" set");
    }

    fn readyLine(c: Card, w: *Writer, style: Style) Writer.Error!void {
        var l = try Line.open(w, style, "ready");
        try l.next();
        try paint(w, style, .bold, "{f}", .{clean(c.url)});
        if (c.loaded_ms > 0) {
            const tenths = (c.loaded_ms + 50) / 100;
            try l.next();
            try w.print("loaded in {d}.{d} s", .{ tenths / 10, tenths % 10 });
        }
        try l.close();
    }
};

/// The same model in another format, with what the fit contract says it needs at `context`.
pub const Variant = struct { repo: []const u8, format: []const u8, need: u64, context: u32 };

/// A shorter window of the same files that fits; `streams` only when --parallel was named and must drop too.
pub const Shorter = struct { context: u32, streams: ?u32 = null };

/// A load the fit contract refused for device memory; every byte count and window here is one it priced.
pub const TooBig = struct {
    model: []const u8, // as typed after `serve`
    context: u32,
    need: u64,
    room: u64,
    shorter: ?Shorter = null,
    variants: []const Variant = &.{},

    /// The largest other format that fits, which gives up the least; null when none does.
    pub fn best(t: TooBig) ?Variant {
        var out: ?Variant = null;
        for (t.variants) |v| {
            if (v.need > t.room or std.ascii.eqlIgnoreCase(v.repo, t.model)) continue;
            if (out == null or v.need > out.?.need) out = v;
        }
        return out;
    }

    /// What it needs against what it may have, then each command that fits, ready to paste.
    pub fn write(t: TooBig, w: *Writer, style: Style) Writer.Error!void {
        const need: Gib = .{ .bytes = t.need, .up = true };
        const room: Gib = .{ .bytes = t.room };
        try w.print("{f} does not fit on this machine", .{clean(t.model)});
        try w.print(": at a {f}-token context it needs {f}, and this machine can give it {f}.\n", .{ Count{ .n = t.context }, need, room });
        const other = t.best();
        if (t.shorter == null and other == null)
            return w.writeAll("No shorter context fits either. See what does: tensorfold fit --recommend\n");
        try w.writeAll(if (t.shorter != null and other != null) "Either of these fits:\n" else "This fits:\n");
        if (t.shorter) |s| {
            try w.writeAll("  ");
            try paint(w, style, .bold, "tensorfold serve {f} --context {d}", .{ Arg{ .text = t.model }, s.context });
            if (s.streams) |n| try paint(w, style, .bold, " --parallel {d}", .{n});
            try w.print("\n    the same files at a {f}-token context", .{Count{ .n = s.context }});
            if (s.streams) |n| try w.print(" and {d} stream{s}", .{ n, if (n == 1) "" else "s" });
            try w.writeAll(", nothing to download\n");
        }
        if (other) |v| {
            try w.writeAll("  ");
            try paint(w, style, .bold, "tensorfold serve {f}", .{Arg{ .text = v.repo }});
            const smaller: Gib = .{ .bytes = v.need, .up = true };
            try w.print("\n    {f}, {f} at a {f}-token context\n", .{ clean(v.format), smaller, Count{ .n = v.context } });
        }
    }
};

/// Defaults that can reach a request unchecked, and the rule it then applies; penalties are checked when read.
const Field = enum {
    temperature,
    top_p,
    top_k,
    min_p,

    fn accepts(f: Field, v: f64) bool {
        return std.math.isFinite(v) and switch (f) {
            .temperature, .top_p => true,
            .top_k => v == @trunc(v),
            .min_p => v >= 0 and v <= 1,
        };
    }

    fn rule(f: Field) []const u8 {
        return switch (f) {
            .temperature, .top_p => "a finite number",
            .top_k => "a whole number",
            .min_p => "between 0 and 1",
        };
    }

    fn fix(f: Field) []const u8 {
        return switch (f) {
            .temperature => "your own --temperature",
            .top_p => "your own --top-p",
            .top_k => "your own --top-k",
            .min_p => "your own --min-p",
        };
    }
};

const Ink = enum { dim, bold, good, warn };

fn paint(w: *Writer, style: Style, ink: Ink, comptime fmt: []const u8, args: anytype) Writer.Error!void {
    const code: []const u8 = if (style == .plain) "" else switch (ink) {
        .dim => "\x1b[2m",
        .bold => "\x1b[1m",
        .good => "\x1b[32m",
        .warn => "\x1b[33m",
    };
    try w.writeAll(code);
    try w.print(fmt, args);
    if (code.len > 0) try w.writeAll("\x1b[0m");
}

/// Names on one line, a comma between each.
fn list(w: *Writer, names: []const []const u8) Writer.Error!void {
    for (names, 0..) |name, i| try w.print("{s}{f}", .{ if (i > 0) ", " else "", clean(name) });
}

/// One card line: a dim label in a fixed column, then its parts with a dot between them.
const Line = struct {
    w: *Writer,
    style: Style,
    started: bool = false,

    fn open(w: *Writer, style: Style, label: []const u8) Writer.Error!Line {
        try w.writeAll("  ");
        try paint(w, style, .dim, "{s:<10}", .{label});
        return .{ .w = w, .style = style };
    }

    fn next(l: *Line) Writer.Error!void {
        if (l.started) try paint(l.w, l.style, .dim, " \u{b7} ", .{});
        l.started = true;
    }

    fn close(l: Line) Writer.Error!void {
        try l.w.writeByte('\n');
    }
};

/// A count with thousands separators, as in 262,144.
const Count = struct {
    n: u64,

    pub fn format(c: Count, w: *Writer) Writer.Error!void {
        var buf: [20]u8 = undefined;
        const digits = std.fmt.bufPrint(&buf, "{d}", .{c.n}) catch unreachable;
        for (digits, 0..) |d, i| {
            if (i > 0 and (digits.len - i) % 3 == 0) try w.writeByte(',');
            try w.writeByte(d);
        }
    }
};

/// Bytes in GiB to a tenth: a need rounds up and room rounds down, so a load that lacks memory always reads so.
const Gib = struct {
    bytes: u64,
    up: bool = false,

    pub fn format(g: Gib, w: *Writer) Writer.Error!void {
        const scaled = @as(u128, g.bytes) * 10;
        const tenths = if (g.up) (scaled + GiB - 1) / GiB else scaled / GiB;
        try w.print("{d}", .{tenths / 10});
        if (tenths % 10 != 0) try w.print(".{d}", .{tenths % 10});
        try w.writeAll(" GiB");
    }
};

/// The next character of `text` that is safe to show: a break or tab becomes a space, controls and bad UTF-8 go.
fn printable(text: []const u8, at: *usize) ?[]const u8 {
    while (at.* < text.len) {
        const from = at.*;
        const len = std.unicode.utf8ByteSequenceLength(text[from]) catch {
            at.* = from + 1;
            continue;
        };
        if (from + len > text.len) {
            at.* = from + 1;
            continue;
        }
        const bytes = text[from .. from + len];
        const code = std.unicode.utf8Decode(bytes) catch {
            at.* = from + 1;
            continue;
        };
        at.* = from + len;
        switch (code) {
            '\t', '\n', '\r' => return " ",
            0...0x08, 0x0b, 0x0c, 0x0e...0x1f, 0x7f...0x9f => {},
            else => return bytes,
        }
    }
    return null;
}

fn clean(text: []const u8) Clean {
    return .{ .text = text };
}

const Clean = struct {
    text: []const u8,

    pub fn format(c: Clean, w: *Writer) Writer.Error!void {
        var at: usize = 0;
        while (printable(c.text, &at)) |bytes| try w.writeAll(bytes);
    }
};

/// One argument of a pasted sh command, in single quotes unless every byte is plain.
const Arg = struct {
    text: []const u8,

    pub fn format(a: Arg, w: *Writer) Writer.Error!void {
        const plain = for (a.text) |b| {
            if (!std.ascii.isAlphanumeric(b) and std.mem.indexOfScalar(u8, "-_./:@+", b) == null) break false;
        } else a.text.len > 0;
        if (plain) return w.writeAll(a.text);
        try w.writeByte('\'');
        var at: usize = 0;
        while (printable(a.text, &at)) |bytes| try w.writeAll(if (bytes[0] == '\'') "'\\''" else bytes);
        try w.writeByte('\'');
    }
};

test {
    _ = @import("boot_card_test.zig");
}
