//! CLI handler for `tensorfold image <build|inspect|verify>`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const pack = @import("image_pack.zig");

pub const usage =
    \\usage: tensorfold image build <model_dir|file.gguf> -o <out.tfimage> [--sign-key <key>] [--name <name>] [--family <family>] [--json]
    \\       tensorfold image inspect <file.tfimage> [--json]
    \\       tensorfold image verify <file.tfimage> [--pubkey <key>] [--json]
    \\
;

pub fn run(
    a: Allocator,
    gpa: Allocator,
    io: Io,
    out: *Io.Writer,
    err: *Io.Writer,
    _: *const std.process.Environ.Map,
    args: []const []const u8,
) !u8 {
    if (args.len == 0) {
        try err.writeAll(usage);
        return 2;
    }
    const sub = args[0];
    if (isHelp(sub)) {
        try out.writeAll(usage);
        return 0;
    }
    if (std.mem.eql(u8, sub, "build")) return runBuild(a, gpa, io, out, err, args[1..]);
    if (std.mem.eql(u8, sub, "inspect")) return runInspect(a, gpa, io, out, err, args[1..]);
    if (std.mem.eql(u8, sub, "verify")) return runVerify(a, gpa, io, out, err, args[1..]);
    try err.print("tensorfold image: unknown subcommand '{s}'\n{s}", .{ sub, usage });
    return 2;
}

fn runBuild(a: Allocator, gpa: Allocator, io: Io, out: *Io.Writer, err: *Io.Writer, args: []const []const u8) !u8 {
    var input_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var opts: pack.BuildOptions = .{};
    var json_out = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) {
            try out.writeAll(usage);
            return 0;
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--out")) {
            out_path = nextVal(args, &i) orelse return badFlag(err, "missing path after -o/--out");
        } else if (std.mem.startsWith(u8, arg, "--out=")) {
            out_path = arg["--out=".len..];
        } else if (std.mem.eql(u8, arg, "--sign-key")) {
            opts.sign_key_path = nextVal(args, &i) orelse return badFlag(err, "missing key path after --sign-key");
        } else if (std.mem.startsWith(u8, arg, "--sign-key=")) {
            opts.sign_key_path = arg["--sign-key=".len..];
        } else if (std.mem.eql(u8, arg, "--name")) {
            opts.name = nextVal(args, &i) orelse return badFlag(err, "missing value after --name");
        } else if (std.mem.startsWith(u8, arg, "--name=")) {
            opts.name = arg["--name=".len..];
        } else if (std.mem.eql(u8, arg, "--family")) {
            opts.family = nextVal(args, &i) orelse return badFlag(err, "missing value after --family");
        } else if (std.mem.startsWith(u8, arg, "--family=")) {
            opts.family = arg["--family=".len..];
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            try err.print("tensorfold image build: unknown flag '{s}'\n{s}", .{ arg, usage });
            return 2;
        } else if (input_path == null) {
            input_path = arg;
        } else {
            try err.print("tensorfold image build: unexpected argument '{s}'\n{s}", .{ arg, usage });
            return 2;
        }
    }
    const src = input_path orelse return badFlag(err, "requires <model_dir|file.gguf>");
    const dst = out_path orelse return badFlag(err, "requires -o <out.tfimage>");

    var problem: []const u8 = "";
    const summary = (try pack.buildAndVerify(gpa, a, io, src, dst, opts, &problem)) orelse {
        return failResult(a, out, err, "build", dst, json_out, problem);
    };
    if (json_out) {
        try writeSummaryJson(a, out, "build", true, dst, summary);
    } else {
        try writeSummaryText(out, "built", dst, summary, false);
    }
    return 0;
}

fn runInspect(a: Allocator, gpa: Allocator, io: Io, out: *Io.Writer, err: *Io.Writer, args: []const []const u8) !u8 {
    var path: ?[]const u8 = null;
    var json_out = false;

    for (args) |arg| {
        if (isHelp(arg)) {
            try out.writeAll(usage);
            return 0;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            try err.print("tensorfold image inspect: unknown flag '{s}'\n{s}", .{ arg, usage });
            return 2;
        } else if (path == null) {
            path = arg;
        } else {
            try err.print("tensorfold image inspect: unexpected argument '{s}'\n{s}", .{ arg, usage });
            return 2;
        }
    }
    const target = path orelse return badFlag(err, "inspect requires <file.tfimage>");

    var problem: []const u8 = "";
    const summary = (try pack.inspectImage(gpa, a, io, target, &problem)) orelse {
        return failResult(a, out, err, "inspect", target, json_out, problem);
    };
    if (json_out) {
        try writeSummaryJson(a, out, "inspect", true, target, summary);
    } else {
        try writeSummaryText(out, "inspect", target, summary, true);
    }
    return 0;
}

fn runVerify(a: Allocator, gpa: Allocator, io: Io, out: *Io.Writer, err: *Io.Writer, args: []const []const u8) !u8 {
    var path: ?[]const u8 = null;
    var pubkey: ?[]const u8 = null;
    var json_out = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) {
            try out.writeAll(usage);
            return 0;
        } else if (std.mem.eql(u8, arg, "--pubkey")) {
            pubkey = nextVal(args, &i) orelse return badFlag(err, "missing key after --pubkey");
        } else if (std.mem.startsWith(u8, arg, "--pubkey=")) {
            pubkey = arg["--pubkey=".len..];
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            try err.print("tensorfold image verify: unknown flag '{s}'\n{s}", .{ arg, usage });
            return 2;
        } else if (path == null) {
            path = arg;
        } else {
            try err.print("tensorfold image verify: unexpected argument '{s}'\n{s}", .{ arg, usage });
            return 2;
        }
    }
    const target = path orelse return badFlag(err, "verify requires <file.tfimage>");

    var problem: []const u8 = "";
    const summary = (try pack.verifyImage(gpa, a, io, target, pubkey, &problem)) orelse {
        return failResult(a, out, err, "verify", target, json_out, problem);
    };
    if (json_out) {
        try writeSummaryJson(a, out, "verify", true, target, summary);
    } else {
        try writeSummaryText(out, "verified", target, summary, false);
    }
    return 0;
}

fn writeSummaryText(out: *Io.Writer, verb: []const u8, path: []const u8, s: pack.Summary, list_sections: bool) !void {
    try out.print("image {s}: {s}\n", .{ verb, path });
    try out.print("  image_id: {s}\n", .{s.image_id});
    try out.print("  model:    {s} (family: {s})\n", .{ s.model_name, s.model_family });
    if (s.model_revision.len > 0) try out.print("  revision: {s}\n", .{s.model_revision});
    try out.print("  engine:   {s}\n", .{s.engine});
    try out.print("  size:     {d} bytes ({d} weights bytes, {d} sections, {d} leaves)\n", .{
        s.file_bytes,
        s.weights_bytes,
        s.section_count,
        s.leaf_count,
    });
    if (s.signer) |pk| {
        try out.print("  signer:   ed25519:{s}\n", .{pk});
    } else {
        try out.writeAll("  signer:   unsigned\n");
    }
    if (list_sections) {
        try out.writeAll("  sections:\n");
        for (s.sections) |sec| {
            try out.print("    - {s} [{s}] {s} ({d} bytes, {d} leaves)\n", .{
                sec.kind,
                sec.target,
                sec.name,
                sec.bytes,
                sec.leaves,
            });
        }
    }
}

fn writeSummaryJson(
    a: Allocator,
    out: *Io.Writer,
    action: []const u8,
    verified_payloads: bool,
    path: []const u8,
    s: pack.Summary,
) !void {
    const JsonModel = struct { name: []const u8, revision: []const u8, family: []const u8 };
    const JsonOut = struct {
        action: []const u8,
        ok: bool,
        verified_payloads: bool,
        path: []const u8,
        image_id: []const u8,
        engine: []const u8,
        model: JsonModel,
        file_bytes: u64,
        weights_bytes: u64,
        section_count: usize,
        leaf_count: u64,
        signed: bool,
        signer: ?[]const u8,
        targets: []const []const u8,
        sections: []const pack.SectionSummary,
    };
    const payload = try std.json.Stringify.valueAlloc(a, JsonOut{
        .action = action,
        .ok = true,
        .verified_payloads = verified_payloads and !std.mem.eql(u8, action, "inspect"),
        .path = path,
        .image_id = &s.image_id,
        .engine = s.engine,
        .model = .{ .name = s.model_name, .revision = s.model_revision, .family = s.model_family },
        .file_bytes = s.file_bytes,
        .weights_bytes = s.weights_bytes,
        .section_count = s.section_count,
        .leaf_count = s.leaf_count,
        .signed = s.signed,
        .signer = if (s.signer) |*pk| pk[0..] else null,
        .targets = s.targets,
        .sections = s.sections,
    }, .{});
    try out.writeAll(payload);
    try out.writeByte('\n');
}

fn failResult(
    a: Allocator,
    out: *Io.Writer,
    err: *Io.Writer,
    action: []const u8,
    path: []const u8,
    json_out: bool,
    problem: []const u8,
) !u8 {
    if (json_out) {
        const JsonErr = struct { action: []const u8, ok: bool, path: []const u8, @"error": []const u8 };
        const payload = try std.json.Stringify.valueAlloc(a, JsonErr{
            .action = action,
            .ok = false,
            .path = path,
            .@"error" = problem,
        }, .{});
        try out.writeAll(payload);
        try out.writeByte('\n');
    }
    try err.print("tensorfold image {s}: {s}\n", .{ action, problem });
    return 1;
}

fn badFlag(err: *Io.Writer, msg: []const u8) !u8 {
    try err.print("tensorfold image: {s}\n{s}", .{ msg, usage });
    return 2;
}

fn nextVal(args: []const []const u8, idx: *usize) ?[]const u8 {
    if (idx.* + 1 >= args.len) return null;
    idx.* += 1;
    return args[idx.*];
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "help");
}
