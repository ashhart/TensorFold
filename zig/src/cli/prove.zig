//! `tensorfold prove`: sign verify seals into Ed25519 parity receipts (SHA-256 Merkle leaves) and check them.

const std = @import("std");
const builtin = @import("builtin");
pub const receipt = @import("prove_receipt.zig");
pub const json = @import("prove_json.zig");
const Allocator = std.mem.Allocator;
const Ed25519 = receipt.Ed25519;

pub const max_file_bytes: usize = 4 << 20;

pub const usage =
    \\usage: tensorfold prove keygen --out KEY
    \\       tensorfold prove sign --key KEY --seal [LABEL=]SEAL.json... [--prev RECEIPT.json] [--out RECEIPT.json]
    \\       tensorfold prove verify RECEIPT.json [--pubkey HEX] [--require AXIS[,AXIS]] [--require-concurrency N] [--json]
    \\
    \\Seals come from `tensorfold verify --out`; each is checked before it enters the receipt. Every run's digests
    \\become a SHA-256 Merkle leaf; claims pair runs that must hold the same bits: repeat, speculation (plain vs
    \\drafted), resumed, concurrency (C=1 vs C=N) and backend (each later seal against the first, same prompt).
    \\PROVEN needs every claim's token and logit digests equal, and every seal a PASS. The receipt is signed with
    \\Ed25519 (deterministic, RFC 8032) over its canonical digest; --prev chains it to an earlier receipt.
    \\verify recomputes leaves, Merkle root, claims, verdict and digest, then the signature; --pubkey pins the
    \\signer. Exit 0: verified and PROVEN with every requirement met; 1: not; 2: usage.
    \\AXIS: repeat, speculation, resumed, concurrency, backend
    \\
;

pub const Command = union(enum) {
    help,
    keygen: []const u8,
    sign: Sign,
    verify: Verify,
};

pub const Sign = struct {
    key: []const u8,
    seals: []const []const u8,
    prev: ?[]const u8 = null,
    out: ?[]const u8 = null,
};

pub const Verify = struct {
    path: []const u8,
    pubkey: ?[]const u8 = null,
    axes: []const receipt.Axis = &.{},
    concurrency: ?u32 = null,
    json: bool = false,
};

fn value(args: []const []const u8, i: *usize) ?[]const u8 {
    if (i.* + 1 >= args.len) return null;
    i.* += 1;
    return args[i.*];
}

/// Parses argv after `prove`; null on any unknown flag, missing value or missing required argument.
pub fn parseArgs(a: Allocator, args: []const []const u8) Allocator.Error!?Command {
    if (args.len == 0) return null;
    const sub = args[0];
    if (std.mem.eql(u8, sub, "--help") or std.mem.eql(u8, sub, "-h") or std.mem.eql(u8, sub, "help")) return .help;
    var i: usize = 1;
    if (std.mem.eql(u8, sub, "keygen")) {
        var out: ?[]const u8 = null;
        while (i < args.len) : (i += 1) {
            if (!std.mem.eql(u8, args[i], "--out")) return null;
            out = value(args, &i) orelse return null;
        }
        return .{ .keygen = out orelse return null };
    }
    if (std.mem.eql(u8, sub, "sign")) {
        var s: Sign = .{ .key = "", .seals = &.{} };
        var seals: std.ArrayList([]const u8) = .empty;
        var key: ?[]const u8 = null;
        while (i < args.len) : (i += 1) {
            const f = args[i];
            const v = value(args, &i) orelse return null;
            if (std.mem.eql(u8, f, "--key")) {
                key = v;
            } else if (std.mem.eql(u8, f, "--seal")) {
                try seals.append(a, v);
            } else if (std.mem.eql(u8, f, "--prev")) {
                s.prev = v;
            } else if (std.mem.eql(u8, f, "--out")) {
                s.out = v;
            } else return null;
        }
        s.key = key orelse return null;
        if (seals.items.len == 0) return null;
        s.seals = try seals.toOwnedSlice(a);
        return .{ .sign = s };
    }
    if (std.mem.eql(u8, sub, "verify")) {
        var v: Verify = .{ .path = "" };
        var path: ?[]const u8 = null;
        while (i < args.len) : (i += 1) {
            const f = args[i];
            if (std.mem.eql(u8, f, "--json")) {
                v.json = true;
            } else if (std.mem.eql(u8, f, "--pubkey")) {
                v.pubkey = value(args, &i) orelse return null;
            } else if (std.mem.eql(u8, f, "--require-concurrency")) {
                const n = std.fmt.parseInt(u32, value(args, &i) orelse return null, 10) catch return null;
                if (n < 2) return null;
                v.concurrency = n;
            } else if (std.mem.eql(u8, f, "--require")) {
                var axes: std.ArrayList(receipt.Axis) = .empty;
                var it = std.mem.splitScalar(u8, value(args, &i) orelse return null, ',');
                while (it.next()) |t| try axes.append(a, receipt.Axis.parse(t) orelse return null);
                v.axes = try axes.toOwnedSlice(a);
            } else if (std.mem.startsWith(u8, f, "-") or path != null) {
                return null;
            } else path = f;
        }
        v.path = path orelse return null;
        return .{ .verify = v };
    }
    return null;
}

/// Reads an Ed25519 key file: the 32-byte seed as 64 lowercase hex characters, then an optional newline.
pub fn readKey(io: std.Io, path: []const u8) !Ed25519.KeyPair {
    var buf: [80]u8 = undefined;
    defer std.crypto.secureZero(u8, &buf);
    const raw = try std.Io.Dir.cwd().readFile(io, path, &buf);
    const text = std.mem.trimEnd(u8, raw, "\r\n");
    var seed = receipt.parseHex(text) orelse return error.BadKeyFile;
    defer std.crypto.secureZero(u8, &seed);
    return Ed25519.KeyPair.generateDeterministic(seed);
}

fn keygen(io: std.Io, out: *std.Io.Writer, err_w: *std.Io.Writer, path: []const u8) !u8 {
    var seed: [Ed25519.KeyPair.seed_length]u8 = undefined;
    defer std.crypto.secureZero(u8, &seed);
    try io.randomSecure(&seed);
    const kp = try Ed25519.KeyPair.generateDeterministic(seed);
    var text: [2 * Ed25519.KeyPair.seed_length + 1]u8 = undefined;
    defer std.crypto.secureZero(u8, &text);
    text[0 .. text.len - 1].* = std.fmt.bytesToHex(seed, .lower);
    text[text.len - 1] = '\n';
    const perms: std.Io.File.Permissions = if (comptime builtin.os.tag == .windows) .default_file else .fromMode(0o600);
    var file = std.Io.Dir.cwd().createFile(io, path, .{ .exclusive = true, .permissions = perms }) catch |e| {
        try err_w.print("tensorfold prove: cannot create key file '{s}' (an existing file is never overwritten): {s}\n", .{ path, @errorName(e) });
        return 1;
    };
    defer file.close(io);
    try file.writeStreamingAll(io, &text);
    try out.print("public key {s}\n", .{std.fmt.bytesToHex(kp.public_key.toBytes(), .lower)});
    return 0;
}

fn readAll(a: Allocator, io: std.Io, err_w: *std.Io.Writer, path: []const u8) !?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_file_bytes)) catch |e| {
        try err_w.print("tensorfold prove: cannot read '{s}': {s}\n", .{ path, @errorName(e) });
        return null;
    };
}

/// Splits `LABEL=PATH`; a bare path takes its file name as the label.
pub fn splitSeal(arg: []const u8) struct { label: []const u8, path: []const u8 } {
    if (std.mem.indexOfScalar(u8, arg, '=')) |eq| if (eq > 0) return .{ .label = arg[0..eq], .path = arg[eq + 1 ..] };
    return .{ .label = std.fs.path.basename(arg), .path = arg };
}

fn sign(a: Allocator, io: std.Io, out: *std.Io.Writer, err_w: *std.Io.Writer, s: Sign) !u8 {
    const inputs = try a.alloc(receipt.SealInput, s.seals.len);
    for (s.seals, inputs) |arg, *in| {
        const sp = splitSeal(arg);
        const raw = try readAll(a, io, err_w, sp.path) orelse return 1;
        var why: []const u8 = "not a tensorfold verify seal";
        in.* = .{ .label = sp.label, .receipt = json.readSeal(a, raw, &why) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                try err_w.print("tensorfold prove: seal '{s}' refused: {s}\n", .{ sp.path, why });
                return 1;
            },
        } };
    }
    var prev = receipt.genesis;
    if (s.prev) |p| {
        const raw = try readAll(a, io, err_w, p) orelse return 1;
        const earlier = json.decode(a, raw) catch {
            try err_w.print("tensorfold prove: --prev '{s}' is not a prove receipt\n", .{p});
            return 1;
        };
        const problem = try receipt.check(a, earlier, .{});
        if (problem != .none and problem != .not_proven) {
            try err_w.print("tensorfold prove: --prev '{s}' does not verify: {s}\n", .{ p, problem.detail() });
            return 1;
        }
        prev = earlier.receipt_sha256;
    }
    const kp = readKey(io, s.key) catch |e| {
        try err_w.print("tensorfold prove: cannot read key '{s}': {s}\n", .{ s.key, @errorName(e) });
        return 1;
    };
    const r = receipt.build(a, inputs, prev, kp) catch |e| {
        const why = switch (e) {
            error.DuplicateLabel => "two seals share a label: name them LABEL=PATH",
            error.SourcesDisagree => "seals differ in prompt or max_tokens: backends can only be compared on the same request",
            error.NoEvidence => "no enabled check in any seal",
            error.BadLeaves => "a seal lists a check twice",
            error.BadSealDigest => "a seal digest is not 64 lowercase hex characters",
            else => @errorName(e),
        };
        try err_w.print("tensorfold prove: cannot build receipt: {s}\n", .{why});
        return 1;
    };
    const encoded = try json.encode(a, r);
    if (s.out) |path| {
        std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = try std.fmt.allocPrint(a, "{s}\n", .{encoded}) }) catch |e| {
            try err_w.print("tensorfold prove: cannot write receipt '{s}': {s}\n", .{ path, @errorName(e) });
            return 1;
        };
        try summary(out, r);
    } else try out.print("{s}\n", .{encoded});
    return if (r.verdict == .PROVEN) 0 else 1;
}

/// One line per claim, then the verdict, receipt digest and signer; `r` was built or decoded, so its indices hold.
pub fn summary(out: *std.Io.Writer, r: receipt.Receipt) !void {
    for (r.claims) |c| {
        const l = r.leaves[c.left];
        const rt = r.leaves[c.right];
        try out.print("{s:<11} {s} C={d}{s} vs {s} C={d}{s}: {s}\n", .{
            @tagName(c.axis),           r.sources[l.source].label, l.concurrency,                      if (l.drafted) " drafted" else "",
            r.sources[rt.source].label, rt.concurrency,            if (rt.drafted) " drafted" else "", @tagName(c.status),
        });
    }
    try out.print("verdict {s}  receipt {s}\nsigner  {s}\n", .{
        @tagName(r.verdict),
        std.fmt.bytesToHex(r.receipt_sha256, .lower),
        std.fmt.bytesToHex(r.public_key, .lower),
    });
}

fn verify(a: Allocator, io: std.Io, out: *std.Io.Writer, err_w: *std.Io.Writer, v: Verify) !u8 {
    var policy: receipt.Policy = .{ .axes = v.axes, .concurrency = v.concurrency };
    if (v.pubkey) |p| {
        policy.pin = receipt.parseHex(p) orelse {
            try err_w.writeAll("tensorfold prove: --pubkey takes the signer's 64-character lowercase hex key\n");
            return 2;
        };
    }
    const raw = try readAll(a, io, err_w, v.path) orelse return 1;
    const r = json.decode(a, raw) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadReceipt => {
            try err_w.print("tensorfold prove: '{s}' is not a prove receipt (strict schema, lowercase hex)\n", .{v.path});
            return 1;
        },
    };
    const problem = try receipt.check(a, r, policy);
    if (v.json) {
        const Out = struct { ok: bool, problem: []const u8, detail: []const u8, verdict: []const u8, receipt_sha256: []const u8, signer: []const u8, pinned: bool };
        const digest = std.fmt.bytesToHex(r.receipt_sha256, .lower);
        const signer = std.fmt.bytesToHex(r.public_key, .lower);
        const encoded = try std.json.Stringify.valueAlloc(a, Out{
            .ok = problem == .none,
            .problem = @tagName(problem),
            .detail = problem.detail(),
            .verdict = @tagName(r.verdict),
            .receipt_sha256 = &digest,
            .signer = &signer,
            .pinned = policy.pin != null,
        }, .{});
        try out.print("{s}\n", .{encoded});
    } else {
        // claims are printed only once the signature and any pin hold: until then anyone could have written them
        switch (problem) {
            .none, .not_proven, .axis_missing, .concurrency_missing => try summary(out, r),
            else => {},
        }
        try out.print("{s}: {s}{s}\n", .{
            if (problem == .none) "OK" else "FAIL",
            problem.detail(),
            if (problem == .none and policy.pin == null) " (signer not pinned: pass --pubkey to name who signed)" else "",
        });
    }
    return if (problem == .none) 0 else 1;
}

/// CLI entrypoint for `tensorfold prove`.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, err_w: *std.Io.Writer, args: []const []const u8) !u8 {
    const cmd = try parseArgs(a, args) orelse {
        try err_w.writeAll(usage);
        return 2;
    };
    return switch (cmd) {
        .help => {
            try out.writeAll(usage);
            return 0;
        },
        .keygen => |path| keygen(io, out, err_w, path),
        .sign => |s| sign(a, io, out, err_w, s),
        .verify => |v| verify(a, io, out, err_w, v),
    };
}
