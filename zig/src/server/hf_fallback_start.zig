//! Run the opt-in bridge only after the native family dispatch reports an unsupported architecture.
const std = @import("std");
const bridge = @import("checkpoint_cli").hf_fallback;
const cli = @import("cli.zig");

pub fn start(init: std.process.Init, args: cli.Args, dir: []const u8, model_type: []const u8, native_supported: bool) !?u8 {
    const a = init.arena.allocator();
    switch (bridge.decide(model_type, native_supported, bridge.enabled(args.hf_fallback.enabled, init.environ_map.get("TF_HF_FALLBACK")))) {
        .passthrough => return null,
        .disabled => return refuse(try bridge.disabledMessage(a, model_type)),
        .handoff => {},
    }
    const raw_key = init.environ_map.get("TENSORFOLD_API_KEY") orelse "";
    if (args.api_key.len > 0 or raw_key.len > 0 or
        (args.require_api_key and args.api_key_file == null))
        return refuse("Hugging Face fallback authentication requires --api-key-file; raw API keys are never forwarded");
    if (bridge.distributed(args.tp, args.rank, init.environ_map))
        return refuse("Hugging Face fallback requires --tp 1, --rank 0 and no stage or distributed rank/world environment settings");
    if (args.unix_socket != null or args.listen_fd != null or args.confidential or args.execution_witness)
        return refuse("Hugging Face fallback does not support socket inheritance, confidential mode or execution witnesses");
    const python = try bridge.resolvePython(a, init.io, init.environ_map.get("TF_HF_FALLBACK_PYTHON"), init.environ_map.get("PATH")) orelse
        return refuse("Hugging Face fallback needs python3 in PATH or TF_HF_FALLBACK_PYTHON pointing to a Python executable");
    const self_dir = std.process.executableDirPathAlloc(init.io, a) catch null;
    const script = try bridge.resolveScript(a, init.io, self_dir, ".") orelse
        return refuse("Hugging Face fallback needs tools/hf_fallback/server.py beside the executable's root or in the repository root");
    const argv = try bridge.buildArgv(a, python, script, .{
        .model = dir,
        .host = args.host,
        .port = args.port,
        .device = args.hf_fallback.device,
        .cache_dir = args.hf_fallback.cache_dir,
        .api_key_file = args.api_key_file,
    });
    return bridge.exec(init.io, argv, init.environ_map) catch |err|
        refuse(try std.fmt.allocPrint(a, "could not start Hugging Face fallback ({s})", .{@errorName(err)}));
}

fn refuse(message: []const u8) u8 {
    std.debug.print("tensorfold: {s}\n", .{message});
    return 2;
}
