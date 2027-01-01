//! Optional runtime dependencies: one diagnostic and discovery description per feature.
const std = @import("std");
const builtin = @import("builtin");
const mac = builtin.os.tag == .macos;
const win = builtin.os.tag == .windows;
pub const video_library = @import("video_library.zig");
pub const hip_blas = @import("hip_blas_library.zig");
const grammar_library = @import("grammar_library.zig");

pub const Id = enum { cublaslt, cublas, rocblas, hipblaslt, miopen, aotriton, nccl, verbs, video, jpeg, webp, pdfium, grammar, rccl, mcdma_rpc, mcdma_fabric, mp3lame, opus, fdkaac, textnorm };
pub const Failure = error{ CublasLtUnavailable, CublasUnavailable, RocblasUnavailable, HipblasltUnavailable, MiopenUnavailable, AotritonUnavailable, NcclUnavailable, VerbsUnavailable, VideoLibraryUnavailable, JpegLibraryUnavailable, WebpLibraryUnavailable, PdfiumLibraryUnavailable, GrammarLibraryUnavailable, RcclUnavailable, McdmaRpcUnavailable, McdmaFabricUnavailable, Mp3LibraryUnavailable, OpusLibraryUnavailable, AacLibraryUnavailable, TextNormLibraryUnavailable };
pub const Spec = struct {
    id: Id,
    name: []const u8,
    names: []const []const u8,
    feature: []const u8,
    install: []const u8,
    message: []const u8,
    failure: Failure,
    env: ?[*:0]const u8 = null,
    local: bool = false,
};

fn item(comptime id: Id, comptime name: []const u8, comptime names: []const []const u8, comptime feature: []const u8, comptime install: []const u8, comptime failure: Failure, comptime env: ?[*:0]const u8, comptime local: bool) Spec {
    return .{ .id = id, .name = name, .names = names, .feature = feature, .install = install, .message = names[0] ++ " is required for " ++ feature ++ "; " ++ install, .failure = failure, .env = env, .local = local };
}

const loader_path = if (win) "add its directory to PATH" else "on Linux, add its directory to LD_LIBRARY_PATH";
const blas_loader_path = if (win) "set HIP_PATH or ROCM_PATH to the SDK root, or " ++ loader_path else loader_path;

pub const all = [_]Spec{
    item(.cublaslt, "cuBLASLt", if (win) &.{"cublasLt64_13.dll"} else &.{ "libcublasLt.so.13", "libcublasLt.so" }, "CUDA vision towers (--vision) and CUDA cuBLASLt projections", "install the NVIDIA CUDA 13 cuBLAS runtime; " ++ loader_path ++ "; a driver-only host does not include it", error.CublasLtUnavailable, null, false),
    item(.cublas, "cuBLAS", if (win) &.{"cublas64_13.dll"} else &.{ "libcublas.so.13", "libcublas.so" }, "Drama CUDA prompt and codec GEMMs", "install the NVIDIA CUDA 13 cuBLAS runtime; " ++ loader_path ++ "", error.CublasUnavailable, null, false),
    item(.rocblas, "rocBLAS", if (win) &.{"rocblas.dll"} else &.{ "librocblas.so.5", "librocblas.so", "/opt/rocm/lib/librocblas.so" }, "HIP BF16 dense projections and image towers", "install the rocBLAS runtime matching the ROCm installation; " ++ blas_loader_path, error.RocblasUnavailable, null, false),
    item(.hipblaslt, "hipBLASLt", if (win) &.{"hipblaslt.dll"} else &.{ "libhipblaslt.so.1", "libhipblaslt.so" }, "HIP BF16 projections with a fixed decode algorithm", "install the hipBLASLt runtime matching the ROCm installation; " ++ blas_loader_path, error.HipblasltUnavailable, null, false),
    item(.miopen, "MIOpen", if (win) &.{"MIOpen.dll"} else &.{ "libMIOpen.so.1", "libMIOpen.so", "/opt/rocm/lib/libMIOpen.so.1" }, "HIP BF16 image convolutions", "install the MIOpen runtime matching the ROCm installation; " ++ loader_path, error.MiopenUnavailable, null, false),
    item(.aotriton, "AOTriton", &.{"libaotriton_v2.so.0.11.1"}, "HIP BF16 flash attention", "install AOTriton 0.11.1 with its matching aotriton.images directory and set TENSORFOLD_AOTRITON to its library", error.AotritonUnavailable, "TENSORFOLD_AOTRITON", false),
    item(.nccl, "NCCL", if (win) &.{"nccl.dll"} else &.{"libnccl.so.2"}, "CUDA ranks (including the GLM pair)", "install the NVIDIA NCCL 2 runtime compatible with CUDA 13; " ++ loader_path ++ "", error.NcclUnavailable, null, false),
    item(.verbs, "RDMA verbs", if (mac) &.{"/usr/lib/librdma.dylib"} else &.{"libibverbs.so.1"}, "RoCE/RDMA gathers", if (mac) "use a macOS installation with its RDMA runtime" else "install rdma-core's libibverbs runtime and the provider for the network adapter", error.VerbsUnavailable, null, false),
    item(.video, "TensorFold video", if (mac) &.{"libtfvideo.dylib"} else if (win) &.{"tfvideo.dll"} else &.{video_library.soname}, "video inputs (--vision)", "build the optional zig build video -Dffmpeg=PREFIX runtime against FFmpeg 9.0.2 and place it in lib beside the server; see packaging/RUNTIME.md", error.VideoLibraryUnavailable, null, true),
    item(.jpeg, "libjpeg-turbo", if (mac) &.{"libturbojpeg.0.dylib"} else if (win) &.{"turbojpeg.dll"} else &.{"libturbojpeg.so.0"}, "JPEG inputs (--vision)", "install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path", error.JpegLibraryUnavailable, "TENSORFOLD_LIBTURBOJPEG", true),
    item(.webp, "libwebp", if (mac) &.{"libwebpdecoder.3.dylib"} else &.{"libwebpdecoder.so.3"}, "WebP inputs (--vision)", "install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path", error.WebpLibraryUnavailable, "TENSORFOLD_LIBWEBP", true),
    item(.pdfium, "PDFium", if (mac) &.{"libpdfium.dylib"} else if (win) &.{"pdfium.dll"} else &.{"libpdfium.so"}, "PDF inputs (--vision --vision-pdf)", "install PDFium (chromium/7725) in lib/ beside the server or set TENSORFOLD_LIBPDFIUM to its file", error.PdfiumLibraryUnavailable, "TENSORFOLD_LIBPDFIUM", true),
    item(.grammar, "TensorFold grammar", if (mac) &.{"libtfgrammar.dylib"} else if (win) &.{"tfgrammar.dll"} else &.{"libtfgrammar.so"}, "structured output and required tool calls (HTTP 400 when missing)", "restore the matching release archive's lib/ directory or run zig build grammar -Dxgrammar=DIR; prepare DIR with " ++ grammar_library.clone, error.GrammarLibraryUnavailable, null, true),
    item(.rccl, "RCCL", if (win) &.{"rccl.dll"} else &.{ "librccl.so.1", "librccl.so", "/opt/rocm/lib/librccl.so.1" }, "HIP tensor-parallel ranks", "install the RCCL runtime matching the ROCm installation; " ++ loader_path ++ "", error.RcclUnavailable, null, false),
    item(.mcdma_rpc, "MCDMA RPC", if (mac) &.{"libmcdma-rpc.dylib"} else &.{"libmcdma-rpc.so"}, "MCDMA mailbox and Metal speed-up communication", "build and install MCDMA's RPC helper and set MCDMA_RPC_LIBRARY to its file", error.McdmaRpcUnavailable, "MCDMA_RPC_LIBRARY", false),
    item(.mcdma_fabric, "MCDMA fabric", if (mac) &.{"libmcdma-fabric.dylib"} else &.{"libmcdma-fabric.so"}, "MCDMA peer fabric", "build MCDMA's fabric helper and name its inspected absolute path in the peer settings", error.McdmaFabricUnavailable, null, false),
    item(.mp3lame, "LAME", if (mac) &.{"libmp3lame.0.dylib"} else if (win) &.{"libmp3lame-0.dll"} else &.{"libmp3lame.so.0"}, "MP3 speech replies (response_format mp3)", "install LAME 3.100 (libmp3lame) and set TENSORFOLD_LIBMP3LAME to its file, or put it on the loader path", error.Mp3LibraryUnavailable, "TENSORFOLD_LIBMP3LAME", true),
    item(.opus, "libopus", if (mac) &.{"libopus.0.dylib"} else if (win) &.{"libopus-0.dll"} else &.{"libopus.so.0"}, "Opus speech replies (response_format opus)", "install libopus 1.x and set TENSORFOLD_LIBOPUS to its file, or put it on the loader path", error.OpusLibraryUnavailable, "TENSORFOLD_LIBOPUS", true),
    item(.fdkaac, "FDK AAC", if (mac) &.{"libfdk-aac.2.dylib"} else if (win) &.{"libfdk-aac-2.dll"} else &.{"libfdk-aac.so.2"}, "AAC speech replies (response_format aac)", "install FDK AAC 2.0 (libfdk-aac) and set TENSORFOLD_LIBFDKAAC to its file, or put it on the loader path", error.AacLibraryUnavailable, "TENSORFOLD_LIBFDKAAC", true),
    item(.textnorm, "zyphra-textnorm", if (mac) &.{"libzyphra_textnorm.dylib"} else if (win) &.{"zyphra_textnorm.dll"} else &.{"libzyphra_textnorm.so"}, "ZONOS3 text normalization (text_normalization)", "build zyphra-textnorm 0.2.0 with its capi feature as a cdylib (docs/recipes/zonos3-mini.md) and set TENSORFOLD_LIBZYPHRA_TEXTNORM to its file, or put it in lib/ beside the TensorFold installation", error.TextNormLibraryUnavailable, "TENSORFOLD_LIBZYPHRA_TEXTNORM", true),
};

pub fn spec(id: Id) Spec {
    return all[@backingInt(id)];
}

pub fn explain(err: anyerror) ?[]const u8 {
    for (all) |s| if (err == s.failure) return s.message;
    return null;
}

pub fn unavailable(id: Id) Failure {
    const s = spec(id);
    warn(id);
    return s.failure;
}

threadlocal var boundary_reports = false;

pub const Boundary = struct {
    previous: bool,
    pub fn deinit(b: Boundary) void {
        boundary_reports = b.previous;
    }
};

/// The native caller renders the returned refusal; direct users still get the dependency warning.
pub fn atBoundary() Boundary {
    const previous = boundary_reports;
    boundary_reports = true;
    return .{ .previous = previous };
}

pub fn warn(id: Id) void {
    if (boundary_reports) return;
    std.log.warn("{s}", .{spec(id).message});
}

/// Report one missing startup dependency using the same candidates and warning as its runtime refusal.
pub fn warnMissing(id: Id, a: std.mem.Allocator, io: std.Io, comptime Sys: type) void {
    const exe = std.process.executableDirPathAlloc(io, a) catch null;
    defer if (exe) |p| a.free(p);
    if (!found(spec(id), a, Sys, exe)) warn(id);
}

/// The RPC runtime and discovery share these absolute defaults, after a nonempty MCDMA_RPC_LIBRARY.
pub fn rpcPaths(comptime os: std.Target.Os.Tag) []const [:0]const u8 {
    return if (os == .macos) &.{"/usr/local/lib/libmcdma-rpc.dylib"} else &.{ "/usr/local/lib/libmcdma-rpc.so", "/usr/lib/libmcdma-rpc.so" };
}

pub const Status = struct {
    name: []const u8,
    feature: []const u8,
    soname: []const u8,
    found: bool,
    install: []const u8,
    usable: ?bool = null,
    problem: ?[]const u8 = null,
};

/// Loader discovery, including Windows HIP BLAS exports; device support and feature configuration remain unchecked.
pub fn probe(a: std.mem.Allocator, io: std.Io, comptime Sys: type) ![]Status {
    const out = try a.alloc(Status, all.len);
    errdefer a.free(out);
    const exe = std.process.executableDirPathAlloc(io, a) catch null;
    defer if (exe) |p| a.free(p);
    for (all, out) |s, *row| row.* = .{ .name = s.name, .feature = s.feature, .soname = s.names[0], .found = found(s, a, Sys, exe), .install = s.install };
    return out;
}

fn openOne(s: Spec, comptime Sys: type, path: []const u8) ?@typeInfo(@typeInfo(@TypeOf(Sys.DynLib.open)).@"fn".return_type.?).error_union.payload {
    const is_win = if (@hasDecl(Sys, "windows")) Sys.windows else win;
    if (is_win and s.id == .pdfium and @hasDecl(Sys.DynLib, "openRestricted")) return Sys.DynLib.openRestricted(path) catch null;
    return Sys.DynLib.open(path) catch null;
}

pub fn open(s: Spec, a: std.mem.Allocator, comptime Sys: type, exe: ?[]const u8) ?@typeInfo(@typeInfo(@TypeOf(Sys.DynLib.open)).@"fn".return_type.?).error_union.payload {
    if (builtin.os.tag == .linux and s.id == .video) return video_library.open(a, Sys, exe);
    if (win and @hasDecl(Sys, "hipSdkRoots")) switch (s.id) {
        .rocblas => return (hip_blas.open(Sys, hip_blas.Rocblas(?*anyopaque), s.names) catch return null).lib,
        .hipblaslt => return (hip_blas.open(Sys, hip_blas.Hipblaslt(?*anyopaque), s.names) catch return null).lib,
        else => {},
    };
    if (s.env) |name| if (Sys.getenv(name)) |value| {
        if (value.len == 0 and s.id != .mcdma_rpc) return null;
        if (value.len > 0) return openOne(s, Sys, value);
    };
    if (s.local) if (exe) |dir| for (s.names) |name| {
        for ([_][]const []const u8{ &.{ dir, "..", "lib", name }, &.{ dir, name } }) |parts| {
            const path = std.fs.path.join(a, parts) catch continue;
            defer a.free(path);
            if (openOne(s, Sys, path)) |dl| return dl;
        }
    };
    if (s.id == .pdfium) return null;
    if (mac and (s.id == .jpeg or s.id == .webp or s.id == .mp3lame or s.id == .opus or s.id == .fdkaac)) {
        const package = switch (s.id) {
            .jpeg => "jpeg-turbo",
            .webp => "webp",
            .mp3lame => "lame",
            .opus => "opus",
            else => "fdk-aac",
        };
        for ([_][]const u8{ "/opt/homebrew/opt", "/usr/local/opt" }) |root| {
            const path = std.fs.path.join(a, &.{ root, package, "lib", s.names[0] }) catch continue;
            defer a.free(path);
            if (Sys.DynLib.open(path)) |dl| return dl else |_| {}
        }
    }
    if (s.id == .mcdma_rpc) {
        for (rpcPaths(builtin.os.tag)) |path| if (Sys.DynLib.open(path)) |dl| return dl else |_| {};
        return null;
    }
    for (s.names) |name| if (Sys.DynLib.open(name)) |dl| return dl else |_| {};
    return null;
}

pub fn found(s: Spec, a: std.mem.Allocator, comptime Sys: type, exe: ?[]const u8) bool {
    // Constructors may register process or thread exit handlers: keep every found loader reference until exit.
    return open(s, a, Sys, exe) != null;
}
