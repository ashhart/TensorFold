//! Read-only std.Io.VTable wiring for iOS POSIX handlers and unsupported-operation stubs.
const std = @import("std");
const Io = std.Io;
const Dir = Io.Dir;
const File = Io.File;
const ops = @import("ios_io.zig");

fn noopCrash(_: ?*anyopaque) void {}
fn noopRecancel(_: ?*anyopaque) void {}
fn swapCancel(_: ?*anyopaque, new: Io.CancelProtection) Io.CancelProtection {
    return new;
}
fn checkCancel(_: ?*anyopaque) Io.Cancelable!void {}
fn noopAwait(_: ?*anyopaque, _: *Io.AnyFuture, _: []u8, _: std.mem.Alignment) void {}
fn noopGroupAwait(_: ?*anyopaque, _: *Io.Group, _: *anyopaque) Io.Cancelable!void {}
fn noopGroupCancel(_: ?*anyopaque, _: *Io.Group, _: *anyopaque) void {}
fn noopFutexWait(_: ?*anyopaque, _: *const u32, _: u32, _: Io.Timeout) Io.Cancelable!void {}
fn noopFutexWaitU(_: ?*anyopaque, _: *const u32, _: u32) void {}
fn noopFutexWake(_: ?*anyopaque, _: *const u32, _: u32) void {}
fn noopBatchAwait(_: ?*anyopaque, _: *Io.Batch) Io.Cancelable!void {}
fn noopBatchAwaitC(_: ?*anyopaque, _: *Io.Batch, _: Io.Timeout) Io.Batch.AwaitConcurrentError!void {}
fn noopBatchCancel(_: ?*anyopaque, _: *Io.Batch) void {}
fn concurrentUnavail(_: ?*anyopaque, _: usize, _: std.mem.Alignment, _: []const u8, _: std.mem.Alignment, _: *const fn (*const anyopaque, *anyopaque) void) Io.ConcurrentError!*Io.AnyFuture {
    return error.ConcurrencyUnavailable;
}
fn groupConcurrentUnavail(_: ?*anyopaque, _: *Io.Group, _: []const u8, _: std.mem.Alignment, _: *const fn (*const anyopaque) void) Io.ConcurrentError!void {
    return error.ConcurrencyUnavailable;
}

pub const vtable: Io.VTable = .{
    .crashHandler = noopCrash,
    .async = ops.asyncEager,
    .concurrent = concurrentUnavail,
    .await = noopAwait,
    .cancel = noopAwait,
    .groupAsync = ops.groupAsyncEager,
    .groupConcurrent = groupConcurrentUnavail,
    .groupAwait = noopGroupAwait,
    .groupCancel = noopGroupCancel,
    .recancel = noopRecancel,
    .swapCancelProtection = swapCancel,
    .checkCancel = checkCancel,
    .futexWait = noopFutexWait,
    .futexWaitUncancelable = noopFutexWaitU,
    .futexWake = noopFutexWake,
    .operate = ops.operate,
    .batchAwaitAsync = noopBatchAwait,
    .batchAwaitConcurrent = noopBatchAwaitC,
    .batchCancel = noopBatchCancel,
    .dirCreateDir = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions) Dir.CreateDirError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirCreateDirPath = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions) Dir.CreateDirPathError!Dir.CreatePathStatus {
            return error.AccessDenied;
        }
    }.f,
    .dirCreateDirPathOpen = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions, _: Dir.OpenOptions) Dir.CreateDirPathOpenError!Dir {
            return error.AccessDenied;
        }
    }.f,
    .dirOpenDir = ops.dirOpenDir,
    .dirStat = ops.dirStat,
    .dirStatFile = ops.dirStatFile,
    .dirAccess = ops.dirAccess,
    .dirCreateFile = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.CreateFileOptions) File.OpenError!File {
            return error.AccessDenied;
        }
    }.f,
    .dirCreateFileAtomic = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.CreateFileAtomicOptions) Dir.CreateFileAtomicError!File.Atomic {
            return error.AccessDenied;
        }
    }.f,
    .dirOpenFile = ops.dirOpenFile,
    .dirClose = ops.dirClose,
    .dirRead = struct {
        fn f(_: ?*anyopaque, _: *Dir.Reader, _: []Dir.Entry) Dir.Reader.Error!usize {
            return 0;
        }
    }.f,
    .dirRealPath = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []u8) Dir.RealPathError!usize {
            return error.Unexpected;
        }
    }.f,
    .dirRealPathFile = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: []u8) Dir.RealPathFileError!usize {
            return error.Unexpected;
        }
    }.f,
    .dirDeleteFile = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8) Dir.DeleteFileError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirDeleteDir = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8) Dir.DeleteDirError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirRename = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8) Dir.RenameError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirRenamePreserve = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8) Dir.RenamePreserveError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirSymLink = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: []const u8, _: Dir.SymLinkFlags) Dir.SymLinkError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirReadLink = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: []u8) Dir.ReadLinkError!usize {
            return error.Unexpected;
        }
    }.f,
    .dirSetOwner = struct {
        fn f(_: ?*anyopaque, _: Dir, _: ?File.Uid, _: ?File.Gid) Dir.SetOwnerError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirSetFileOwner = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: ?File.Uid, _: ?File.Gid, _: Dir.SetFileOwnerOptions) Dir.SetFileOwnerError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirSetPermissions = struct {
        fn f(_: ?*anyopaque, _: Dir, _: Dir.Permissions) Dir.SetPermissionsError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirSetFilePermissions = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: File.Permissions, _: Dir.SetFilePermissionsOptions) Dir.SetFilePermissionsError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirSetTimestamps = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.SetTimestampsOptions) Dir.SetTimestampsError!void {
            return error.AccessDenied;
        }
    }.f,
    .dirHardLink = struct {
        fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8, _: Dir.HardLinkOptions) Dir.HardLinkError!void {
            return error.AccessDenied;
        }
    }.f,
    .fileStat = ops.fileStat,
    .fileLength = ops.fileLength,
    .fileClose = ops.fileClose,
    .fileWritePositional = struct {
        fn f(_: ?*anyopaque, _: File, _: []const u8, _: []const []const u8, _: usize, _: u64) File.WritePositionalError!usize {
            return error.AccessDenied;
        }
    }.f,
    .fileWriteFileStreaming = struct {
        fn f(_: ?*anyopaque, _: File, _: []const u8, _: *Io.File.Reader, _: Io.Limit) File.Writer.WriteFileError!usize {
            return error.AccessDenied;
        }
    }.f,
    .fileWriteFilePositional = struct {
        fn f(_: ?*anyopaque, _: File, _: []const u8, _: *Io.File.Reader, _: Io.Limit, _: u64) File.WritePositionalError!usize {
            return error.AccessDenied;
        }
    }.f,
    .fileReadPositional = ops.fileReadPositional,
    .fileSeekBy = ops.fileSeekBy,
    .fileSeekTo = ops.fileSeekTo,
    .fileSync = struct {
        fn f(_: ?*anyopaque, _: File) File.SyncError!void {}
    }.f,
    .fileIsTty = struct {
        fn f(_: ?*anyopaque, _: File) Io.Cancelable!bool {
            return false;
        }
    }.f,
    .fileEnableAnsiEscapeCodes = struct {
        fn f(_: ?*anyopaque, _: File) File.EnableAnsiEscapeCodesError!void {}
    }.f,
    .fileSupportsAnsiEscapeCodes = struct {
        fn f(_: ?*anyopaque, _: File) Io.Cancelable!bool {
            return false;
        }
    }.f,
    .fileSetLength = struct {
        fn f(_: ?*anyopaque, _: File, _: u64) File.SetLengthError!void {
            return error.AccessDenied;
        }
    }.f,
    .fileSetOwner = struct {
        fn f(_: ?*anyopaque, _: File, _: ?File.Uid, _: ?File.Gid) File.SetOwnerError!void {
            return error.AccessDenied;
        }
    }.f,
    .fileSetPermissions = struct {
        fn f(_: ?*anyopaque, _: File, _: File.Permissions) File.SetPermissionsError!void {
            return error.AccessDenied;
        }
    }.f,
    .fileSetTimestamps = struct {
        fn f(_: ?*anyopaque, _: File, _: File.SetTimestampsOptions) File.SetTimestampsError!void {
            return error.AccessDenied;
        }
    }.f,
    .fileLock = struct {
        fn f(_: ?*anyopaque, _: File, _: File.Lock) File.LockError!void {}
    }.f,
    .fileTryLock = struct {
        fn f(_: ?*anyopaque, _: File, _: File.Lock) File.LockError!bool {
            return true;
        }
    }.f,
    .fileUnlock = struct {
        fn f(_: ?*anyopaque, _: File) void {}
    }.f,
    .fileDowngradeLock = struct {
        fn f(_: ?*anyopaque, _: File) File.DowngradeLockError!void {}
    }.f,
    .fileRealPath = struct {
        fn f(_: ?*anyopaque, _: File, _: []u8) File.RealPathError!usize {
            return error.Unexpected;
        }
    }.f,
    .fileHardLink = struct {
        fn f(_: ?*anyopaque, _: File, _: Dir, _: []const u8, _: File.HardLinkOptions) File.HardLinkError!void {
            return error.AccessDenied;
        }
    }.f,
    .fileMemoryMapCreate = ops.fileMemoryMapCreate,
    .fileMemoryMapDestroy = ops.fileMemoryMapDestroy,
    .fileMemoryMapSetLength = struct {
        fn f(_: ?*anyopaque, _: *File.MemoryMap, _: usize) File.MemoryMap.SetLengthError!void {
            return error.Unexpected;
        }
    }.f,
    .fileMemoryMapRead = ops.fileMemoryMapRead,
    .fileMemoryMapWrite = ops.fileMemoryMapWrite,
    .processExecutableOpen = struct {
        fn f(_: ?*anyopaque, _: Dir.OpenFileOptions) std.process.OpenExecutableError!File {
            return error.AccessDenied;
        }
    }.f,
    .processExecutablePath = struct {
        fn f(_: ?*anyopaque, _: []u8) std.process.ExecutablePathError!usize {
            return error.Unexpected;
        }
    }.f,
    .lockStderr = struct {
        fn f(_: ?*anyopaque, _: ?Io.Terminal.Mode) Io.Cancelable!Io.LockedStderr {
            unreachable;
        }
    }.f,
    .tryLockStderr = struct {
        fn f(_: ?*anyopaque, _: ?Io.Terminal.Mode) Io.Cancelable!?Io.LockedStderr {
            return null;
        }
    }.f,
    .unlockStderr = struct {
        fn f(_: ?*anyopaque) void {}
    }.f,
    .processCurrentPath = struct {
        fn f(_: ?*anyopaque, _: []u8) std.process.CurrentPathError!usize {
            return error.Unexpected;
        }
    }.f,
    .processSetCurrentDir = struct {
        fn f(_: ?*anyopaque, _: Dir) std.process.SetCurrentDirError!void {
            return error.AccessDenied;
        }
    }.f,
    .processSetCurrentPath = struct {
        fn f(_: ?*anyopaque, _: []const u8) std.process.SetCurrentPathError!void {
            return error.AccessDenied;
        }
    }.f,
    .processReplace = struct {
        fn f(_: ?*anyopaque, _: std.process.ReplaceOptions) std.process.ReplaceError {
            return error.AccessDenied;
        }
    }.f,
    .processSpawn = struct {
        fn f(_: ?*anyopaque, _: std.process.SpawnOptions) std.process.SpawnError!std.process.Child {
            return error.AccessDenied;
        }
    }.f,
    .childWait = struct {
        fn f(_: ?*anyopaque, _: *std.process.Child) std.process.Child.WaitError!std.process.Child.Term {
            return error.Unexpected;
        }
    }.f,
    .childKill = struct {
        fn f(_: ?*anyopaque, _: *std.process.Child) void {}
    }.f,
    .progressParentFile = struct {
        fn f(_: ?*anyopaque) std.Progress.ParentFileError!File {
            return error.UnsupportedOperation;
        }
    }.f,
    .inheritParentDir = struct {
        fn f(_: ?*anyopaque, h: Dir.Handle) Io.InheritParentHandleError!Dir {
            return .{ .handle = h };
        }
    }.f,
    .inheritParentFile = struct {
        fn f(_: ?*anyopaque, h: File.Handle, fl: File.Flags) Io.InheritParentHandleError!File {
            return .{ .handle = h, .flags = fl };
        }
    }.f,
    .now = ops.nowFn,
    .clockResolution = struct {
        fn f(_: ?*anyopaque, _: Io.Clock) Io.Clock.ResolutionError!Io.Duration {
            return .{ .nanoseconds = 1 };
        }
    }.f,
    .sleep = ops.sleepFn,
    .random = ops.randomFn,
    .randomSecure = ops.randomSecureFn,
    .netListenIp = struct {
        fn f(_: ?*anyopaque, _: *const Io.net.IpAddress, _: Io.net.IpAddress.ListenOptions) Io.net.IpAddress.ListenError!Io.net.Socket {
            return error.Unexpected;
        }
    }.f,
    .netAccept = struct {
        fn f(_: ?*anyopaque, _: Io.net.Socket.Handle, _: Io.net.Server.AcceptOptions) Io.net.Server.AcceptError!Io.net.Socket {
            return error.Unexpected;
        }
    }.f,
    .netBindIp = struct {
        fn f(_: ?*anyopaque, _: *const Io.net.IpAddress, _: Io.net.IpAddress.BindOptions) Io.net.IpAddress.BindError!Io.net.Socket {
            return error.Unexpected;
        }
    }.f,
    .netConnectIp = struct {
        fn f(_: ?*anyopaque, _: *const Io.net.IpAddress, _: Io.net.IpAddress.ConnectOptions) Io.net.IpAddress.ConnectError!Io.net.Socket {
            return error.Unexpected;
        }
    }.f,
    .netListenUnix = struct {
        fn f(_: ?*anyopaque, _: *const Io.net.UnixAddress, _: Io.net.UnixAddress.ListenOptions) Io.net.UnixAddress.ListenError!Io.net.Socket.Handle {
            return error.Unexpected;
        }
    }.f,
    .netConnectUnix = struct {
        fn f(_: ?*anyopaque, _: *const Io.net.UnixAddress) Io.net.UnixAddress.ConnectError!Io.net.Socket.Handle {
            return error.Unexpected;
        }
    }.f,
    .netSocketCreatePair = struct {
        fn f(_: ?*anyopaque, _: Io.net.Socket.CreatePairOptions) Io.net.Socket.CreatePairError![2]Io.net.Socket {
            return error.Unexpected;
        }
    }.f,
    .netWriteFile = struct {
        fn f(_: ?*anyopaque, _: Io.net.Socket.Handle, _: []const u8, _: *Io.File.Reader, _: Io.Limit) Io.net.Stream.Writer.WriteFileError!usize {
            return error.Unexpected;
        }
    }.f,
    .netClose = struct {
        fn f(_: ?*anyopaque, _: []const Io.net.Socket) void {}
    }.f,
    .netShutdown = struct {
        fn f(_: ?*anyopaque, _: Io.net.Socket.Handle, _: Io.net.ShutdownHow) Io.net.ShutdownError!void {
            return error.Unexpected;
        }
    }.f,
    .netInterfaceNameResolve = struct {
        fn f(_: ?*anyopaque, _: *const Io.net.Interface.Name) Io.net.Interface.Name.ResolveError!Io.net.Interface {
            return error.Unexpected;
        }
    }.f,
    .netInterfaceName = struct {
        fn f(_: ?*anyopaque, _: Io.net.Interface) Io.net.Interface.NameError!Io.net.Interface.Name {
            return error.Unexpected;
        }
    }.f,
    .netLookup = struct {
        fn f(_: ?*anyopaque, _: Io.net.HostName, _: *Io.Queue(Io.net.HostName.LookupResult), _: Io.net.HostName.LookupOptions) Io.net.HostName.LookupError!void {
            return error.Unexpected;
        }
    }.f,
};
