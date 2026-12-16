import { spawnSync } from 'node:child_process'
import { realpathSync } from 'node:fs'

export interface ConfinedFileRead {
  readonly data: Buffer | null
  readonly mode: number
  readonly size: number
  readonly mtimeMs: number
}

export interface ConfinedWalkEntry {
  readonly relPath: string
  readonly size: number
  readonly mtimeMs: number
  readonly sha256: string | null
  readonly textPreview: Buffer | null
}

export interface ConfinedFsOptions {
  pythonBin?: string
}

// OS-enforced POSIX openat/fdopendir walker: every directory and file read binds to its parent dir_fd.
export const CONFINED_FS_PYTHON_SCRIPT = String.raw`
import base64, hashlib, json, os, stat, sys

O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)
O_NOFOLLOW = getattr(os, 'O_NOFOLLOW', None)
O_DIRECTORY = getattr(os, 'O_DIRECTORY', None)
O_NONBLOCK = getattr(os, 'O_NONBLOCK', 0)

def fail_closed():
    sys.exit(2)

if O_NOFOLLOW is None or O_DIRECTORY is None:
    fail_closed()
if os.open not in os.supports_dir_fd or os.listdir not in os.supports_fd:
    fail_closed()

DIR_FLAGS = os.O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC

def safe_seg(name):
    return isinstance(name, str) and len(name) > 0 and name not in ('.', '..') and '/' not in name and '\\' not in name and '\x00' not in name

def open_root(root_path):
    fd = os.open(root_path, DIR_FLAGS)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            os.close(fd)
            return None
        return fd
    except OSError:
        os.close(fd)
        return None

def open_dir_at(parent_fd, name):
    if not safe_seg(name):
        return None
    try:
        fd = os.open(name, DIR_FLAGS, dir_fd=parent_fd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            os.close(fd)
            return None
        return fd
    except OSError:
        os.close(fd)
        return None

def read_file_at(parent_fd, name, max_bytes, read_limit):
    if not safe_seg(name):
        return None
    try:
        fd = os.open(name, FILE_FLAGS, dir_fd=parent_fd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if max_bytes is not None and st.st_size > max_bytes:
            return None
        mode = stat.S_IMODE(st.st_mode) & 0o777
        mtime_ms = st.st_mtime * 1000.0
        if read_limit is not None and st.st_size > read_limit:
            return {'dataB64': None, 'mode': mode, 'size': st.st_size, 'mtimeMs': mtime_ms}
        cap = read_limit if read_limit is not None else max_bytes
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, 16384)
            if not chunk:
                break
            total += len(chunk)
            if cap is not None and total > cap:
                return None
            chunks.append(chunk)
        raw = b''.join(chunks)
        return {'dataB64': base64.b64encode(raw).decode('ascii'), 'mode': mode, 'size': len(raw), 'mtimeMs': mtime_ms}
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

def hash_artifact_at(parent_fd, name, max_hash, max_text):
    if not safe_seg(name):
        return None
    try:
        fd = os.open(name, FILE_FLAGS, dir_fd=parent_fd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        mtime_ms = st.st_mtime * 1000.0
        if st.st_size > max_hash:
            return {'size': st.st_size, 'mtimeMs': mtime_ms, 'sha256': None, 'textPreviewBase64': None}
        digest = hashlib.sha256()
        capture_text = max_text > 0 and st.st_size <= max_text
        text_chunks = [] if capture_text else None
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_hash:
                return {'size': total, 'mtimeMs': mtime_ms, 'sha256': None, 'textPreviewBase64': None}
            digest.update(chunk)
            if capture_text:
                if total > max_text or b'\x00' in chunk:
                    capture_text = False
                    text_chunks = None
                else:
                    text_chunks.append(chunk)
        text_b64 = None
        if capture_text and text_chunks is not None:
            raw_text = b''.join(text_chunks)
            try:
                raw_text.decode('utf-8')
                text_b64 = base64.b64encode(raw_text).decode('ascii')
            except UnicodeDecodeError:
                text_b64 = None
        return {'size': total, 'mtimeMs': mtime_ms, 'sha256': digest.hexdigest(), 'textPreviewBase64': text_b64}
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

def list_fd_names(dir_fd):
    try:
        return sorted(os.listdir(dir_fd))
    except OSError:
        return []

def walk_dir(dir_fd, prefix, out, max_files, max_hash, max_text, skip_dirs):
    if len(out) >= max_files:
        return
    for name in list_fd_names(dir_fd):
        if len(out) >= max_files:
            break
        if not safe_seg(name):
            continue
        rel = f'{prefix}/{name}' if prefix else name
        child_dir = None if name in skip_dirs else open_dir_at(dir_fd, name)
        if child_dir is not None:
            try:
                walk_dir(child_dir, rel, out, max_files, max_hash, max_text, skip_dirs)
            finally:
                os.close(child_dir)
            continue
        if name in skip_dirs:
            continue
        item = hash_artifact_at(dir_fd, name, max_hash, max_text)
        if item is not None:
            out.append({'relPath': rel, 'size': item['size'], 'mtimeMs': item['mtimeMs'], 'sha256': item['sha256'], 'textPreviewBase64': item['textPreviewBase64']})

def walk_segments(parent_fd, segments, idx, prefix, out, max_files, max_hash, max_text, skip_dirs):
    if len(out) >= max_files:
        return
    seg = segments[idx]
    if not safe_seg(seg):
        return
    rel = f'{prefix}/{seg}' if prefix else seg
    if idx < len(segments) - 1:
        if seg in skip_dirs:
            return
        child_dir = open_dir_at(parent_fd, seg)
        if child_dir is None:
            return
        try:
            walk_segments(child_dir, segments, idx + 1, rel, out, max_files, max_hash, max_text, skip_dirs)
        finally:
            os.close(child_dir)
        return
    if seg not in skip_dirs:
        child_dir = open_dir_at(parent_fd, seg)
        if child_dir is not None:
            try:
                walk_dir(child_dir, rel, out, max_files, max_hash, max_text, skip_dirs)
            finally:
                os.close(child_dir)
            return
    item = hash_artifact_at(parent_fd, seg, max_hash, max_text)
    if item is not None:
        out.append({'relPath': rel, 'size': item['size'], 'mtimeMs': item['mtimeMs'], 'sha256': item['sha256'], 'textPreviewBase64': item['textPreviewBase64']})

def main():
    req = json.loads(sys.stdin.read())
    op = req['op']
    if op == 'probe':
        sys.stdout.write(json.dumps({'ok': True}))
        return
    root_fd = open_root(req['root'])
    if root_fd is None:
        sys.stdout.write(json.dumps({'ok': False}))
        return
    try:
        if op == 'read_top_level':
            res = read_file_at(root_fd, req['name'], req['maxBytes'], req['maxBytes'])
            sys.stdout.write(json.dumps({'ok': res is not None, 'file': res}))
        elif op == 'walk_artifacts':
            out = []
            max_files = int(req['maxFiles'])
            max_hash = int(req['maxHashBytes'])
            max_text = int(req.get('maxTextBytes', 200000))
            skip_dirs = set(req['skipDirs'])
            for rel_root in req['roots']:
                if len(out) >= max_files:
                    break
                segs = [s for s in rel_root.replace('\\', '/').split('/') if s]
                if not segs or not all(safe_seg(s) for s in segs):
                    continue
                walk_segments(root_fd, segs, 0, '', out, max_files, max_hash, max_text, skip_dirs)
            out.sort(key=lambda e: e['relPath'])
            sys.stdout.write(json.dumps({'ok': True, 'entries': out}))
        else:
            fail_closed()
    finally:
        os.close(root_fd)

if __name__ == '__main__':
    main()
`

function isSafeSegment(name: string): boolean {
  return name.length > 0 && name !== '.' && name !== '..' && !name.includes('/') && !name.includes('\\') && !name.includes('\0')
}

function defaultPythonBin(): string {
  return process.platform === 'darwin' ? '/usr/bin/python3' : 'python3'
}

// Fail closed unless the OS supplies POSIX openat/fdopendir containment via python3.
function runConfinedHelper(payload: Record<string, unknown>, maxBuffer: number, opts?: ConfinedFsOptions): any | null {
  if (process.platform === 'win32') return null
  const pythonBin = opts?.pythonBin ?? defaultPythonBin()
  const result = spawnSync(pythonBin, ['-I', '-c', CONFINED_FS_PYTHON_SCRIPT], {
    input: JSON.stringify(payload),
    encoding: 'utf8',
    maxBuffer,
    timeout: 15_000,
    env: { PATH: process.env.PATH || '/usr/bin:/bin', LC_ALL: 'C.UTF-8', LANG: 'C.UTF-8' },
  })
  if (result.error || result.status !== 0 || !result.stdout) return null
  try { return JSON.parse(result.stdout) } catch { return null }
}

export function canUseConfinedFs(opts?: ConfinedFsOptions): boolean {
  const parsed = runConfinedHelper({ op: 'probe' }, 64 * 1024, opts)
  return Boolean(parsed?.ok)
}

export function readConfinedTopLevelFile(
  cwd: string,
  relName: string,
  maxBytes: number,
  opts?: ConfinedFsOptions,
): ConfinedFileRead | null {
  if (!isSafeSegment(relName) || maxBytes < 0) return null
  let root: string
  try { root = realpathSync.native(cwd) } catch { return null }
  const maxBuffer = Math.max(2 * 1024 * 1024, Math.ceil((maxBytes * 4) / 3) + 1024 * 1024)
  const parsed = runConfinedHelper({ op: 'read_top_level', root, name: relName, maxBytes }, maxBuffer, opts)
  if (!parsed?.ok || !parsed.file) return null
  const file = parsed.file
  return {
    data: typeof file.dataB64 === 'string' ? Buffer.from(file.dataB64, 'base64') : null,
    mode: Number(file.mode) & 0o777,
    size: Number(file.size),
    mtimeMs: Number(file.mtimeMs),
  }
}

export function walkConfinedArtifacts(
  cwd: string,
  roots: readonly string[],
  opts: { maxFiles: number; maxHashBytes: number; maxTextBytes?: number; skipDirs: ReadonlySet<string>; pythonBin?: string },
): ConfinedWalkEntry[] {
  let root: string
  try { root = realpathSync.native(cwd) } catch { return [] }
  const maxTextBytes = Math.max(0, opts.maxTextBytes ?? 200_000)
  // Response carries digests and bounded text previews only, so transport stays independent of file sizes.
  const perEntryBound = Math.ceil((maxTextBytes * 4) / 3) + 2048
  const maxBuffer = Math.min(64 * 1024 * 1024, Math.max(4 * 1024 * 1024, opts.maxFiles * perEntryBound + 1024 * 1024))
  const parsed = runConfinedHelper(
    {
      op: 'walk_artifacts',
      root,
      roots: [...roots],
      maxFiles: opts.maxFiles,
      maxHashBytes: opts.maxHashBytes,
      maxTextBytes,
      skipDirs: [...opts.skipDirs],
    },
    maxBuffer,
    { pythonBin: opts.pythonBin },
  )
  if (!parsed?.ok || !Array.isArray(parsed.entries)) return []
  return parsed.entries.map((entry: any) => ({
    relPath: String(entry.relPath),
    size: Number(entry.size),
    mtimeMs: Number(entry.mtimeMs),
    sha256: typeof entry.sha256 === 'string' ? entry.sha256 : null,
    textPreview: typeof entry.textPreviewBase64 === 'string' ? Buffer.from(entry.textPreviewBase64, 'base64') : null,
  }))
}
