#!/bin/sh
# Cross-platform POSIX installer for TensorFold (macOS Apple Silicon and Linux CUDA).
set -eu

TF_DEFAULT_BASE_URL="https://github.com/ashhart/TensorFold/releases/download"
TF_DEFAULT_API_URL="https://api.github.com/repos/ashhart/TensorFold/releases/latest"
TF_RELEASE_PUBKEY_B64="MCowBQYDK2VwAyEA80FFo6a9/NXHNX9zBV3/2tM9AbC//mShbseG74mkkGw="
TF_VERSION=""; TF_PREFIX=""; TF_PUBLIC_KEY_FILE=""; TF_REQUESTED_BACKEND="auto"
TF_BASE_URL="$TF_DEFAULT_BASE_URL"; TF_DRY_RUN=0; TF_YES=0; TF_MIN_LATEST="1.5.0"
TF_PROBE_PUB="MCowBQYDK2VwAyEAPUAXw+hDiVqStwqnTRt+vJyYLM8uxJaMwM1V8Sr0Zgw="; TF_PROBE_SIG="kqAJqfDUyrhyDoILX2QlQKKye1QWUD+Ps3YiI+vbadoIWsHkPhWZbkWPNhPQ8R2MOHsurrQwKu6wDSkWErsMAA=="
TF_MODIFY_PATH=0; TF_NO_MODIFY_PATH=0; TF_ALLOW_LOOPBACK=0; TF_WITH_MYELIN=0
TF_LOOPBACK_AUTHORITY=""; TF_TMP_DIR=""; TF_STAGE_FILE=""
TF_NL='
'

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != "dumb" ]; then
    C_RST=$(printf '\033[0m'); C_BLD=$(printf '\033[1m'); C_DIM=$(printf '\033[2m')
    C_CYN=$(printf '\033[36m'); C_GRN=$(printf '\033[32m'); C_YLW=$(printf '\033[33m'); C_RED=$(printf '\033[31m'); TF_COLOR=1
else
    C_RST=""; C_BLD=""; C_DIM=""; C_CYN=""; C_GRN=""; C_YLW=""; C_RED=""; TF_COLOR=0
fi

say_step() { [ "$TF_COLOR" -eq 1 ] && printf '%s==>%s %s%s%s\n' "$C_CYN" "$C_RST" "$C_BLD" "$1" "$C_RST" || printf '==> %s\n' "$1"; }
say_info() { [ "$TF_COLOR" -eq 1 ] && printf '  %s-%s %s\n' "$C_DIM" "$C_RST" "$1" || printf '[info] %s\n' "$1"; }
say_ok()   { [ "$TF_COLOR" -eq 1 ] && printf '%s[ok]%s %s\n' "$C_GRN" "$C_RST" "$1" || printf '[ok] %s\n' "$1"; }
say_warn() { [ "$TF_COLOR" -eq 1 ] && printf '%s[warn]%s %s\n' "$C_YLW" "$C_RST" "$1" >&2 || printf '[warn] %s\n' "$1" >&2; }
die()      { [ "$TF_COLOR" -eq 1 ] && printf '%s[error]%s %s\n' "$C_RED" "$C_RST" "$1" >&2 || printf '[error] %s\n' "$1" >&2; exit 1; }

cleanup() {
    [ -n "$TF_STAGE_FILE" ] && [ -e "$TF_STAGE_FILE" ] && rm -f -- "$TF_STAGE_FILE" 2>/dev/null || true
    [ -n "$TF_TMP_DIR" ] && [ -d "$TF_TMP_DIR" ] && rm -rf -- "$TF_TMP_DIR" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

usage() {
    cat <<'USAGE'
TensorFold installer (macOS Apple Silicon Metal and Linux NVIDIA CUDA)

Usage:
  sh install.sh [OPTIONS]

Options:
  --version <ver>     Install a specific version (e.g. 1.4.4, v1.4.4, or latest)
  --prefix <dir>      Install directory (default: /usr/local/bin if writable, else ~/.local/bin)
  --backend <mode>    Backend selection: auto (default) or cuda (stage Linux CUDA without GPU probe)
  --with-myelin       Install the opt-in Myelin/Hive archive (default: off, standard zero-Myelin)
  --no-myelin         Override an earlier --with-myelin; install the standard zero-Myelin archive
  --dry-run           Show detected hardware, URLs, and install plan without changing anything
  --yes, -y           Run non-interactively
  --modify-path       Append the install directory to your shell profile if missing
  --no-modify-path    Never edit shell profile files; only print PATH instructions
  --base-url <url>    Override release base URL (HTTPS or http://127.0.0.1:...; verified by release key)
  --public-key <pem>  Override embedded Ed25519 release public key PEM (for mirrors/tests)
  --help, -h          Show this help text
USAGE
}

require_value() {
    if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        printf '[error] Missing value for %s\n' "$1" >&2
        exit 2
    fi
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --version) require_value "$@"; TF_VERSION=$2; shift 2 ;;
            --version=*) TF_VERSION=${1#--version=}; [ -n "$TF_VERSION" ] || { printf '[error] Missing value for --version\n' >&2; exit 2; }; shift ;;
            --prefix) require_value "$@"; TF_PREFIX=$2; shift 2 ;;
            --prefix=*) TF_PREFIX=${1#--prefix=}; [ -n "$TF_PREFIX" ] || { printf '[error] Missing value for --prefix\n' >&2; exit 2; }; shift ;;
            --base-url) require_value "$@"; TF_BASE_URL=$2; shift 2 ;;
            --base-url=*) TF_BASE_URL=${1#--base-url=}; [ -n "$TF_BASE_URL" ] || { printf '[error] Missing value for --base-url\n' >&2; exit 2; }; shift ;;
            --public-key) require_value "$@"; TF_PUBLIC_KEY_FILE=$2; shift 2 ;;
            --public-key=*) TF_PUBLIC_KEY_FILE=${1#--public-key=}; [ -n "$TF_PUBLIC_KEY_FILE" ] || { printf '[error] Missing value for --public-key\n' >&2; exit 2; }; shift ;;
            --backend) require_value "$@"; TF_REQUESTED_BACKEND=$2; shift 2 ;;
            --backend=*) TF_REQUESTED_BACKEND=${1#--backend=}; [ -n "$TF_REQUESTED_BACKEND" ] || { printf '[error] Missing value for --backend\n' >&2; exit 2; }; shift ;;
            --with-myelin) TF_WITH_MYELIN=1; shift ;;
            --no-myelin) TF_WITH_MYELIN=0; shift ;;
            --dry-run) TF_DRY_RUN=1; shift ;;
            --yes|-y) TF_YES=1; shift ;;
            --modify-path) TF_MODIFY_PATH=1; TF_NO_MODIFY_PATH=0; shift ;;
            --no-modify-path) TF_NO_MODIFY_PATH=1; TF_MODIFY_PATH=0; shift ;;
            --help|-h) usage; exit 0 ;;
            *) printf '[error] Unknown option: %s (run with --help)\n' "$1" >&2; exit 2 ;;
        esac
    done
    case "$TF_REQUESTED_BACKEND" in
        auto|cuda) ;;
        *) printf '[error] Invalid --backend value: %s (expected auto or cuda)\n' "$TF_REQUESTED_BACKEND" >&2; exit 2 ;;
    esac
}

validate_port() {
    case "$1" in ''|*[!0-9]*) die "Refusing malformed port in URL: $1" ;; esac
    [ "$1" -ge 1 ] && [ "$1" -le 65535 ] || die "Refusing out-of-range port in URL: $1"
}

validate_url() {
    tf_u=$1; tf_allow_lb=$2; tf_pinned_auth=$3
    case "$tf_u" in ''|*[!A-Za-z0-9._~:/?%\&=+-]*) die "Refusing URL with invalid or unsafe characters." ;; esac
    case "$tf_u" in
        https://*)
            tf_rest=${tf_u#https://}; tf_auth=${tf_rest%%/*}; tf_auth=${tf_auth%%\?*}
            [ -n "$tf_auth" ] || die "Refusing URL with empty host."
            case "$tf_auth" in *:*) tf_h=${tf_auth%%:*}; tf_p=${tf_auth#*:}; [ -n "$tf_h" ] || die "Refusing URL with empty host."; validate_port "$tf_p" ;; esac
            TF_HOP_SCHEME="https"; TF_HOP_AUTHORITY="$tf_auth" ;;
        http://127.0.0.1|http://127.0.0.1/*|http://127.0.0.1:*)
            [ "$tf_allow_lb" -eq 1 ] || die "Refusing HTTP URL where HTTPS is required."
            tf_rest=${tf_u#http://}; tf_auth=${tf_rest%%/*}; tf_auth=${tf_auth%%\?*}
            case "$tf_auth" in
                127.0.0.1) ;;
                127.0.0.1:*) validate_port "${tf_auth#127.0.0.1:}" ;;
                *) die "Refusing non-loopback HTTP URL." ;;
            esac
            [ -z "$tf_pinned_auth" ] || [ "$tf_auth" = "$tf_pinned_auth" ] || die "Refusing HTTP redirect outside permitted loopback authority ($tf_pinned_auth)."
            TF_HOP_SCHEME="http-loopback"; TF_HOP_AUTHORITY="$tf_auth" ;;
        http://*) die "Refusing insecure HTTP URL (only https:// or http://127.0.0.1:... is allowed)." ;;
        *) die "Refusing unsupported URL scheme (only https:// or http://127.0.0.1:... is allowed)." ;;
    esac
}

validate_base_url() {
    tf_raw_base=${1%/}
    case "$tf_raw_base" in *\?*|*\&*|*=*) die "Refusing --base-url containing query parameters." ;; esac
    validate_url "$tf_raw_base" 1 ""
    TF_BASE_URL="$tf_raw_base"
    if [ "$TF_HOP_SCHEME" = "http-loopback" ]; then TF_ALLOW_LOOPBACK=1; TF_LOOPBACK_AUTHORITY="$TF_HOP_AUTHORITY"; else TF_ALLOW_LOOPBACK=0; TF_LOOPBACK_AUTHORITY=""; fi
}

resolve_redirect_url() {
    tf_cur=$1; tf_loc=$2
    case "$tf_loc" in
        https://*|http://*) printf '%s\n' "$tf_loc" ;;
        //*) printf '%s:%s\n' "${tf_cur%%://*}" "$tf_loc" ;;
        /*)
            tf_sc=${tf_cur%%://*}
            tf_no_sc=${tf_cur#*://}
            printf '%s://%s%s\n' "$tf_sc" "${tf_no_sc%%/*}" "$tf_loc" ;;
        *) tf_no_q=${tf_cur%%\?*}; printf '%s/%s\n' "${tf_no_q%/*}" "$tf_loc" ;;
    esac
}

validate_semver() {
    tf_raw=$1
    case "$tf_raw" in v*|V*) tf_v=${tf_raw#?} ;; *) tf_v=$tf_raw ;; esac
    case "$tf_v" in */*|*\\*|*..*|*[!0-9A-Za-z.+-]*) die "Invalid version string: $tf_raw" ;; esac
    tf_core=${tf_v%%[-+]*}
    tf_old_ifs=$IFS; IFS=.; set -- $tf_core; IFS=$tf_old_ifs
    [ "$#" -eq 3 ] || die "Version must use MAJOR.MINOR.PATCH format: $tf_raw"
    for tf_part in "$1" "$2" "$3"; do
        case "$tf_part" in
            ''|*[!0-9]*) die "Invalid numeric version component in: $tf_raw" ;;
            0[0-9]*) die "Leading zeros are not allowed in version: $tf_raw" ;;
        esac
    done
    TF_VERSION="$tf_v"
}

detect_platform() {
    tf_raw_os=$(uname -s 2>/dev/null || printf unknown)
    tf_raw_arch=$(uname -m 2>/dev/null || printf unknown)
    case "$tf_raw_os" in
        Darwin)
            TF_OS="macos"
            case "$tf_raw_arch" in
                arm64|aarch64) TF_ARCH="arm64" ;;
                x86_64|amd64)
                    [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || printf 0)" = "1" ] || die "Prebuilt macOS releases require Apple Silicon (arm64); Intel x86_64 is unsupported."
                    TF_ARCH="arm64"; say_info "Apple Silicon detected under Rosetta; selecting macos-arm64 archive." ;;
                *) die "Unsupported macOS architecture: $tf_raw_arch" ;;
            esac ;;
        Linux)
            TF_OS="linux"
            case "$tf_raw_arch" in
                x86_64|amd64) TF_ARCH="x86_64" ;;
                aarch64|arm64) TF_ARCH="aarch64" ;;
                *) die "Unsupported Linux architecture: $tf_raw_arch" ;;
            esac ;;
        MINGW*|MSYS*|CYGWIN*) die "Windows shell detected; run packaging/install.ps1 from PowerShell instead." ;;
        *) die "Unsupported operating system: $tf_raw_os" ;;
    esac
    TF_PLATFORM="${TF_OS}-${TF_ARCH}"
}

detect_gpu() {
    TF_BACKEND="cpu"; TF_GPU_SUMMARY="CPU fallback (no supported GPU runtime detected)"; TF_GPU_GUIDANCE=""; TF_ROCM_GFX=""
    if [ "$TF_OS" = "macos" ]; then
        [ "$TF_REQUESTED_BACKEND" = "cuda" ] && die "--backend cuda is supported on Linux only; macOS Apple Silicon uses Metal."
        TF_BACKEND="metal"; TF_GPU_SUMMARY="Apple Silicon Metal"; return
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        TF_BACKEND="cuda"
        tf_drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' \t\r' || true)
        tf_drv_major=${tf_drv%%.*}
        case "$tf_drv_major" in
            ''|*[!0-9]*)
                TF_GPU_SUMMARY="NVIDIA CUDA (driver version unreadable)"
                TF_GPU_GUIDANCE="Linux CUDA inference requires NVIDIA driver R580+ (CUDA 13.0) and glibc 2.28+." ;;
            *)
                if [ "$tf_drv_major" -lt 580 ]; then
                    TF_GPU_SUMMARY="NVIDIA CUDA (driver $tf_drv; upgrade required)"
                    TF_GPU_GUIDANCE="Detected NVIDIA driver $tf_drv; Linux CUDA archives require NVIDIA driver R580+ (CUDA 13.0)."
                else
                    TF_GPU_SUMMARY="NVIDIA CUDA (driver $tf_drv, R580+ OK)"
                fi ;;
        esac
        return
    fi
    if [ "$TF_REQUESTED_BACKEND" = "cuda" ]; then
        TF_BACKEND="cuda"; TF_GPU_SUMMARY="Linux CUDA requested explicitly via --backend cuda (no local NVIDIA GPU probed)"
        TF_GPU_GUIDANCE="Runtime inference requires an NVIDIA GPU with driver R580+ (CUDA 13.0) and glibc 2.28+."; return
    fi
    tf_kfd_path=${INSTALL_KFD_PATH-/dev/kfd}
    if command -v rocminfo >/dev/null 2>&1 || { [ -n "$tf_kfd_path" ] && [ -e "$tf_kfd_path" ]; }; then
        TF_BACKEND="rocm"
        command -v rocminfo >/dev/null 2>&1 && TF_ROCM_GFX=$(rocminfo 2>/dev/null | sed -n 's/.*\(gfx[0-9][0-9][0-9][0-9a-z]*\).*/\1/p' | grep -v '^gfx000$' | head -n 1 || true)
        TF_GPU_SUMMARY="AMD ROCm (${TF_ROCM_GFX:-/dev/kfd detected})"
        tf_groups=" $(id -nG 2>/dev/null || true) "; tf_missing=""
        case "$tf_groups" in *" render "*) ;; *) tf_missing="render" ;; esac
        case "$tf_groups" in *" video "*) ;; *) tf_missing="${tf_missing:+${tf_missing},}video" ;; esac
        tf_target_gfx=${TF_ROCM_GFX:-gfx1201}
        TF_GPU_GUIDANCE="Prebuilt Linux archives target NVIDIA CUDA only. Build HIP from source: zig build -Dgpu=${tf_target_gfx} -Dhipcc=/opt/rocm/bin/hipcc"
        [ -n "$tf_missing" ] && TF_GPU_GUIDANCE="${TF_GPU_GUIDANCE}. Missing ${tf_missing} group(s): sudo usermod -aG render,video \"\$USER\""
        return
    fi
    TF_GPU_GUIDANCE="Prebuilt Linux archives require an NVIDIA GPU with driver R580+ (CUDA 13.0); no prebuilt CPU inference archive is published. Pass --backend cuda only when staging for a CUDA host."
}

ensure_supported_release_backend() {
    if [ "$TF_OS" = "macos" ] && [ "$TF_BACKEND" = "metal" ]; then return; fi
    if [ "$TF_OS" = "linux" ] && [ "$TF_BACKEND" = "cuda" ]; then return; fi
    die "No prebuilt ${TF_PLATFORM} archive is available for backend '${TF_BACKEND}'. ${TF_GPU_GUIDANCE}"
}

resolve_prefix() {
    if [ -n "$TF_PREFIX" ]; then
        case "$TF_PREFIX" in *"$TF_NL"*) die "Invalid newline in --prefix." ;; esac
        [ "$TF_PREFIX" = "/" ] || TF_PREFIX=${TF_PREFIX%/}; return
    fi
    if [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then TF_PREFIX="/usr/local/bin"
    elif [ -n "${HOME:-}" ]; then TF_PREFIX="${HOME%/}/.local/bin"
    else die "HOME is unset and /usr/local/bin is not writable; pass --prefix <dir>."; fi
}

fetch_file() {
    tf_cur_url=$1; tf_dst_file=$2; tf_hops=0
    while [ "$tf_hops" -lt 6 ]; do
        validate_url "$tf_cur_url" "$TF_ALLOW_LOOPBACK" "$TF_LOOPBACK_AUTHORITY"
        tf_hdr="${TF_TMP_DIR}/hdr.$$"
        rm -f -- "$tf_hdr"
        if command -v curl >/dev/null 2>&1; then
            if [ "$TF_HOP_SCHEME" = "https" ]; then
                tf_code=$(curl -sS --connect-timeout 15 --max-time 300 --proto '=https' --tlsv1.2 \
                    -D "$tf_hdr" -o "$tf_dst_file" -w '%{http_code}' "$tf_cur_url") || die "Download failed: $tf_cur_url"
            else
                tf_code=$(curl -sS --connect-timeout 15 --max-time 300 --proto '=http' \
                    -D "$tf_hdr" -o "$tf_dst_file" -w '%{http_code}' "$tf_cur_url") || die "Download failed: $tf_cur_url"
            fi
        elif command -v wget >/dev/null 2>&1; then
            if [ "$TF_HOP_SCHEME" = "https" ]; then
                wget -q --timeout=30 --max-redirect=0 --https-only --server-response -O "$tf_dst_file" "$tf_cur_url" 2>"$tf_hdr" || true
            else
                wget -q --timeout=30 --max-redirect=0 --server-response -O "$tf_dst_file" "$tf_cur_url" 2>"$tf_hdr" || true
            fi
            tf_code=$(awk '/^  *HTTP\//{code=$2} END{print code}' "$tf_hdr")
            [ -n "$tf_code" ] || die "Download failed: $tf_cur_url"
        else
            die "Neither curl nor wget was found on PATH."
        fi
        case "$tf_code" in
            200) rm -f -- "$tf_hdr"; return 0 ;;
            301|302|303|307|308)
                tf_loc=$(tr -d '\r' < "$tf_hdr" | awk 'tolower($1)=="location:"{sub(/^[^:]*:[ \t]*/,""); loc=$0} END{print loc}')
                rm -f -- "$tf_hdr"
                [ -n "$tf_loc" ] || die "Redirect without Location header from: $tf_cur_url"
                tf_cur_url=$(resolve_redirect_url "$tf_cur_url" "$tf_loc")
                tf_hops=$((tf_hops + 1)) ;;
            *) rm -f -- "$tf_hdr"; die "Download failed (HTTP $tf_code): $tf_cur_url" ;;
        esac
    done
    die "Too many redirects while downloading: $1"
}

resolve_version() {
    if [ -n "$TF_VERSION" ] && [ "$TF_VERSION" != "latest" ]; then
        validate_semver "$TF_VERSION"
        return
    fi
    if [ "$TF_DRY_RUN" -eq 1 ]; then
        TF_VERSION="latest"
        return
    fi
    tf_ver_file="$TF_TMP_DIR/latest.txt"
    if [ "$TF_BASE_URL" = "$TF_DEFAULT_BASE_URL" ]; then
        say_info "Resolving latest stable TensorFold release..."
        fetch_file "$TF_DEFAULT_API_URL" "$tf_ver_file"
        tf_tag=$(sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$tf_ver_file" | head -n 1 || true)
    else
        fetch_file "${TF_BASE_URL}/latest" "$tf_ver_file"
        tf_tag=$(head -n 1 "$tf_ver_file" | tr -d ' \t\r\n' || true)
    fi
    [ -n "$tf_tag" ] || die "Could not determine latest version; pass --version <MAJOR.MINOR.PATCH>."
    validate_semver "$tf_tag"
    ! version_below "$TF_VERSION" "$TF_MIN_LATEST" || die "Refusing stale latest release v$TF_VERSION (older than v$TF_MIN_LATEST); pass --version to choose one."
}
version_below() { awk -v a="${1%%[-+]*}" -v b="$2" 'BEGIN { split(a, x, "."); split(b, y, "."); for (i = 1; i <= 3; i++) { if (x[i] + 0 != y[i] + 0) exit !(x[i] + 0 < y[i] + 0) } exit 1 }'; }

compute_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -- "$1" | awk '{print $1}' | tr 'A-F' 'a-f'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -- "$1" | awk '{print $1}' | tr 'A-F' 'a-f'
    else
        die "Neither sha256sum nor shasum was found; refusing unverified download."
    fi
}

openssl_ed25519_rawin() {
    tf_p="${TF_TMP_DIR}/probe"; printf '%s\n%s\n%s\n' '-----BEGIN PUBLIC KEY-----' "$TF_PROBE_PUB" '-----END PUBLIC KEY-----' > "$tf_p.pem"
    printf '%s\n' "$TF_PROBE_SIG" | "$1" base64 -d -A > "$tf_p.sig" 2>/dev/null || return 1; printf r > "$tf_p.ok"; printf s > "$tf_p.bad"
    "$1" pkeyutl -verify -pubin -inkey "$tf_p.pem" -rawin -in "$tf_p.ok" -sigfile "$tf_p.sig" >/dev/null 2>&1 || return 1
    ! "$1" pkeyutl -verify -pubin -inkey "$tf_p.pem" -rawin -in "$tf_p.bad" -sigfile "$tf_p.sig" >/dev/null 2>&1
}

find_openssl_ed25519() {
    tf_cand=$(command -v openssl 2>/dev/null || true)
    for tf_bin in "$tf_cand" /opt/homebrew/opt/openssl@3/bin/openssl /opt/homebrew/bin/openssl /usr/local/opt/openssl@3/bin/openssl /usr/local/bin/openssl; do
        [ -n "$tf_bin" ] && [ -x "$tf_bin" ] && openssl_ed25519_rawin "$tf_bin" && { printf '%s\n' "$tf_bin"; return 0; }
    done
    return 1
}

verify_signature_python() {
    python3 -I - "$1" "$2" "$3" <<'PY'
import base64, hashlib, sys
p, L = (1 << 255) - 19, (1 << 252) + 27742317777372353535851937790883648493
d, I = (-121665 * pow(121666, p - 2, p)) % p, pow(2, (p - 1) // 4, p)
def pt(b):
    y = int.from_bytes(b, "little"); s, y = y >> 255, y & ((1 << 255) - 1)
    if y >= p: raise ValueError
    u, v = (y * y - 1) % p, (d * y * y + 1) % p; x = pow(u * pow(v, p - 2, p), (p + 3) // 8, p)
    if (v * x * x - u) % p: x = (x * I) % p
    if (v * x * x - u) % p or (x == 0 and s): raise ValueError
    x = p - x if (x & 1) != s else x; return (x, y, 1, (x * y) % p)
def add(P, Q):
    A, B, C, D = ((P[1] - P[0]) * (Q[1] - Q[0])) % p, ((P[1] + P[0]) * (Q[1] + Q[0])) % p, (2 * P[3] * Q[3] * d) % p, (2 * P[2] * Q[2]) % p
    E, F, G, H = (B - A) % p, (D - C) % p, (D + C) % p, (B + A) % p; return ((E * F) % p, (G * H) % p, (F * G) % p, (E * H) % p)
def mul(P, e):
    R = (0, 1, 1, 0)
    while e:
        if e & 1: R = add(R, P)
        P, e = add(P, P), e >> 1
    return R
der = base64.b64decode("".join(l.strip() for l in open(sys.argv[1]) if not l.startswith("-----")))
if len(der) != 44 or der[:12] != b"\x30\x2a\x30\x05\x06\x03\x2b\x65\x70\x03\x21\x00": sys.exit(1)
A_b, msg, sig = der[12:], open(sys.argv[2], "rb").read(), open(sys.argv[3], "rb").read()
if len(sig) != 64: sys.exit(1)
R_b, s = sig[:32], int.from_bytes(sig[32:], "little")
if s >= L: sys.exit(1)
B, A, R = pt(((4 * pow(5, p - 2, p)) % p).to_bytes(32, "little")), pt(A_b), pt(R_b)
k = int.from_bytes(hashlib.sha512(R_b + A_b + msg).digest(), "little") % L
Lpt, Rpt = mul(B, s), add(R, mul(A, k))
sys.exit(0 if (Lpt[0] * Rpt[2] - Rpt[0] * Lpt[2]) % p == 0 and (Lpt[1] * Rpt[2] - Rpt[1] * Lpt[2]) % p == 0 else 1)
PY
}

verify_signature() {
    tf_sum_file=$1; tf_sig_file=$2; tf_expected_name=$3
    tf_sig_len=$(wc -c < "$tf_sig_file" | tr -d ' ')
    [ "$tf_sig_len" -eq 64 ] || die "Invalid Ed25519 signature size for ${tf_expected_name}.sha256."
    tf_key_pem="${TF_TMP_DIR}/release.pem"
    if [ -n "$TF_PUBLIC_KEY_FILE" ]; then
        [ -f "$TF_PUBLIC_KEY_FILE" ] && [ ! -L "$TF_PUBLIC_KEY_FILE" ] || die "Refusing unreadable or symlink --public-key: $TF_PUBLIC_KEY_FILE"
        cp -- "$TF_PUBLIC_KEY_FILE" "$tf_key_pem"
    else
        printf '%s\n%s\n%s\n' '-----BEGIN PUBLIC KEY-----' "$TF_RELEASE_PUBKEY_B64" '-----END PUBLIC KEY-----' > "$tf_key_pem"
    fi
    tf_signed="${TF_TMP_DIR}/signed.txt"
    { printf 'tensorfold-native-checksum-v1\n'; cat "$tf_sum_file"; } > "$tf_signed"
    if tf_ossl=$(find_openssl_ed25519); then
        "$tf_ossl" pkeyutl -verify -pubin -inkey "$tf_key_pem" -rawin -in "$tf_signed" -sigfile "$tf_sig_file" >/dev/null 2>&1 || die "Ed25519 signature verification failed for ${tf_expected_name}.sha256."
    elif command -v python3 >/dev/null 2>&1; then
        verify_signature_python "$tf_key_pem" "$tf_signed" "$tf_sig_file" 2>/dev/null || die "Ed25519 signature verification failed for ${tf_expected_name}.sha256."
    else
        die "Ed25519 signature verification requires OpenSSL with pkeyutl -rawin Ed25519 support or python3; refusing unverified download."
    fi
    say_ok "Ed25519 signature verified"
}

verify_sha256() {
    tf_archive=$1; tf_sum_file=$2; tf_expected_name=$3
    [ "$(wc -l < "$tf_sum_file" | tr -d ' ')" -eq 1 ] || die "Malformed SHA-256 checksum file for $tf_expected_name."
    tf_line=$(head -n 1 "$tf_sum_file" | tr -d '\r' || true)
    tf_expected=$(printf '%s\n' "$tf_line" | awk '{print $1}' | tr 'A-F' 'a-f')
    tf_recorded=$(printf '%s\n' "$tf_line" | awk '{print $2}' | sed 's/^\*//; s|^\./||')
    case "$tf_expected" in *[!0-9a-f]*) die "Malformed SHA-256 checksum file for $tf_expected_name." ;; esac
    [ "${#tf_expected}" -eq 64 ] || die "Invalid SHA-256 checksum length for $tf_expected_name."
    if [ -n "$tf_recorded" ] && [ "$(basename -- "$tf_recorded")" != "$tf_expected_name" ]; then
        die "Checksum filename mismatch: expected $tf_expected_name, got $tf_recorded."
    fi
    tf_actual=$(compute_sha256 "$tf_archive")
    [ "$tf_actual" = "$tf_expected" ] || die "SHA-256 mismatch for $tf_expected_name (expected $tf_expected, got $tf_actual)."
    say_ok "SHA-256 verified ($tf_actual)"
}

check_archive_members() {
    tf_names="${TF_TMP_DIR}/entries.txt"; tf_verb="${TF_TMP_DIR}/members.txt"
    LC_ALL=C tar -tzf "$1" > "$tf_names" || die "Could not inspect release archive entries."
    LC_ALL=C tar -tvzf "$1" > "$tf_verb" || die "Could not inspect release archive member types."
    tf_n_count=$(wc -l < "$tf_names" | tr -d ' '); tf_v_count=$(wc -l < "$tf_verb" | tr -d ' ')
    [ "$tf_n_count" -gt 0 ] && [ "$tf_n_count" -eq "$tf_v_count" ] || die "Refusing archive with malformed member listing."
    while IFS= read -r tf_entry; do
        case "$tf_entry" in /*|..|../*|*/..|*/../*|*\\*) die "Refusing archive with unsafe path entry: $tf_entry" ;; esac
    done < "$tf_names"
    while IFS= read -r tf_meta; do
        case "$tf_meta" in -*|d*) ;; *) die "Refusing archive with non-regular or link member: $tf_meta" ;; esac
        case "$tf_meta" in *" -> "*|*" link to "*) die "Refusing archive with symbolic or hard link member: $tf_meta" ;; esac
    done < "$tf_verb"
}

verify_extracted_tree() {
    tf_tree=$1
    [ -d "$tf_tree" ] && [ ! -L "$tf_tree" ] || die "Extracted root is not a real directory."
    tf_bad=$(find "$tf_tree" ! -type f ! -type d -print | head -n 1 || true)
    [ -z "$tf_bad" ] || die "Refusing extracted archive containing non-regular or link entry: $tf_bad"
    tf_hl=$(find "$tf_tree" -type f -links +1 -print | head -n 1 || true)
    [ -z "$tf_hl" ] || die "Refusing extracted archive containing hard-linked file: $tf_hl"
}

atomic_install_file() {
    tf_src=$1; tf_dst=$2; tf_mode=$3; tf_dir=$(dirname -- "$tf_dst")
    TF_STAGE_FILE=$(mktemp "${tf_dir}/.tensorfold.install.XXXXXX") || die "Failed to create staging file in ${tf_dir}."
    cp -- "$tf_src" "$TF_STAGE_FILE"
    chmod -- "$tf_mode" "$TF_STAGE_FILE"
    mv -f -- "$TF_STAGE_FILE" "$tf_dst"
    TF_STAGE_FILE=""
}

find_extracted_root() {
    tf_ext_dir=$1
    tf_expected_root="$tf_ext_dir/tensorfold-${TF_VERSION}-${TF_PLATFORM}${tf_suffix}"
    [ -d "$tf_expected_root" ] && [ ! -L "$tf_expected_root" ] && { printf '%s\n' "$tf_expected_root"; return; }
    tf_found=""; tf_count=0
    for tf_cand in "$tf_ext_dir"/*; do
        [ -d "$tf_cand" ] && [ ! -L "$tf_cand" ] || continue
        tf_found=$tf_cand; tf_count=$((tf_count + 1))
    done
    [ "$tf_count" -eq 1 ] && { printf '%s\n' "$tf_found"; return; }
    die "Release archive did not contain the expected top-level directory."
}

shell_quote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

fish_quote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/\\\\/\\\\\\\\/g; s/'/\\\\'/g")"
}

detect_shell_rc() {
    case "$(basename -- "${SHELL:-sh}")" in
        zsh) TF_RC_FILE="${HOME%/}/.zshrc"; TF_PATH_LINE="export PATH=$(shell_quote "$TF_PREFIX"):\"\$PATH\"" ;;
        bash)
            if [ "$TF_OS" = "macos" ] && [ -f "${HOME%/}/.bash_profile" ]; then TF_RC_FILE="${HOME%/}/.bash_profile"; else TF_RC_FILE="${HOME%/}/.bashrc"; fi
            TF_PATH_LINE="export PATH=$(shell_quote "$TF_PREFIX"):\"\$PATH\"" ;;
        fish) TF_RC_FILE="${HOME%/}/.config/fish/config.fish"; TF_PATH_LINE="fish_add_path $(fish_quote "$TF_PREFIX")" ;;
        *) TF_RC_FILE="${HOME%/}/.profile"; TF_PATH_LINE="export PATH=$(shell_quote "$TF_PREFIX"):\"\$PATH\"" ;;
    esac
}

handle_path() {
    case ":${PATH:-}:" in *":${TF_PREFIX}:"*|*":${TF_PREFIX}/:"*) say_ok "PATH already includes ${TF_PREFIX}"; return ;; esac
    if [ -z "${HOME:-}" ]; then say_warn "${TF_PREFIX} is not on PATH; add it before running tensorfold."; return; fi
    detect_shell_rc
    if [ "$TF_MODIFY_PATH" -eq 1 ] && [ "$TF_NO_MODIFY_PATH" -eq 0 ]; then
        if [ "$TF_DRY_RUN" -eq 1 ]; then say_info "Dry run: would add ${TF_PREFIX} to ${TF_RC_FILE}"; return; fi
        mkdir -p -- "$(dirname -- "$TF_RC_FILE")"
        if [ -f "$TF_RC_FILE" ] && grep -Fx -- "$TF_PATH_LINE" "$TF_RC_FILE" >/dev/null 2>&1; then
            say_ok "${TF_RC_FILE} already configures ${TF_PREFIX}"
        else
            printf '\n# TensorFold\n%s\n' "$TF_PATH_LINE" >> "$TF_RC_FILE"
            say_ok "Updated ${TF_RC_FILE} with ${TF_PREFIX}"
        fi
        say_info "Reload your shell or run: ${TF_PATH_LINE}"
    else
        say_info "Add TensorFold to your PATH (or rerun with --modify-path):"
        printf '  %s\n' "$TF_PATH_LINE"
    fi
}

main() {
    parse_args "$@"
    validate_base_url "$TF_BASE_URL"
    detect_platform
    detect_gpu
    resolve_prefix

    say_step "TensorFold installer"
    say_info "Platform: ${TF_PLATFORM} (backend: ${TF_BACKEND})"
    say_info "Hardware: ${TF_GPU_SUMMARY}"
    [ -z "$TF_GPU_GUIDANCE" ] || say_warn "$TF_GPU_GUIDANCE"
    ensure_supported_release_backend

    [ "$TF_DRY_RUN" -eq 0 ] && TF_TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/tensorfold-install.XXXXXX")
    resolve_version

    tf_edition="standard (zero Myelin)"; tf_suffix=""
    [ "$TF_WITH_MYELIN" -eq 1 ] && tf_edition="myelin (opt-in)" && tf_suffix="-myelin"

    if [ "$TF_VERSION" = "latest" ]; then
        tf_asset="tensorfold-<version>-${TF_PLATFORM}${tf_suffix}.tar.gz"
        tf_archive_url="${TF_BASE_URL}/v<version>/${tf_asset}"
    else
        tf_asset="tensorfold-${TF_VERSION}-${TF_PLATFORM}${tf_suffix}.tar.gz"
        tf_archive_url="${TF_BASE_URL}/v${TF_VERSION}/${tf_asset}"
    fi
    tf_checksum_url="${tf_archive_url}.sha256"
    tf_sig_url="${tf_checksum_url}.sig"

    say_info "Edition: ${tf_edition}"
    say_info "Version:  ${TF_VERSION}"
    say_info "Archive:  ${tf_asset}"
    say_info "URL:      ${tf_archive_url}"
    say_info "Checksum: ${tf_checksum_url}"
    say_info "Sig:      ${tf_sig_url}"
    say_info "Install:  ${TF_PREFIX}/tensorfold"

    if [ "$TF_DRY_RUN" -eq 1 ]; then
        handle_path
        say_ok "Dry run complete; no files were downloaded or modified."
        return
    fi

    say_step "Downloading and verifying archive"
    tf_archive_path="${TF_TMP_DIR}/${tf_asset}"
    tf_checksum_path="${TF_TMP_DIR}/${tf_asset}.sha256"
    tf_sig_path="${TF_TMP_DIR}/${tf_asset}.sha256.sig"
    fetch_file "$tf_archive_url" "$tf_archive_path"
    fetch_file "$tf_checksum_url" "$tf_checksum_path"
    fetch_file "$tf_sig_url" "$tf_sig_path"
    verify_signature "$tf_checksum_path" "$tf_sig_path" "$tf_asset"
    verify_sha256 "$tf_archive_path" "$tf_checksum_path" "$tf_asset"

    say_step "Extracting and installing tensorfold"
    check_archive_members "$tf_archive_path"
    tf_extract_dir="${TF_TMP_DIR}/extract"
    mkdir -p -- "$tf_extract_dir"
    tar -xzf "$tf_archive_path" -C "$tf_extract_dir"
    verify_extracted_tree "$tf_extract_dir"
    tf_root=$(find_extracted_root "$tf_extract_dir")

    tf_src_bin=""
    if [ -d "${tf_root}/bin" ] && [ ! -L "${tf_root}/bin" ]; then
        if [ -f "${tf_root}/bin/tensorfold-native" ] && [ ! -L "${tf_root}/bin/tensorfold-native" ]; then
            tf_src_bin="${tf_root}/bin/tensorfold-native"
        elif [ -f "${tf_root}/bin/tensorfold" ] && [ ! -L "${tf_root}/bin/tensorfold" ]; then
            tf_src_bin="${tf_root}/bin/tensorfold"
        fi
    fi
    [ -n "$tf_src_bin" ] || die "Release archive is missing regular bin/tensorfold-native (or bin/tensorfold)."

    mkdir -p -- "$TF_PREFIX"
    atomic_install_file "$tf_src_bin" "${TF_PREFIX}/tensorfold" 755
    say_ok "Installed ${TF_PREFIX}/tensorfold"
    for tf_extra_bin in tensorfold-dsv41 tf-dsv41; do
        if [ -f "${tf_root}/bin/${tf_extra_bin}" ] && [ ! -L "${tf_root}/bin/${tf_extra_bin}" ]; then
            atomic_install_file "${tf_root}/bin/${tf_extra_bin}" "${TF_PREFIX}/${tf_extra_bin}" 755
            say_ok "Installed ${TF_PREFIX}/${tf_extra_bin}"
        fi
    done

    tf_libs_installed=0
    for tf_lib_dir in "${tf_root}/lib" "${tf_root}/bin"; do
        [ -d "$tf_lib_dir" ] && [ ! -L "$tf_lib_dir" ] || continue
        for tf_lib in "$tf_lib_dir"/libtfgrammar.*; do
            [ -f "$tf_lib" ] && [ ! -L "$tf_lib" ] || continue
            tf_lib_base=$(basename -- "$tf_lib")
            atomic_install_file "$tf_lib" "${TF_PREFIX}/${tf_lib_base}" 755
            say_ok "Preserved ${TF_PREFIX}/${tf_lib_base}"
            tf_libs_installed=$((tf_libs_installed + 1))
        done
    done
    [ "$tf_libs_installed" -gt 0 ] || say_info "No bundled libtfgrammar library in archive; continuing."

    if [ -d "${tf_root}/share/tensorfold" ] && [ ! -L "${tf_root}/share/tensorfold" ] && [ "$(basename -- "$TF_PREFIX")" = "bin" ]; then
        tf_share_parent="$(dirname -- "$TF_PREFIX")/share"
        if mkdir -p -- "$tf_share_parent/tensorfold" 2>/dev/null; then
            cp -RP -- "${tf_root}/share/tensorfold/." "$tf_share_parent/tensorfold/"
            say_ok "Installed runtime assets into ${tf_share_parent}/tensorfold"
        fi
    fi

    handle_path
    say_step "Next steps"
    say_info "Start and verify a model: tensorfold start --check"
    say_info "Configure coding agents:  tensorfold setup claude-code"
}

main "$@"
