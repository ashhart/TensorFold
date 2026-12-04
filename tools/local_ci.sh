#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
zig=${ZIG:-zig}
case "$(uname -s)" in
Linux)
    "$zig" build compile-kernels-all --summary all "$@"
    ;;
Darwin)
    "$zig" build compile-kernels-all --summary all "$@"
    ;;
*)
    echo "compile-kernels-all has Linux CUDA and macOS Metal legs; unsupported host: $(uname -s)" >&2
    exit 2
    ;;
esac
