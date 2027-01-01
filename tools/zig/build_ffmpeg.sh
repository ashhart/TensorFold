#!/usr/bin/env bash
# FFmpeg 9.0.2 (PyAV 19.0.1's) for libtfvideo, static PIC, PyAV's decoders only: build_ffmpeg.sh PREFIX [SOURCE_DIR]
set -euo pipefail
version=9.0.2
sha256=8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e
prefix="$(mkdir -p "$1" && cd "$1" && pwd)"
work="${2:-$prefix/src}"
mkdir -p "$work"
cd "$work"
if [ ! -d "ffmpeg-$version" ]; then
  [ -f "ffmpeg-$version.tar.xz" ] || curl -sSfLO "https://ffmpeg.org/releases/ffmpeg-$version.tar.xz"
  echo "$sha256  ffmpeg-$version.tar.xz" | shasum -a 256 -c -
  tar xf "ffmpeg-$version.tar.xz"
fi
# Permissive codecs only, never GPL; the manifest lists the external libs the final link carries, none for decode-only.
codecs=""
encoder_libs=""
if command -v pkg-config >/dev/null && pkg-config --exists openh264 2>/dev/null; then
  codecs="$codecs --enable-libopenh264 --enable-encoder=libopenh264"
  encoder_libs="$encoder_libs openh264"
fi
if command -v pkg-config >/dev/null && pkg-config --exists vpx 2>/dev/null; then
  codecs="$codecs --enable-libvpx --enable-encoder=libvpx_vp8 --enable-encoder=libvpx_vp9"
  encoder_libs="$encoder_libs vpx"
fi
if command -v pkg-config >/dev/null && pkg-config --exists SvtAv1Enc 2>/dev/null; then
  codecs="$codecs --enable-libsvtav1 --enable-encoder=libsvtav1"
  encoder_libs="$encoder_libs SvtAv1Enc"
fi
# FFmpeg's built-in av1 decoder is hardware-only; libdav1d is the permissive software path when it is installed.
if command -v pkg-config >/dev/null && pkg-config --exists dav1d 2>/dev/null; then
  codecs="$codecs --enable-libdav1d --enable-decoder=libdav1d"
  encoder_libs="$encoder_libs dav1d"
fi
cd "ffmpeg-$version"
./configure --prefix="$prefix" --enable-static --disable-shared --enable-pic \
  --disable-programs --disable-doc --disable-network --disable-autodetect --disable-everything \
  --disable-avdevice --disable-avfilter --disable-swresample --disable-gpl --disable-nonfree \
  --enable-avcodec --enable-avformat --enable-swscale \
  --enable-decoder=h264,hevc,vp8,vp9,mpeg4 \
  --enable-encoder=aac \
  --enable-parser=h264,hevc,vp8,vp9,mpeg4video \
  --enable-demuxer=mov,matroska \
  --enable-muxer=mov,mp4,matroska,webm \
  --enable-bsf=vp9_superframe,vp9_superframe_split \
  $codecs
mkdir -p "$prefix/lib"
for lib in $encoder_libs; do echo "$lib"; done > "$prefix/lib/tfvideo-encoders.txt"
make -j"$(getconf _NPROCESSORS_ONLN)"
make install
echo "FFmpeg $version in $prefix"
