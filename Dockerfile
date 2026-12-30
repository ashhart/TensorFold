# The signed Linux release archive in an image. Build, run and limits: docs/evaluating.md#container.
FROM nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701 AS fetch
ARG TENSORFOLD_VERSION=1.5.1
ARG TARGETARCH
# Rolling Ubuntu security updates prune old .deb versions; stage 1 stays minimal and cleans apt state.
RUN DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 update \
    && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
      ca-certificates curl openssl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
COPY packaging/runtime-trust.json /fetch/trust.json
WORKDIR /fetch
# Verify version, Ed25519 signature over the checksum, archive SHA-256, then every unpacked file's checksum.
RUN set -eu; \
    printf '%s' "$TENSORFOLD_VERSION" | awk -F. 'NF==3 && $1~/^(0|[1-9][0-9]*)$/ && $2~/^(0|[1-9][0-9]*)$/ && $3~/^(0|[1-9][0-9]*)$/ {ok=1} END{exit !ok}'; \
    case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
      amd64) p=linux-x86_64 ;; \
      arm64) p=linux-aarch64 ;; \
      *) echo "no TensorFold release archive for ${TARGETARCH:-this CPU}" >&2; exit 1 ;; \
    esac; \
    a="tensorfold-$TENSORFOLD_VERSION-$p.tar.gz"; \
    u="https://github.com/ashhart/TensorFold/releases/download/v$TENSORFOLD_VERSION"; \
    curl -fsSLO "$u/$a" -fsSLO "$u/$a.sha256" -fsSLO "$u/$a.sha256.sig"; \
    sed -n 's/.*"ed25519PublicKey": *"\([^"]*\)".*/\1/p' trust.json | sed 's/\\n/\n/g' > release.pem; \
    { printf 'tensorfold-native-checksum-v1\n'; cat "$a.sha256"; } > signed; \
    openssl pkeyutl -verify -pubin -inkey release.pem -rawin -in signed -sigfile "$a.sha256.sig"; \
    awk -v f="$a" 'NR==1 && NF==2 && $1~/^[0-9a-fA-F]{64}$/ && $2==f {ok=1} END{exit !(ok && NR==1)}' "$a.sha256"; \
    sha256sum -c "$a.sha256"; \
    mkdir /opt/tensorfold; \
    tar --no-same-owner --no-same-permissions -xzf "$a" -C /opt/tensorfold --strip-components=1; \
    cd /opt/tensorfold && sha256sum --quiet -c SHA256SUMS

FROM nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701 AS runtime
RUN DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 update \
    && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
      ca-certificates libcublas-13-0=13.0.2.14-1 libnccl2=2.30.7-1+cuda13.3 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o ubuntu -g ubuntu /huggingface \
    && printf '%s\n' /usr/local/nvidia/lib /usr/local/nvidia/lib64 > /etc/ld.so.conf.d/zz-nvidia-driver.conf \
    && ldconfig

# The base image sets LD_LIBRARY_PATH, which --confidential refuses and no later ENV can remove. Its files are copied
# into an empty image instead, the settings it needs restated; the loader finds the same folders through ld.so.conf.
FROM scratch
COPY --from=runtime / /
COPY --from=fetch /opt/tensorfold /opt/tensorfold
ENV PATH=/opt/tensorfold/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HF_HOME=/huggingface \
    CUDA_VERSION=13.0.2 \
    NVIDIA_REQUIRE_CUDA="cuda>=13.0" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER ubuntu
EXPOSE 8080
ENTRYPOINT ["tensorfold-native"]
CMD ["--version"]
