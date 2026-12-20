# Multi-stage Dockerfile for building and running shojs on x86-64-v3 Linux.
# Note: shojs uses Linux 6.1+ io_uring; Docker's default seccomp profile blocks
# io_uring_setup, so run with `--security-opt seccomp=unconfined` (or a custom
# seccomp profile permitting io_uring_setup, io_uring_enter, io_uring_register).
FROM ubuntu:24.04 AS builder

ARG RUST_TOOLCHAIN=1.96.0
ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gcc \
      libc6-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" --target wasm32-unknown-unknown

WORKDIR /src
COPY . .
RUN cargo build -p shojs --release --locked

FROM ubuntu:24.04 AS runtime

LABEL org.opencontainers.image.title="shojs" \
      org.opencontainers.image.description="Node.js-compatible pure-Rust JS/WASM runtime powered by shoken" \
      org.opencontainers.image.source="https://github.com/jgarzik/sho" \
      org.opencontainers.image.licenses="GPL-3.0-only"

COPY --from=builder /src/target/release/shojs /usr/local/bin/shojs
COPY --from=builder /src/LICENSE /usr/share/licenses/shojs/LICENSE
RUN mkdir -p /work && chown ubuntu:ubuntu /work

USER ubuntu
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/shojs"]
