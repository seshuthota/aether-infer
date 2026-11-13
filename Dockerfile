# `aether serve` as one `docker run` (plan release-and-llamacpp-compat.md,
# section 3.5). CPU only: the Vulkan and Hexagon builds need a GPU, a DSP and
# their SDKs at build time, which a server image does not have.
#
#   docker build -t aether .
#   docker run -v "$PWD/testdata/gguf:/models:ro" -p 8080:8080 aether \
#     -m /models/smollm2-360m-instruct-q8_0.gguf

FROM rust:1.98-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY bench ./bench
RUN cargo build --release -p aether-cli --bin aether \
    && strip target/release/aether

FROM debian:bookworm-slim
LABEL org.opencontainers.image.title="aether" \
      org.opencontainers.image.description="An OpenAI-compatible server for the Aether inference engine" \
      org.opencontainers.image.source="https://github.com/seshuthota/aether-infer" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0"
RUN useradd --system --uid 10001 --home-dir /models --shell /usr/sbin/nologin aether \
    && mkdir -p /models \
    && chown aether:aether /models
COPY --from=build /src/target/release/aether /usr/local/bin/aether
USER aether
WORKDIR /models
EXPOSE 8080
ENTRYPOINT ["aether", "serve", "--host", "0.0.0.0"]
