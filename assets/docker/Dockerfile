# syntax=docker/dockerfile:1
FROM python:3.12-trixie AS runtime
WORKDIR /app
ENV VIRTUAL_ENV=/opt/applio PATH="/opt/applio/bin:$PATH"
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libfontconfig1 fonts-dejavu-core libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements*.txt ./
ARG TORCH_BACKEND=cpu
RUN python -m venv "$VIRTUAL_ENV" && \
    pip install --no-cache-dir torch==2.11.0 --index-url "https://download.pytorch.org/whl/$TORCH_BACKEND" && \
    pip install --no-cache-dir -r requirements.txt

FROM rust:1-trixie AS rust
FROM runtime AS build
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup PATH="/usr/local/cargo/bin:$PATH"
RUN apt-get update && apt-get install -y --no-install-recommends libfontconfig1-dev pkg-config
COPY Cargo.toml Cargo.lock ./
COPY .cargo .cargo
COPY assets/config_template.json assets/tts_voices.json assets/
COPY backend backend
RUN cargo build --locked --release --no-default-features && target/release/applio --version

FROM runtime
COPY . .
COPY --from=build /app/target/release/applio /usr/local/bin/applio
EXPOSE 6969
VOLUME ["/app/logs", "/app/models"]
CMD ["python", "app.py", "--client", "--server-name", "0.0.0.0", "--port", "6969"]
