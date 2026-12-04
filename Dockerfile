FROM python:3.12-slim-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends g++ make && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN make worker
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /app/build/worker build/worker
COPY scripts/server.py scripts/service.py scripts/
RUN useradd --system app
USER app
ENV HOST=0.0.0.0 PORT=8080
EXPOSE 8080
CMD ["python", "scripts/server.py"]
