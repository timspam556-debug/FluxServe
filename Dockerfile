FROM gcc:14 AS builder
WORKDIR /app
COPY . .
RUN make worker
FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /app/build/worker build/worker
COPY scripts/server.py scripts/service.py scripts/
RUN useradd --system app
USER app
ENV HOST=0.0.0.0 PORT=8080
EXPOSE 8080
CMD ["python", "scripts/server.py"]
