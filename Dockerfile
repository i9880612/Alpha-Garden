FROM node:24-bookworm-slim AS ui
WORKDIR /ui
RUN npm install --global pnpm@11.7.0 --no-audit --no-fund
COPY webui/package.json webui/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY webui/ ./
RUN pnpm build

FROM python:3.13-slim-bookworm
LABEL org.opencontainers.image.licenses="LicenseRef-MITNC-1.1"
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY LICENSE ./
COPY src/ ./src/
COPY --from=ui /ui/dist/ ./webui/dist/
COPY config/backtest.default.json config/run.default.json ./state/config/
RUN mkdir -p state/data && chown -R 10001:10001 state && chmod 700 state
WORKDIR /app/state
USER 10001:10001
EXPOSE 8787
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "-m", "alpha_garden.cli"]
CMD ["web", "--container", "--assets", "/app/webui/dist"]
