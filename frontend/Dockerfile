FROM oven/bun:1

WORKDIR /app

COPY frontend/package.json .
COPY frontend/bun.lock* .
RUN bun install --frozen-lockfile

COPY frontend/ .
COPY ml_deploy/tfjs_model ./dist/tfjs_model

RUN bun run build.ts --outdir=dist --minify

EXPOSE 3000

CMD ["bun", "run", "src/index.ts"]
