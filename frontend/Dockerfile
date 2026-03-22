FROM oven/bun:1

WORKDIR /app

COPY frontend/package.json .
RUN bun install

COPY frontend/ .
COPY ml_deploy/tfjs_model ./ml_deploy/tfjs_model

EXPOSE 3000

CMD ["bun", "run", "--hot", "src/index.ts"]
