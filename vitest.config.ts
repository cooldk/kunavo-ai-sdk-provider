import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    testTimeout: 30_000,
    hookTimeout: 120_000,
  },
  resolve: {
    alias: {
      // The README's samples import the package by its name.
      "kunavo-ai-sdk-provider": fileURLToPath(new URL("./src/index.ts", import.meta.url)),
    },
  },
});
