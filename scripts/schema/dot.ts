import { readFile, writeFile } from "node:fs/promises";
import { dot } from "../../src/schema.js";

const files = [
  "fixtures/data.json",
  "fixtures/corpora/manifest.json",
  "fixtures/controlled/seed/registry.json",
  "fixtures/books/corpus/run.json",
  "fixtures/benchmark/held/report.json",
  "fixtures/benchmark/document/structure.json",
  "fixtures/benchmark/.checkpoint.json",
  "fixtures/benchmark/documents/checkpoint.json",
  "fixtures/benchmark/dead/letter.json",
  "fixtures/corpora/.checkpoint.json",
  "fixtures/corpora/dead/letter.json",
];
for (const file of files) {
  try {
    const data = JSON.parse(await readFile(file, "utf8"));
    const depth = file.endsWith("document/structure.json") ? 0 : 2;
    await writeFile(file, `${JSON.stringify(dot(data), null, depth)}\n`);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }
}
