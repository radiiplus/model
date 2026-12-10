import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";

const root = resolve("fixtures/corpora");
const manifest = JSON.parse(await readFile(resolve(root, "manifest.json"), "utf8")) as {
  files: Array<{ id: string; path: string | null; sha256: string | null; bytes: number | null; split: string; "selection.eligible": boolean; status: string }>;
};
const failures: string[] = [];
for (const item of manifest.files) {
  if (item.split === "held.out" && item["selection.eligible"]) failures.push(`${item.id}: held-out is selection eligible`);
  if (!item.path) {
    if (item.status !== "not.acquired.license.unverified" || item.sha256 !== null) failures.push(`${item.id}: excluded artifact metadata is inconsistent`);
    continue;
  }
  if (item.status !== "acquired" || !item.sha256 || item.bytes === null) {
    failures.push(`${item.id}: acquisition is incomplete`);
    continue;
  }
  try {
    const content = await readFile(resolve(root, item.path));
    const sha256 = createHash("sha256").update(content).digest("hex");
    if (sha256 !== item.sha256) failures.push(`${item.id}: SHA-256 mismatch`);
    if (content.byteLength !== item.bytes) failures.push(`${item.id}: byte count mismatch`);
  } catch { failures.push(`${item.id}: file missing (${item.path})`); }
}
if (manifest.files.filter(item => item.split === "held.out").length !== 4) failures.push("expected four held-out controls");
if (failures.length) { console.error(failures.join("\n")); process.exitCode = 1; }
else console.log(`Verified ${manifest.files.filter(item => item.path).length} acquired artifacts, including four held-out controls.`);
