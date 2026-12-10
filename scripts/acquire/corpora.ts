import { createHash } from "node:crypto";
import { copyFile, mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { dot, shape } from "../../src/schema.js";

type Split = "acquisition" | "candidate" | "held.out" | "reference";
type Item = {
  id: string;
  path: string;
  url?: string;
  local?: string;
  source: string;
  license: string;
  "license.url"?: string;
  split: Split;
  "selection.eligible": boolean;
  note?: string;
};

const root = resolve("fixtures/corpora");
const base = "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/491be069d36e378f67c29f183699eea88308ea42";
const items: Item[] = [
  ...(["train", "dev", "test"] as const).map(split => ({
    id: `ud.ewt.${split}`, path: `ud/en.ewt.ud.${split}.conllu`,
    url: `${base}/en_ewt-ud-${split}.conllu`, source: "Universal Dependencies English EWT at commit 491be069d36e378f67c29f183699eea88308ea42",
    license: "CC BY-SA 4.0", "license.url": "https://creativecommons.org/licenses/by-sa/4.0/", split: "acquisition" as const, "selection.eligible": false,
    note: `Corpus partition ${split}; source snapshot pinned to the builder commit.`
  })),
  { id: "wordnet.3", path: "gloss/wordnet.zip", url: "https://cdn.jsdelivr.net/gh/nltk/nltk_data@gh-pages/packages/corpora/wordnet.zip", source: "NLTK data WordNet corpus package, gh-pages snapshot", license: "WordNet 3.0 Princeton University license (included in archive)", "license.url": "https://wordnet.princeton.edu/license-and-commercial-use", split: "acquisition", "selection.eligible": false },
  { id: "basic.english.850", path: "candidates/basic/english/850.txt", url: "https://cdn.jsdelivr.net/gh/ChristopherA/iambic-mnemonic@master/word-lists/basic-english-850.txt", source: "ChristopherA/iambic-mnemonic word-lists/basic-english-850.txt; based on Ogden Basic English", license: "Ogden Basic English list; public-domain status supplied by task, upstream file does not state a separate license", split: "candidate", "selection.eligible": true, note: "Candidate pool only; never loaded as a seed." },
  { id: "alice.11", path: "usage/alice/11.txt", local: "fixtures/books/alice.txt", url: "https://www.gutenberg.org/cache/epub/11/pg11.txt", source: "Project Gutenberg eBook 11, local checked-in copy", license: "Project Gutenberg License and applicable work copyright; preserve the included notice", "license.url": "https://www.gutenberg.org/policy/license.html", split: "acquisition", "selection.eligible": false },
  { id: "frankenstein.84", path: "usage/frankenstein/84.txt", local: "fixtures/books/frankenstein.txt", url: "https://www.gutenberg.org/cache/epub/84/pg84.txt", source: "Project Gutenberg eBook 84, local checked-in copy", license: "Project Gutenberg License and applicable work copyright; preserve the included notice", "license.url": "https://www.gutenberg.org/policy/license.html", split: "acquisition", "selection.eligible": false },
  ...([1342, 2701, 1661, 35] as const).map(id => ({
    id: `gutenberg.${id}`, path: `held/out/pg${id}.txt`, url: `https://www.gutenberg.org/cache/epub/${id}/pg${id}.txt`,
    source: `Project Gutenberg eBook ${id}`, license: "Project Gutenberg License; check the individual ebook notice and applicable local copyright law", "license.url": "https://www.gutenberg.org/policy/license.html",
    split: "held.out" as const, "selection.eligible": false, note: "Control text; excluded from candidate selection and all seed-building inputs."
  })),
  { id: "google.10000.english", path: "reference/google/10000/english.txt", url: "https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english.txt", source: "first20hours/google-10000-english; derived from Peter Norvig compilation", license: "MIT (repository LICENSE.md)", split: "reference", "selection.eligible": false, note: "Optional usage-frequency reference axis only." },
  { id: "google.10000.license", path: "reference/google/10000/license.md", url: "https://raw.githubusercontent.com/first20hours/google-10000-english/master/LICENSE.md", source: "first20hours/google-10000-english LICENSE.md", license: "MIT", split: "reference", "selection.eligible": false, note: "License notice for google-10000-english.txt." }
];

const oxford = {
  id: "oxford.3000", path: null,
  "source.url": "https://www.oxfordlearnersdictionaries.com/us/external/pdf/wordlists/oxford-3000-5000/The_Oxford_3000.pdf",
  source: "Oxford Learner's Dictionaries, official Oxford 3000 word-list PDF",
  license: "Unresolved: official terms restrict use of site Products and no redistribution license for the list was found.",
  "license.url": "https://www.oxfordlearnersdictionaries.com/terms-and-conditions",
  split: "candidate" as const, status: "not.acquired.license.unverified", sha256: null, bytes: null,
  "selection.eligible": false,
  note: "Do not copy or redistribute until Oxford grants or publishes a suitable license."
};

const check = resolve(root, ".checkpoint.json");
const failure = resolve(root, "dead/letter.json");
const registry = resolve(root, "manifest.json");
const checkpoint: { completed: Record<string, { sha256: string; bytes: number }>; "last.batch": number } = await read(check, { completed: {}, "last.batch": -1 });
let dead: Array<{ id: string; url?: string; attempts: number; error: string }> = await read(failure, []);

async function read<T>(path: string, fallback: T): Promise<T> {
  try { return shape(JSON.parse(await readFile(path, "utf8"))) as T; } catch { return fallback; }
}
async function save(path: string, value: unknown) {
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.tmp`;
  await writeFile(temporary, `${JSON.stringify(dot(value), null, 2)}\n`);
  await rename(temporary, path);
}
async function digest(path: string) {
  const content = await readFile(path);
  return { sha256: createHash("sha256").update(content).digest("hex"), bytes: content.byteLength };
}
async function retry(item: Item) {
  let error = "unknown failure";
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      if (item.local) await copyFile(resolve(item.local), resolve(root, item.path));
      else {
        const response = await fetch(item.url!, { signal: AbortSignal.timeout(90000) });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = new Uint8Array(await response.arrayBuffer());
        await writeFile(resolve(root, item.path), data);
      }
      return await digest(resolve(root, item.path));
    } catch (caught) {
      error = caught instanceof Error ? caught.message : String(caught);
      if (attempt < 4) await new Promise(wait => setTimeout(wait, attempt * 1000));
    }
  }
  dead = [...dead.filter(entry => entry.id !== item.id), { id: item.id, url: item.url, attempts: 4, error }];
  await save(failure, dead);
  throw new Error(`${item.id} exhausted retries: ${error}`);
}

await mkdir(root, { recursive: true });
const files: Array<Record<string, unknown>> = [];
const size = 3;
for (let start = 0; start < items.length; start += size) {
  const batch = items.slice(start, start + size);
  for (const item of batch) {
    const prior = checkpoint.completed[item.id];
    let actual: { sha256: string; bytes: number } | undefined;
    if (prior) {
      try { actual = await digest(resolve(root, item.path)); } catch { actual = undefined; }
      if (actual?.sha256 !== prior.sha256) actual = undefined;
    }
    if (!actual) {
      try {
        await mkdir(dirname(resolve(root, item.path)), { recursive: true });
        actual = await retry(item);
        checkpoint.completed[item.id] = actual;
        dead = dead.filter(entry => entry.id !== item.id);
        await save(check, { ...checkpoint, "last.batch": Math.floor(start / size) });
        await save(failure, dead);
      } catch (error) {
        console.error(error instanceof Error ? error.message : String(error));
      }
    }
    files.push({
      id: item.id, path: item.path, source: item.source, "source.url": item.url ?? null,
      license: item.license, "license.url": item["license.url"] ?? null, split: item.split, "selection.eligible": item["selection.eligible"],
      status: actual ? "acquired" : "dead.letter", sha256: actual?.sha256 ?? null,
      bytes: actual?.bytes ?? null, note: item.note ?? null
    });
  }
}

await save(registry, {
  schema: 1,
  "generated.at": new Date().toISOString(),
  "policy.split": { "held.out": "held-out artifacts are never eligible for candidate selection or seed building" },
  acquisition: { "batch.size": size, "retry.artifact": 4, checkpoint: ".checkpoint.json", "dead.letter": "dead/letter.json" },
  files: [...files, oxford]
});
console.log(JSON.stringify({ manifest: registry, acquired: files.filter(file => file.status === "acquired").length, failed: files.filter(file => file.status !== "acquired").map(file => file.id), "held.out": files.filter(file => file.split === "held.out").length, excluded: oxford.id }, null, 2));
