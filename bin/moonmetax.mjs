#!/usr/bin/env node
import { readFile, mkdir, writeFile, rename, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve, join } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { spawnSync } from 'node:child_process';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const digest = data => createHash('sha256').update(data).digest('hex');
function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort().map(k => [k, canonical(value[k])]));
  return value;
}
async function compile(raw, profile, replay = false) {
  const compiled = join(root, '_build/js/release/build/cmd/main/main.js');
  if (!existsSync(compiled)) throw new Error('Build the compiler first: moon build --target js --release');
  const args = [join(root, 'tools/compiler_host.mjs'), compiled];
  if (profile !== undefined) args.push('--analyze');
  if (replay) args.push('--replay');
  const child = spawnSync(process.execPath, args, {
    input: profile === undefined ? raw : JSON.stringify([raw, profile]),
    encoding: 'utf8', maxBuffer: 8 * 1024 * 1024,
  });
  if (child.status !== 0) throw new Error(child.stderr || `compiler exited ${child.status}`);
  const result = JSON.parse(child.stdout);
  if (!result.ok) throw new Error(`${result.error.code}: ${result.error.message}`);
  if (profile !== undefined || replay) return result;
  const spec = JSON.parse(raw);
  const compilerHash = digest(await readFile(compiled));
  result.compiler_sha256 = compilerHash;
  result.specification = spec;
  result.source_sha256 = digest(result.source);
  if (result.native?.enabled) {
    result.native.source_sha256 = digest(result.native_source);
  }
  result.cache_key = digest(JSON.stringify(canonical({ spec, compilerHash })));
  return result;
}

async function save(artifact, folder) {
  const destination = resolve(folder);
  const parent = dirname(destination);
  await mkdir(parent, { recursive: true });
  const { source, native_source: cpp, ...manifest } = artifact;
  async function verifyExisting() {
    const previous = JSON.parse(await readFile(join(destination, 'manifest.json'), 'utf8'));
    if (JSON.stringify(canonical(previous)) !== JSON.stringify(canonical(manifest)) ||
        digest(await readFile(join(destination, 'kernel.py'))) !== artifact.source_sha256 ||
        (cpp !== undefined && digest(await readFile(join(destination, 'kernel.cpp'))) !== artifact.native.source_sha256)) {
      throw new Error(`Output already contains a different artifact: ${destination}`);
    }
  }
  if (existsSync(destination)) return verifyExisting();
  const temporary = `${destination}.tmp-${randomUUID()}`;
  await mkdir(temporary);
  try {
    await writeFile(join(temporary, 'kernel.py'), source);
    if (cpp !== undefined) await writeFile(join(temporary, 'kernel.cpp'), cpp);
    await writeFile(join(temporary, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
    try { await rename(temporary, destination); }
    catch (error) {
      if (!existsSync(destination)) throw error;
      await verifyExisting();
    }
  } finally { await rm(temporary, { recursive: true, force: true }); }
}

const usage = `Usage:
  node bin/moonmetax.mjs compile SPEC.json [--out ARTIFACT_DIRECTORY]
  node bin/moonmetax.mjs explain SPEC.json
  node bin/moonmetax.mjs analyze MATRIX.json PROFILE.json
  node bin/moonmetax.mjs replay TIMINGS.json
  node bin/moonmetax.mjs --help | --version

compile writes kernel.py, manifest.json and kernel.cpp for eligible maca_mma or maca_pack_mma targets.
The default output is a content-addressed cache.
explain prints contracts and schedules without executing device code.
analyze reports tiles, padding and a logical bound for supplied anchors.
With task_runs it also checks device samples and reports distance to a target.
replay checks C/X/X/C order, sample counts, precision status and recorded aggregates.
GPU correctness remains pending until independently validated.`;
try {
  const args = process.argv.slice(2);
  if (args.length === 1 && ['--help', '-h'].includes(args[0])) {
    console.log(usage);
    process.exit(0);
  }
  if (args.length === 1 && args[0] === '--version') {
    const metadata = await readFile(join(root, 'moon.mod'), 'utf8');
    const version = metadata.match(/^version\s*=\s*"([^"]+)"/m)?.[1];
    if (!version) throw new Error('Module version is missing from moon.mod');
    console.log(`moonmetax ${version}`);
    process.exit(0);
  }
  const [command, input, flag, output] = args;
  const valid = input && !input.startsWith('-') && (
    (['explain','replay'].includes(command) && args.length === 2) ||
    (command === 'analyze' && args.length === 3 && !flag.startsWith('-')) ||
    (command === 'compile' && (args.length === 2 || (args.length === 4 && flag === '--out' && output && !output.startsWith('-'))))
  );
  if (!valid) {
    throw new Error(usage);
  }
  const profile = command === 'analyze' ? await readFile(flag, 'utf8') : undefined;
  const artifact = await compile(await readFile(input, 'utf8'), profile, command === 'replay');
  if (command === 'compile') {
    const folder = output || join(root, '.moonmetax', 'cache', artifact.cache_key);
    await save(artifact, folder);
    console.log(JSON.stringify({ ok: true, directory: resolve(folder), cache_key: artifact.cache_key, schedule: artifact.schedule,
      schedule_scope: artifact.schedule_scope, native: artifact.native }));
  } else {
    const { source, native_source, ...description } = artifact;
    console.log(JSON.stringify(description, null, 2));
  }
} catch (error) {
  console.error(JSON.stringify({ ok: false, error: error.message }));
  process.exitCode = 1;
}
