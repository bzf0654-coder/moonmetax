#!/usr/bin/env node
// The fixed shape set exercises geometry gates. Only large_matmul is timed.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const flags = new Set(process.argv.slice(3));
const xor = flags.has('--xor');
const triple = flags.has('--triple') || flags.has('--triple-prefetch');
if (!process.argv[2] || flags.size !== process.argv.length - 3 || (triple && flags.size > 1) ||
    [...flags].some(flag => !['--xor','--pack','--triple','--triple-prefetch'].includes(flag))) {
  throw Error('Usage: node tools/build_mma_suite.mjs OUTPUT_DIRECTORY [[--xor] [--pack] | --triple | --triple-prefetch]');
}
const out = resolve(process.argv[2]);
const template = flags.has('--pack') ? 'c500_pack_mma' : xor ? 'c500_mma_xor' :
  flags.has('--triple') ? 'c500_mma_triple' : triple ? 'c500_mma_prefetch' : 'c500_mma';
const base = JSON.parse(readFileSync(join(root, 'benchmarks', template + '.json'), 'utf8'));
if (xor) base.panel_layout = 'xor';
const cases = [
  ['large_matmul', 2048, 2048, 2048, true],
  ['one_row', 1, 256, 64, true],
  ['odd_rows', 159, 512, 128, true],
  ['one_panel', 160, 768, 192, true],
  ['one_extra_row', 161, 256, 256, true],
  ['partial_band', 817, 1024, 320, true],
  ['last_offset', 164, 3840, 64, true],
  ['unaligned_n', 193, 513, 128, false],
  ['wide_offset', 17, 4096, 128, false],
  ['partial_k', 129, 512, 127, false],
  ['empty', 0, 256, 64, false],
];
if (triple) cases.push(
  ['cycle_6', 173, 256, 384, true],
  ['cycle_7', 160, 512, 448, true],
  ['cycle_8', 321, 256, 512, true],
);
mkdirSync(join(out, 'specs'), { recursive: true });
for (const [name, m, n, k, enabled] of cases) {
  const input = join(out, 'specs', name + '.json');
  writeFileSync(input, JSON.stringify({...base, name, m, n, k}) + '\n', {flag:'wx'});
  const result = spawnSync(process.execPath, [join(root, 'bin/moonmetax.mjs'), 'compile',
    input, '--out', join(out, name)], {encoding:'utf8'});
  if (result.status !== 0) throw Error(result.stderr || result.error);
  if (JSON.parse(result.stdout).native.enabled !== enabled) throw Error('unexpected route: ' + name);
}
writeFileSync(join(out, 'suite.json'), JSON.stringify(cases, null, 2) + '\n', {flag:'wx'});
console.log('Compiled ' + cases.length + ' C500 dispatch cases');
