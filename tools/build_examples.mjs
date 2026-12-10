import { readdirSync, mkdirSync } from 'node:fs';
import { dirname, resolve, join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const usage = 'Usage: node tools/build_examples.mjs [OUTPUT_DIRECTORY] [INPUT_DIRECTORY]';
const args = process.argv.slice(2);
try {
  if (args.length === 1 && args[0] === '--help') {
    console.log(usage);
    process.exit(0);
  }
  if (args.length > 2 || args.some(a => a.startsWith('--'))) throw new Error(usage);
  const output = resolve(args[0] || join(root, 'generated'));
  const input = resolve(args[1] || join(root, 'examples'));
  const files = readdirSync(input, { withFileTypes: true })
    .filter(f => f.isFile() && f.name.endsWith('.json')).map(f => f.name).sort();
  if (!files.length) throw new Error(`No JSON examples found: ${input}`);
  mkdirSync(output, { recursive: true });
  for (const file of files) {
    const p = spawnSync(process.execPath, [join(root, 'bin/moonmetax.mjs'), 'compile', join(input, file), '--out', join(output, file.slice(0, -5))], {
      cwd: root, encoding: 'utf8',
    });
    if (p.error || p.status !== 0) throw new Error(`${file}: ${p.error || p.stderr}`);
    console.log(p.stdout.trim());
  }
} catch (error) {
  console.error(JSON.stringify({ ok: false, error: error.message }));
  process.exitCode = 1;
}
