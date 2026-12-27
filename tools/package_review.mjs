#!/usr/bin/env node
// Export a committed source snapshot; the public repository retains full history.
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const usage = 'Usage: node tools/package_review.mjs [--include-drafts] [OUTPUT_DIRECTORY]';
const drafts = args[0] === '--include-drafts';
if (drafts) args.shift();
function git(argv) {
  const result = spawnSync('git', argv, { cwd: root, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 });
  if (result.error || result.status !== 0) throw new Error(String(result.error || result.stderr));
  return result.stdout.trim();
}
const sha = file => createHash('sha256').update(readFileSync(file)).digest('hex');

try {
  if (args.length === 1 && args[0] === '--help') {
    console.log(usage);
    process.exit(0);
  }
  if (args.length > 1 || args.some(a => a.startsWith('--'))) throw new Error(usage);
  if (git(['status', '--porcelain', '--untracked-files=normal'])) {
    throw new Error('Commit or set aside working-tree changes before exporting. Only committed files belong in the review snapshot.');
  }
  const commit = git(['rev-parse', 'HEAD']);
  const parent = resolve(args[0] || join(root, '.moonmetax/submission'));
  mkdirSync(parent, { recursive: true });
  const output = mkdtempSync(join(parent, `moonmetax-${commit.slice(0, 12)}-`));
  const zip = join(output, 'moonmetax-source.zip');
  git(['archive', '--format=zip', '--prefix=moonmetax/', '--output', zip, commit]);
  const copies = {
    'acceptance.md': 'docs/ACCEPTANCE.md',
    'demo.md': 'docs/DEMO.md',
    'attainment.md': 'docs/ATTAINMENT.md',
    ...(drafts ? {
      'application.md': 'docs/APPLICATION.md',
      'application.pdf': 'output/pdf/moonmetax-application.pdf',
      'submission-status.md': 'docs/SUBMISSION.md',
    } : {}),
  };
  const repository = 'https://github.com/bzf0654-coder/moonmetax';
  for (const [name, source] of Object.entries(copies)) {
    if (name.startsWith('application.')) {
      copyFileSync(join(root, source), join(output, name));
      continue;
    }
    // Standalone copies must keep working outside docs/. Pin every relative
    // link to the reviewed commit, including links to example directories.
    const text = readFileSync(join(root, source), 'utf8').replace(
      /\]\((?!https?:|#)([^)]+)\)/g, (_, href) => {
        const path = new URL(href, 'https://local/' + source);
        const kind = statSync(join(root, decodeURIComponent(path.pathname))).isDirectory() ? 'tree' : 'blob';
        return '](' + repository + '/' + kind + '/' + commit + path.pathname + path.hash + ')';
      });
    writeFileSync(join(output, name), text);
  }
  const manifest = {
    schema_version: 1,
    repository,
    commit,
    commit_count: Number(git(['rev-list', '--count', commit])),
    scope: 'committed source snapshot, review guide and device analysis' + (drafts ? ' with historical drafts' : ''),
    module: {
      name: 'bzf0654-coder/moonmetax',
      version: git(['show', commit + ':moon.mod']).match(/^version\s*=\s*"([^"]+)"/m)[1],
      url: 'https://mooncakes.io/docs/bzf0654-coder/moonmetax',
    },
    registration_submitted: true,
    registration_evidence: 'December application history, personal fields omitted',
    organizer_accepted: null,
    device_validation: 'historical results only; packaging does not execute or certify device code',
    files: Object.fromEntries(['moonmetax-source.zip', ...Object.keys(copies)].map(name => [name, { sha256: sha(join(output, name)) }])),
  };
  writeFileSync(join(output, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  console.log(JSON.stringify({ ok: true, directory: output, commit, commit_count: manifest.commit_count }));
} catch (error) {
  console.error(JSON.stringify({ ok: false, error: error.message }));
  process.exitCode = 1;
}
