// Inspect the compiler that moon actually invokes, not the date of the CLI.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';

function supported(version) {
  const token = version.trim().split(/\s+/)[0];
  const parsed = /^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/.exec(token);
  if (!parsed) return false;
  const [, major, minor, patch, stage] = parsed;
  if (Number(major) !== 1) return Number(major) > 1;
  if (minor !== '0' || patch !== '0' || !stage) return true;
  const rc = /^rc\.?([1-9]\d*)$/.exec(stage);
  return rc !== null && Number(rc[1]) >= 3;
}

for (const value of ['v1.0.0-rc3+59b6157b9 (2026-12-22)', '1.0.0-rc.3', 'v1.0.0-rc10',
  '1.0.0', '1.0.1', 'v1.1.0-beta.1', 'v2.0.0']) assert.equal(supported(value), true, value);
for (const value of ['0.1.20261218', '0.99.0', '1.0.0-alpha.4', 'v1.0.0-rc2+abc',
  '1.0.0-rc3oops', '1.0', 'unknown', '']) assert.equal(supported(value), false, value);

const items = JSON.parse(execFileSync('moon', ['version', '--all', '--json'], { encoding: 'utf8' })).items;
const versions = items.filter(item => item.name === 'moonc').map(item => item.version);
assert.equal(versions.length, 1, 'Expected a single moonc in moon version --all --json');
const version = versions[0];
if (!supported(version)) throw Error('Requires moonc >= 1.0.0-rc3, found ' + version);
console.log('Verified moonc ' + version + ' (minimum 1.0.0-rc3)');
if (process.env.GITHUB_ACTIONS === 'true') {
  const note = JSON.stringify({ sha: process.env.GITHUB_SHA, moonc: version, minimum: '1.0.0-rc3' });
  console.log('::notice title=MoonBit compiler version::' + note.replaceAll('%', '%25'));
}
