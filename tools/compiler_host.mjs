import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
// Pass raw JSON through the standard MoonBit argv interface without relying
// on OS command-line length limits or parsing away duplicate object keys.
const input = readFileSync(0, 'utf8');
if (process.argv[3] === '--analyze') process.argv.push(...JSON.parse(input));
else process.argv.push(input);
await import(pathToFileURL(process.argv[2]).href);
