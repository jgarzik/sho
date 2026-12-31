import { createRequire } from 'node:module';
import { balanced } from 'balanced-match';
import { expand } from 'brace-expansion';

const require = createRequire(import.meta.url);
const match = require('balanced-match');
const braces = require('brace-expansion');
const input = 'a{b{c}d}e';
const pattern = 'src/{foo,bar}/{1..3}.js';
const [mode, count] = process.argv.slice(2);

if (mode === 'startup') {
  console.log(JSON.stringify([
    balanced('{', '}', input), match.balanced('{', '}', input),
    expand(pattern), braces.expand(pattern),
    require.resolve('balanced-match').endsWith('/dist/commonjs/index.js'),
    import.meta.resolve('brace-expansion').endsWith('/dist/esm/index.js')
  ]));
} else {
  const jobs = {
    resolve: () => require.resolve('balanced-match').length,
    require: () => Number(require('brace-expansion') === braces),
    balanced: i => balanced('{', '}', input + i).post.length,
    expand: i => expand(pattern + i)[5].length
  };
  async function run(n) {
    let sum = 0;
    if (mode === 'import') {
      for (let i = 0; i < n; i++) {
        sum += Number((await import('balanced-match')).balanced === balanced);
      }
    } else {
      const job = jobs[mode];
      for (let i = 0; i < n; i++) sum += job(i);
    }
    return sum;
  }
  await run(Number(count));
  const start = process.hrtime.bigint();
  const sum = await run(Number(count));
  console.log(String(sum), String(process.hrtime.bigint() - start));
}
