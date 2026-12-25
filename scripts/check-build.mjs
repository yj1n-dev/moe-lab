import { readFileSync } from 'node:fs';
import { Script } from 'node:vm';
import assert from 'node:assert/strict';

const html = readFileSync('dist/index.html', 'utf8');
for (const marker of ['/*CSS*/', '/*JS*/', 'NOTICES</pre>']) assert.ok(!html.includes(marker), marker);
assert.match(html, /MoE Lab/);
assert.match(html, /Copyright \(c\) 2026 Eco-Sphere/);
assert.doesNotMatch(html, /<script[^>]*\bsrc\s*=|<link[^>]*rel=["']stylesheet/i);
const scripts = Array.from(html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi));
assert.ok(scripts.length);
for (const [,code] of scripts) new Script(code);
console.log('Verified standalone HTML, scripts and third-party notices.');
