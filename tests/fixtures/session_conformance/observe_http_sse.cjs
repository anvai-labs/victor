'use strict';

// Test-only transport witness. The lenient diagnostic deliberately does NOT
// implement the preview decoder or establish a business outcome.
const assert = require('node:assert/strict');

function lenientDiagnostic(bytes) {
    let text;
    try {
        text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
    } catch (_) {
        return null;
    }
    let last = null;
    for (const block of text.replace(/\r\n|\r/g, '\n').split('\n\n')) {
        const data = block.split('\n').filter(line => line.startsWith('data: '))
            .map(line => line.slice(6)).join('\n');
        if (!data) continue;
        try {
            const frame = JSON.parse(data);
            if (frame?.event === 'turn_end') last = frame.outcome;
        } catch (_) {
            // Diagnostic intentionally continues on a bad record.
        }
    }
    return last;
}

async function main() {
    const base = new URL(process.argv[2]);
    assert.equal(base.protocol, 'http:');
    assert.equal(base.hostname, '127.0.0.1');
    const observations = {};
    for (const id of process.argv.slice(3)) {
        assert.match(id, /^[a-z_]+$/);
        const response = await fetch(new URL(`/fixture/${id}`, base), {
            redirect: 'error', signal: AbortSignal.timeout(4000),
        });
        assert.equal(response.status, 200);
        assert.match(response.headers.get('content-type'), /^text\/event-stream/);
        const fragments = [];
        let length = 0;
        for await (const data of response.body) {
            length += data.byteLength;
            assert.ok(length <= 4096, 'fixture byte budget exceeded');
            fragments.push(Buffer.from(data));
        }
        const bytes = Buffer.concat(fragments);
        observations[id] = { hex: bytes.toString('hex'), lenient: lenientDiagnostic(bytes) };
    }
    process.stdout.write(JSON.stringify(observations));
}
main().catch(error => { console.error(error.message); process.exitCode = 1; });
