//! Terminal ownership for node:http relay requests (issue #270).
//! The shared cases replace fetch's I/O boundary and use a small upload limit.
//! The runtime tests also check cancellation of `PiJS` streaming hostcalls after headers.

use pi::extensions_js::PiJsRuntime;
use pi::http_shim::NODE_HTTP_JS;
use pi::scheduler::{DeterministicClock, HostcallOutcome};
use serde_json::{Value, json};

/// The shim's one transport lookup. In `PiJS` it names a frozen host global,
/// so the cases run against a copy of the exact embedded module in which
/// this expression reads a global they can replace. The Node diagnostic
/// uses the same transport and upload-limit substitutions.
const TRANSPORT_LOOKUP: &str = "globalThis.__pi_fetch_for_node_http || globalThis.fetch";
const CASE_TRANSPORT: &str = "globalThis.__httpLifecycleFetch";
// Give the isolated module a small host upload limit so boundary cases
// exercise the real accumulator without allocating a production-sized body.
const REQUEST_LIMIT_LOOKUP: &str = "globalThis.__pi_fetch_max_request_bytes";
const CASE_REQUEST_LIMIT: &str = "4096";

// Also executed against the exact embedded module by the Node diagnostic.
const LIFECYCLE_CASES_JS: &str = r"
globalThis.__httpLifecycleCases = async function(http) {
  const savedFetch = globalThis.__httpLifecycleFetch;
  const { Readable, Writable, promises } = await import('node:stream');
  const results = [];
  const flush = async () => { for (let i = 0; i < 40; i++) await Promise.resolve(); };
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const run = async (name, action) => {
    try { await action(); results.push({ name, passed: true }); }
    catch (error) { results.push({ name, passed: false, error: String(error) }); }
  };
  function bodyFixture(chunks = [], pending = false, readError = null) {
    const state = { reads: 0, cancels: 0, releases: 0, locked: false, canceled: false };
    let position = 0;
    let waiting = null;
    const cancel = () => {
      state.cancels++;
      state.canceled = true;
      if (waiting) { const resolve = waiting; waiting = null; resolve({ done: true }); }
      return Promise.resolve();
    };
    const reader = {
      read() {
        state.reads++;
        if (state.canceled) return Promise.resolve({ done: true });
        if (position < chunks.length) return Promise.resolve({ done: false, value: chunks[position++] });
        if (readError) return Promise.reject(readError);
        if (pending) return new Promise(resolve => { waiting = resolve; });
        return Promise.resolve({ done: true });
      },
      cancel,
      releaseLock() { state.releases++; state.locked = false; },
    };
    return {
      state,
      getReader() {
        if (state.locked) throw new Error('body already locked');
        state.locked = true;
        return reader;
      },
      cancel() {
        if (state.locked) return Promise.reject(new Error('cancel requires reader ownership'));
        return cancel();
      },
    };
  }
  function deferred() {
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    promise.catch(() => {});
    return { promise, resolve, reject };
  }
  function delayedBody(chunks = []) {
    const body = bodyFixture(chunks, true), acknowledgement = deferred();
    const cancel = body.cancel.bind(body);
    body.cancel = reason => Promise.resolve(cancel(reason)).then(() => acknowledgement.promise);
    const acquire = body.getReader.bind(body);
    body.getReader = () => {
      const reader = acquire(), cancel = reader.cancel.bind(reader);
      reader.cancel = reason => Promise.resolve(cancel(reason)).then(() => acknowledgement.promise);
      return reader;
    };
    return { body, acknowledgement };
  }
  const response = body => ({ status: 200, headers: { entries: () => [] }, body });
  function observe(req) {
    const events = { errors: [], closed: 0 };
    req.on('error', error => events.errors.push(error));
    req.on('close', () => events.closed++);
    return events;
  }
  try {
    await run('callback-driven upload can supply another chunk and end', async () => {
      let body, writes = 0, ends = 0;
      globalThis.__httpLifecycleFetch = (_url, opts) => { body = opts.body; return new Promise(() => {}); };
      const req = http.request('https://relay.invalid/', { method: 'POST' });
      req.write('first', error => {
        check(!error, 'first write acknowledged'); writes++;
        req.write(' second', 'utf8', secondError => {
          check(!secondError, 'second write acknowledged'); writes++;
          req.end(' third', () => ends++);
        });
      });
      check(!req.writableEnded && writes === 0, 'callback is asynchronous');
      await flush();
      check(body === 'first second third' && writes === 2 && ends === 1, 'producer completed');
      check(req.writableEnded && req.writableFinished, 'upload reached finish before response headers');
      req.destroy();
    });
    await run('queued write callbacks precede finish', async () => {
      globalThis.__httpLifecycleFetch = () => new Promise(() => {});
      const req = http.request('https://relay.invalid/', { method: 'POST' });
      const order = [];
      req.on('finish', () => order.push('finish'));
      req.write('one', () => order.push('one'));
      req.write('', () => order.push('empty'));
      req.end('two', () => order.push('end'));
      check(req.writableEnded && !req.writableFinished && !order.length, 'finish is deferred');
      await flush();
      check(order.join(',') === 'one,empty,finish,end', 'FIFO before finish, once each');
      req.destroy();
    });
    await run('upload failures settle outstanding write and end callbacks', async () => {
      for (const oversized of [false, true]) {
        let fetches = 0;
        globalThis.__httpLifecycleFetch = () => { fetches++; return new Promise(() => {}); };
        const req = http.request('https://relay.invalid/', { method: 'POST' });
        const events = observe(req), errors = [];
        const reason = new Error('caller stopped upload');
        req.write('prefix', e => errors.push(e));
        if (oversized) req.write('x'.repeat(4096), e => errors.push(e));
        else req.destroy(reason);
        req.end(e => errors.push(e));
        await flush();
        const failure = oversized ? events.errors[0] : reason;
        check(failure && errors.length === (oversized ? 3 : 2) && errors.every(e => e === failure),
          'all pending producers receive the originating error');
        check(!fetches && !req.writableFinished && events.closed === 1, 'failed prefix never sent');
      }
    });
    await run('late writes and preflight failures wake callers', async () => {
      globalThis.__httpLifecycleFetch = () => new Promise(() => {});
      const req = http.request('https://relay.invalid/', { method: 'POST' });
      observe(req);
      req.end(); await flush();
      let late, preflight;
      check(!req.write('late', e => { late = e; }), 'late write rejected');
      const invalid = http.request('https://relay.invalid/', { rejectUnauthorized: false });
      const events = observe(invalid);
      invalid.end(e => { preflight = e; });
      await flush();
      check(late?.code === 'ERR_STREAM_WRITE_AFTER_END', 'late producer notified');
      check(preflight && preflight === events.errors[0] && events.closed === 1, 'end reports preflight error');
    });
    await run('encoded writes and final chunks deliver their original bytes', async () => {
      let body;
      globalThis.__httpLifecycleFetch = (_url, opts) => { body = opts.body; return new Promise(() => {}); };
      const req = http.request('https://relay.invalid/', { method: 'POST' });
      req.write('00fFa', 'hex');
      req.write('41xx42', 'hex');
      req.write(' /\n8 ? A=ignored', 'base64');
      req.write('-_8', 'base64url');
      req.write('A', 'base64');
      req.write('\u0141Q==', 'base64');
      req.write('\u0146\u0146', 'hex');
      req.write('\u00e9', 'latin1');
      req.write('Z', 'UTF-16LE');
      req.end('w6k=', 'BASE64');
      await flush();
      check(body instanceof Uint8Array &&
        Array.from(body).join(',') === '0,255,65,255,192,251,255,1,255,233,90,0,195,169',
        'encodings, alphabet variants, padding and discarded tails match Node byte semantics');
      req.destroy();
    });
    await run('upload quota counts decoded bytes for encoded text', async () => {
      for (const overflow of [false, true]) {
        let body, fetches = 0;
        globalThis.__httpLifecycleFetch = (_url, opts) => {
          body = opts.body; fetches++; return new Promise(() => {});
        };
        const req = http.request('https://relay.invalid/', { method: 'POST' });
        const events = observe(req);
        req.write('ff'.repeat(4095), 'hex');
        if (overflow) req.end('A', 'ucs-2');
        else req.end(' '.repeat(8192) + 'gA==', 'base64');
        await flush();
        if (overflow) {
          check(fetches === 0 && events.errors[0]?.code === 'ERR_PIJS_BODY_TOO_LARGE', 'oversized decoded body rejected');
        } else {
          check(fetches === 1 && body.length === 4096 && body[0] === 255 && body[4095] === 128,
            'large encoded representation fits the decoded byte quota');
          req.destroy();
        }
      }
    });
    await run('unrecognized upload encoding leaves the request writable', async () => {
      let body, failure;
      globalThis.__httpLifecycleFetch = (_url, opts) => { body = opts.body; return new Promise(() => {}); };
      const req = http.request('https://relay.invalid/', { method: 'POST' });
      try { req.end('oops', 'unknown-codec'); } catch (error) { failure = error; }
      check(failure?.code === 'ERR_UNKNOWN_ENCODING' && !req.writableEnded, 'bad codec rejected before state changes');
      req.end('ok'); await flush();
      check(body === 'ok', 'only subsequent valid data was sent');
      req.destroy();
    });
    await run('oversized request writes stop before fetch or finish', async () => {
      for (const oversized of [false, true]) {
        let fetches = 0, finishes = 0;
        globalThis.__httpLifecycleFetch = () => { fetches++; return Promise.resolve(response(null)); };
        const req = http.request('https://relay.invalid/', { method: 'POST' });
        const events = observe(req);
        req.on('finish', () => finishes++);
        if (!oversized) check(req.write('x'.repeat(4095)), 'valid prefix accepted');
        const admitted = req.write(oversized ? new Uint8Array(4097) : '\u00e9');
        check(!admitted && !req.write('ignored'), 'over-limit writes stop the producer');
        req.end(); req.end(); await flush();
        check(fetches === 0 && finishes === 0 && events.closed === 1, 'partial request never sent');
        check(events.errors.length === 1 && events.errors[0].code === 'ERR_PIJS_BODY_TOO_LARGE', 'one body limit error');
      }
    });
    await run('fragmented mixed upload preserves its exact byte limit and snapshot', async () => {
      let received;
      globalThis.__httpLifecycleFetch = (_url, options) => {
        received = options.body;
        return Promise.resolve(response(null));
      };
      const req = http.request('https://relay.invalid/', { method: 'POST' });
      const events = observe(req);
      const mutable = Uint8Array.of(222, 173);
      check(req.write(mutable), 'initial binary write admitted');
      mutable.fill(0);
      for (let i = 0; i < 2046; i++) check(req.write('\u00e9'), 'UTF8 fragment admitted');
      req.end(Uint8Array.of(190, 239)); await flush();
      check(received instanceof Uint8Array && received.byteLength === 4096, 'exact limit accepted');
      check(received[0] === 222 && received[1] === 173 && received[4094] === 190 && received[4095] === 239,
        'binary chunks retain their original bytes');
      check(received.subarray(2, 4094).every((byte, i) => byte === (i % 2 ? 169 : 195)), 'all text blocks preserved in order');
      check(events.closed === 1 && events.errors.length === 0, 'successful upload closes normally');
    });
    await run('text upload encodes each write before joining chunks', async () => {
      let received;
      globalThis.__httpLifecycleFetch = (_url, options) => {
        received = options.body;
        return Promise.resolve(response(null));
      };
      const req = http.request('https://relay.invalid/', { method: 'POST' });
      const events = observe(req);
      req.write('\ufeff\ud83d'); req.write('\ude42'); req.end('\ud83d\ude42');
      await flush();
      check(received === '\ufeff\ufffd\ufffd\ud83d\ude42', 'isolated surrogates and the leading BOM preserve their encoded bytes');
      check(events.closed === 1 && events.errors.length === 0, 'text upload completes');
    });
    await run('HTTP events preserve once ordering and listener receiver', async () => {
      const req = http.request('https://relay.invalid/');
      const calls = [];
      req.on('probe', function(value) {
        check(this === req, 'listener receives emitter'); calls.push('normal:' + value);
      });
      req.prependOnceListener('probe', function(value) {
        check(this === req, 'once listener receives emitter'); calls.push('once:' + value);
      });
      check(req.emit('probe', 1) && req.emit('probe', 2), 'emit reports listeners');
      check(!req.emit('missing'), 'empty emit returns false');
      check(calls.join(',') === 'once:1,normal:1,normal:2', 'once and prepend preserved');
      check(req.listenerCount('probe') === 1, 'once wrapper removed');
      req.destroy();
    });
    await run('HTTP listener changes apply to the next dispatch', async () => {
      const req = http.request('https://relay.invalid/');
      const calls = [];
      const second = () => calls.push('second');
      const later = () => calls.push('later');
      req.once('probe', () => {
        calls.push('first'); req.removeListener('probe', second); req.on('probe', later);
      });
      req.on('probe', second);
      req.emit('probe'); req.emit('probe');
      check(calls.join(',') === 'first,second,later', 'dispatch uses a listener snapshot');
      req.destroy();
    });
    await run('HTTP listener exceptions stop dispatch and keep once removal', async () => {
      const req = http.request('https://relay.invalid/');
      const failure = new Error('observer failure');
      let after = 0, errorEvents = 0;
      req.once('probe', () => { throw failure; });
      req.on('probe', () => after++);
      req.on('error', () => errorEvents++);
      let caught;
      try { req.emit('probe'); } catch (error) { caught = error; }
      check(caught === failure && after === 0 && errorEvents === 0, 'throw reaches teardown boundary');
      req.emit('probe');
      check(after === 1 && req.listenerCount('probe') === 1, 'throwing once listener removed');
      req.destroy();
    });
    await run('fetch rejection is terminal', async () => {
      let signal;
      globalThis.__httpLifecycleFetch = (_url, options) => {
        signal = options.signal;
        return Promise.reject(new Error('relay refused'));
      };
      const req = http.request('https://relay.invalid/');
      const events = observe(req);
      req.end(); await flush();
      check(events.closed === 1 && events.errors.length === 1, 'one error and one close');
      check(events.errors[0].message === 'relay refused', 'original error');
      check(req.destroyed && signal.aborted && req._timeoutId === null, 'transport released');
      req.destroy();
      check(events.closed === 1, 'later destruction is idempotent');
    });
    await run('response callback throw cancels unread body', async () => {
      const body = bodyFixture([], true);
      let signal;
      globalThis.__httpLifecycleFetch = (_url, options) => {
        signal = options.signal; return Promise.resolve(response(body));
      };
      let incoming;
      const req = http.request('https://relay.invalid/', res => {
        incoming = res; throw new Error('response observer failed');
      });
      const events = observe(req);
      req.end(); await flush();
      check(body.state.cancels === 1 && body.state.reads === 0, 'unread body canceled exactly once');
      check(events.closed === 1 && events.errors.length === 1, 'request finalized');
      check(incoming.destroyed && !incoming.complete && signal.aborted, 'not a successful response');
    });
    await run('header iteration failure releases body', async () => {
      const body = bodyFixture([], true);
      globalThis.__httpLifecycleFetch = () => Promise.resolve({
        status: 200, body, headers: { entries() { throw new Error('bad response headers'); } },
      });
      const req = http.request('https://relay.invalid/');
      const events = observe(req);
      req.end(); await flush();
      check(body.state.cancels === 1 && events.closed === 1, 'body owned before header iteration');
      check(events.errors.length === 1, 'failure reported');
    });
    await run('finish listener failure aborts pending headers', async () => {
      const dispatch = deferred();
      let signal;
      globalThis.__httpLifecycleFetch = (_url, options) => {
        signal = options.signal; return dispatch.promise;
      };
      const req = http.request('https://relay.invalid/');
      const events = observe(req);
      req.on('finish', () => { throw new Error('finish observer failed'); });
      req.end(); await flush();
      check(events.closed === 0 && events.errors.length === 1 && signal.aborted, 'pending transport retains terminal ownership');
      dispatch.reject(signal.reason); await flush();
      check(events.closed === 1 && events.errors.length === 1 && signal.aborted, 'pending transport cancelled');
    });
    await run('end listener failure still closes response and request', async () => {
      const body = bodyFixture();
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let closed = 0;
      const req = http.request('https://relay.invalid/', res => {
        res.on('end', () => { throw new Error('end observer failed'); });
        res.on('close', () => closed++);
        res.resume();
      });
      const events = observe(req);
      req.end(); await flush();
      check(closed === 1 && events.closed === 1 && events.errors.length === 1, 'end failure finalized');
      check(!body.state.locked, 'reader released despite end failure');
    });
    await run('data observer failure cancels remaining frames', async () => {
      const body = bodyFixture([new Uint8Array([1]), new Uint8Array([2])], true);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let data = 0, ended = 0, closed = 0, responseErrors = 0;
      const req = http.request('https://relay.invalid/', res => {
        res.on('data', () => { data++; throw new Error('data observer failed'); });
        res.on('end', () => ended++);
        res.on('close', () => closed++);
        res.on('error', () => responseErrors++);
      });
      const events = observe(req);
      req.end(); await flush();
      check(data === 1 && ended === 0, 'no later bytes or successful end');
      check(closed === 1 && responseErrors === 1 && events.closed === 1, 'both lifecycles finalized');
      check(events.errors.length === 1 && body.state.cancels === 1, 'request failure and cancellation');
      check(!body.state.locked && body.state.releases === 1, 'reader released');
    });
    await run('body failure reaches request even when response handles error', async () => {
      const failure = new Error('relay disconnected');
      const body = bodyFixture([new Uint8Array([1])], false, failure);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let ended = 0;
      const req = http.request('https://relay.invalid/', res => {
        res.on('error', () => {}); res.on('end', () => ended++);
        res.resume();
      });
      const events = observe(req);
      req.end(); await flush();
      check(events.errors.length === 1 && events.errors[0] === failure, 'original failure reaches request');
      check(events.closed === 1 && ended === 0 && !body.state.locked, 'not a successful end');
    });
    for (const empty of [false, true]) {
      await run(`end listener destruction closes once (null body=${empty})`, async () => {
        const body = empty ? null : bodyFixture();
        let signal;
        globalThis.__httpLifecycleFetch = (_url, options) => {
          signal = options.signal; return Promise.resolve(response(body));
        };
        let closed = 0, ended = 0;
        const req = http.request('https://relay.invalid/', res => {
          res.on('end', () => { ended++; res.destroy(); });
          res.on('close', () => closed++);
          res.resume();
        });
        const events = observe(req);
        req.end(); await flush();
        check(ended === 1 && closed === 1 && events.closed === 1, 'exactly one end/close');
        check(events.errors.length === 0 && !signal.aborted, 'normal EOF is not abort');
        req.destroy();
        check(events.closed === 1, 'later request destruction is idempotent');
      });
    }
    await run('successful binary response completes without abort', async () => {
      const body = bodyFixture([new Uint8Array([0, 255, 65]), new Uint8Array([66])]);
      let signal, incoming;
      globalThis.__httpLifecycleFetch = (_url, options) => {
        signal = options.signal; return Promise.resolve(response(body));
      };
      const bytes = [];
      let closed = 0, ended = 0;
      const req = http.request('https://relay.invalid/', res => {
        incoming = res;
        res.on('data', chunk => bytes.push(...chunk));
        res.on('end', () => ended++); res.on('close', () => closed++);
      });
      const events = observe(req);
      req.end(); await flush();
      check(JSON.stringify(bytes) === '[0,255,65,66]', 'binary content unchanged');
      check(ended === 1 && closed === 1 && events.closed === 1 && incoming.complete, 'successful completion');
      check(!signal.aborted && body.state.cancels === 0 && !body.state.locked, 'no successful transport abort');
      check(events.errors.length === 0 && req._timeoutId === null, 'no spurious error or timer');
      req.destroy(); incoming.destroy();
      check(closed === 1 && events.closed === 1 && !signal.aborted, 'completed lifecycles are idempotent');
    });
    await run('error listener throw cannot skip request close', async () => {
      const req = http.request('https://relay.invalid/');
      let closed = 0;
      req.on('close', () => closed++);
      req.on('error', () => { throw new Error('observer failed'); });
      try { req.destroy(new Error('failed')); } catch (_) {}
      req.destroy();
      check(closed === 1 && req.destroyed, 'request close survives observer');
    });
    await run('error listener throw cannot skip response close', async () => {
      const res = new http.IncomingMessage(200, {}, '');
      let closed = 0;
      res.on('close', () => closed++);
      res.on('error', () => { throw new Error('observer failed'); });
      try { res.destroy(new Error('failed')); } catch (_) {}
      res.destroy();
      check(closed === 1 && res.destroyed, 'response close survives observer');
    });
    await run('response close listener throw cannot skip request cleanup', async () => {
      const body = bodyFixture([], true);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      const req = http.request('https://relay.invalid/', res => {
        res.on('close', () => { throw new Error('close observer failed'); });
      });
      const events = observe(req);
      req.end(); await flush();
      try { req.destroy(new Error('caller cancelled')); } catch (_) {}
      await flush();
      check(events.closed === 1 && events.errors.length === 1, 'request receives terminal events');
      check(body.state.cancels === 1 && !body.state.locked && req._timeoutId === null, 'transport released');
    });
    await run('late fetch after cancellation disposes body', async () => {
      const body = bodyFixture([], true);
      let resolveFetch;
      globalThis.__httpLifecycleFetch = () => new Promise(resolve => { resolveFetch = resolve; });
      let responses = 0;
      const req = http.request('https://relay.invalid/', () => responses++);
      const events = observe(req);
      req.end(); req.abort(); req.abort();
      resolveFetch(response(body)); await flush();
      check(body.state.cancels === 1 && body.state.reads === 0, 'late body disposed');
      check(responses === 0 && events.closed === 1 && events.errors.length === 0, 'no late response');
    });
    for (const action of ['destroy', 'abort', 'timeout']) {
      await run(`request ${action} waits for pending headers and late body disposal`, async () => {
        const savedSet = globalThis.setTimeout, savedClear = globalThis.clearTimeout;
        const timers = new Map();
        let nextId = 0, signal, responses = 0;
        globalThis.setTimeout = fn => { timers.set(++nextId, fn); return nextId; };
        globalThis.clearTimeout = id => timers.delete(id);
        const dispatch = deferred(), { body, acknowledgement } = delayedBody();
        globalThis.__httpLifecycleFetch = (_url, options) => {
          signal = options.signal; return dispatch.promise;
        };
        const req = http.request('https://relay.invalid/', { timeout: action === 'timeout' ? 25 : 0 }, () => responses++);
        const events = observe(req);
        try {
          req.end(); await flush();
          if (action === 'timeout') timers.values().next().value();
          else if (action === 'abort') req.abort();
          else req.destroy();
          await flush();
          check(req.destroyed && signal.aborted && events.closed === 0, 'abort fences promptly but cannot acknowledge a pending fetch');
          check(timers.size === 0 && events.errors.length === Number(action === 'timeout'), 'timer retired and original failure preserved');
          dispatch.resolve(response(body)); await flush();
          check(body.state.cancels === 1 && body.state.reads === 0 && responses === 0, 'late response is cancelled without delivery or reading');
          check(events.closed === 0 && body.state.releases === 0, 'terminal notification waits for late cancellation acknowledgement');
          req.destroy(); req.abort(); await flush();
          check(events.closed === 0 && body.state.cancels === 1, 'repeated stop cannot release or cancel the owner twice');
          acknowledgement.resolve(); await flush();
          check(events.closed === 1 && events.errors.length === Number(action === 'timeout'), 'one close after every admitted owner settles');
          if (action === 'timeout') check(events.errors[0].code === 'ETIMEDOUT', 'timeout is not replaced by cleanup');
        } finally {
          dispatch.resolve(response(body)); acknowledgement.resolve(); req.destroy(); await flush();
          globalThis.setTimeout = savedSet; globalThis.clearTimeout = savedClear;
        }
      });
    }
    for (const original of [false, true]) {
      for (const synchronous of [false, true]) {
        await run(`late body cancellation failure is retained (original=${original}, synchronous=${synchronous})`, async () => {
          const dispatch = deferred(), acknowledgement = deferred();
          const origin = new Error('caller rejected transfer'), cleanup = new Error('late body release failed');
          let cancels = 0, readers = 0, responses = 0, cancellationReason;
          const body = {
            getReader() { readers++; throw new Error('cancelled body must not be read'); },
            cancel(reason) {
              cancels++; cancellationReason = reason;
              if (synchronous) throw cleanup;
              return acknowledgement.promise;
            },
          };
          globalThis.__httpLifecycleFetch = () => dispatch.promise;
          const req = http.request('https://relay.invalid/', () => responses++);
          const events = observe(req), order = [];
          req.on('error', () => order.push('error')); req.on('close', () => order.push('close'));
          try {
            req.end(); req.destroy(original ? origin : undefined); await flush();
            check(events.closed === 0 && events.errors.length === Number(original), 'pending fetch keeps the first failure and defers close');
            dispatch.resolve(response(body)); await flush();
            if (!synchronous) {
              check(events.closed === 0 && cancels === 1, 'asynchronous cleanup remains owned');
              acknowledgement.reject(cleanup); await flush();
            }
            check(cancels === 1 && readers === 0 && responses === 0, 'late cancellation has exactly one owner');
            check(cancellationReason === (original ? origin : undefined), 'cleanup receives the original request reason');
            check(events.errors.length === 1 && events.errors[0] === (original ? origin : cleanup), 'first real failure is retained by identity');
            check(events.closed === 1 && order.join(',') === 'error,close', 'cleanup failure precedes the only close');
          } finally { dispatch.resolve(response(body)); acknowledgement.resolve(); req.destroy(); await flush(); }
        });
      }
    }
    for (const original of [false, true]) {
      await run(`fetch rejection acknowledges requested cancellation (original=${original})`, async () => {
        const dispatch = deferred(), origin = new Error('request stopped');
        let signal;
        globalThis.__httpLifecycleFetch = (_url, options) => { signal = options.signal; return dispatch.promise; };
        const req = http.request('https://relay.invalid/');
        const events = observe(req);
        req.end(); req.destroy(original ? origin : undefined); await flush();
        check(signal.aborted && events.closed === 0, 'signal cancellation is not transport completion');
        dispatch.reject(signal.reason); await flush();
        check(events.closed === 1 && events.errors.length === Number(original), 'expected abort rejection is not a second error');
        if (original) check(events.errors[0] === origin, 'original request failure is retained');
        req.destroy(); check(events.closed === 1, 'late destruction remains idempotent');
      });
    }
    for (const synchronousFailure of [false, true]) {
      await run(`transport can abort during dispatch (throws=${synchronousFailure})`, async () => {
        const { body, acknowledgement } = delayedBody();
        const req = http.request('https://relay.invalid/');
        const events = observe(req);
        let finishes = 0, responses = 0, closedDuringDispatch;
        req.on('finish', () => finishes++); req.on('response', () => responses++);
        globalThis.__httpLifecycleFetch = (_url, { signal }) => {
          req.destroy();
          closedDuringDispatch = events.closed;
          if (synchronousFailure) throw signal.reason;
          return response(body);
        };
        try {
          req.end(); await flush();
          check(closedDuringDispatch === 0, 'transport owner exists before reentrant cancellation');
          if (!synchronousFailure) {
            check(events.closed === 0 && body.state.cancels === 1, 'synchronous response retains asynchronous disposal');
            acknowledgement.resolve(); await flush();
          }
          check(events.closed === 1 && events.errors.length === 0 && finishes === 0 && responses === 0, 'reentrant cancellation terminates once without false success events');
          check(body.state.cancels === Number(!synchronousFailure), 'only an acquired response body is cancelled');
        } finally { acknowledgement.resolve(); req.destroy(); await flush(); }
      });
    }
    for (const paused of [false, true]) {
      await run(`abort releases pending response (paused=${paused})`, async () => {
        const body = bodyFixture([], true);
        globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
        let closed = 0, ended = 0;
        const req = http.request('https://relay.invalid/', res => {
          if (paused) res.pause(); else res.resume();
          res.on('close', () => closed++); res.on('end', () => ended++);
        });
        const events = observe(req);
        req.end(); await flush();
        check(body.state.reads === (paused ? 0 : 1), 'pause does not pull body');
        req.destroy(); req.destroy(); await flush();
        check(closed === 1 && ended === 0 && events.closed === 1, 'abort is terminal without end');
        check(body.state.cancels === 1 && body.state.releases === 1 && !body.state.locked, 'cancel and release exactly once');
      });
    }
    for (const consumeFirst of [false, true]) {
      await run(`external abort retires an idle response (consumed=${consumeFirst})`, async () => {
        const caller = new AbortController(), reason = new Error('relay owner cancelled');
        let incoming, body, pulls = 0, closed = 0, ended = 0;
        const bytes = [], errors = [];
        globalThis.__httpLifecycleFetch = (_url, { signal }) => {
          body = new ReadableStream({
            start(c) { signal.addEventListener('abort', () => c.error(signal.reason), { once: true }); },
            pull(c) { pulls++; c.enqueue(Uint8Array.of(42)); },
          }, { highWaterMark: 0 });
          return Promise.resolve(response(body));
        };
        const req = http.get('https://relay.invalid/', { signal: caller.signal }, res => {
          incoming = res;
          res.on('close', () => closed++); res.on('end', () => ended++);
          res.on('error', error => errors.push(error));
          if (consumeFirst) res.on('data', chunk => { bytes.push(...chunk); res.pause(); });
        });
        const events = observe(req);
        try {
          await flush();
          check(body.locked && pulls === Number(consumeFirst), 'only requested frames are pulled');
          caller.abort(reason); await flush();
          check(events.errors.length === 1 && events.errors[0] === reason, 'request reports original abort');
          check(errors.length === 1 && errors[0] === reason, 'response reports original abort');
          check(events.closed === 1 && closed === 1 && ended === 0 && !incoming.complete, 'both owners closed without EOF');
          check(!body.locked && pulls === Number(consumeFirst) && bytes.length === pulls, 'unlocked without draining');
        } finally { req.destroy(); await flush(); }
      });
    }
    await run('Web EOF preserves the final paused HTTP response frame', async () => {
      const bytes = [];
      const body = new ReadableStream({ start(c) { c.enqueue(Uint8Array.of(42)); c.close(); } });
      let incoming;
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      const req = http.get('https://relay.invalid/', res => { incoming = res; });
      const events = observe(req);
      try {
        await flush();
        check(body.locked && !incoming.complete, 'waits for demand');
        for await (const chunk of incoming) bytes.push(...chunk);
        await flush();
        check(bytes.join(',') === '42' && incoming.complete && !body.locked, 'final frame and EOF delivered');
        check(events.closed === 1 && events.errors.length === 0, 'request closed once');
      } finally { req.destroy(); await flush(); }
    });
    await run('timeout closes a pending body and clears timer', async () => {
      const savedSet = globalThis.setTimeout, savedClear = globalThis.clearTimeout;
      const timers = new Map();
      let nextId = 0;
      globalThis.setTimeout = fn => { timers.set(++nextId, fn); return nextId; };
      globalThis.clearTimeout = id => timers.delete(id);
      try {
        const body = bodyFixture([], true);
        globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
        const req = http.request('https://relay.invalid/', { timeout: 25 });
        const events = observe(req);
        let timedOut = 0;
        req.on('timeout', () => timedOut++);
        req.end(); await flush();
        check(timers.size === 1, 'one active inactivity timer');
        timers.values().next().value(); await flush();
        check(timedOut === 1 && events.closed === 1 && events.errors[0].code === 'ETIMEDOUT', 'timeout delivered');
        check(body.state.cancels === 1 && !body.state.locked && timers.size === 0, 'timeout releases all ownership');
      } finally {
        globalThis.setTimeout = savedSet; globalThis.clearTimeout = savedClear;
      }
    });
    await run('http.get observes preflight rejection without egress', async () => {
      let fetches = 0;
      globalThis.__httpLifecycleFetch = () => { fetches++; throw new Error('unexpected egress'); };
      const req = http.get('https://relay.invalid/', { rejectUnauthorized: false });
      const events = observe(req);
      await flush();
      check(fetches === 0 && events.closed === 1 && events.errors.length === 1, 'rejected before fetch');
      check(events.errors[0].message.includes('host networking'), 'host trust policy preserved');
    });
    await run('IncomingMessage implements the shared Readable contract', async () => {
      const incoming = new http.IncomingMessage(200, {}, '');
      try {
        check(incoming instanceof Readable, 'response is a Readable');
        check(typeof incoming.read === 'function' && typeof incoming.pipe === 'function' &&
          typeof incoming[Symbol.asyncIterator] === 'function', 'read, pipe and async iteration exist');
      } finally { incoming.destroy(); }
    });
    await run('late data consumers receive the complete response', async () => {
      const body = bodyFixture([new Uint8Array([65, 66]), new Uint8Array([0, 255, 67])]);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let incoming, ended = 0;
      const bytes = [];
      const req = http.request('https://relay.invalid/', res => { incoming = res; });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(incoming && events.closed === 0, 'response remains available before consumption');
        incoming.on('data', chunk => bytes.push(...chunk));
        incoming.on('end', () => ended++);
        await flush();
        check(JSON.stringify(bytes) === '[65,66,0,255,67]' && ended === 1, 'late consumer loses no binary bytes or EOF');
        check(incoming.complete && events.closed === 1 && events.errors.length === 0, 'consumption completes request');
        check(body.state.cancels === 0 && body.state.releases === 1, 'successful reader released once');
      } finally { req.destroy(); await flush(); }
    });
    await run('readable consumers pull response bytes with read', async () => {
      const body = bodyFixture([new Uint8Array([65, 66]), new Uint8Array([67])]);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      const bytes = [];
      let ended = 0;
      const req = http.request('https://relay.invalid/', incoming => {
        incoming.on('readable', () => {
          let chunk;
          while ((chunk = incoming.read()) !== null) bytes.push(...chunk);
        });
        incoming.on('end', () => ended++);
      });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(JSON.stringify(bytes) === '[65,66,67]' && ended === 1, 'readable/read preserves response order and EOF');
        check(events.errors.length === 0 && events.closed === 1 && body.state.releases === 1, 'manual reads release request');
      } finally { req.destroy(); await flush(); }
    });
    await run('response pipe stops pulling until a slow writer drains', async () => {
      const body = bodyFixture([new Uint8Array([65]), new Uint8Array([66]), new Uint8Array([67])]);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      const bytes = [];
      let releaseWrite = null, finished = 0;
      const sink = new Writable({ highWaterMark: 1, write(chunk, _encoding, callback) {
        bytes.push(...chunk); releaseWrite = callback;
      } });
      sink.on('finish', () => finished++);
      const req = http.request('https://relay.invalid/', incoming => incoming.pipe(sink));
      const events = observe(req);
      try {
        req.end(); await flush();
        check(body.state.reads === 1 && bytes.length === 1 && finished === 0, 'first blocked write stops source reads');
        await flush();
        check(body.state.reads === 1, 'paused source does not prefetch while sink is blocked');
        for (let count = 1; count <= 3; count++) {
          check(typeof releaseWrite === 'function', 'writer exposes pending completion');
          const release = releaseWrite; releaseWrite = null; release();
          await flush();
          if (count < 3) check(body.state.reads === count + 1 && bytes.length === count + 1, 'each drain admits one next frame');
        }
        check(JSON.stringify(bytes) === '[65,66,67]' && finished === 1, 'pipe delivers each byte once and finishes sink');
        check(events.closed === 1 && events.errors.length === 0 && body.state.cancels === 0, 'pipe EOF is normal completion');
      } finally { req.destroy(); sink.destroy(); await flush(); }
    });
    await run('response async iteration consumes all bytes and EOF', async () => {
      const body = bodyFixture([new Uint8Array([65, 0]), new Uint8Array([255, 66])]);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      const bytes = [];
      let settled = false, failure = null;
      const req = http.request('https://relay.invalid/', incoming => {
        (async () => { for await (const chunk of incoming) bytes.push(...chunk); })().then(
          () => { settled = true; }, error => { failure = error; settled = true; });
      });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(settled && !failure && JSON.stringify(bytes) === '[65,0,255,66]', 'iterator receives binary response and terminates');
        check(events.closed === 1 && events.errors.length === 0 && body.state.cancels === 0, 'iterator EOF is not cancellation');
        check(body.state.releases === 1 && !body.state.locked, 'iterator EOF releases reader');
      } finally { req.destroy(); await flush(); }
    });
    await run('response iterator break cancels live transport exactly once', async () => {
      const body = bodyFixture([new Uint8Array([65]), new Uint8Array([66])], true);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let incoming, first = null, settled = false, failure = null, ended = 0;
      const req = http.request('https://relay.invalid/', res => {
        incoming = res;
        res.on('end', () => ended++);
        (async () => { for await (const chunk of res) { first = Array.from(chunk); break; } })().then(
          () => { settled = true; }, error => { failure = error; settled = true; });
      });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(settled && !failure && JSON.stringify(first) === '[65]', 'iterator delivers first frame before returning');
        check(body.state.reads === 1 && ended === 0 && incoming.destroyed && !incoming.complete, 'break does not drain or report successful EOF');
        check(body.state.cancels === 1 && body.state.releases === 1 && !body.state.locked, 'break cancels and unlocks once');
        check(events.closed === 1 && events.errors.length === 0, 'request closes after iterator owns cancellation');
        incoming.destroy(); req.destroy(); await flush();
        check(body.state.cancels === 1 && body.state.releases === 1 && events.closed === 1, 'later cleanup is idempotent');
      } finally { req.destroy(); await flush(); }
    });
    await run('unconsumed response does not drain an unbounded producer', async () => {
      const body = bodyFixture(Array.from({ length: 64 }, () => new Uint8Array(64 * 1024)));
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let incoming;
      const req = http.request('https://relay.invalid/', res => { incoming = res; });
      const events = observe(req);
      try {
        req.end(); await flush(); await flush();
        check(incoming && body.state.reads <= 1, 'no consumer permits at most one retained transport frame');
        check(!incoming.complete && events.closed === 0 && events.errors.length === 0, 'unconsumed bytes remain available');
        req.destroy(); await flush();
        check(body.state.cancels === 1 && body.state.releases === 1 && !body.state.locked, 'unconsumed response remains cancellable');
      } finally { req.destroy(); await flush(); }
    });
    await run('response decoder preserves split characters and flushes EOF once', async () => {
      const body = bodyFixture([
        new Uint8Array([0xcf]), new Uint8Array([0x80, 0xf0]), new Uint8Array([0x9f]),
        new Uint8Array([0x99, 0x82, 0x68, 0xc3]), new Uint8Array([0xa9, 0x6c, 0x6c, 0x6f, 0xe2]),
      ]);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      const chunks = [];
      let ended = 0;
      const req = http.request('https://relay.invalid/', incoming => {
        incoming.setEncoding('utf8');
        incoming.on('data', chunk => chunks.push(chunk));
        incoming.on('end', () => ended++);
      });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(chunks.every(chunk => typeof chunk === 'string') && chunks.join('') === 'π🙂héllo�', 'split codepoints and malformed final byte decode once');
        check(ended === 1 && events.closed === 1 && events.errors.length === 0, 'decoded response has one EOF');
      } finally { req.destroy(); await flush(); }
    });
    await run('pause during an in-flight body read retains its bytes', async () => {
      const body = bodyFixture([new Uint8Array([65, 66, 67])]);
      const acquire = body.getReader.bind(body);
      let incoming, ended = 0;
      body.getReader = () => {
        const reader = acquire();
        const pull = reader.read.bind(reader);
        reader.read = () => {
          const frame = pull();
          if (body.state.reads === 1) incoming.pause();
          return frame;
        };
        return reader;
      };
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      const bytes = [];
      const req = http.request('https://relay.invalid/', res => {
        incoming = res;
        res.on('data', chunk => bytes.push(...chunk));
        res.on('end', () => ended++);
      });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(body.state.reads === 1 && bytes.length === 0 && ended === 0, 'completed in-flight frame waits while paused');
        incoming.resume(); await flush();
        check(JSON.stringify(bytes) === '[65,66,67]' && ended === 1, 'resume delivers retained frame without loss');
        check(events.closed === 1 && events.errors.length === 0, 'resumed response completes');
      } finally { req.destroy(); await flush(); }
    });
    for (const rejects of [false, true]) {
      await run(`response iterator return owns asynchronous cancellation (rejects=${rejects})`, async () => {
        const { body, acknowledgement } = delayedBody([new Uint8Array([65])]);
        const cleanupFailure = new Error('producer cancellation failed');
        globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
        let incoming, settled = false, failure = null, closed = 0, closedWhileLocked = false, ended = 0;
        const responseErrors = [];
        const req = http.request('https://relay.invalid/', res => {
          incoming = res;
          res.on('error', error => responseErrors.push(error));
          res.on('end', () => ended++);
          res.on('close', () => { closed++; closedWhileLocked = body.state.locked; });
          (async () => { for await (const chunk of res) { check(chunk[0] === 65, 'first byte preserved'); break; } })()
            .then(() => { settled = true; }, error => { failure = error; settled = true; });
        });
        const events = observe(req);
        try {
          req.end(); await flush();
          check(body.state.cancels === 1 && incoming.destroyed, 'early return starts cancellation once');
          check(!settled && closed === 0 && events.closed === 0, 'return and both close events await cancellation');
          check(body.state.locked && body.state.releases === 0, 'reader stays owned until producer acknowledges');
          incoming.destroy(); req.destroy(); await flush();
          check(body.state.cancels === 1 && !settled, 'reentrant cleanup cannot complete or cancel twice');
          if (rejects) acknowledgement.reject(cleanupFailure); else acknowledgement.resolve();
          await flush();
          check(settled && failure === (rejects ? cleanupFailure : null), 'return retains cleanup failure');
          check(closed === 1 && events.closed === 1 && !closedWhileLocked, 'terminal events follow reader release');
          check(body.state.releases === 1 && !body.state.locked && ended === 0, 'one release without false EOF');
          check(events.errors.length === Number(rejects) && responseErrors.length === Number(rejects), 'cleanup failure reaches both owners once');
          if (rejects) check(events.errors[0] === cleanupFailure && incoming.errored === cleanupFailure, 'original cleanup error identity');
        } finally { acknowledgement.resolve(); req.destroy(); await flush(); }
      });
    }
    for (const action of ['destroy', 'abort', 'timeout']) {
      await run(`request ${action} retains an asynchronously cancelling body`, async () => {
        const savedSet = globalThis.setTimeout, savedClear = globalThis.clearTimeout;
        const timers = new Map();
        let nextId = 0;
        globalThis.setTimeout = fn => { timers.set(++nextId, fn); return nextId; };
        globalThis.clearTimeout = id => timers.delete(id);
        const { body, acknowledgement } = delayedBody();
        globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
        let incoming, closed = 0, ended = 0;
        const req = http.request('https://relay.invalid/', { timeout: action === 'timeout' ? 25 : 0 }, res => {
          incoming = res;
          res.on('close', () => closed++); res.on('end', () => ended++); res.resume();
        });
        const events = observe(req);
        try {
          req.end(); await flush();
          check(body.state.reads === 1, 'body read is admitted');
          if (action === 'timeout') timers.values().next().value();
          else if (action === 'abort') req.abort();
          else req.destroy();
          await flush();
          check(req.destroyed && incoming.destroyed && body.state.cancels === 1, 'termination promptly fences both owners');
          check(events.closed === 0 && closed === 0 && body.state.releases === 0, 'close and reader release wait for acknowledgement');
          check(events.errors.length === Number(action === 'timeout') && timers.size === 0, 'originating timeout is reported and timer retired');
          acknowledgement.resolve(); await flush();
          check(events.closed === 1 && closed === 1 && ended === 0, 'both close once without EOF');
          check(!body.state.locked && body.state.releases === 1 && body.state.cancels === 1, 'all known body ownership settled');
        } finally {
          acknowledgement.resolve(); req.destroy(); await flush();
          globalThis.setTimeout = savedSet; globalThis.clearTimeout = savedClear;
        }
      });
    }
    await run('cancellation acknowledgement also waits for the admitted body read', async () => {
      const read = deferred(), body = bodyFixture([], true);
      const acquire = body.getReader.bind(body);
      body.getReader = () => {
        const reader = acquire();
        reader.read = () => { body.state.reads++; return read.promise; };
        reader.cancel = () => { body.state.cancels++; return Promise.resolve(); };
        return reader;
      };
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let closed = 0;
      const req = http.request('https://relay.invalid/', res => {
        res.on('close', () => closed++); res.resume();
      });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(body.state.reads === 1, 'one pending read');
        req.destroy(); await flush();
        check(body.state.cancels === 1 && closed === 0 && events.closed === 0, 'cancel acknowledgement does not abandon pending read');
        check(body.state.releases === 0 && body.state.locked, 'pending read retains exclusive reader');
        read.resolve({ done: true }); await flush();
        check(closed === 1 && events.closed === 1 && body.state.releases === 1 && !body.state.locked, 'late read settles before terminal ownership release');
      } finally { read.resolve({ done: true }); req.destroy(); await flush(); }
    });
    await run('pipeline failure waits for HTTP cleanup and preserves its first error', async () => {
      const { body, acknowledgement } = delayedBody([new Uint8Array([65])]);
      const origin = new Error('sink failed'), secondary = new Error('cancellation also failed');
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let settled = false, failure = null;
      const sink = new Writable({ write(_chunk, _encoding, callback) { callback(origin); } });
      const req = http.request('https://relay.invalid/', incoming => {
        promises.pipeline(incoming, sink).then(
          () => { settled = true; }, error => { settled = true; failure = error; });
      });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(body.state.cancels === 1 && !settled && events.closed === 0, 'pipeline owns producer teardown');
        acknowledgement.reject(secondary); await flush();
        check(settled && failure === origin, 'secondary cancellation failure cannot mask sink failure');
        check(events.errors.length === 1 && events.errors[0] === origin && events.closed === 1, 'request retains originating failure exactly once');
        check(body.state.releases === 1 && !body.state.locked, 'pipeline finishes after reader release');
      } finally { acknowledgement.resolve(); req.destroy(); sink.destroy(); await flush(); }
    });
    await run('header rejection retains unread body disposal until acknowledgement', async () => {
      const { body, acknowledgement } = delayedBody();
      const origin = new Error('header iterator failed'), secondary = new Error('unread body disposal failed');
      globalThis.__httpLifecycleFetch = () => Promise.resolve({
        status: 200, body, headers: { entries() { throw origin; } },
      });
      const req = http.request('https://relay.invalid/');
      const events = observe(req);
      try {
        req.end(); await flush();
        check(body.state.cancels === 1 && body.state.reads === 0 && events.closed === 0, 'known unread body remains owned');
        check(events.errors.length === 1 && events.errors[0] === origin, 'header failure remains visible during cleanup');
        acknowledgement.reject(secondary); await flush();
        check(events.closed === 1 && events.errors.length === 1 && events.errors[0] === origin, 'disposal failure does not replace the original error');
        check(body.state.releases === 0 && !body.state.locked, 'no reader was unnecessarily acquired');
      } finally { acknowledgement.resolve(); req.destroy(); await flush(); }
    });
    await run('response callback cancellation waits without acquiring a reader', async () => {
      const { body, acknowledgement } = delayedBody();
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      let incoming, closed = 0;
      const req = http.request('https://relay.invalid/', res => {
        incoming = res; res.on('close', () => closed++); res.destroy();
      });
      const events = observe(req);
      try {
        req.end(); await flush();
        check(incoming.destroyed && body.state.cancels === 1 && body.state.reads === 0, 'callback cancellation owns the unopened body');
        check(closed === 0 && events.closed === 0, 'response and request stay pending');
        acknowledgement.resolve(); await flush();
        check(closed === 1 && events.closed === 1 && events.errors.length === 0, 'acknowledged cleanup completes both lifecycles');
        check(body.state.cancels === 1 && body.state.releases === 0 && !body.state.locked, 'no repeated cancel or unnecessary reader lock');
      } finally { acknowledgement.resolve(); req.destroy(); await flush(); }
    });
    await run('successful HTTP close follows the final reader release', async () => {
      const body = bodyFixture([new Uint8Array([65])]);
      globalThis.__httpLifecycleFetch = () => Promise.resolve(response(body));
      const order = [];
      let closedWhileLocked = false, ended = 0;
      const req = http.request('https://relay.invalid/', res => {
        res.on('end', () => { ended++; order.push('end'); });
        res.on('close', () => {
          closedWhileLocked = closedWhileLocked || body.state.locked;
          order.push('response-close');
        });
        res.resume();
      });
      const events = observe(req);
      req.on('close', () => {
        closedWhileLocked = closedWhileLocked || body.state.locked;
        order.push('request-close');
      });
      try {
        req.end(); await flush();
        check(!closedWhileLocked && body.state.releases === 1, 'both close events acknowledge an unlocked reader');
        check(ended === 1 && order.join(',') === 'end,response-close,request-close', 'normal end and close ordering is preserved');
        check(events.errors.length === 0 && events.closed === 1 && body.state.cancels === 0, 'successful EOF is not cancellation');
      } finally { req.destroy(); await flush(); }
    });
    await run('buffered response survives delayed listener attachment', async () => {
      let incoming, ended = 0;
      const bytes = [];
      const req = http.request('https://relay.invalid/', res => { incoming = res; });
      const events = observe(req);
      try {
        req._handleResponse({ status: 201, headers: {}, body_bytes: 'AP9BQg==' });
        await flush();
        check(incoming && incoming.statusCode === 201, 'buffered headers delivered');
        incoming.on('data', chunk => bytes.push(...chunk));
        incoming.on('end', () => ended++);
        await flush();
        check(JSON.stringify(bytes) === '[0,255,65,66]' && ended === 1 && incoming.complete, 'buffered body remains readable until consumed');
        check(events.errors.length === 0, 'buffered consumption reports no spurious failure');
      } finally { req.destroy(); await flush(); }
    });
  } finally {
    globalThis.__httpLifecycleFetch = savedFetch;
  }
  return results;
};
";

#[test]
fn node_http_terminal_lifecycle_contract() {
    assert_eq!(
        NODE_HTTP_JS.matches(TRANSPORT_LOOKUP).count(),
        1,
        "the shim's transport lookup moved; update TRANSPORT_LOOKUP"
    );
    let root = tempfile::tempdir().expect("extension root"); // ubs:ignore test fixture setup
    let module = root.path().join("node_http_under_test.mjs");
    // ubs:ignore test fixture setup
    std::fs::write(
        &module,
        NODE_HTTP_JS
            .replace(TRANSPORT_LOOKUP, CASE_TRANSPORT)
            .replace(REQUEST_LIMIT_LOOKUP, CASE_REQUEST_LIMIT),
    )
    .expect("write module copy");
    futures::executor::block_on(async {
        let runtime = PiJsRuntime::with_clock(DeterministicClock::new(0))
            .await
            .expect("runtime");
        runtime.add_extension_root(root.path().to_path_buf());
        runtime
            .eval(LIFECYCLE_CASES_JS)
            .await
            .expect("case definitions");
        runtime
            .eval(&format!(
                "globalThis.lifecycleResults = null; \
                 import({module:?}).then(__httpLifecycleCases).then(\
                   results => {{ lifecycleResults = results; }}, \
                   error => {{ lifecycleResults = [{{ passed: false, error: String(error) }}]; }}\
                 );"
            ))
            .await
            .expect("start lifecycle cases");
        for _ in 0..32 {
            runtime.drain_microtasks().await.expect("drain cases");
            let result = runtime
                .get_global_json("lifecycleResults")
                .await
                .expect("results");
            if !result.is_null() {
                let cases = result.as_array().expect("case array");
                assert_eq!(cases.len(), 65, "all cases must finish: {result}");
                assert!(
                    cases.iter().all(|case| case["passed"] == true),
                    "lifecycle failure: {result}"
                );
                assert!(runtime.drain_hostcall_requests().is_empty());
                return;
            }
        }
        panic!("HTTP lifecycle cases did not settle");
    });
}

#[test]
fn response_callback_failure_cancels_real_streaming_hostcall() {
    futures::executor::block_on(async {
        let runtime = PiJsRuntime::with_clock(DeterministicClock::new(0))
            .await
            .expect("runtime");
        runtime
            .eval(
                r"
                globalThis.lifecycleResult = { errors: [], closed: 0 };
                import('node:http').then(http => {
                    const request = http.get('https://relay.example/stream', () => {
                        throw new Error('consumer rejected response');
                    });
                    request.on('error', error => lifecycleResult.errors.push(error.message));
                    request.on('close', () => { lifecycleResult.closed++; });
                });
                ",
            )
            .await
            .expect("start request");
        runtime.drain_microtasks().await.expect("enqueue request");
        let requests = runtime.drain_hostcall_requests();
        assert_eq!(requests.len(), 1);
        let request = requests.front().expect("request");
        assert_eq!(request.payload["stream"], true);
        assert!(runtime.is_hostcall_active(&request.call_id));
        runtime.complete_hostcall(
            &request.call_id,
            HostcallOutcome::StreamChunk {
                sequence: 0,
                chunk: json!({ "status": 200, "headers": {} }),
                is_final: false,
            },
        );
        runtime.tick().await.expect("deliver headers");
        runtime
            .drain_microtasks()
            .await
            .expect("cancel failed consumer");
        assert!(!runtime.is_hostcall_active(&request.call_id));
        let result: Value = runtime
            .get_global_json("lifecycleResult")
            .await
            .expect("result");
        assert_eq!(
            result,
            json!({ "errors": ["consumer rejected response"], "closed": 1 })
        );
        assert!(runtime.drain_hostcall_requests().is_empty());
    });
}

#[test]
fn caller_abort_after_headers_retires_unread_http_response_and_hostcall() {
    futures::executor::block_on(async {
        let runtime = PiJsRuntime::with_clock(DeterministicClock::new(0))
            .await
            .expect("runtime");
        runtime
            .eval(
                r"
                globalThis.caller = new AbortController();
                globalThis.events = { request: [], response: [] };
                import('node:http').then(http => {
                    const req = http.get('https://relay.example/stream', { signal: caller.signal }, res => {
                        events.response.push(res.statusCode);
                        res.on('error', e => events.response.push(e.message));
                        res.on('end', () => events.response.push('end'));
                        res.on('close', () => events.response.push('close'));
                    });
                    req.on('error', e => events.request.push(e.message));
                    req.on('close', () => events.request.push('close'));
                });
                ",
            )
            .await
            .expect("start request");
        runtime.drain_microtasks().await.expect("enqueue request");
        let requests = runtime.drain_hostcall_requests();
        assert_eq!(requests.len(), 1);
        let id = &requests[0].call_id;
        runtime.complete_hostcall(
            id,
            HostcallOutcome::StreamChunk {
                sequence: 0,
                chunk: json!({ "status": 200, "headers": {} }),
                is_final: false,
            },
        );
        runtime.tick().await.expect("deliver headers");
        runtime.drain_microtasks().await.expect("pause at headers");
        assert!(runtime.is_hostcall_active(id));
        assert_eq!(
            runtime.get_global_json("events").await.expect("headers"),
            json!({ "request": [], "response": [200] })
        );
        runtime
            .eval("caller.abort(new Error('caller stopped'));")
            .await
            .expect("abort without starting a body read");
        runtime.drain_microtasks().await.expect("settle abort");
        assert!(!runtime.is_hostcall_active(id));
        assert_eq!(
            runtime.get_global_json("events").await.expect("events"),
            json!({ "request": ["caller stopped", "close"], "response": [200, "caller stopped", "close"] })
        );
        assert!(runtime.drain_hostcall_requests().is_empty());
    });
}
