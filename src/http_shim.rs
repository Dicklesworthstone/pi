//! Node.js `http` and `https` shim — pure-JS implementation for the QuickJS
//! extension runtime.
//!
//! Provides `http.request`, `http.get`, `https.request`, `https.get` that route
//! all HTTP traffic through the capability-gated `pi.http()` hostcall. Uses the
//! `EventEmitter` from `node:events` for the standard Node.js event-based API.

/// The JS source for the `node:http` virtual module.
pub const NODE_HTTP_JS: &str = r#"
import EventEmitter from "node:events";
import { StringDecoder } from "node:string_decoder";
import { Readable } from "node:stream";

// ─── STATUS_CODES ────────────────────────────────────────────────────────────

const STATUS_CODES = {
  200: 'OK', 201: 'Created', 204: 'No Content',
  301: 'Moved Permanently', 302: 'Found', 304: 'Not Modified',
  400: 'Bad Request', 401: 'Unauthorized', 403: 'Forbidden',
  404: 'Not Found', 405: 'Method Not Allowed', 408: 'Request Timeout',
  500: 'Internal Server Error', 502: 'Bad Gateway', 503: 'Service Unavailable',
};

const METHODS = [
  'GET', 'HEAD', 'POST', 'PUT', 'DELETE', 'CONNECT',
  'OPTIONS', 'TRACE', 'PATCH',
];

function __pi_http_is_binary_chunk(chunk) {
  if (typeof Buffer !== 'undefined' && Buffer.isBuffer && Buffer.isBuffer(chunk)) {
    return true;
  }
  if (chunk instanceof Uint8Array || chunk instanceof ArrayBuffer) {
    return true;
  }
  return !!(ArrayBuffer.isView && ArrayBuffer.isView(chunk));
}

function __pi_http_to_uint8(chunk) {
  if (typeof Buffer !== 'undefined' && Buffer.isBuffer && Buffer.isBuffer(chunk)) {
    return new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength);
  }
  if (chunk instanceof Uint8Array) {
    return chunk;
  }
  if (chunk instanceof ArrayBuffer) {
    return new Uint8Array(chunk);
  }
  if (ArrayBuffer.isView && ArrayBuffer.isView(chunk)) {
    return new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength);
  }
  return new TextEncoder().encode(String(chunk ?? ''));
}

function __pi_http_clone_body_chunk(chunk) {
  const view = __pi_http_to_uint8(chunk);
  if (typeof Buffer !== 'undefined' && typeof Buffer.from === 'function') {
    return Buffer.from(view);
  }
  return new Uint8Array(view);
}

function __pi_http_join_bytes(chunks) {
  const parts = chunks.map((chunk) => __pi_http_to_uint8(chunk));
  const total = parts.reduce((sum, part) => sum + part.byteLength, 0);
  const merged =
    typeof Buffer !== 'undefined' && typeof Buffer.alloc === 'function'
      ? Buffer.alloc(total)
      : new Uint8Array(total);

  let offset = 0;
  for (const part of parts) {
    merged.set(part, offset);
    offset += part.byteLength;
  }
  return merged;
}

function __pi_http_chunks_to_base64(chunks) {
  const merged = __pi_http_join_bytes(chunks);
  if (typeof globalThis.__pi_base64_encode_bytes_native === 'function') {
    return __pi_base64_encode_bytes_native(merged);
  }

  // Fallback for older runtime bounds
  let binary = '';
  let chunk = [];
  for (let i = 0; i < merged.length; i++) {
    chunk.push(merged[i]);
    if (chunk.length >= 4096) {
      binary += String.fromCharCode.apply(null, chunk);
      chunk.length = 0;
    }
  }
  if (chunk.length > 0) {
    binary += String.fromCharCode.apply(null, chunk);
  }
  return __pi_base64_encode_native(binary);
}

function __pi_http_decode_body_bytes(bodyBytes) {
  const encoded = String(bodyBytes ?? '');
  const binary = globalThis.__pi_base64_decode_native(encoded);
  const out =
    typeof Buffer !== 'undefined' && typeof Buffer.alloc === 'function'
      ? Buffer.alloc(binary.length)
      : new Uint8Array(binary.length);

  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i) & 0xff;
  }
  return out;
}

function __pi_http_decode_chunk(chunk, encoding) {
  if (!encoding || typeof chunk === 'string') {
    return chunk;
  }

  const bytes = __pi_http_to_uint8(chunk);
  if (typeof Buffer !== 'undefined' && typeof Buffer.from === 'function') {
    return Buffer.from(bytes).toString(encoding);
  }
  return new TextDecoder(encoding).decode(bytes);
}

// ─── IncomingMessage ─────────────────────────────────────────────────────────

// The general PiJS EventEmitter isolates listener failures and continues
// dispatch. HTTP callbacks instead own live bodies: a failed callback must
// propagate to the request's teardown boundary, not leave its producer alive.
// Use the public raw-listener API so once wrappers and listener ordering stay
// intact without changing node:events for other extensions.
class HttpEventEmitter extends EventEmitter {
  emit(event, ...args) {
    const listeners = super.rawListeners(event).slice();
    if (listeners.length === 0) {
      if (event === 'error') {
        throw args[0] instanceof Error ? args[0] : new Error(String(args[0]));
      }
      return false;
    }
    for (const listener of listeners) Reflect.apply(listener, this, args);
    return true;
  }
}

class IncomingMessage extends Readable {
  constructor(statusCode, headers, body) {
    // HTTP owns the transport and terminal notifications. The shared readable
    // owns buffering, decoding and consumer demand, but must not auto-destroy
    // the request when its end listener is still running.
    super({ autoDestroy: false });
    this.statusCode = statusCode;
    this.statusMessage = STATUS_CODES[statusCode] || 'Unknown';
    this.headers = headers || {};
    this._body = body || '';
    this._destroyed = false;
    this._closed = false;
    this._reader = null;
    this._bodyStream = null;
    this._bodyCancelled = false;
    this._bodyCancellation = null;
    this._bodyDelivery = null;
    this._bodyDeliveryDone = true;
    this._cleanupPending = false;
    this._closeFailure = null;
    this._cancelRequest = null;
    this._closeRequest = null;
    this.complete = false;
    this.httpVersion = '1.1';
    this.method = null;
    this.url = '';
  }

  emit(event, ...args) {
    if (event === 'close') return this._close();
    try {
      return HttpEventEmitter.prototype.emit.call(this, event, ...args);
    } catch (error) {
      if (event === 'error') throw error;
      // Readable may deliver buffered data/end on a later microtask, outside
      // the transport pump's try/catch. Consumer failures still own teardown.
      this.destroy(error);
      return false;
    } finally {
      if (event === 'end') this._close();
    }
  }

  _deliver() {
    if (this._destroyed) return;
    const body = this._body;
    this._body = null;
    const bytes = __pi_http_clone_body_chunk(body);
    if (bytes.length > 0) this.push(bytes);
    if (!this._destroyed) this._finish();
  }

  _close(error = null) {
    if (this._closed) return false;
    this._closeFailure = this._closeFailure || this.errored || error;
    // An end/error observer can call destroy() reentrantly. Its outer emit
    // must not publish close before the body cancellation owner has settled.
    if (this._cleanupPending || !this._bodyDeliveryDone) return false;
    this._closed = true;
    this.closed = true;
    this.destroyed = true;
    this.readable = false;
    this._body = null;
    this._bodyStream = null;
    this._cancelRequest = null;
    const closeRequest = this._closeRequest;
    this._closeRequest = null;
    let failure = this._closeFailure;
    let emitted = false;
    try {
      emitted = HttpEventEmitter.prototype.emit.call(this, 'close');
    } catch (error) {
      failure = failure || error;
    } finally {
      if (closeRequest) closeRequest(failure);
    }
    if (failure && !closeRequest) throw failure;
    return emitted;
  }

  _finish() {
    if (this._destroyed || this._closed) return;
    this.complete = true;
    this.push(null);
  }

  _cancelBody(error) {
    if (this._bodyCancelled) return this._bodyCancellation;
    if (this.complete) return null;
    const source = this._reader || this._bodyStream;
    if (!source) return null;
    this._bodyCancelled = true;
    let resolve, reject;
    this._bodyCancellation = new Promise((yes, no) => { resolve = yes; reject = no; });
    // Install the shared acknowledgement before calling a foreign cancel hook,
    // which may reenter request/response destruction.
    this._bodyCancellation.catch(() => {});
    try { resolve(source.cancel(error)); } catch (cause) { reject(cause); }
    return this._bodyCancellation;
  }

  _destroy(error, callback) {
    const cancellation = this._cancelBody(error);
    const delivery = this._bodyDelivery;
    const finish = failure => {
      this._cleanupPending = false;
      let observerFailure = null;
      try { callback(error || failure); }
      catch (cause) { observerFailure = cause; }
      finally { this._close(observerFailure); }
    };
    if (!cancellation && !delivery) { finish(null); return; }
    this._cleanupPending = true;
    const asError = cause => cause instanceof Error ? cause : new Error(String(cause));
    Promise.resolve(cancellation).then(() => null, asError).then(async failure => {
      // A cancelled read may settle before cancel() acknowledges producer
      // cleanup. Conversely, cancel may settle before an admitted read does.
      // Both owners, including reader.releaseLock(), precede close.
      const deliveryFailure = this._bodyDelivery ? await this._bodyDelivery : null;
      finish(failure || deliveryFailure);
    }).catch(cause => {
      this._cleanupPending = false;
      this._close(asError(cause));
    });
  }

  destroy(error) {
    if (this._destroyed || this._closed) return this;
    this._destroyed = true;
    this._cancelBody(error);
    // Latch before invoking the request: request.destroy() may re-enter here.
    // The shared Readable _destroy callback owns terminal acknowledgement.
    try {
      if ((error || !this.complete) && this._cancelRequest) this._cancelRequest(error);
    } finally {
      super.destroy(error);
    }
    return this;
  }

  async _deliverWeb(body, onActivity) {
    this._bodyStream = body;
    let finishDelivery;
    this._bodyDeliveryDone = false;
    this._bodyDelivery = new Promise(resolve => { finishDelivery = resolve; });
    let reader;
    try {
      if (!body || this._destroyed) {
        if (!this._destroyed) this._finish();
        else this._cancelBody();
        return;
      }
      reader = body.getReader();
      this._reader = reader;
      // Hold one owned reader, but pull only when the consumer asks. A pause
      // during read() is safe: push() retains the returned frame in the queue.
      const delivery = (async () => {
        while (await this._waitForRead()) {
          if (this._destroyed) break;
          const { done, value } = await reader.read();
          if (this._destroyed) break;
          if (done) { this._finish(); break; }
          onActivity();
          this.push(__pi_http_clone_body_chunk(value));
        }
      })();
      // An abort after headers can error the Web body while delivery waits
      // for demand. Observe that failure without pulling. Successful closure
      // still waits for delivery of the final buffered frame.
      const closed = reader.closed;
      if (closed) await Promise.race([delivery, closed.then(() => delivery)]);
      else await delivery;
    } catch (error) {
      if (!this._destroyed) this.destroy(error);
    } finally {
      let failure = null;
      if (this._bodyCancellation) {
        try { await this._bodyCancellation; }
        catch (cause) { failure = cause instanceof Error ? cause : new Error(String(cause)); }
      }
      try { if (reader) reader.releaseLock(); }
      catch (cause) { failure = failure || (cause instanceof Error ? cause : new Error(String(cause))); }
      this._reader = null;
      this._bodyStream = null;
      this._bodyDeliveryDone = true;
      finishDelivery(failure);
      if (failure && !this._destroyed) this.destroy(failure);
      else if (this._readableState.endEmitted || this._destroyed) this._close();
    }
  }
}

// ─── ClientRequest ───────────────────────────────────────────────────────────

const __pi_http_request_limit = Number(globalThis.__pi_fetch_max_request_bytes);

function __pi_http_digit_values(alphabet) {
  const values = new Int8Array(256).fill(-1);
  for (let i = 0; i < alphabet.length; i++) values[alphabet.charCodeAt(i)] = i;
  return values;
}
const __pi_http_base64_values = __pi_http_digit_values('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/');
__pi_http_base64_values[45] = 62; // '-'
__pi_http_base64_values[95] = 63; // '_'
const __pi_http_hex_values = __pi_http_digit_values('0123456789abcdef');
for (let i = 0; i < 6; i++) __pi_http_hex_values[65 + i] = 10 + i;

// Node decodes base64/hex strings as low bytes of UTF-16 code units. Count
// before allocating: a small decoded body can have arbitrarily much padding
// or ignored input, which we never need to normalize into a second string.
function __pi_http_decode_upload(text, encoding, remaining) {
  if (encoding === 'base64' || encoding === 'base64url') {
    let count = 0;
    for (let i = 0; i < text.length; i++) {
      const byte = text.charCodeAt(i) & 255;
      if (byte === 61) break;
      if (__pi_http_base64_values[byte] < 0) continue;
      count++;
      if (Math.floor(count * 3 / 4) > remaining) return null;
    }
    const bytes = new Uint8Array(Math.floor(count * 3 / 4));
    let bits = 0, carry = 0, offset = 0;
    for (let i = 0; offset < bytes.length; i++) {
      const digit = __pi_http_base64_values[text.charCodeAt(i) & 255];
      if (digit < 0) continue;
      carry = (carry << 6) | digit;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        bytes[offset++] = (carry >>> bits) & 255;
      }
    }
    return bytes;
  }
  if (encoding === 'hex') {
    let count = 0;
    while (count < text.length && __pi_http_hex_values[text.charCodeAt(count) & 255] >= 0) {
      count++;
      if (Math.floor(count / 2) > remaining) return null;
    }
    const bytes = new Uint8Array(Math.floor(count / 2));
    for (let i = 0; i < bytes.length; i++) {
      const high = __pi_http_hex_values[text.charCodeAt(i * 2) & 255];
      const low = __pi_http_hex_values[text.charCodeAt(i * 2 + 1) & 255];
      bytes[i] = (high << 4) | low;
    }
    return bytes;
  }
  if (!Buffer.isEncoding(encoding)) {
    throw Object.assign(new TypeError('Unknown encoding: ' + encoding), { code: 'ERR_UNKNOWN_ENCODING' });
  }
  const wide = ['ucs2', 'ucs-2', 'utf16le', 'utf-16le'].includes(encoding);
  return text.length * (wide ? 2 : 1) > remaining ? null : Buffer.from(text, encoding);
}

class ClientRequest extends HttpEventEmitter {
  constructor(options, callback) {
    super();
    this._options = options;
    this._body = [];
    this._bodyBlocks = [];
    this._bodySize = 0;
    this._bodyPresent = false;
    this._binaryBody = false;
    this._bodyError = null;
    this._ended = false;
    this._sent = false;
    this._dispatchPending = false;
    this._closePending = false;
    this._finished = false;
    this._abortError = null;
    this._terminalError = null;
    this._errorEmitted = false;
    this._aborted = false;
    this._closed = false;
    this.destroyed = false;
    this._controller = new AbortController();
    this._response = null;
    this._responseBody = null;
    this._timeoutId = null;
    this._timeoutMs = Number(options.timeout) > 0 ? Number(options.timeout) : 0;
    this._headers = {};
    this.socket = { remoteAddress: '127.0.0.1', remotePort: 0 };
    this.method = options.method || 'GET';
    this.path = options.path || '/';

    if (options.headers) {
      for (const [k, v] of Object.entries(options.headers)) {
        this._headers[String(k).toLowerCase()] = String(v);
      }
    }

    if (typeof callback === 'function') {
      this.once('response', callback);
    }
  }

  get writableEnded() { return this._ended; }
  get writableFinished() { return this._finished; }

  _completeWrite(callback, error) {
    if (typeof callback !== 'function') return;
    queueMicrotask(() => {
      const failure = error || this._bodyError || this._abortError;
      if (failure) callback(failure);
      else callback();
    });
  }

  write(chunk, encoding, callback) {
    if (typeof encoding === 'function') callback = encoding;
    if (this._bodyError || this._aborted) {
      this._completeWrite(callback, this._bodyError || this._abortError);
      return false;
    }
    if (this._ended) {
      const error = Object.assign(new Error('write after end'), { code: 'ERR_STREAM_WRITE_AFTER_END' });
      this._completeWrite(callback, error);
      if (!this._closed) queueMicrotask(() => this.destroy(error));
      return false;
    }
    const borrowed = __pi_http_is_binary_chunk(chunk);
    const encodingName = typeof chunk === 'string' && typeof encoding === 'string' ? encoding.toLowerCase() : '';
    const encoded = !!encodingName && encodingName !== 'utf8' && encodingName !== 'utf-8';
    const binary = borrowed || encoded;
    const remaining = Number.isSafeInteger(__pi_http_request_limit) && __pi_http_request_limit > 0
      ? __pi_http_request_limit - this._bodySize : -1;
    let part = borrowed ? __pi_http_to_uint8(chunk) : encoded
      ? __pi_http_decode_upload(chunk, encodingName, remaining) : String(chunk);
    // Count before copying. PiJS Buffer.byteLength encodes the entire string
    // and could allocate a second oversized buffer merely to reject a write.
    let size = part === null ? Infinity : binary ? part.byteLength : part.length;
    let loneSurrogate = false;
    if (!binary && size <= remaining && /[^\x00-\x7f]/.test(part)) {
      size = 0;
      for (const character of part) {
        const point = character.codePointAt(0);
        if (point >= 0xd800 && point <= 0xdfff) loneSurrogate = true;
        size += point < 0x80 ? 1 : point < 0x800 ? 2 : point < 0x10000 ? 3 : 4;
        if (size > remaining) break;
      }
    }
    if (size > remaining) {
      const error = new RangeError('HTTP request body exceeds the configured byte limit');
      error.code = 'ERR_PIJS_BODY_TOO_LARGE';
      this._bodyError = error;
      this._completeWrite(callback, error);
      this._clearBody();
      queueMicrotask(() => this.destroy(error));
      return false;
    }
    this._bodyPresent = true;
    this._binaryBody ||= binary;
    if (size > 0) {
      this._bodySize += size;
      // Node encodes each write separately. Joining isolated surrogate halves
      // across writes would change both their bytes and the counted length.
      if (borrowed) part = __pi_http_clone_body_chunk(part);
      else if (loneSurrogate) part = part.replace(/[\uD800-\uDFFF]/gu, '\uFFFD');
      this._body.push(part);
      // Release per-write objects as a group, including for one-byte uploads.
      if (this._body.length === 1024) {
        this._bodyBlocks.push(this._body.some(__pi_http_is_binary_chunk)
          ? __pi_http_join_bytes(this._body) : this._body.join(''));
        this._body.length = 0;
      }
    }
    // Producers may wait for this write before supplying the next chunk or
    // calling end(). Acknowledgement means the bounded collector owns it.
    this._completeWrite(callback);
    return true;
  }

  _clearBody() {
    this._body.length = 0;
    this._bodyBlocks.length = 0;
    this._bodySize = 0;
    this._bodyPresent = false;
    this._binaryBody = false;
  }

  end(chunk, encoding, callback) {
    if (typeof chunk === 'function') { callback = chunk; chunk = undefined; }
    if (typeof encoding === 'function') { callback = encoding; encoding = undefined; }
    if (chunk) this.write(chunk, encoding);
    if (typeof callback === 'function') {
      if (this._finished) queueMicrotask(() => callback());
      else if (this._closed) this._completeWrite(callback);
      else {
        const onFinish = () => { this.removeListener('close', onClose); callback(); };
        const onClose = () => { this.removeListener('finish', onFinish); this._completeWrite(callback); };
        this.once('finish', onFinish);
        this.once('close', onClose);
      }
    }

    this._ended = true;
    this._send();
    return this;
  }

  abort() {
    if (this._aborted || this._closed) return;
    try { this.emit('abort'); } finally { this.destroy(); }
  }

  _reportError(error) {
    this._terminalError = this._terminalError || error;
    if (!this._terminalError || this._errorEmitted) return;
    this._errorEmitted = true;
    this._abortError = this._terminalError;
    this.emit('error', this._terminalError);
  }

  _finishDestroy(error = null) {
    try { this._reportError(error); } finally { this._close(); }
  }

  _responseClosed(incoming, error) {
    if (this._aborted) this._finishDestroy(error);
    else if (error) this.destroy(error);
    else if (incoming.complete) this._close();
    else this.destroy();
  }

  destroy(error) {
    if (this._aborted || this._closed) return this;
    error = this._bodyError || error;
    this._aborted = true;
    this._terminalError = error || null;
    this._abortError = error || Object.assign(new Error('Request destroyed'), { code: 'ERR_STREAM_DESTROYED' });
    this.destroyed = true;
    this._clearTimeout();
    this._clearBody();
    let pending = false;
    // Abort transport promptly, but a known body retains ownership until its
    // cancellation and reader cleanup acknowledge completion. Reporting the
    // original error must not skip that cleanup or let a later error replace it.
    try { this._controller.abort(error); } finally {
      try {
        if (this._response) {
          pending = true;
          this._response.destroy();
        } else if (this._responseBody) {
          pending = true;
          let cancellation;
          try { cancellation = this._responseBody.cancel(error); }
          catch (cause) { cancellation = Promise.reject(cause); }
          Promise.resolve(cancellation).then(
            () => this._finishDestroy(),
            cause => this._finishDestroy(cause instanceof Error ? cause : new Error(String(cause))),
          ).catch(() => {});
        }
      } finally {
        try { this._reportError(error); }
        finally { if (!pending || this._response?.closed) this._close(); }
      }
    }
    return this;
  }

  _close() {
    if (this._closed) return;
    this._clearTimeout();
    // Aborting the fetch signal requests cancellation; its pending result
    // still owns a possible late response body. Do not publish terminal
    // completion until that result and any late-body disposal have settled.
    if (this._dispatchPending) { this._closePending = true; return; }
    this._closePending = false;
    this._closed = true;
    this.destroyed = true;
    this._responseBody = null;
    this._clearBody();
    this._clearTimeout();
    this.emit('close');
  }

  setTimeout(ms, callback) {
    if (typeof callback === 'function') this.once('timeout', callback);
    if (!Number.isFinite(Number(ms)) || Number(ms) < 0) throw new RangeError('Invalid HTTP timeout');
    this._timeoutMs = Number(ms);
    if (this._ended && !this._aborted) this._armTimeout();
    return this;
  }

  _clearTimeout() {
    if (this._timeoutId !== null) clearTimeout(this._timeoutId);
    this._timeoutId = null;
  }

  _armTimeout() {
    this._clearTimeout();
    if (!this._timeoutMs || this._aborted || this._closed || (this._response && this._response.complete)) return;
    this._timeoutId = setTimeout(() => {
      const error = new Error('HTTP request timed out');
      error.code = 'ETIMEDOUT';
      try { this.emit('timeout'); } finally { this.destroy(error); }
    }, this._timeoutMs);
  }

  setNoDelay() { return this; }
  setSocketKeepAlive() { return this; }
  flushHeaders() {}
  getHeader(name) { return this._headers[String(name).toLowerCase()]; }
  setHeader(name, value) {
    if (!this._ended && !this._aborted) {
      this._headers[String(name).toLowerCase()] = String(value);
    }
    return this;
  }
  removeHeader(name) {
    if (!this._ended && !this._aborted) {
      delete this._headers[String(name).toLowerCase()];
    }
    return this;
  }

  _send() {
    if (this._aborted || this._sent || this._bodyError) {
      return;
    }
    this._sent = true;

    const opts = this._options;
    const protocol = opts.protocol || 'http:';
    const hostname = opts.hostname || opts.host || 'localhost';
    const port = opts.port ? `:${opts.port}` : '';
    const path = opts.path || '/';
    const url = `${protocol}//${hostname}${port}${path}`;

    const headers = { ...this._headers };

    const method = (opts.method || 'GET').toUpperCase();
    // Reuse global fetch so requests and response streams share the same host
    // capability checks, cancellation, deadlines, and virtual loopback routing.
    if (typeof globalThis.pi === 'object' && typeof globalThis.pi.http === 'function') {
      try {
        if (opts.rejectUnauthorized === false || opts.ca !== undefined || opts.cert !== undefined ||
            opts.key !== undefined || opts.createConnection !== undefined || opts.lookup !== undefined || opts.socketPath !== undefined) {
          throw new Error('Custom HTTP sockets and TLS trust are not supported in PiJS; configure host networking instead');
        }
        const signal = opts.signal ? AbortSignal.any([this._controller.signal, opts.signal]) : this._controller.signal;
        this._armTimeout();
        const chunks = this._bodyBlocks.concat(this._body);
        const body = !this._bodyPresent ? undefined : this._binaryBody
          ? __pi_http_join_bytes(chunks) : chunks.join('');
        this._clearBody();
        const fetchHttp = globalThis.__pi_fetch_for_node_http || globalThis.fetch;
        // Install the owner before invoking transport code, which can abort
        // this request synchronously and still return an asynchronous body.
        this._dispatchPending = true;
        const dispatch = fetchHttp(url, { method, headers, body, signal, timeout: this._timeoutMs || undefined });
        // Previously queued write callbacks must settle before finish. Schedule
        // finish before a synchronously available response can reach observers.
        queueMicrotask(() => {
          if (this._aborted) return;
          this._finished = true;
          try { this.emit('finish'); } catch (error) { this.destroy(error); }
        });
        Promise.resolve(dispatch).then(async (response) => {
          if (this._aborted) {
            try {
              if (response.body) await response.body.cancel(this._terminalError || undefined);
            } catch (error) {
              // A late body remains ours even though abort preceded headers.
              // Preserve an earlier request error, but expose a cleanup
              // failure when cancellation was otherwise successful.
              this._finishDestroy(error instanceof Error ? error : new Error(String(error)));
            }
            return;
          }
          // Take ownership before any header iterator or response listener
          // executes. A throw before getReader() used to orphan the body.
          this._responseBody = response.body;
          const responseHeaders = {};
          for (const [name, value] of response.headers.entries()) responseHeaders[name] = value;
          const incoming = new IncomingMessage(response.status, responseHeaders, '');
          incoming._bodyStream = this._responseBody;
          incoming._cancelRequest = (reason) => this.destroy(reason);
          incoming._closeRequest = (error) => this._responseClosed(incoming, error);
          this._response = incoming;
          this._responseBody = null;
          this._armTimeout();
          if (!this.emit('response', incoming)) incoming.resume();
          await incoming._deliverWeb(response.body, () => this._armTimeout());
        }).catch((error) => {
          if (!this._aborted) this.destroy(error instanceof Error ? error : new Error(String(error)));
        }).finally(() => {
          this._dispatchPending = false;
          this._clearTimeout();
          if (this._closePending) this._close();
        }).catch(() => {});
      } catch (err) {
        this._dispatchPending = false;
        this._clearTimeout();
        // http.get(...).on('error', ...) must be able to observe preflight
        // failures too, without allowing the rejected request to reach I/O.
        queueMicrotask(() => {
          if (this._aborted) this._close();
          else this.destroy(err);
        });
        return;
      }
    } else {
      // No pi.http available — emit error
      queueMicrotask(() => this.destroy(new Error('HTTP requests require pi.http() hostcall')));
      return;
    }
  }

  _handleResponse(result) {
    if (this._aborted) {
      return;
    }

    if (!result || typeof result !== 'object') {
      this.destroy(new Error('Invalid HTTP response from hostcall'));
      return;
    }

    const statusCode = result.status || result.statusCode || 200;
    const headers = result.headers || {};
    const body =
      result.body_bytes !== undefined && result.body_bytes !== null
        ? __pi_http_decode_body_bytes(result.body_bytes)
        : (result.body || result.data || '');

    const res = new IncomingMessage(statusCode, headers, body);
    this._response = res;
    res._cancelRequest = (reason) => this.destroy(reason);
    res._closeRequest = (error) => this._responseClosed(res, error);
    try {
      if (!this.emit('response', res)) res.resume();
      // The readable retains buffered bytes until a consumer is attached.
      Promise.resolve().then(() => {
        if (!this._aborted) res._deliver();
      }).catch((error) => this.destroy(error));
    } catch (error) { this.destroy(error); }
  }
}

// ─── Module API ──────────────────────────────────────────────────────────────

function _parseOptions(input, options) {
  if (typeof input === 'string') {
    try {
      const url = new URL(input);
      return {
        protocol: url.protocol,
        hostname: url.hostname,
        port: url.port || undefined,
        path: url.pathname + url.search,
        ...(options || {}),
      };
    } catch (_e) {
      return { path: input, ...(options || {}) };
    }
  }
  if (input && typeof input === 'object' && !(input instanceof URL)) {
    return { ...input };
  }
  if (input instanceof URL) {
    return {
      protocol: input.protocol,
      hostname: input.hostname,
      port: input.port || undefined,
      path: input.pathname + input.search,
      ...(options || {}),
    };
  }
  return options || {};
}

export function request(input, optionsOrCallback, callback) {
  let options;
  if (typeof optionsOrCallback === 'function') {
    callback = optionsOrCallback;
    options = _parseOptions(input);
  } else {
    options = _parseOptions(input, optionsOrCallback);
  }
  if (!options.protocol) options.protocol = 'http:';
  return new ClientRequest(options, callback);
}

export function get(input, optionsOrCallback, callback) {
  const req = request(input, optionsOrCallback, callback);
  req.end();
  return req;
}

// These servers are extension-owned in-memory routes. They never open a socket,
// and only the owning extension and its explicitly registered providers can
// dispatch requests to them. Every outbound request still uses the host bridge.
const VIRTUAL_HTTP_QUEUE_LIMIT = 1024 * 1024;
const VIRTUAL_HTTP_HIGH_WATER_MARK = 64 * 1024;
const VIRTUAL_HTTP_REQUEST_LIMIT = 10 * 1024 * 1024;
const VIRTUAL_HTTP_REQUEST_CHUNK_BYTES = 16 * 1024;

function virtualHttpError(message, code = 'ERR_PIJS_VIRTUAL_HTTP') {
  const error = new Error(message);
  error.code = code;
  return error;
}

function virtualHttpHeader(name, value) {
  const key = String(name).toLowerCase();
  const text = Array.isArray(value) ? value.map(String).join(', ') : String(value);
  if (!/^[!#$%&'*+.^_`|~0-9a-z-]+$/.test(key) || /[\r\n\0]/.test(text)) {
    throw virtualHttpError('Invalid virtual HTTP header', 'ERR_INVALID_HTTP_TOKEN');
  }
  return [key, text];
}

function makeVirtualTransaction(server, request) {
  const url = new URL(request.url);
  let body = request.body_bytes !== undefined
    ? __pi_http_decode_body_bytes(request.body_bytes)
    : __pi_http_clone_body_chunk(request.body || '');
  if (body.length > VIRTUAL_HTTP_REQUEST_LIMIT) {
    throw virtualHttpError('Virtual HTTP request exceeds 10 MiB');
  }
  // Request listeners run inside the transaction's failure boundary. Unlike
  // the general EventEmitter, swallowing a data/end exception here can leave
  // a live relay operation waiting forever or continue it after rejection.
  const req = new HttpEventEmitter();
  req.method = String(request.method || 'GET').toUpperCase();
  req.url = url.pathname + url.search;
  req.headers = Object.create(null);
  for (const [name, value] of Object.entries(request.headers || {})) {
    const [key, text] = virtualHttpHeader(name, value);
    req.headers[key] = text;
  }
  req.headers.host = url.host;
  req.httpVersion = '1.1';
  req.complete = false;
  req.aborted = false;
  req.destroyed = false;
  req.socket = new EventEmitter();
  req.socket.remoteAddress = url.hostname === '[::1]' ? '::1' : '127.0.0.1';
  req.socket.localAddress = req.socket.remoteAddress;
  req.socket.localPort = Number(url.port || 80);
  req.socket.setNoDelay = () => req.socket;
  req.socket.setKeepAlive = () => req.socket;
  req.connection = req.socket;
  let requestStarted = false;
  let requestScheduled = false;
  let requestPaused = false;
  let requestOffset = 0;
  let requestDecoder = null;
  req.setEncoding = (encoding) => {
    const name = encoding ? String(encoding) : 'utf8';
    const decoder = new StringDecoder(name);
    req._encoding = name;
    requestDecoder = decoder;
    return req;
  };
  req.pause = () => { requestPaused = true; return req; };
  req.resume = () => { requestPaused = false; scheduleRequestBody(); return req; };
  req.isPaused = () => requestPaused;

  const res = new HttpEventEmitter();
  res.statusCode = 200;
  res.headersSent = false;
  res.writableEnded = false;
  res.writableFinished = false;
  res.destroyed = false;
  res.socket = req.socket;
  const headers = Object.create(null);
  const queue = [];
  let queuedBytes = 0;
  let backpressured = false;
  let head = null;
  let headDelivered = false;
  let failure = null;
  let finished = false;
  let waiting = null;
  let timeoutMs = 0;
  let timeoutHandle = null;
  let finish;
  const finishedPromise = new Promise((resolve) => { finish = resolve; });
  const wake = () => {
    if (waiting) { const resolve = waiting; waiting = null; resolve(); }
  };
  const complete = () => {
    if (finished) return;
    finished = true;
    // The response may outlive the upload, or reject it before consumption.
    // Do not retain up to 10 MiB in the transaction after either terminal path.
    body = null;
    requestDecoder = null;
    if (timeoutHandle !== null) clearTimeout(timeoutHandle);
    timeoutHandle = null;
    wake();
    finish();
  };
  const notifyCleanup = (emitter, event) => {
    // Once wrappers and ordering are retained, but one cleanup observer must
    // never prevent a later observer from releasing its upstream operation.
    for (const listener of emitter.rawListeners(event).slice()) {
      try { Reflect.apply(listener, emitter, []); } catch (_) {}
    }
  };
  const fail = (reason) => {
    // Producer teardown after finish must not discard the successful response
    // that its consumer has yet to read. Reader cancellation is separate below.
    if (res.destroyed || finished) return;
    failure = reason instanceof Error ? reason : virtualHttpError(String(reason || 'Virtual HTTP request cancelled'), 'ABORT_ERR');
    queue.length = 0;
    queuedBytes = 0;
    req.aborted = !req.complete;
    req.destroyed = true;
    res.destroyed = true;
    // Notify every cancellation observer even if one listener throws.
    for (const [emitter, event] of [
      [req, 'aborted'], [req, 'close'],
      [res, 'close'], [req.socket, 'close'],
    ]) {
      if (event === 'aborted' && !req.aborted) continue;
      notifyCleanup(emitter, event);
    }
    complete();
  };
  const acknowledge = (callback) => {
    if (typeof callback !== 'function') return;
    queueMicrotask(() => {
      // A cancellation between enqueue and delivery is not a successful write.
      // Callback failures belong to this transaction, not the realm scheduler.
      try { callback(failure || undefined); } catch (error) { fail(error); }
    });
  };
  const armTimeout = () => {
    if (timeoutHandle !== null) clearTimeout(timeoutHandle);
    timeoutHandle = null;
    if (!timeoutMs || finished) return;
    timeoutHandle = setTimeout(() => {
      timeoutHandle = null;
      try { res.emit('timeout'); } catch (error) { fail(error); }
      if (!finished && timeoutHandle === null) {
        fail(virtualHttpError('Virtual HTTP request timed out', 'ETIMEDOUT'));
      }
    }, timeoutMs);
  };
  req.destroy = (err) => { fail(err); return req; };
  req.socket.destroy = (err) => { fail(err); return req.socket; };
  res.destroy = (err) => { fail(err); return res; };
  res.setHeader = (name, value) => {
    if (res.headersSent) throw virtualHttpError('Headers already sent', 'ERR_HTTP_HEADERS_SENT');
    const [key, text] = virtualHttpHeader(name, value);
    if (!(key in headers) && Object.keys(headers).length >= 100) {
      throw virtualHttpError('Too many virtual HTTP response headers');
    }
    headers[key] = text;
    return res;
  };
  res.getHeader = (name) => headers[String(name).toLowerCase()];
  res.getHeaders = () => ({ ...headers });
  res.hasHeader = (name) => Object.prototype.hasOwnProperty.call(headers, String(name).toLowerCase());
  res.removeHeader = (name) => {
    if (res.headersSent) throw virtualHttpError('Headers already sent', 'ERR_HTTP_HEADERS_SENT');
    delete headers[String(name).toLowerCase()];
  };
  res.flushHeaders = () => {
    if (res.destroyed || res.headersSent) return;
    const status = Number(res.statusCode);
    if (!Number.isInteger(status) || status < 100 || status > 599) {
      throw virtualHttpError('Invalid virtual HTTP response status');
    }
    res.headersSent = true;
    head = { status, headers: { ...headers } };
    wake();
  };
  res.writeHead = (status, reasonOrHeaders, maybeHeaders) => {
    if (res.headersSent) throw virtualHttpError('Headers already sent', 'ERR_HTTP_HEADERS_SENT');
    res.statusCode = status;
    const values = typeof reasonOrHeaders === 'string' ? maybeHeaders : reasonOrHeaders;
    for (const [name, value] of Object.entries(values || {})) res.setHeader(name, value);
    res.flushHeaders();
    return res;
  };
  res.write = (chunk, encoding, callback) => {
    const cb = typeof encoding === 'function' ? encoding : callback;
    if (res.destroyed) { acknowledge(cb); return false; }
    if (res.writableEnded) throw virtualHttpError('Write after end', 'ERR_STREAM_WRITE_AFTER_END');
    res.flushHeaders();
    const bytes = typeof chunk === 'string' && typeof Buffer !== 'undefined'
      ? Buffer.from(chunk, typeof encoding === 'string' ? encoding : 'utf8')
      : __pi_http_clone_body_chunk(chunk);
    if (queuedBytes + bytes.length > VIRTUAL_HTTP_QUEUE_LIMIT) {
      fail(virtualHttpError('Virtual HTTP response buffer exceeds 1 MiB'));
      acknowledge(cb);
      return false;
    }
    if (bytes.length > 0) {
      queue.push(bytes);
      queuedBytes += bytes.length;
      armTimeout();
      wake();
    }
    acknowledge(cb);
    backpressured = queuedBytes >= VIRTUAL_HTTP_HIGH_WATER_MARK;
    return !backpressured;
  };
  res.end = (chunk, encoding, callback) => {
    const cb = typeof chunk === 'function' ? chunk : typeof encoding === 'function' ? encoding : callback;
    if (res.destroyed) { acknowledge(cb); return res; }
    if (res.writableEnded) return res;
    if (chunk !== undefined && chunk !== null && typeof chunk !== 'function') {
      // The second argument may be the end callback, not a write callback.
      res.write(chunk, typeof encoding === 'string' ? encoding : undefined);
    }
    if (res.destroyed) { acknowledge(cb); return res; }
    res.flushHeaders();
    res.writableEnded = true;
    res.writableFinished = true;
    // Commit the terminal result before user cleanup runs. A finish/close
    // observer may destroy the request, response, or socket reentrantly.
    complete();
    notifyCleanup(res, 'finish');
    notifyCleanup(res, 'close');
    acknowledge(cb);
    return res;
  };
  res.setTimeout = (ms, callback) => {
    if (!Number.isFinite(Number(ms)) || Number(ms) < 0) throw new RangeError('Invalid virtual HTTP timeout');
    if (typeof callback === 'function') res.once('timeout', callback);
    timeoutMs = Number(ms);
    armTimeout();
    return res;
  };
  req.setTimeout = (ms, callback) => { res.setTimeout(ms, callback); return req; };
  req.socket.setTimeout = (ms, callback) => { res.setTimeout(ms, callback); return req.socket; };
  const poll = () => {
    if (failure) throw failure;
    if (head && !headDelivered) {
      headDelivered = true;
      return { done: false, value: head };
    }
    if (queue.length > 0) {
      const bytes = queue.shift();
      queuedBytes -= bytes.length;
      armTimeout();
      if (backpressured && queuedBytes < VIRTUAL_HTTP_HIGH_WATER_MARK) {
        backpressured = false;
        queueMicrotask(() => {
          if (finished || res.destroyed || queuedBytes >= VIRTUAL_HTTP_HIGH_WATER_MARK) return;
          try { res.emit('drain'); } catch (error) { fail(error); }
        });
      }
      return { done: false, value: { body_bytes: __pi_http_chunks_to_base64([bytes]) } };
    }
    return finished ? { done: true } : { done: false, value: { pending: true } };
  };
  function canDeliverRequestBody() {
    return requestStarted && !requestPaused && body !== null &&
      !req.destroyed && !res.destroyed && !res.writableEnded;
  }
  function scheduleRequestBody() {
    if (requestScheduled || !canDeliverRequestBody()) return;
    requestScheduled = true;
    queueMicrotask(deliverRequestBody);
  }
  function deliverRequestBody() {
    requestScheduled = false;
    if (!canDeliverRequestBody()) return;
    try {
      if (requestOffset < body.length) {
        const end = Math.min(requestOffset + VIRTUAL_HTTP_REQUEST_CHUNK_BYTES, body.length);
        const bytes = __pi_http_clone_body_chunk(body.subarray(requestOffset, end));
        requestOffset = end;
        armTimeout();
        const chunk = requestDecoder ? requestDecoder.write(bytes) : bytes;
        if (chunk.length > 0) req.emit('data', chunk);
        // Even the last chunk yields before end. A data listener may pause,
        // destroy, respond early, or queue cancellation in a microtask.
        scheduleRequestBody();
        return;
      }
      const tail = requestDecoder ? requestDecoder.end() : '';
      requestDecoder = null;
      if (tail) {
        req.emit('data', tail);
        scheduleRequestBody();
        return;
      }
      if (!canDeliverRequestBody()) return;
      req.complete = true;
      body = null;
      req.emit('end');
    } catch (error) { fail(error); }
  }
  // Dispatch only after callers own cancellation. Bounded body deliveries on
  // later microtasks honor pause/resume without opening a socket or accepting
  // streaming fetch uploads; the existing whole-request limit is unchanged.
  queueMicrotask(() => {
    if (res.destroyed) return;
    try {
      server.emit('request', req, res);
      requestStarted = true;
      scheduleRequestBody();
    } catch (error) { fail(error); }
  });
  return {
    finished: finishedPromise,
    poll,
    async next() {
      for (;;) {
        const result = poll();
        if (!result.value || !result.value.pending) return result;
        await new Promise((resolve) => { waiting = resolve; });
      }
    },
    cancel(reason) {
      if (finished && !failure) {
        // Only the consumer may discard an already completed unread body.
        queue.length = 0;
        queuedBytes = 0;
      } else {
        fail(reason);
      }
      return { done: true };
    },
  };
}

class Server extends EventEmitter {
  constructor(listener) {
    super();
    this._binding = null;
    this.listening = false;
    this.on('request', (req, res) => {
      try { Promise.resolve(listener.call(this, req, res)).catch((error) => res.destroy(error)); }
      catch (error) { res.destroy(error); }
    });
  }
  listen(portOrOptions, hostOrCallback, callback) {
    if (this.listening) throw virtualHttpError('Server is already listening', 'ERR_SERVER_ALREADY_LISTEN');
    const options = portOrOptions && typeof portOrOptions === 'object' ? portOrOptions : { port: portOrOptions, host: hostOrCallback };
    const cb = typeof hostOrCallback === 'function' ? hostOrCallback : callback;
    this._binding = globalThis.__pi_virtual_http_listen(options.host, options.port, (request) => makeVirtualTransaction(this, request), () => {
      this.listening = false;
      this._binding = null;
      this.emit('close');
    });
    this.listening = true;
    queueMicrotask(() => {
      if (!this.listening) return;
      this.emit('listening');
      if (typeof cb === 'function') cb();
    });
    return this;
  }
  address() {
    return this._binding ? { address: this._binding.host, family: this._binding.host === '::1' ? 'IPv6' : 'IPv4', port: this._binding.port } : null;
  }
  close(callback) {
    if (typeof callback === 'function') this.once('close', callback);
    if (this._binding) this._binding.close();
    else if (typeof callback === 'function') queueMicrotask(() => callback());
    return this;
  }
  closeAllConnections() { if (this._binding) this._binding.cancelRequests(); }
  closeIdleConnections() {}
  ref() { return this; }
  unref() { return this; }
}

export function createServer(optionsOrListener, listener) {
  const callback = typeof optionsOrListener === 'function' ? optionsOrListener : listener;
  if (typeof callback !== 'function') {
    throw new Error('node:http.createServer is not available without an explicit request listener in PiJS');
  }
  return new Server(callback);
}

export { STATUS_CODES, METHODS, IncomingMessage, ClientRequest, Server };
export default { request, get, createServer, STATUS_CODES, METHODS, IncomingMessage, ClientRequest, Server };
"#;

/// The JS source for the `node:https` virtual module.
pub const NODE_HTTPS_JS: &str = r#"
import EventEmitter from "node:events";
import * as http from "node:http";

export function request(input, optionsOrCallback, callback) {
  let options;
  if (typeof optionsOrCallback === 'function') {
    callback = optionsOrCallback;
    options = typeof input === 'string' || input instanceof URL
      ? { ...(typeof input === 'string' ? (() => { try { const u = new URL(input); return { protocol: u.protocol, hostname: u.hostname, port: u.port, path: u.pathname + u.search }; } catch(_) { return { path: input }; } })() : { protocol: input.protocol, hostname: input.hostname, port: input.port, path: input.pathname + input.search }) }
      : { ...(input || {}) };
  } else {
    options = typeof input === 'string' || input instanceof URL
      ? { ...(typeof input === 'string' ? (() => { try { const u = new URL(input); return { protocol: u.protocol, hostname: u.hostname, port: u.port, path: u.pathname + u.search }; } catch(_) { return { path: input }; } })() : { protocol: input.protocol, hostname: input.hostname, port: input.port, path: input.pathname + input.search }), ...(optionsOrCallback || {}) }
      : { ...(input || {}), ...(optionsOrCallback || {}) };
  }
  if (!options.protocol) options.protocol = 'https:';
  return http.request(options, callback);
}

export function get(input, optionsOrCallback, callback) {
  const req = request(input, optionsOrCallback, callback);
  req.end();
  return req;
}

export function createServer() {
  throw new Error('node:https.createServer is not available in PiJS');
}

export const globalAgent = {};

export default { request, get, createServer, globalAgent };
"#;
