import test from 'node:test';
import assert from 'node:assert/strict';

import { getBackendUrl } from './backend-url.js';

test('requires a configured backend URL', () => {
  delete process.env.AZURE_BACKEND_URL;
  assert.throws(() => getBackendUrl(), /not configured/);
});

test('requires HTTPS outside local development', () => {
  process.env.AZURE_BACKEND_URL = 'http://backend.example.com';
  process.env.NODE_ENV = 'production';
  assert.throws(() => getBackendUrl(), /HTTPS/);
});

test('normalizes a valid HTTPS backend URL', () => {
  process.env.AZURE_BACKEND_URL = 'https://backend.example.com/';
  process.env.NODE_ENV = 'production';
  assert.equal(getBackendUrl(), 'https://backend.example.com');
});
