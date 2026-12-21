export function getBackendUrl() {
  const raw = process.env.AZURE_BACKEND_URL?.trim();
  if (!raw) {
    throw new Error('Backend URL is not configured');
  }

  let parsed;
  try {
    parsed = new URL(raw);
  } catch {
    throw new Error('Backend URL is invalid');
  }

  const localDevelopment = process.env.NODE_ENV === 'development' &&
    (parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1');
  if (parsed.protocol !== 'https:' && !localDevelopment) {
    throw new Error('Backend URL must use HTTPS');
  }

  return parsed.toString().replace(/\/$/, '');
}
