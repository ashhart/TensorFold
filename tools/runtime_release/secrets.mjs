// The signing key leaves the environment before any child process or network call; children get an allowlisted env.
const KEEP = ['PATH', 'HOME', 'TMPDIR', 'TMP', 'TEMP', 'LANG', 'LC_ALL', 'SYSTEMROOT'];
export function takeSigningKey(env = process.env) {
  const key = env.TF_RUNTIME_SIGNING_KEY;
  delete env.TF_RUNTIME_SIGNING_KEY;
  return key ? key : undefined;
}
export function childEnv(env = process.env) {
  return Object.fromEntries(KEEP.filter(name => typeof env[name] === 'string').map(name => [name, env[name]]));
}
