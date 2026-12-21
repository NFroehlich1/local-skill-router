// Node.js 18+. No runtime packages. Do not expose the server token in browser code.
const token = process.env.SKILL_ROUTER_TOKEN;
if (!token) throw new Error('SKILL_ROUTER_TOKEN missing');
const base = 'http://127.0.0.1:' + (process.env.SKILL_ROUTER_PORT || '8765') + '/v1';
async function route(action, input) {
  const response = await fetch(base + '/' + action, {
    method: 'POST',
    headers: {Authorization: 'Bearer ' + token, 'Content-Type': 'application/json'},
    body: JSON.stringify(input),
    signal: AbortSignal.timeout(5000),
    redirect: 'error'
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error.code);
  return result;
}

const first = await route('select', {query: 'Rechnungen aus PDF in Excel übertragen', budget: 300});
const next = await route('search', {
  query: 'Ergebnisse als Folien für die Präsentation', budget: 160,
  exclude_ids: first.skills.map(skill => skill.id)
});
console.log(JSON.stringify({first, next}, null, 2));
