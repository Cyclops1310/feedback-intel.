// Sync load test for POST /v1/analyze: VUS closed-loop clients, one text per request.
//   k6 run -e BASE_URL=http://localhost:8000 -e VUS=32 -e DURATION=30s bench/k6_analyze.js
import http from 'k6/http';
import { check } from 'k6';
import { SharedArray } from 'k6/data';

const texts = new SharedArray('texts', () => JSON.parse(open('./payload.json')));
const BASE = __ENV.BASE_URL || 'http://localhost:8000';

export const options = {
  vus: Number(__ENV.VUS || 32),
  duration: __ENV.DURATION || '30s',
  summaryTrendStats: ['avg', 'p(50)', 'p(95)', 'p(99)', 'max'],
  thresholds: { http_req_failed: ['rate<0.01'] },
};

export default function () {
  const text = texts[Math.floor(Math.random() * texts.length)];
  const res = http.post(`${BASE}/v1/analyze`, JSON.stringify({ texts: [text] }), {
    headers: { 'Content-Type': 'application/json' },
  });
  check(res, { 'status 200': (r) => r.status === 200 });
}
