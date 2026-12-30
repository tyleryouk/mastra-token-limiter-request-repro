// Checks promised on mastra-ai/mastra#34711:
//  A. SteveKravchenko's RequestSafeLimiter keeps the request in all calls (limit 8000, both modes).
//  B. A rescued request that still overflows the limit: visible error (tripwire/throw) or silent over-limit run?
//  C. Overshoot when the rescued message is large: unit-level processLLMRequest, stock vs subclass.
// Token counts use the limiter's own countPromptMessageTokens so numbers are comparable with the limit.
import { Agent } from '@mastra/core/agent';
import { TokenLimiterProcessor } from '@mastra/core/processors';
import { createTool } from '@mastra/core/tools';
import { MockLanguageModelV2 } from 'ai/test';
import { z } from 'zod';

const STEPS = 25;
const REQUEST = 'Find where order 4419 got stuck.' + '\ndepot scan 4419, status held, waiting for label'.repeat(40);
const textOf = message => message.content.map(part => part.text ?? '').join('');

class RequestSafeLimiter extends TokenLimiterProcessor {
  async processLLMRequest(args) {
    const before = args.prompt;
    const result = await super.processLLMRequest(args);
    const kept = result?.prompt ?? before;
    const at = before.findLastIndex(m => m.role === 'user');
    if (at < 0 || kept.includes(before[at])) return result;
    const next = kept.findIndex(m => before.indexOf(m) > at);
    const prompt = next < 0 ? [...kept, before[at]] : kept.toSpliced(next, 0, before[at]);
    return { ...result, prompt };
  }
}

const counterFor = limiter => prompt =>
  24 + prompt.reduce((sum, message) => sum + limiter.countPromptMessageTokens(message), 0);

function makeAgent(Processor, limit, trimMode) {
  const prompts = [];
  const model = new MockLanguageModelV2({
    doGenerate: async ({ prompt }) => {
      prompts.push(prompt);
      const done = prompts.length === STEPS;
      return {
        content: done
          ? [{ type: 'text', text: 'done' }]
          : [{ type: 'tool-call', toolCallId: `call-${prompts.length}`, toolName: 'readLog', input: JSON.stringify({ page: prompts.length }) }],
        finishReason: done ? 'stop' : 'tool-calls',
        usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
        warnings: [],
      };
    },
  });
  const readLog = createTool({
    id: 'readLog',
    description: 'Read one page of the depot log',
    inputSchema: z.object({ page: z.number() }),
    execute: async ({ page }) => ({ page, log: 'parcel scanned at depot, status held\n'.repeat(45) }),
  });
  const limiter = new Processor({ limit, trimMode });
  const agent = new Agent({
    id: 'support',
    name: 'support',
    instructions: 'You are a support agent.',
    model,
    tools: { readLog },
    inputProcessors: [limiter],
  });
  return { agent, prompts, limiter };
}

async function runScenario(name, Processor, limit, trimMode) {
  const { agent, prompts, limiter } = makeAgent(Processor, limit, trimMode);
  const count = counterFor(limiter);
  let error = null;
  let result = null;
  try {
    result = await agent.generate(
      [
        { role: 'user', content: 'What time does the courier come?' },
        { role: 'assistant', content: 'Between nine and noon on Friday.' },
        { role: 'user', content: REQUEST },
      ],
      { maxSteps: STEPS },
    );
  } catch (e) {
    error = e;
  }
  const users = prompts.map(prompt => prompt.filter(m => m.role === 'user').map(textOf));
  const lostAt = users.findIndex(texts => !texts.includes(REQUEST));
  const totals = prompts.map(count);
  const maxOver = Math.max(0, ...totals.map(t => t - limit));
  console.log(`\n== ${name} | limit ${limit} | ${trimMode} ==`);
  if (error) {
    console.log(`  THREW: ${error.name}: ${String(error.message).slice(0, 160)}`);
    console.log(`  model calls before throw: ${prompts.length}`);
    return;
  }
  console.log(`  model calls: ${prompts.length}, finishReason: ${result.finishReason}, tripwire: ${result.tripwire?.reason ?? 'none'}`);
  console.log(`  request missing from model call: ${lostAt === -1 ? 'never' : `${lostAt + 1} onwards`}`);
  console.log(`  prompt tokens per call: first ${totals[0]}, last ${totals.at(-1)}, max ${Math.max(...totals)} (limit ${limit})`);
  console.log(`  max over limit: ${maxOver} tokens${maxOver > 0 ? ' — run completed with no error' : ''}`);
}

// A. subclass at the docs limit: request kept?
await runScenario('A. RequestSafeLimiter', RequestSafeLimiter, 8000, 'best-fit');
await runScenario('A. RequestSafeLimiter', RequestSafeLimiter, 8000, 'contiguous');

// B. rescued request still overflows: set limit just above the request size so stock trimming
//    keeps almost nothing and the splice pushes the prompt over the limit.
await runScenario('B. RequestSafeLimiter (overflow)', RequestSafeLimiter, 1400, 'best-fit');
await runScenario('B. stock (same small limit)', TokenLimiterProcessor, 1400, 'best-fit');

// C. unit-level: large rescued message. Prompt = [bigUserRequest, assistant tool-call, tool result].
const mkPart = text => ({ role: 'user', content: [{ type: 'text', text }] });
const bigText = 'x'.repeat(24000); // ~6k tokens by the estimator
const unitPrompt = [
  mkPart(bigText),
  { role: 'assistant', content: [{ type: 'tool-call', toolCallId: 'c1', toolName: 'readLog', input: '{"page":1}' }] },
  { role: 'tool', content: [{ type: 'tool-result', toolCallId: 'c1', toolName: 'readLog', output: { type: 'json', value: { page: 1, log: 'parcel scanned at depot\n'.repeat(45) } } }] },
];
const LIMIT = 2000;
for (const [label, P] of [['stock', TokenLimiterProcessor], ['RequestSafeLimiter', RequestSafeLimiter]]) {
  const limiter = new P({ limit: LIMIT, trimMode: 'best-fit' });
  const count = counterFor(limiter);
  const before = count(unitPrompt);
  let out;
  try {
    out = await limiter.processLLMRequest({ prompt: unitPrompt });
  } catch (e) {
    console.log(`\n== C. ${label} | limit ${LIMIT} ==\n  THREW: ${e.name}: ${String(e.message).slice(0, 160)}`);
    continue;
  }
  const kept = out?.prompt ?? unitPrompt;
  const after = count(kept);
  const hasBig = kept.some(m => m.role === 'user' && textOf(m).length === bigText.length);
  console.log(`\n== C. ${label} | limit ${LIMIT} ==`);
  console.log(`  prompt before: ${before} tokens; after: ${after} tokens; over limit by: ${Math.max(0, after - LIMIT)}`);
  console.log(`  big user message kept: ${hasBig}; roles kept: ${kept.map(m => m.role).join(',')}`);
}
