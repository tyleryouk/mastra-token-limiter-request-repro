// TokenLimiterProcessor drops the user's current request during a long tool loop.
// The model is a fake that records every prompt: no API key and no network.
import { Agent } from '@mastra/core/agent';
import { TokenLimiterProcessor } from '@mastra/core/processors';
import { createTool } from '@mastra/core/tools';
import { MockLanguageModelV2 } from 'ai/test';
import { z } from 'zod';

const STEPS = 25;
const REQUEST = 'Find where order 4419 got stuck.' + '\ndepot scan 4419, status held, waiting for label'.repeat(40);
const textOf = message => message.content.map(part => part.text ?? '').join('');

async function run(trimMode) {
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
  const agent = new Agent({
    id: 'support',
    name: 'support',
    instructions: 'You are a support agent.',
    model,
    tools: { readLog },
    inputProcessors: [new TokenLimiterProcessor({ limit: 8000, trimMode })],
  });

  const result = await agent.generate(
    [
      { role: 'user', content: 'What time does the courier come?' },
      { role: 'assistant', content: 'Between nine and noon on Friday.' },
      { role: 'user', content: REQUEST },
    ],
    { maxSteps: STEPS },
  );

  const users = prompts.map(prompt => prompt.filter(message => message.role === 'user').map(textOf));
  const lost = users.findIndex(texts => !texts.includes(REQUEST));
  console.log(`${trimMode}: ${prompts.length} model calls`);
  console.log(`  request missing from model call: ${lost === -1 ? 'never' : `${lost + 1} onwards`}`);
  if (lost !== -1) {
    console.log(`  still missing in every later call: ${users.slice(lost).every(texts => !texts.includes(REQUEST))}`);
    console.log(`  last user message the model then sees: ${users[lost].at(-1) ?? '(none)'}`);
  }
  console.log(`  tripwire: ${result.tripwire?.reason ?? 'none'}, finishReason: ${result.finishReason}`);
}

await run('best-fit');
await run('contiguous');
