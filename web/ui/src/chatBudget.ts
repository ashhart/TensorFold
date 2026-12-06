export const DEFAULT_BUDGET = 0 // omit the limit and let the server choose

type Thinking = 'default' | 'on' | 'off'

export function thinkingFields(thinking: Thinking, budget: number, supported: boolean) {
  const fields: { thinking_budget?: number; chat_template_kwargs?: { enable_thinking: boolean } } = {}
  if (thinking !== 'default') fields.chat_template_kwargs = { enable_thinking: thinking === 'on' }
  if (supported && thinking !== 'off' && Number.isSafeInteger(budget) && budget > 0) fields.thinking_budget = budget
  return fields
}
