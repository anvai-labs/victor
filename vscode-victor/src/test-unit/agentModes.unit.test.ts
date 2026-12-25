import { describe, expect, it } from 'vitest';
import { agentModeChoices, normalizeAgentMode } from '../agentsView';

describe('agent mode parity', () => {
    it('preserves all backend modes in the picker and incoming events', () => {
        const modes = ['build', 'delegate', 'explore', 'plan', 'review'];
        expect(agentModeChoices.map(choice => choice.value).sort()).toEqual(modes);
        for (const mode of modes) {
            expect(normalizeAgentMode(mode)).toBe(mode);
        }
        expect(normalizeAgentMode('typo')).toBeUndefined();
    });
});
