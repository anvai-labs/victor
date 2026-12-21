import * as vscode from 'vscode';
import { describe, expect, it, vi } from 'vitest';
import { ChatViewProvider } from '../chatViewProvider';
import type { VictorClient } from '../victorClient';
import type { VictorEvent } from '../eventBridgeClient';

vi.mock('vscode', () => {
    const uri = (fsPath: string) => ({ fsPath, toString: () => fsPath });
    return { Uri: {
        file: uri,
        joinPath: (base: { fsPath: string }, ...parts: string[]) =>
            uri([base.fsPath, ...parts].join('/')),
    } };
});

vi.mock('../eventBridgeClient', () => ({
    getEventBridgeClient: () => ({
        onAny: () => ({ dispose: vi.fn() }),
        connect: vi.fn(),
        disconnect: vi.fn(),
        subscribe: vi.fn(),
    }),
}));

function viewFixture() {
    let onDispose = () => {};
    let onMessage = (_message: unknown) => Promise.resolve();
    const postMessage = vi.fn(message => {
        posts.push(structuredClone(message));
        return Promise.resolve(true);
    });
    const posts: Array<{ type: string; [key: string]: unknown }> = [];
    const view = {
        webview: {
            cspSource: 'test',
            asWebviewUri: (value: vscode.Uri) => value,
            postMessage,
            onDidReceiveMessage: (callback: typeof onMessage) => {
                onMessage = callback;
                return { dispose: vi.fn() };
            },
        },
        onDidDispose: (callback: () => void) => {
            onDispose = callback;
            return { dispose: vi.fn() };
        },
    } as unknown as vscode.WebviewView;
    return { view, posts, dispose: () => onDispose(), message: (data: unknown) => onMessage(data) };
}

function fixture() {
    type Turn = { callbacks: Parameters<VictorClient['streamChat']>; finish: () => void };
    const turns: Turn[] = [];
    const streamChat = vi.fn((...callbacks: Turn['callbacks']) =>
        new Promise<void>(finish => turns.push({ callbacks, finish })));
    const getRecentEvents = vi.fn<VictorClient['getRecentEvents']>().mockResolvedValue([]);
    const resetChatSession = vi.fn();
    const client = {
        streamChat,
        getRecentEvents,
        resetChatSession,
        onConnectionChange: () => ({ dispose: vi.fn() }),
        getConnectionConfig: () => ({ serverUrl: 'http://127.0.0.1:1234' }),
    } as unknown as VictorClient;
    const provider = new ChatViewProvider(vscode.Uri.file('/fixture'), client);
    const attach = (view: vscode.WebviewView) => provider.resolveWebviewView(view,
        {} as vscode.WebviewViewResolveContext, {} as vscode.CancellationToken);
    return { provider, attach, turns, streamChat, getRecentEvents, resetChatSession };
}

describe('ChatViewProvider stream ownership', () => {
    it.each(['view', 'provider'] as const)('aborts the owned request when disposing the %s', async owner => {
        const { provider, attach, turns } = fixture();
        const view = viewFixture();
        attach(view.view);
        const sending = provider.sendMessage('first');
        const old = turns[0];
        if (owner === 'view') view.dispose();
        else provider.dispose();
        old.finish();
        await sending;
        expect(old.callbacks[4]?.aborted).toBe(true);
    });

    it('does not publish or commit old callbacks after replacing the view', async () => {
        const { provider, attach, turns } = fixture();
        const first = viewFixture();
        attach(first.view);
        const obsolete = provider.sendMessage('obsolete');
        first.dispose();
        const second = viewFixture();
        attach(second.view);
        const fresh = provider.sendMessage('fresh');
        first.dispose(); // late disposal from the previous view must not detach the new one
        const old = turns[0];
        old.callbacks[1]('late content');
        old.callbacks[3]?.({ type: 'thinking', content: 'late thinking', raw: {} });
        old.finish();
        await obsolete;
        expect(second.posts).not.toContainEqual({ type: 'thinking', thinking: false });
        const current = turns[1];
        current.callbacks[1]('fresh answer');
        current.finish();
        await fresh;
        expect(current.callbacks[4]?.aborted).toBe(false);
        expect(second.posts.filter(post => post.type === 'stream')).toEqual([
            { type: 'stream', content: 'fresh answer' },
        ]);
        expect(second.posts.filter(post => post.type === 'messages').at(-1)?.messages)
            .toEqual([
                { role: 'user', content: 'obsolete' },
                { role: 'user', content: 'fresh' },
                { role: 'assistant', content: 'fresh answer', toolCalls: undefined },
            ]);
    });

    it('does not apply late tool hydration from the disposed turn to a new view', async () => {
        const { provider, attach, turns, getRecentEvents } = fixture();
        let resolveHydration!: (events: VictorEvent[]) => void;
        getRecentEvents.mockImplementationOnce(() => new Promise(resolve => { resolveHydration = resolve; }));
        const first = viewFixture();
        attach(first.view);
        const obsolete = provider.sendMessage('first');
        turns[0].callbacks[3]?.({ type: 'request', requestId: 'old', raw: {} });
        const second = viewFixture();
        attach(second.view); // replacement is sufficient even without a disposal notification
        const fresh = provider.sendMessage('second');
        turns[1].callbacks[3]?.({ type: 'request', requestId: 'new', raw: {} });
        resolveHydration([{ id: 'old-tool', type: 'tool.start', data: { tool_name: 'read' }, timestamp: 0 }]);
        await Promise.resolve();
        expect(turns[0].callbacks[4]?.aborted).toBe(true);
        expect(second.posts.some(post => post.type === 'toolCall')).toBe(false);
        turns.forEach(turn => turn.finish());
        await Promise.all([obsolete, fresh]);
    });

    it('clears history and cancels the turn without appending a late assistant message', async () => {
        const { provider, attach, turns, resetChatSession } = fixture();
        const view = viewFixture();
        attach(view.view);
        const pending = provider.sendMessage('first');
        await view.message({ type: 'clearHistory' });
        expect(turns[0].callbacks[4]?.aborted).toBe(true);
        turns[0].callbacks[1]('late');
        turns[0].finish();
        await pending;
        expect(resetChatSession).toHaveBeenCalledTimes(1);
        expect(view.posts.filter(post => post.type === 'messages').at(-1)?.messages).toEqual([]);
        expect(view.posts.some(post => post.type === 'stream')).toBe(false);
    });

    it('does not dispatch a second turn into the same active view', async () => {
        const { provider, attach, turns, streamChat } = fixture();
        attach(viewFixture().view);
        const first = provider.sendMessage('first');
        const second = provider.sendMessage('overlap');
        const count = streamChat.mock.calls.length;
        turns.forEach(turn => turn.finish());
        await Promise.all([first, second]);
        expect(count).toBe(1);
    });
});
