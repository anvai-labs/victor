# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ASGI response ownership for request-scoped chat turns."""

from __future__ import annotations

import asyncio

from anyio import CancelScope
from starlette.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from victor.core.async_utils import aclosing_if_supported


class _PeerClosed(Exception):
    """The transport rejected a send because the connection closed."""


class ChatSSEResponse(StreamingResponse):
    """Cancel and drain the local turn on disconnect, even between response writes."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_to_peer(message: Message) -> None:
            try:
                await send(message)
            except OSError as exc:
                raise _PeerClosed from exc

        async def send_body() -> None:
            try:
                # Close in the same task that drives the iterator, even if send fails
                # while the body is suspended at a yield with request context bound.
                async with aclosing_if_supported(self.body_iterator):
                    await self.stream_response(send_to_peer)
            except _PeerClosed:
                pass

        # The request body has already been parsed. Watch receive on all supported
        # HTTP ASGI versions, not just versions older than 2.4: a silent model pull
        # will not notice a disconnect via a send error. Cancel the sender once,
        # outside AnyIO level cancellation, so async turn cleanup can await.
        sender = asyncio.create_task(send_body())
        listener = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            done, _ = await asyncio.wait((sender, listener), return_when=asyncio.FIRST_COMPLETED)
            if listener in done:
                listener.result()
            if sender in done:
                sender.result()
        finally:
            for task in (sender, listener):
                if not task.done():
                    task.cancel()
            with CancelScope(shield=True):
                await asyncio.gather(sender, listener, return_exceptions=True)

        # An unexpected failure while unwinding after disconnect still belongs to
        # the request. Only the cancellation we issued above is expected here.
        if not sender.cancelled():
            sender.result()
        if self.background is not None:
            await self.background()
