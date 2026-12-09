import asyncio
from langchain_core.messages import HumanMessage, AIMessage
from app.agent.graph import build_unified_graph


class OrchestratorAgent:
    """
    Entry point agent. Wraps the unified LangGraph routing graph and exposes
    run() / run_stream() for the messages router.

    Graph topology:  supervisor → memagent → END
                              ↘ prodagent → END
                              ↘ END (direct answer)

    Streaming events are tagged by LLM instance:
      supervisor-routing  → thinking stream (routing decision, not shown as answer)
      supervisor-direct   → token stream (direct answers from supervisor)
      memagent (checkpoint_ns) → token stream (real tokens from memagent subgraph)
      prodagent           → token stream via progress queue
    """

    name = "orchestrator"
    description = "Unified routing graph — supervisor + memagent + prodagent"

    def __init__(self):
        self.graph = build_unified_graph()

    async def run_stream(
        self,
        messages: list[dict],
        attachment_paths: list[str] | None = None,
        attachment_path: str | None = None,
        context: dict | None = None,
    ):
        """
        Stream response as SSE events.

        Yields dicts:
          {"type": "thinking", "content": "..."}  — supervisor routing reasoning
          {"type": "token",    "content": "..."}  — final answer tokens
        """
        from app.agent.context import set_agent_context

        paths = [p for p in (attachment_paths or ([attachment_path] if attachment_path else [])) if p]
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        base_ctx = {k: v for k, v in (context or {}).items() if not k.startswith("_")}
        set_agent_context({
            **base_ctx,
            "messages": messages,
            "attachment_paths": paths,
            "attachment_path": paths[0] if paths else None,
            "progress_queue": queue,
            "event_loop": loop,
        })

        langchain_messages = self._convert_to_langchain_messages(messages)
        state = {"messages": langchain_messages}

        async for event in self.graph.astream_events(state, version="v2"):
            await asyncio.sleep(0)

            # Drain queue — carries prodagent tokens and emit_progress messages
            while not queue.empty():
                try:
                    item = queue.get_nowait()
                except Exception:
                    break
                if isinstance(item, tuple):
                    event_type, content = item
                    yield {"type": event_type, "content": content}
                else:
                    yield {"type": "thinking", "content": item + "\n"}

            if event["event"] != "on_chat_model_stream":
                continue

            chunk = event["data"].get("chunk")
            token = getattr(chunk, "content", None) if chunk else None
            if not token:
                continue

            tags = event.get("tags", [])
            checkpoint_ns = event["metadata"].get("langgraph_checkpoint_ns", "")

            if "supervisor-direct" in tags:
                yield {"type": "token", "content": token}
            elif "memagent" in checkpoint_ns:
                yield {"type": "token", "content": token}
            # prodagent tokens arrive via queue above

        # Final queue drain
        while not queue.empty():
            try:
                item = queue.get_nowait()
            except Exception:
                break
            if isinstance(item, tuple):
                event_type, content = item
                yield {"type": event_type, "content": content}
            else:
                yield {"type": "thinking", "content": item + "\n"}

    async def run(
        self,
        messages: list[dict],
        attachment_paths: list[str] | None = None,
        attachment_path: str | None = None,
        context: dict | None = None,
    ) -> str:
        """Non-streaming invocation. Used by the create_message endpoint."""
        from app.agent.context import set_agent_context

        paths = [p for p in (attachment_paths or ([attachment_path] if attachment_path else [])) if p]
        base_ctx = {k: v for k, v in (context or {}).items() if not k.startswith("_")}
        set_agent_context({
            **base_ctx,
            "messages": messages,
            "attachment_paths": paths,
            "attachment_path": paths[0] if paths else None,
        })

        langchain_messages = self._convert_to_langchain_messages(messages)

        result = await self.graph.ainvoke({"messages": langchain_messages})
        messages_out = result.get("messages", [])
        for msg in reversed(messages_out):
            if isinstance(msg, AIMessage) and getattr(msg, "content", None):
                return msg.content
        return ""

    def _convert_to_langchain_messages(self, messages: list[dict]) -> list:
        out = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                out.append(HumanMessage(content=content))
            elif role == "assistant":
                out.append(AIMessage(content=content))
        return out
