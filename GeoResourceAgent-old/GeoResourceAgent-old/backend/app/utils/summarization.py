import os
from openai import AsyncOpenAI

SUMMARY_THRESHOLD = 10   # summarize when history exceeds this many messages
SUMMARY_KEEP_RECENT = 4  # always keep the N most recent messages verbatim

def should_summarize(messages: list[dict], threshold: int = SUMMARY_THRESHOLD) -> bool:
    return len(messages) > threshold

def build_summary_prompt(messages: list[dict], existing_summary: str) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        lines.append(f"{role.upper()}: {content[:500]}")
    history_text = "\n".join(lines)

    if existing_summary:
        return (
            f"Previous summary:\n{existing_summary}\n\n"
            f"New messages since last summary:\n{history_text}\n\n"
            "Update the summary to include the new messages. Be concise (3-5 sentences). "
            "Focus on what data/files the user provided and what was analysed."
        )
    return (
        f"Conversation:\n{history_text}\n\n"
        "Write a summary of this conversation in 3-5 sentences. "
        "Focus on what data/files the user provided and what was analysed."
    )

async def summarize_messages(
    messages: list[dict],
    existing_summary: str = "",
    keep_recent: int = SUMMARY_KEEP_RECENT,
) -> tuple[str, list[dict]]:
    """
    Summarise older messages and return (new_summary, trimmed_message_list).
    Returns (existing_summary, messages) unchanged if below threshold.
    """
    if not should_summarize(messages):
        return existing_summary, messages

    older = messages[:-keep_recent]
    recent = messages[-keep_recent:]

    prompt = build_summary_prompt(older, existing_summary)
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=300,
    )
    new_summary = response.choices[0].message.content.strip()

    trimmed = [{"role": "system", "content": f"[Conversation summary so far]: {new_summary}"}] + recent
    return new_summary, trimmed
