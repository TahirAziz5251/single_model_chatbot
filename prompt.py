MAX_HISTORY_TURNS = 5
def get_prompt(context_history: list[str], user_input: str, answer: str | None = None) -> dict | str:
    context = "\n".join(context_history[-MAX_HISTORY_TURNS:])
    prompt = f"""Instruction:
You are a helpful, accurate, and professional conversational AI assistant.
Your task is to answer user questions clearly, correctly, and concisely.
Use prior conversation context only when it is relevant to the current question.
Provide step-by-step reasoning for technical or complex queries when appropriate.

Conversation so far:
Context:
{context}

Input:
{user_input}

Answer:"""

    if answer is not None:
        return {"prompt": prompt, "completion": answer.strip()}
    else:
        return prompt