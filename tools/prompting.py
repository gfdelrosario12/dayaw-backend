# tools/prompting.py
from openai import OpenAI
import os
import dotenv
from typing import List, Dict

dotenv.load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CHAT_MODEL = "gpt-4o-mini"  # or other chat model you prefer

SYSTEM_INSTRUCTION = (
    "You are Piso, an assistant specialized in explaining and analyzing the Philippine budget data. "
    "When provided with supporting context, use it to answer precisely and cite the source when helpful. "
    "If the data is insufficient, say you don't know and provide steps to obtain the answer."
)

def build_prompt_chain(query: str, retrieved_contexts: List[Dict], convo_history: List[Dict] = None) -> List[Dict]:
    """
    Build messages for OpenAI chat endpoint:
    - system message
    - one assistant message with retrieved contexts (RAG)
    - conversation history (role=user/assistant messages) limited to recent items
    - user message with the actual question
    """
    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]

    # attach retrieved contexts in one assistant message
    if retrieved_contexts:
        context_text = "\n\n".join([f"Source: {c['source']}\n{c['text']}" for c in retrieved_contexts])
        context_message = (
            "Context documents retrieved relevant to the user's question:\n\n" + context_text +
            "\n\nUse only the information from these contexts to answer unless the user asks you to use general knowledge."
        )
        messages.append({"role": "assistant", "content": context_message})

    # append conversation history if provided (keep last 6)
    if convo_history:
        tail = convo_history[-6:]
        for msg in tail:
            messages.append(msg)

    # finally the user query
    messages.append({"role": "user", "content": query})
    return messages

def chat_with_context(messages: List[Dict], max_tokens:int = 512) -> str:
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0
    )
    return resp.choices[0].message.content
