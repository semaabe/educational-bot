import os, asyncio
from langchain_openai import ChatOpenAI
from utlis.config import require_openai_api_key
from jinja2 import Template
import logging

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# OpenAI retires models; every chat call uses this one, so it is changed here only.
CHAT_MODEL = "gpt-5.4-mini"

def create_llm():
    return ChatOpenAI(
        temperature=0,
        model_name=CHAT_MODEL,
        max_tokens=500,
        openai_api_key=require_openai_api_key(),
        cache=None,
    )


MAX_CONTEXT_DOCS = 5
MAX_CHARS_PER_DOC = 1500


def _truncate_documents(documents, max_docs=MAX_CONTEXT_DOCS, max_chars=MAX_CHARS_PER_DOC):
    """Keep context small by trimming the number and length of documents."""
    if not isinstance(documents, list):
        documents = [documents]

    trimmed = []
    for doc in documents[:max_docs]:
        text = doc if isinstance(doc, str) else str(doc)
        if max_chars and len(text) > max_chars:
            text = text[:max_chars].rstrip() + "..."
        trimmed.append(text)
    return trimmed

async def fetchGptResponse(query, role, data=None):
    # Build a context for rendering templates
    context = {}
    if data is None:
        data = []

    llm = create_llm()

    if isinstance(data, dict):
        context.update(data)

    # ensure common keys are available
    context.setdefault('query', query)
    if 'student_submission' in context and 'submission' not in context:
        context['submission'] = context['student_submission']
    if 'retrieved_context' in context and 'rubric' not in context:
        context['rubric'] = context['retrieved_context']
    # handle alternate keys
    if 'relevant_messages' in context and 'relevant_documents' not in context:
        context['relevant_documents'] = context['relevant_messages']

    # Trim large collections before converting to strings
    for key in ('relevant_documents', 'relevant_messages', 'rubric'):
        if key in context and context[key]:
            context[key] = _truncate_documents(context[key])

    # Render the role prompt if it contains template placeholders.
    role_rendered = role
    try:
        if '{{' in role and '}}' in role:
            role_rendered = Template(role).render(**context)
        elif '{' in role and '}' in role:
            # safe formatting: missing keys become empty string
            class SafeDict(dict):
                def __missing__(self, key):
                    return ''
            role_rendered = role.format_map(SafeDict(context))
    except Exception as e:
        # fallback to original role on any render error
        logging.info(f'fetchGPT role error: {e}')
        role_rendered = role

    # If we rendered the role template, don't append raw data again (to avoid duplication).
    if role_rendered != role:
        system_content = role_rendered
    else:
        system_content = f"{role} Here are the relevant information {str(data)}."

    response = await asyncio.to_thread(
        llm.invoke,
        [
            ("system", system_content),
            ("user", query)
        ]
    )
    return response.content
