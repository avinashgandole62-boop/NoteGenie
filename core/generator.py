"""
Question Generation - MCQs, short answers, long answers
"""
import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from config.settings import GROQ_API_KEY, LLM_MODEL


def get_llm(temperature: float = 0.4):
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=LLM_MODEL,
        temperature=temperature,
    )


MCQ_PROMPT = """You are an expert teacher. Based on the following document content, generate {num} multiple-choice questions.

**Document Content:**
{context}

**Instructions:**
- Each question must have exactly 4 options (A, B, C, D)
- Exactly ONE correct answer
- Include difficulty: easy/medium/hard
- Return ONLY valid JSON, no markdown.

**Output JSON format:**
{{
  "questions": [
    {{
      "question": "...",
      "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "correct_answer": "A",
      "difficulty": "easy",
      "explanation": "..."
    }}
  ]
}}
"""

SHORT_ANSWER_PROMPT = """You are an expert teacher. Based on the following document content, generate {num} short-answer questions.

**Document Content:**
{context}

**Instructions:**
- Each answer 2-4 sentences
- Include difficulty: easy/medium/hard
- Return ONLY valid JSON.

**Output JSON format:**
{{
  "questions": [
    {{
      "question": "...",
      "answer": "...",
      "difficulty": "easy"
    }}
  ]
}}
"""

LONG_ANSWER_PROMPT = """You are an expert teacher. Based on the following document content, generate {num} long-answer questions.

**Document Content:**
{context}

**Instructions:**
- Each answer 1-2 paragraphs
- Include difficulty: easy/medium/hard
- Return ONLY valid JSON.

**Output JSON format:**
{{
  "questions": [
    {{
      "question": "...",
      "answer": "...",
      "difficulty": "medium"
    }}
  ]
}}
"""


def _safe_json_parse(raw_text: str) -> dict:
    raw_text = raw_text.strip()
    if raw_text.startswith("```"):
        lines = raw_text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        raw_text = "\n".join(lines)
    start = raw_text.find("{")
    end = raw_text.rfind("}") + 1
    if start != -1 and end > start:
        raw_text = raw_text[start:end]
    return json.loads(raw_text)


def _get_context(vectorstore, query: str = "", k: int = 6) -> str:
    if query:
        docs = vectorstore.similarity_search(query, k=k)
    else:
        results = vectorstore._collection.get(limit=k)
        docs = [
            Document(page_content=t, metadata=m)
            for t, m in zip(results["documents"], results["metadatas"])
        ]
    return "\n\n---\n\n".join([d.page_content for d in docs])


def generate_mcqs(vectorstore, num: int = 5, query: str = "") -> list[dict]:
    context = _get_context(vectorstore, query=query)
    if not context.strip():
        return []
    llm = get_llm(0.4)
    chain = ChatPromptTemplate.from_template(MCQ_PROMPT) | llm
    response = chain.invoke({"context": context, "num": num})
    try:
        return _safe_json_parse(response.content).get("questions", [])
    except Exception as e:
        print(f"[ERROR] MCQ parse: {e}")
        return []


def generate_short_answers(vectorstore, num: int = 3, query: str = "") -> list[dict]:
    context = _get_context(vectorstore, query=query)
    if not context.strip():
        return []
    llm = get_llm(0.4)
    chain = ChatPromptTemplate.from_template(SHORT_ANSWER_PROMPT) | llm
    response = chain.invoke({"context": context, "num": num})
    try:
        return _safe_json_parse(response.content).get("questions", [])
    except Exception as e:
        print(f"[ERROR] Short parse: {e}")
        return []


def generate_long_answers(vectorstore, num: int = 2, query: str = "") -> list[dict]:
    context = _get_context(vectorstore, query=query)
    if not context.strip():
        return []
    llm = get_llm(0.5)
    chain = ChatPromptTemplate.from_template(LONG_ANSWER_PROMPT) | llm
    response = chain.invoke({"context": context, "num": num})
    try:
        return _safe_json_parse(response.content).get("questions", [])
    except Exception as e:
        print(f"[ERROR] Long parse: {e}")
        return []


def generate_all(vectorstore, n_mcq=5, n_short=3, n_long=2, query=""):
    print("Generating MCQs...")
    mcqs = generate_mcqs(vectorstore, num=n_mcq, query=query)
    print("Generating short answers...")
    shorts = generate_short_answers(vectorstore, num=n_short, query=query)
    print("Generating long answers...")
    longs = generate_long_answers(vectorstore, num=n_long, query=query)
    return {"mcqs": mcqs, "short_answers": shorts, "long_answers": longs}