import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from config.settings import GROQ_API_KEY, LLM_MODEL


def get_llm(temperature: float = 0.4):
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=LLM_MODEL,
        temperature=temperature,
        max_retries=1,
    )


MASTER_PROMPT = """You are an expert teacher. Based on the following document content, generate a complete question set.

**Document Content:**
{context}

**Instructions:**
Generate the following in ONE JSON response:
1. {num_mcq} Multiple Choice Questions (4 options each, 1 correct answer, difficulty level)
2. {num_short} Short Answer Questions (2-4 sentence answers, difficulty level)
3. {num_long} Long Answer Questions (1-2 paragraph answers, difficulty level)

Return ONLY valid JSON in this exact format:
{{
  "mcqs": [
    {{
      "question": "...",
      "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "correct_answer": "A",
      "difficulty": "easy",
      "explanation": "..."
    }}
  ],
  "short_answers": [
    {{
      "question": "...",
      "answer": "...",
      "difficulty": "easy"
    }}
  ],
  "long_answers": [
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
    if raw_text.startswith("```json"):
        raw_text = raw_text[7:]
    if raw_text.startswith("```"):
        raw_text = raw_text[3:]
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3]
    start = raw_text.find("{")
    end = raw_text.rfind("}") + 1
    if start != -1 and end > start:
        raw_text = raw_text[start:end]
    return json.loads(raw_text)


def generate_all(vectorstore, n_mcq=5, n_short=3, n_long=2, query=""):
    """Sagle questions ekदाच generate karto (single LLM call)"""
    from langchain_core.documents import Document
    
    # Context ghe
    if query:
        docs = vectorstore.similarity_search(query, k=4)
    else:
        results = vectorstore._collection.get(limit=4)
        docs = [
            Document(page_content=t, metadata=m)
            for t, m in zip(results["documents"], results["metadatas"])
        ]
    
    context = "\n\n---\n\n".join([d.page_content[:1500] for d in docs])
    # Context limit kela (1500 chars per chunk) - memory save sathi
    
    if not context.strip():
        return {"mcqs": [], "short_answers": [], "long_answers": []}
    
    llm = get_llm(temperature=0.4)
    chain = ChatPromptTemplate.from_template(MASTER_PROMPT) | llm
    
    try:
        response = chain.invoke({
            "context": context,
            "num_mcq": n_mcq,
            "num_short": n_short,
            "num_long": n_long,
        })
        data = _safe_json_parse(response.content)
        return {
            "mcqs": data.get("mcqs", []),
            "short_answers": data.get("short_answers", []),
            "long_answers": data.get("long_answers", []),
        }
    except Exception as e:
        print(f"[GENERATOR ERROR] {e}")
        return {
            "mcqs": [],
            "short_answers": [],
            "long_answers": [],
            "error": str(e),
        }
