"""
Relevance Grader - Retrieved docs user query sathi relevant aahet ka te check karto
"""
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from config.settings import GROQ_API_KEY, LLM_MODEL


GRADER_PROMPT = """You are a relevance grader. Given a user question and a document chunk, decide if the chunk contains information relevant to answering the question.

**Question:** {question}

**Document Chunk:** {chunk}

Reply with ONLY one word: "yes" (relevant) or "no" (not relevant).
"""


def get_grader_llm():
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=LLM_MODEL,
        temperature=0.0,
    )


def grade_chunk(question: str, chunk_text: str) -> bool:
    """Ek chunk relevant aahe ka check karto"""
    llm = get_grader_llm()
    chain = ChatPromptTemplate.from_template(GRADER_PROMPT) | llm
    try:
        response = chain.invoke({
            "question": question,
            "chunk": chunk_text[:1500],
        })
        verdict = response.content.strip().lower()
        return verdict.startswith("yes")
    except Exception as e:
        print(f"[GRADER ERROR] {e}")
        return True  # Fail-safe: error aala tar relevant maan


def grade_documents(question: str, docs: list) -> list:
    """List madhun fakt relevant docs return karto"""
    relevant = []
    for doc in docs:
        if grade_chunk(question, doc.page_content):
            relevant.append(doc)
    return relevant