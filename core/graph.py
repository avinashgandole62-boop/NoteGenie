"""
Agentic RAG Flow - LangGraph
Flow:
  User Query -> Local Retrieve -> Grade -> [Relevant? YES: local answer]
                                              [NO: web search]
"""
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from config.settings import GROQ_API_KEY, LLM_MODEL, RETRIEVAL_K
from core.grader import grade_documents
from tools.web_search import web_search


class AgentState(TypedDict):
    question: str
    local_docs: List[Document]
    relevant_docs: List[Document]
    web_results: List[dict]
    answer: str
    citations: List[dict]
    used_web: bool


ANSWER_PROMPT = """You are an expert AI research assistant. Answer the user's question using ONLY the provided context.

**Question:** {question}

**Context (from document):**
{local_context}

**Web Results (if any):**
{web_context}

**Instructions:**
- Answer clearly and concisely.
- If using document content, cite as [Page X].
- If using web results, cite as [Web: URL].
- If neither has answer, say "I don't have enough information to answer this."
- Do NOT make up citations.

**Answer:**
"""


def get_llm(temp=0.3):
    return ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=temp)


def retrieve_node(state: AgentState) -> AgentState:
    """Step 1: Local vector store madhun docs retrieve"""
    from core.ingest import get_vectorstore
    vs = get_vectorstore("notes")
    docs = vs.similarity_search(state["question"], k=RETRIEVAL_K)
    state["local_docs"] = docs
    return state


def grade_node(state: AgentState) -> AgentState:
    """Step 2: Relevance grade"""
    if not state["local_docs"]:
        state["relevant_docs"] = []
        return state
    state["relevant_docs"] = grade_documents(state["question"], state["local_docs"])
    return state


def decide_node(state: AgentState) -> str:
    """Step 3: Router - kay relevant docs ahet?"""
    if len(state["relevant_docs"]) > 0:
        return "generate_local"
    return "web_search"


def generate_local_node(state: AgentState) -> AgentState:
    """Local docs varun answer"""
    context = "\n\n---\n\n".join(
        f"[Page {d.metadata.get('page','?')}] {d.page_content}"
        for d in state["relevant_docs"]
    )
    chain = ChatPromptTemplate.from_template(ANSWER_PROMPT) | get_llm()
    resp = chain.invoke({
        "question": state["question"],
        "local_context": context,
        "web_context": "(none)",
    })
    state["answer"] = resp.content
    state["used_web"] = False
    state["citations"] = [
        {
            "type": "document",
            "source": d.metadata.get("source_file", "?"),
            "page": d.metadata.get("page", "?"),
            "snippet": d.page_content[:200],
        }
        for d in state["relevant_docs"]
    ]
    return state


def web_search_node(state: AgentState) -> AgentState:
    """Web fallback"""
    results = web_search(state["question"], max_results=4)
    state["web_results"] = results

    if not results:
        state["answer"] = "No relevant information found locally or on the web."
        state["used_web"] = True
        state["citations"] = []
        return state

    web_context = "\n\n".join(
        f"[{i+1}] {r['title']}\n{r['content']}\nURL: {r['url']}"
        for i, r in enumerate(results)
    )
    chain = ChatPromptTemplate.from_template(ANSWER_PROMPT) | get_llm()
    resp = chain.invoke({
        "question": state["question"],
        "local_context": "(not found in document)",
        "web_context": web_context,
    })
    state["answer"] = resp.content
    state["used_web"] = True
    state["citations"] = [
        {"type": "web", "title": r["title"], "url": r["url"]}
        for r in results
    ]
    return state


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("generate_local", generate_local_node)
    graph.add_node("web_search", web_search_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        decide_node,
        {"generate_local": "generate_local", "web_search": "web_search"},
    )
    graph.add_edge("generate_local", END)
    graph.add_edge("web_search", END)

    return graph.compile()


_agent = None

def get_agent():
    global _agent
    if _agent is None:
        _agent = build_graph()
    return _agent


def ask(question: str) -> dict:
    agent = get_agent()
    result = agent.invoke({
        "question": question,
        "local_docs": [],
        "relevant_docs": [],
        "web_results": [],
        "answer": "",
        "citations": [],
        "used_web": False,
    })
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "used_web": result["used_web"],
    }