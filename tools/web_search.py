"""
Tavily Web Search - Document madhe nasel tar internet var shodto
"""
from tavily import TavilyClient
from config.settings import TAVILY_API_KEY


def get_client():
    if not TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY missing in .env")
    return TavilyClient(api_key=TAVILY_API_KEY)


def web_search(query: str, max_results: int = 4) -> list[dict]:
    """
    Tavily ne web search karto.
    Returns: [{'title','url','content','score'}, ...]
    """
    client = get_client()
    try:
        result = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",
        )
        hits = result.get("results", [])
        return [
            {
                "title": h.get("title", ""),
                "url": h.get("url", ""),
                "content": h.get("content", ""),
                "score": h.get("score", 0.0),
            }
            for h in hits
        ]
    except Exception as e:
        print(f"[WEB SEARCH ERROR] {e}")
        return []


if __name__ == "__main__":
    results = web_search("What is machine learning?")
    for r in results:
        print(f"- {r['title']}\n  {r['url']}\n")
