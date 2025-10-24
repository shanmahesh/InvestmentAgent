"""Web search tool using Tavily API for latest news and information."""

import os
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from tavily import TavilyClient


@tool
def get_latest_news(
    company: str = "TSLA",
    query_override: Optional[str] = None,
    max_results: int = 3
) -> str:
    """
    Get the latest news about a company using Tavily web search.
    
    This tool searches for recent news articles and information about a specific
    company, providing up-to-date market insights and developments.
    
    Args:
        company: Company ticker or name (e.g., "TSLA", "Tesla", "AAPL", "Apple")
        query_override: Optional custom search query to override default company news search
        max_results: Maximum number of news articles to return (default: 3)
    
    Returns:
        Formatted news results with titles, summaries, sources, and publication dates
        
    Example:
        get_latest_news(company="TSLA", max_results=3)
        get_latest_news(query_override="Tesla earnings Q4 2024", max_results=5)
    """
    # Get Tavily API key
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if not tavily_api_key:
        return "Error: TAVILY_API_KEY not found in environment variables."
    
    try:
        # Initialize Tavily client
        client = TavilyClient(api_key=tavily_api_key)
        
        # Build search query
        if query_override:
            search_query = query_override
        else:
            # Create company-focused news query
            search_query = f"{company} latest news financial earnings stock"
        
        print(f"🔍 Searching for: '{search_query}'")
        
        # Search for news with focus on recent content
        response = client.search(
            query=search_query,
            search_depth="advanced",
            max_results=max_results,
            include_domains=["reuters.com", "bloomberg.com", "cnbc.com", "marketwatch.com", 
                           "yahoo.com", "wsj.com", "ft.com", "seekingalpha.com"],
            include_answer=True,
            include_raw_content=False
        )
        
        if not response or "results" not in response:
            return f"No news found for {company}"
        
        results = response["results"]
        if not results:
            return f"No recent news articles found for {company}"
        
        # Format the results
        formatted_news = [f"📰 **Latest News for {company.upper()}**"]
        formatted_news.append("=" * 50)
        formatted_news.append("")
        
        # Add AI-generated summary if available
        if "answer" in response and response["answer"]:
            formatted_news.extend([
                "🤖 **AI Summary:**",
                response["answer"],
                "",
                "📋 **Individual Articles:**",
                ""
            ])
        
        # Process each news article
        for i, article in enumerate(results, 1):
            title = article.get("title", "No Title")
            url = article.get("url", "")
            content = article.get("content", "")
            published_date = article.get("published_date", "Date not available")
            
            # Create a clean summary (first 200 chars of content)
            summary = content[:200] + "..." if len(content) > 200 else content
            
            formatted_news.extend([
                f"**{i}. {title}**",
                f"📅 Published: {published_date}",
                f"🔗 Source: {url}",
                f"📄 Summary: {summary}",
                ""
            ])
        
        # Add search metadata
        formatted_news.extend([
            "---",
            f"🔍 Search performed: {search_query}",
            f"📊 Results found: {len(results)} articles",
            "⚡ Data source: Tavily web search"
        ])
        
        return "\n".join(formatted_news)
        
    except Exception as e:
        return f"Error searching for news about {company}: {str(e)}"


# Helper function for testing (not exposed as a tool)
def _test_tavily_connection():
    """Test function to verify Tavily API connection."""
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if not tavily_api_key:
        return "❌ TAVILY_API_KEY not found"
    
    try:
        client = TavilyClient(api_key=tavily_api_key)
        # Simple test search
        response = client.search(query="test", max_results=1)
        return "✅ Tavily API connection successful"
    except Exception as e:
        return f"❌ Tavily API connection failed: {str(e)}"


if __name__ == "__main__":
    # Test the connection
    print(_test_tavily_connection())
    
    # Test news search
    result = get_latest_news("TSLA", max_results=2)
    print("\n" + result)
