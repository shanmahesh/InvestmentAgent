"""Streamlit UI for Investment Agent Chat Interface."""

import streamlit as st
import asyncio
import os
from dotenv import load_dotenv
from typing import List, Dict, Any

# Import the investment agent
from src.investment_agent.graph import arun_investment_agent

# Load environment variables
load_dotenv()


def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "agent_initialized" not in st.session_state:
        st.session_state.agent_initialized = False


def check_api_keys() -> bool:
    """Check if required API keys are available."""
    required_keys = [ "OPENAI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY"]
    missing_keys = []
    
    for key in required_keys:
        if not os.getenv(key):
            missing_keys.append(key)
    
    if missing_keys:
        st.error(f"Missing required environment variables: {', '.join(missing_keys)}")
        st.info("Please set up your .env file with the required API keys.")
        return False
    
    return True


async def get_agent_response(user_query: str) -> str:
    """Get response from the investment agent."""
    try:
        # Run the investment agent with the user query
        result = await arun_investment_agent(
            query=user_query,
            max_iterations=10
        )
        
        # Extract the final answer from the result
        if isinstance(result, dict):
            return result.get("final_answer", "I couldn't generate a response. Please try again.")
        else:
            return str(result)
            
    except Exception as e:
        return f"Error: {str(e)}"


def display_message(message: Dict[str, str]):
    """Display a single message in the chat."""
    role = message["role"]
    content = message["content"]
    
    if role == "user":
        with st.chat_message("user"):
            st.write(content)
    else:
        with st.chat_message("assistant"):
            st.write(content)


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Investment Agent Chat",
        page_icon="💰",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Title and description
    st.title("💰 Investment Research Agent")
    st.markdown("*AI-powered financial research assistant with access to SEC filings and company data*")
    
    # Initialize session state
    init_session_state()
    
    # Check API keys
    if not check_api_keys():
        st.stop()
    
    # Sidebar with information
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This investment research agent can help you with:
        
        - **Company Analysis**: Financial performance, competitive position
        - **SEC Filings**: 10-K, 10-Q, 8-K document insights  
        - **Investment Research**: Risks, opportunities, thesis development
        - **Financial Metrics**: Ratios, growth trends, comparisons
        
        **Available Companies**: Tesla (TSLA), Apple (AAPL) and more.
        """)
        
        st.header("Sample Questions")
        sample_questions = [
            "What was Tesla's total revenue for fiscal year 2024?",
            "What was the increase in Tesla’s services and other revenue cost in 2024 compared to 2023?",
            "Apple stock quote",
            "Latest news about Palantir (PLTR)",
            "What was Tesla's total revenue for fiscal year 2024? get stock quote for Tesla and latest news"
        ]
        
        for question in sample_questions:
            st.markdown(f"- {question}")
            #if st.button(question, key=f"sample_{hash(question)}"):
            #    st.session_state.messages.append({"role": "user", "content": question})
            #    st.rerun()
    
    # Display chat history
    for message in st.session_state.messages:
        display_message(message)
    
    # Chat input
    if prompt := st.chat_input("Ask about investments, companies, or financial analysis..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        display_message({"role": "user", "content": prompt})
        
        # Get agent response
        with st.chat_message("assistant"):
            with st.spinner("Researching and analyzing..."):
                # Run the async function
                response = asyncio.run(get_agent_response(prompt))
                st.write(response)
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Clear chat button
    if st.button("🗑️ Clear Chat", type="secondary"):
        st.session_state.messages = []
        st.rerun()


if __name__ == "__main__":
    main()