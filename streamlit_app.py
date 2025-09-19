import streamlit as st
import requests
import json
from typing import Dict, Any, Optional
import time

# API Configuration
API_BASE_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="RAG AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
    }
    .user-message {
        background-color: #e3f2fd;
        margin-left: 20%;
    }
    .assistant-message {
        background-color: #f5f5f5;
        margin-right: 20%;
    }
    .source-box {
        background-color: #fff3e0;
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 0.25rem;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'session_id' not in st.session_state:
    st.session_state.session_id = None
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'metrics' not in st.session_state:
    st.session_state.metrics = {}

def make_api_call(endpoint: str, method: str = "GET", data: Optional[Dict] = None) -> Dict[str, Any]:
    """Make API call to backend"""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        if method == "GET":
            response = requests.get(url)
        elif method == "POST":
            response = requests.post(url, json=data)
        elif method == "DELETE":
            response = requests.delete(url)
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return {}

def process_query(query: str, use_web_search: bool = True):
    """Process user query through RAG pipeline"""
    with st.spinner("Thinking..."):
        response = make_api_call(
            "/query",
            method="POST",
            data={
                "query": query,
                "session_id": st.session_state.session_id,
                "use_web_search": use_web_search,
                "max_results": 5
            }
        )
        
        if response:
            st.session_state.session_id = response.get("session_id")
            return response
        return None

def upload_document(file):
    """Upload document to knowledge base"""
    files = {"file": (file.name, file, file.type)}
    try:
        response = requests.post(f"{API_BASE_URL}/upload/document", files=files)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Upload Error: {str(e)}")
        return None

def main():
    # Header
    st.title("🤖 RAG AI Agent")
    st.markdown("Intelligent assistant with knowledge base and web search capabilities")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Session management
        st.subheader("Session")
        if st.session_state.session_id:
            st.info(f"Session ID: {st.session_state.session_id[:8]}...")
            if st.button("Clear Session"):
                make_api_call(f"/memory/{st.session_state.session_id}", method="DELETE")
                st.session_state.session_id = None
                st.session_state.messages = []
                st.rerun()
        
        # Web search toggle
        use_web_search = st.checkbox("Enable Web Search", value=True)
        
        # Document upload
        st.subheader("📁 Upload Documents")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["txt", "pdf", "docx", "csv", "json"]
        )
        if uploaded_file is not None:
            if st.button("Upload to Knowledge Base"):
                with st.spinner("Processing document..."):
                    result = upload_document(uploaded_file)
                    if result and result.get("status") == "success":
                        st.success(f"✅ {result.get('message')}")
                        st.info(f"Created {result.get('chunks_created', 0)} chunks")
        
        # Metrics
        st.subheader("📊 Metrics")
        if st.button("Refresh Metrics"):
            st.session_state.metrics = make_api_call("/metrics")
        
        if st.session_state.metrics:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Queries", st.session_state.metrics.get("queries_processed", 0))
                st.metric("KB Hits", st.session_state.metrics.get("kb_hits", 0))
            with col2:
                st.metric("Web Searches", st.session_state.metrics.get("web_searches", 0))
                st.metric("Avg Response Time", 
                         f"{st.session_state.metrics.get('avg_response_time', 0):.2f}s")
        
        # Actions
        st.subheader("🔧 Actions")
        if st.button("Clear Vector Store", type="secondary"):
            if st.checkbox("I understand this will delete all documents"):
                make_api_call("/vectorstore/clear", method="DELETE")
                st.success("Vector store cleared")
        
        if st.button("Reset Metrics"):
            make_api_call("/metrics/reset", method="POST")
            st.session_state.metrics = {}
            st.success("Metrics reset")
    
    # Main chat interface
    st.subheader("💬 Chat")
    
    # Display chat history
    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.container():
                st.markdown(
                    f'<div class="chat-message user-message">👤 {message["content"]}</div>',
                    unsafe_allow_html=True
                )
        else:
            with st.container():
                st.markdown(
                    f'<div class="chat-message assistant-message">🤖 {message["content"]}</div>',
                    unsafe_allow_html=True
                )
                
                # Show sources if available
                if "sources" in message and message["sources"]:
                    with st.expander("📚 Sources"):
                        for source in message["sources"]:
                            st.markdown(
                                f'<div class="source-box">{source.get("type", "unknown")}: {source.get("content", "")[:200]}...</div>',
                                unsafe_allow_html=True
                            )
                
                # Show confidence and web search indicator
                col1, col2 = st.columns([1, 1])
                with col1:
                    if "confidence_score" in message:
                        confidence = message["confidence_score"]
                        confidence_color = "green" if confidence > 0.7 else "orange" if confidence > 0.4 else "red"
                        st.markdown(f"Confidence: :{confidence_color}[{confidence:.1%}]")
                with col2:
                    if message.get("web_search_used"):
                        st.markdown(":globe_with_meridians: Web search used")
    
    # Chat input
    with st.container():
        col1, col2 = st.columns([5, 1])
        with col1:
            user_input = st.text_input(
                "Ask your question...",
                key="user_input",
                placeholder="Type your message here..."
            )
        with col2:
            send_button = st.button("Send", type="primary", use_container_width=True)
    
    # Process user input
    if send_button and user_input:
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get response from RAG agent
        response = process_query(user_input, use_web_search)
        
        if response:
            # Add assistant response to history
            assistant_message = {
                "role": "assistant",
                "content": response.get("answer", "I couldn't process your query."),
                "sources": response.get("sources", []),
                "confidence_score": response.get("confidence_score", 0),
                "web_search_used": response.get("web_search_used", False)
            }
            st.session_state.messages.append(assistant_message)
        
        # Rerun to update the chat display
        st.rerun()
    
    # Quick actions
    st.subheader("🚀 Quick Actions")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📝 Sample: Explain RAG"):
            sample_query = "What is Retrieval Augmented Generation and how does it work?"
            st.session_state.messages.append({"role": "user", "content": sample_query})
            response = process_query(sample_query, use_web_search)
            if response:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response.get("answer"),
                    "sources": response.get("sources", []),
                    "confidence_score": response.get("confidence_score", 0),
                    "web_search_used": response.get("web_search_used", False)
                })
            st.rerun()
    
    with col2:
        if st.button("🔍 Sample: Current Events"):
            sample_query = "What are the latest developments in AI?"
            st.session_state.messages.append({"role": "user", "content": sample_query})
            response = process_query(sample_query, use_web_search=True)
            if response:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response.get("answer"),
                    "sources": response.get("sources", []),
                    "confidence_score": response.get("confidence_score", 0),
                    "web_search_used": response.get("web_search_used", False)
                })
            st.rerun()
    
    with col3:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.caption("🔬 RAG Pipeline with LangChain, Azure OpenAI, and Tavily Web Search")

if __name__ == "__main__":
    main()