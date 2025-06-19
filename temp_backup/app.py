import streamlit as st
from utils import (
    create_or_load_chroma_collection,
    extract_text_from_pdf,
    split_text_into_chunks,
    embed_and_store_chunks,
    get_top_k_chunks,
    load_embedding_model,
    ask_llm,
    get_collection_stats,
    clear_collection
)

# Page configuration
st.set_page_config(
    page_title="RAG PDF Chatbot", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("PDF CHATBOT")
st.markdown("Upload multiple PDFs")

# Initialize session state
if 'processed_files' not in st.session_state:
    st.session_state.processed_files = set()

# Sidebar for configuration and stats
with st.sidebar:
    st.header("Configuration & Stats")
    
    # Load models and collection
    embedder = load_embedding_model()
    collection = create_or_load_chroma_collection()
    
    # Display collection statistics
    stats = get_collection_stats(collection)
    st.subheader("📈 Collection Stats")
    st.metric("Total Chunks", stats['total_chunks'])
    st.metric("PDF Sources", stats['source_count'])
    
    if stats['sources']:
        st.subheader("Processed PDFs")
        for source in stats['sources']:
            st.write(f"• {source}")
    
    # Clear collection button
    if st.button("Clear All Data", type="secondary"):
        if clear_collection(collection):
            st.success("All data cleared!")
            st.session_state.processed_files.clear()
            st.rerun()

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload PDFs")
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="You can upload multiple PDF files at once"
    )
    
    # Processing parameters
    with st.expander("Processing Settings"):
        chunk_size = st.slider("Chunk Size", min_value=200, max_value=1000, value=500, step=50)
        overlap = st.slider("Overlap", min_value=50, max_value=200, value=100, step=25)
        top_k = st.slider("Top K Results", min_value=3, max_value=10, value=5)

    # Process uploaded files
    if uploaded_files:
        for uploaded_file in uploaded_files:
            filename = uploaded_file.name.replace(".pdf", "").replace(" ", "_")
            
            if filename not in st.session_state.processed_files:
                with st.spinner(f"Processing {filename}..."):
                    # Extract text
                    text = extract_text_from_pdf(uploaded_file)
                    
                    # Split into chunks
                    chunks = split_text_into_chunks(text, chunk_size=chunk_size, overlap=overlap)
                    
                    # Embed and store
                    embed_and_store_chunks(chunks, embedder, collection, filename)
                    
                    st.session_state.processed_files.add(filename)
                    st.success(f"Processed {len(chunks)} chunks from **{filename}**")
            else:
                st.info(f"{filename} already processed")

with col2:
    st.subheader("Ask Questions")
    
    question = st.text_area(
        "Enter your question:",
        placeholder="Ask anything about your uploaded PDFs...",
        height=100
    )
    
    # Source filter
    stats = get_collection_stats(collection)
    source_options = ["All PDFs"] + stats['sources']
    selected_source = st.selectbox(
        "Filter by PDF source (optional):",
        source_options,
        help="Select a specific PDF to search in, or 'All PDFs' to search across everything"
    )
    source_filter = None if selected_source == "All PDFs" else selected_source
    
    # Answer button
    if st.button("🔍 Get Answer", type="primary", disabled=not question):
        if question:
            with st.spinner("Searching through your PDFs..."):
                # Get relevant chunks
                context_info = get_top_k_chunks(
                    question, 
                    embedder, 
                    collection, 
                    k=top_k,
                    source_filter=source_filter
                )
                
                # Get LLM response
                response = ask_llm(question, context_info)
            
            # Display results
            st.subheader("Answer")
            
            if response.get("answer"):
                st.write(response["answer"])
                
                # Show sources
                if response.get("sources"):
                    st.subheader("Sources")
                    for source in response["sources"]:
                        st.write(f"• {source}")
                
                # Show retrieved chunks in expander
                if context_info.get("chunks"):
                    with st.expander("Retrieved Context Chunks"):
                        for i, chunk in enumerate(context_info["chunks"]):
                            st.write(f"**Chunk {i+1}** (from {chunk['source']}):")
                            st.write(chunk['text'][:200] + "..." if len(chunk['text']) > 200 else chunk['text'])
                            st.write(f"*Similarity score: {1-chunk.get('distance', 0):.3f}*")
                            st.divider()

# Footer
st.markdown("---")
st.markdown(
    "**Model Information:**\n"
    "- **Embedding Model:** BAAI/bge-large-en-v1.5\n"
    "- **LLM:** llama3.2:1b (via Ollama)\n"
    "- **Vector Database:** ChromaDB\n\n"
    "**Requirements:** Make sure Ollama is running with llama3.2:1b model installed."
)