# app.py
import streamlit as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import DocMindPipeline

# --- Page config ---
st.set_page_config(
    page_title="DocMind",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Styling ---
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stChatMessage { border-radius: 12px; }
    .source-pill {
        display: inline-block;
        background: var(--secondary-background-color);
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 12px;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)

# --- Load pipeline (cached) ---
@st.cache_resource(show_spinner=False)
def load_pipeline(pdf_path: str):
    with st.spinner("Initialising DocMind..."):
        pipeline = DocMindPipeline(pdf_path=pdf_path)
        pipeline.index()
    return pipeline

# --- Header ---
st.title("📄 DocMind")
st.caption("Intelligent document analysis powered by RAG")

# --- Layout: PDF viewer left, chat right ---
left, right = st.columns([1.2, 1], gap="large")

with left:
    st.subheader("Document")

    # File uploader
    uploaded = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Upload any PDF document to start asking questions"
    )

    if uploaded:
        # Save to data/raw/
        save_path = Path("data/raw") / uploaded.name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(uploaded.read())

        # Show PDF inline
        with open(save_path, "rb") as f:
            pdf_bytes = f.read()

        st.markdown(f"**{uploaded.name}** — {len(pdf_bytes)/1024/1024:.1f} MB")

        # Embed PDF viewer
        import base64
        b64 = base64.b64encode(pdf_bytes).decode()
        pdf_display = f"""
        <iframe
            src="data:application/pdf;base64,{b64}"
            width="100%"
            height="700px"
            style="border: 1px solid #e0e0e0; border-radius: 8px;"
        ></iframe>
        """
        st.markdown(pdf_display, unsafe_allow_html=True)

        # Load pipeline for this file
        pipeline = load_pipeline(str(save_path))
        st.session_state["pipeline"] = pipeline
        st.session_state["doc_name"] = uploaded.name

    else:
        # Default — load the Infosys report if it exists
        default_pdf = Path("data/raw/infosys_annual_report.pdf")
        if default_pdf.exists():
            with open(default_pdf, "rb") as f:
                pdf_bytes = f.read()

            st.markdown(f"**infosys_annual_report.pdf** — {len(pdf_bytes)/1024/1024:.1f} MB")

            import base64
            b64 = base64.b64encode(pdf_bytes).decode()
            pdf_display = f"""
            <iframe
                src="data:application/pdf;base64,{b64}"
                width="100%"
                height="700px"
                style="border: 1px solid #e0e0e0; border-radius: 8px;"
            ></iframe>
            """
            st.markdown(pdf_display, unsafe_allow_html=True)

            pipeline = load_pipeline(str(default_pdf))
            st.session_state["pipeline"] = pipeline
            st.session_state["doc_name"] = "infosys_annual_report.pdf"
        else:
            st.info("Upload a PDF to get started.")

with right:
    st.subheader("Ask questions")

    # Show doc name if loaded
    if "doc_name" in st.session_state:
        st.caption(f"Asking about: **{st.session_state['doc_name']}**")

    # Suggested questions
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        st.markdown("**Try asking:**")
        suggestions = [
            "What was the total revenue in fiscal 2025?",
            "How many employees does Infosys have?",
            "What are the key risk factors?",
            "What is the dividend per share?",
            "What is Infosys' strategy for AI?",
        ]
        cols = st.columns(2)
        for i, suggestion in enumerate(suggestions):
            with cols[i % 2]:
                if st.button(suggestion, use_container_width=True, key=f"s{i}"):
                    st.session_state.pending_question = suggestion
                    st.rerun()

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 Sources", expanded=False):
                    for src in msg["sources"]:
                        st.caption(f"• {src}")

    # Handle pending question from suggestion buttons
    if "pending_question" in st.session_state:
        question = st.session_state.pop("pending_question")
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        if "pipeline" not in st.session_state:
            with st.chat_message("assistant"):
                st.warning("Please upload a PDF first.")
        else:
            with st.chat_message("assistant"):
                # Show retrieval status
                status = st.status("Searching document...", expanded=False)
                with status:
                    st.write("Running hybrid retrieval...")
                    st.write("Re-ranking results...")
                    status.update(label="Generating answer...", state="running")

                # Stream the answer
                answer = st.write_stream(
                    st.session_state["pipeline"].stream(question)
                )
                status.update(label="Done", state="complete")

                # Get sources
                result = st.session_state["pipeline"].query(question)
                sources = result.get("sources", [])
                if sources:
                    with st.expander("📎 Sources", expanded=False):
                        for src in sources:
                            st.caption(f"• {src}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

    # Chat input
    if question := st.chat_input("Ask anything about the document..."):
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.write(question)

        if "pipeline" not in st.session_state:
            with st.chat_message("assistant"):
                st.warning("Please upload a PDF first.")
        else:
            with st.chat_message("assistant"):
                status = st.status("Searching document...", expanded=False)
                with status:
                    st.write("Running hybrid retrieval...")
                    st.write("Re-ranking results...")
                    status.update(label="Generating answer...", state="running")

                answer = st.write_stream(
                    st.session_state["pipeline"].stream(question)
                )
                status.update(label="Done", state="complete")

                result = st.session_state["pipeline"].query(question)
                sources = result.get("sources", [])
                if sources:
                    with st.expander("📎 Sources", expanded=False):
                        for src in sources:
                            st.caption(f"• {src}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })