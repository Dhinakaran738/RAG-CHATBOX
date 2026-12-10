
import os
from textwrap import dedent

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from rag_engine import SUPPORTED_EXTENSIONS, build_vector_store, retrieve_chunks


load_dotenv()

st.set_page_config(
    page_title="RAG AI | Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 80% 5%, #242052 0%, transparent 35%),
        linear-gradient(135deg, #080d1b, #11152b, #101c35);
    color: #f8fafc;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMain"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 5rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #15152e, #101a30);
    border-right: 1px solid #34345e;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
}

h1, h2, h3 {
    color: #ffffff !important;
}

/* GENERAL TEXT */
p, label, span {
    color: #d1d5e8;
}

/* AI ANSWER TEXT */
[class*="st-key-answer_column"] p,
[class*="st-key-answer_column"] span,
[class*="st-key-answer_column"] div,
[class*="st-key-answer_column"] li,
[class*="st-key-answer_column"] ul,
[class*="st-key-answer_column"] ol,
[class*="st-key-answer_column"] strong,
[class*="st-key-answer_column"] em,
[class*="st-key-answer_column"] h1,
[class*="st-key-answer_column"] h2,
[class*="st-key-answer_column"] h3,
[class*="st-key-answer_column"] [data-testid="stMarkdownContainer"] {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* ANSWER BULLET POINTS */
[class*="st-key-answer_column"] li::marker {
    color: #ffffff !important;
}

/* ANSWER CODE */
[class*="st-key-answer_column"] code {
    color: #00e5c0 !important;
    background: #18213b !important;
    padding: 3px 6px;
    border-radius: 5px;
}

/* ANSWER LINKS */
[class*="st-key-answer_column"] a {
    color: #60a5fa !important;
}

/* HERO */
.hero {
    padding: 28px 30px;
    border-radius: 22px;
    background: linear-gradient(
        110deg,
        rgba(124, 58, 237, 0.24),
        rgba(37, 99, 235, 0.15)
    );
    border: 1px solid rgba(139, 92, 246, 0.35);
    margin-bottom: 28px;
}

.hero-title {
    font-size: 34px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 8px;
}

.hero-subtitle {
    color: #c4c9e4;
    font-size: 15px;
}

.hero-tag {
    display: inline-block;
    background: rgba(124, 58, 237, 0.25);
    border: 1px solid #8b5cf6;
    border-radius: 30px;
    padding: 6px 13px;
    color: #c4b5fd;
    font-size: 12px;
    margin-bottom: 12px;
}

/* FEATURE CARDS */
.feature-card {
    background: rgba(30, 41, 72, 0.65);
    border: 1px solid #343d68;
    border-radius: 17px;
    padding: 20px;
    min-height: 125px;
    margin-bottom: 15px;
}

.feature-icon {
    font-size: 27px;
    margin-bottom: 9px;
}

.feature-title {
    color: #ffffff;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 5px;
}

.feature-description {
    color: #aeb8d6;
    font-size: 13px;
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(100deg, #7c3aed, #2563eb);
    color: #ffffff !important;
    border: none;
    border-radius: 12px;
    padding: 11px 18px;
    font-weight: 650;
    transition: 0.25s;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #9333ea, #3b82f6);
    box-shadow: 0 0 18px rgba(124, 58, 237, 0.45);
    border: none;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: rgba(30, 41, 72, 0.6);
    border: 1px dashed #8b5cf6;
    border-radius: 15px;
    padding: 12px;
}

/* UPLOADER LABEL */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label span {
    color: #000000 !important;
}

/* DRAG AND DROP TEXT */
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #000000 !important;
}

/* FILE SIZE TEXT */
[data-testid="stFileUploader"] small {
    color: #000000 !important;
}

/* BROWSE FILES BUTTON */
[data-testid="stFileUploader"] button {
    color: #000000 !important;
    border-color: #cbd5e1 !important;
}

/* CHATBOX OUTER BACKGROUND */
[data-testid="stBottom"] {
    background: linear-gradient(
        135deg,
        #080d1b,
        #11152b,
        #101c35
    ) !important;
    border: none !important;
    box-shadow: none !important;
}

[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* CHAT INPUT - REMOVE WHITE INNER SPACE */
[data-testid="stChatInput"] {
    background: #18213b !important;
    background-color: #18213b !important;
    border: 1px solid #8b5cf6 !important;
    border-radius: 18px !important;
    box-shadow: none !important;
    overflow: hidden !important;
}

/* ALL INNER CHATBOX WRAPPERS */
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] > div > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    background: #18213b !important;
    background-color: #18213b !important;
    border-color: transparent !important;
    box-shadow: none !important;
}

/* INPUT TEXTAREA */
[data-testid="stChatInput"] textarea {
    background: #18213b !important;
    background-color: #18213b !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    caret-color: #ffffff !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

/* INPUT PLACEHOLDER */
[data-testid="stChatInput"] textarea::placeholder {
    color: #aeb8d6 !important;
    -webkit-text-fill-color: #aeb8d6 !important;
    opacity: 1 !important;
}

/* SEND BUTTON */
[data-testid="stChatInput"] button {
    background: #18213b !important;
    background-color: #18213b !important;
    border: none !important;
    color: #a78bfa !important;
}

/* SEND ICON */
[data-testid="stChatInput"] button svg {
    color: #a78bfa !important;
    fill: #a78bfa !important;
}

/* PURPLE FOCUS EFFECT */
[data-testid="stChatInput"]:focus-within {
    border: 1px solid #a78bfa !important;
    box-shadow: 0 0 15px rgba(139, 92, 246, 0.25) !important;
}

/* CHAT MESSAGE */
[data-testid="stChatMessage"] {
    background: rgba(30, 41, 72, 0.58);
    border: 1px solid #343d68;
    border-radius: 17px;
    padding: 15px;
    margin-bottom: 15px;
}

/* EXPANDER */
[data-testid="stExpander"] {
    background: rgba(30, 41, 72, 0.6);
    border: 1px solid #39436c;
    border-radius: 12px;
}

hr {
    border-color: #343d68;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

.stSlider [data-baseweb="slider"] {
    color: #8b5cf6;
}

.stCaption {
    color: #aeb8d6;
}

/* MOBILE */
@media (max-width: 768px) {
    .hero-title {
        font-size: 25px;
    }

    .block-container {
        padding-top: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)

api_key = os.getenv("GROQ_API_KEY", "").strip()

if not api_key:
    try:
        api_key = st.secrets["GROQ_API_KEY"].strip()
    except (KeyError, FileNotFoundError):
        api_key = ""

if not api_key:
    st.error(
        "Groq API key is missing. "
        "Please configure your .env file."
    )
    st.stop()

try:
    client = Groq(api_key=api_key)
except Exception as error:
    st.error(f"Groq configuration error: {error}")
    st.stop()

model_name = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

with st.sidebar:

    st.markdown(
        dedent("""
        <div style="padding: 10px 0 20px 0;">
            <div style="font-size: 29px; font-weight: 800; color: white;">
                📚 RAG<span style="color:#a78bfa;"> AI</span>
            </div>
            <div style="font-size: 12px; color: #9ca9cc;">
                INTELLIGENT DOCUMENT ASSISTANT
            </div>
        </div>
        """),
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose your documents",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        help=(
            "PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx/.xls), "
            "CSV/TSV, TXT, LOG, MD, JSON."
        )
    )

    if uploaded_files:
        st.caption(
            f"📄 {len(uploaded_files)} document(s) selected"
        )

    if st.button(
        "⚡ Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:
            st.warning("Please upload files first.")

        else:
            try:
                with st.spinner(
                    "Extracting text and creating embeddings..."
                ):

                    index, chunks, skipped = build_vector_store(
                        uploaded_files
                    )

                    st.session_state.vector_store = index
                    st.session_state.chunks = chunks
                    st.session_state.messages = []

                    skipped_names = {name for name, _ in skipped}
                    st.session_state.processed_files = [
                        file.name for file in uploaded_files
                        if file.name not in skipped_names
                    ]

                for name, reason in skipped:
                    st.warning(f"Skipped {name}: {reason}")

                st.success(
                    f"Successfully processed {len(chunks)} chunks!"
                )

            except Exception as error:
                st.error(f"Document processing failed: {error}")

    st.divider()

    st.markdown("### ⚙️ Search Settings")

    top_k = st.slider(
        "Relevant document chunks",
        min_value=1,
        max_value=8,
        value=4
    )

    st.divider()

    st.markdown("### 📊 Knowledge Base")

    if st.session_state.vector_store is not None:

        st.success("● Knowledge Base Active")

        st.metric(
            "Total Text Chunks",
            len(st.session_state.chunks)
        )

        st.caption("Processed documents:")

        for filename in st.session_state.processed_files:
            st.caption(f"📄 {filename}")

    else:
        st.info("Upload and process documents to get started.")

    st.divider()

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        dedent("""
        <div style="
            margin-top: 25px;
            text-align: center;
            color: #7885a8;
            font-size: 11px;
        ">
            POWERED BY GROQ + SENTENCE TRANSFORMERS
        </div>
        """),
        unsafe_allow_html=True
    )

st.html("""
<div class="hero">
    <div class="hero-tag">
        ✨ AI POWERED DOCUMENT INTELLIGENCE
    </div>
    <div class="hero-title">
        Your Documents.
        <span style="color:#a78bfa;">Your Answers.</span>
    </div>
    <div class="hero-subtitle">
        Upload PDF, Word, PowerPoint, Excel, CSV, TXT or LOG files and
        have an intelligent conversation with your information.
    </div>
</div>
""")

if not st.session_state.messages:

    st.markdown(
        "<h2 style='text-align:center;'>👋 Welcome to RAG AI</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center; color:#aeb8d6;'>"
        "Your personal AI assistant for document analysis."
        "</p>",
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            dedent("""
            <div class="feature-card">
                <div class="feature-icon">📄</div>
                <div class="feature-title">Upload Files</div>
                <div class="feature-description">
                    Add PDF, Word, PowerPoint, Excel, CSV, TXT or LOG files.
                </div>
            </div>
            """),
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            dedent("""
            <div class="feature-card">
                <div class="feature-icon">🧠</div>
                <div class="feature-title">AI Understanding</div>
                <div class="feature-description">
                    Retrieve relevant information using semantic search.
                </div>
            </div>
            """),
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            dedent("""
            <div class="feature-card">
                <div class="feature-icon">💬</div>
                <div class="feature-title">Ask Anything</div>
                <div class="feature-description">
                    Get answers grounded in your uploaded documents.
                </div>
            </div>
            """),
            unsafe_allow_html=True
        )

    st.markdown("### 💡 Try asking")

    sample_questions = [
        "What is this document about?",
        "Summarize the main points.",
        "What are the important topics?",
        "Explain the key concepts."
    ]

    question_cols = st.columns(2)

    for i, sample in enumerate(sample_questions):

        with question_cols[i % 2]:

            if st.button(
                f"✦ {sample}",
                key=f"sample_{i}",
                use_container_width=True
            ):
                st.session_state.pending_question = sample
                st.rerun()

for i, message in enumerate(st.session_state.messages):

    with st.chat_message(message["role"]):

        if message["role"] == "assistant":
            # Give every saved AI answer its own CSS-targetable container.
            with st.container(key=f"answer_column_history_{i}"):
                st.markdown(message["content"])

                if message.get("sources"):
                    with st.expander("📚 View Sources"):
                        for source in message["sources"]:
                            st.caption(f"📄 {source}")
        else:
            st.markdown(message["content"])


question = st.chat_input(
    "Ask a question about your documents..."
)

if not question:
    question = st.session_state.pending_question

if question:
    st.session_state.pending_question = None

if question:

    if st.session_state.vector_store is None:

        st.warning(
            "Please upload and process your documents first."
        )

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "🔍 Searching documents and generating your answer..."
            ):

                try:

                    matches = retrieve_chunks(
                        question,
                        st.session_state.vector_store,
                        st.session_state.chunks,
                        top_k=top_k
                    )

                    if not matches:

                        answer = (
                            "I could not find relevant information "
                            "in your uploaded documents."
                        )

                        sources = []

                    else:

                        context_parts = []
                        sources = []

                        for item in matches:

                            context_parts.append(
                                f"[Source: {item['source']} | "
                                f"Location: {item['location']}]\n"
                                f"{item['text']}"
                            )

                            source = (
                                f"{item['source']} - {item['location']}"
                            )

                            if source not in sources:
                                sources.append(source)

                        context = "\n\n---\n\n".join(
                            context_parts
                        )

                        system_prompt = """
                        You are a helpful document assistant.

                        Answer questions using ONLY the supplied
                        document context.

                        Rules:

                        1. Do not invent information.
                        2. If the answer is not in the context,
                           say you could not find it.
                        3. Explain in simple language.
                        4. Include source file and location (page, slide,
                           sheet/rows, or lines) references when possible.
                        """

                        completion = client.chat.completions.create(
                            model=model_name,
                            messages=[
                                {
                                    "role": "system",
                                    "content": system_prompt
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"DOCUMENT CONTEXT:\n{context}\n\n"
                                        f"QUESTION:\n{question}"
                                    )
                                }
                            ],
                            temperature=0.2,
                            max_completion_tokens=1200
                        )

                        answer = (
                            completion.choices[0]
                            .message.content
                        )

                        if not answer:
                            answer = "No answer generated."


                    # Put the live AI answer and its sources in the same
                    # CSS-targetable container used for previous answers.
                    with st.container(key="answer_column_live"):
                        st.markdown(answer)

                        if sources:
                            with st.expander("📚 View Sources"):
                                for source in sources:
                                    st.caption(f"📄 {source}")


                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    st.error(
                        f"Something went wrong: {error}"
                    )
#run command: python -m streamlit run app.py