"""ResearchMate AI Chatbot UI with RAG, ChromaDB citations, Ollama Llama 3.2, and DB persistence."""

import streamlit as st

from config import DEFAULT_OLLAMA_MODEL
from services.history_service import (
    create_conversation_id,
    delete_conversation,
    get_conversation_messages,
    get_user_conversations,
    get_user_papers,
    save_chat_message,
)
from services.rag_service import (
    answer_research_question,
    check_ollama_status,
    get_embedding_backend_name,
)


def render_chatbot_page(user) -> None:
    st.subheader("🤖 ResearchMate AI – Your Scientific Research Assistant")
    st.caption(
        "Ask questions about uploaded papers (objectives, methods, datasets, results, limitations, gaps, comparisons) "
        "using RAG + Ollama, or switch to General Research Assistance mode."
    )

    papers = get_user_papers(user.id)
    st.session_state["papers"] = papers

    model_name = st.session_state.get("preferred_model", DEFAULT_OLLAMA_MODEL)
    online, status_msg, _ = check_ollama_status(model_name)

    s1, s2 = st.columns([2, 1])
    if online:
        s1.success(f"🟢 {status_msg}")
    else:
        s1.warning(f"🟡 {status_msg} — RAG mode will still retrieve grounded paper passages with page citations.")
    s2.caption(f"Embeddings: `{get_embedding_backend_name()}`")

    # Conversation management
    conversations = get_user_conversations(user.id)
    if "active_conversation_id" not in st.session_state or not st.session_state["active_conversation_id"]:
        st.session_state["active_conversation_id"] = (
            conversations[0]["conversation_id"] if conversations else create_conversation_id()
        )

    col_conv, col_ctrl = st.columns([3, 2])
    with col_conv:
        conv_options = {"+ Start New Conversation": "__NEW__"}
        for c in conversations:
            label = f"{c['title']} ({c['message_count']} msgs)"
            conv_options[label] = c["conversation_id"]

        current_cid = st.session_state["active_conversation_id"]
        selected_label = next((k for k, v in conv_options.items() if v == current_cid), "+ Start New Conversation")
        picked = st.selectbox("Conversation History", list(conv_options.keys()), index=list(conv_options.keys()).index(selected_label))
        if conv_options[picked] == "__NEW__":
            if st.button("Create Fresh Chat Thread"):
                st.session_state["active_conversation_id"] = create_conversation_id()
                st.rerun()
        elif conv_options[picked] != current_cid:
            st.session_state["active_conversation_id"] = conv_options[picked]
            st.rerun()

    with col_ctrl:
        c_new, c_del = st.columns(2)
        if c_new.button("🆕 New Chat", width="stretch"):
            st.session_state["active_conversation_id"] = create_conversation_id()
            st.rerun()
        if c_del.button("🗑️ Delete Thread", width="stretch"):
            delete_conversation(user.id, st.session_state["active_conversation_id"])
            st.session_state["active_conversation_id"] = create_conversation_id()
            st.rerun()

    # Mode & Paper Context Selection
    mcol1, mcol2 = st.columns([1, 2])
    mode_label = mcol1.radio(
        "Assistant Mode",
        ["Document-Grounded (RAG)", "General Research Assistance"],
        help="RAG grounds answers in your uploaded PDFs with page numbers. General mode answers broader scientific questions.",
    )
    mode = "rag" if mode_label == "Document-Grounded (RAG)" else "general"

    paper_names = list(papers.keys())
    selected_papers = mcol2.multiselect(
        "Select Uploaded Papers as Context (leave empty for all uploaded papers)",
        options=paper_names,
        default=paper_names[:2] if paper_names else [],
        disabled=(mode == "general"),
    )

    if mode == "general":
        st.info("General Research Assistance Mode: Responses reflect external AI knowledge rather than your uploaded PDFs.")
    elif not papers:
        st.warning("No uploaded PDFs found. Upload PDFs first or switch to General Research Assistance mode.")

    # Render previous messages in active conversation
    active_cid = st.session_state["active_conversation_id"]
    history_msgs = get_conversation_messages(user.id, active_cid)

    for msg in history_msgs:
        with st.chat_message(msg["role"]):
            st.markdown(msg["message"])
            if msg.get("citations"):
                with st.expander("📌 Source Citations & Retrieved Excerpts"):
                    for cit in msg["citations"]:
                        st.markdown(
                            f"- **[{cit.get('paper_title')}, p. {cit.get('page')}]** "
                            f"(relevance: `{cit.get('score')}`): {cit.get('excerpt')}..."
                        )

    prompt = st.chat_input("Ask ResearchMate AI about methods, datasets, results, gaps, or concepts...")
    if prompt:
        conv_title = history_msgs[0]["message"][:60] if history_msgs else prompt[:60]
        save_chat_message(
            user_id=user.id,
            conversation_id=active_cid,
            conversation_title=conv_title,
            role="user",
            message=prompt,
            mode=mode,
            context_papers=selected_papers,
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("ResearchMate AI is retrieving evidence and generating an answer..."):
                res = answer_research_question(
                    user_id=user.id,
                    question=prompt,
                    mode=mode,
                    selected_papers=selected_papers if selected_papers else None,
                    papers_dict=papers,
                    model=model_name,
                    conversation_history=history_msgs,
                )
            st.markdown(res["answer"])
            if res.get("citations"):
                with st.expander("📌 Source Citations & Retrieved Excerpts"):
                    for cit in res["citations"]:
                        st.markdown(
                            f"- **[{cit.get('paper_title')}, p. {cit.get('page')}]** "
                            f"(relevance: `{cit.get('score')}`): {cit.get('excerpt')}..."
                        )

        save_chat_message(
            user_id=user.id,
            conversation_id=active_cid,
            conversation_title=conv_title,
            role="assistant",
            message=res["answer"],
            mode=mode,
            context_papers=selected_papers,
            citations=res.get("citations", []),
        )
        st.rerun()
