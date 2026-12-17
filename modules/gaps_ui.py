"""Research Gap Identification & AI-Assisted Gap Analysis UI."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ai_gap_analysis import (
    analyze_research_gaps,
    generate_grounded_gap_summary,
)
from config import DEFAULT_OLLAMA_MODEL
from modules.styles import get_theme_palette
from services.export_service import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    text_report_to_pdf_bytes,
)
from services.history_service import get_user_papers, save_research_gap


def render_gap_analysis_page(user) -> None:
    st.subheader("🧩 Research Gap Identification & AI Analysis")
    palette = get_theme_palette(st.session_state.get("theme", "light"))
    template = palette["plotly_template"]

    papers = get_user_papers(user.id)
    st.session_state["papers"] = papers

    if not papers:
        st.warning("Upload research papers first to detect research gaps.")
        return

    st.info(
        "This module distinguishes **Author-Stated Limitations** (extracted directly from PDFs with page numbers) "
        "from **AI-Inferred Opportunities & Candidate Questions**. Gaps are not claimed as novel without checking recent external literature."
    )

    tab1, tab2 = st.tabs(["📑 Grounded Gap Detection & Underexplored Topics", "🤖 AI Deep Gap Synthesis (Ollama)"])

    with tab1:
        summary_data = generate_grounded_gap_summary(papers)
        all_gaps = summary_data["author_limitations"]
        cat_counts = summary_data["category_counts"]
        cat_papers = summary_data["category_papers"]
        underexplored = summary_data["underexplored_topics"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Candidate Gap Statements", len(all_gaps))
        c2.metric("Categories Detected", len(cat_counts))
        c3.metric("Potentially Underexplored Topics", len(underexplored))

        if all_gaps:
            cat_df = pd.DataFrame([
                {
                    "Category": cat,
                    "Matching Statements": cnt,
                    "Number of Papers": len(cat_papers[cat]),
                }
                for cat, cnt in cat_counts.most_common()
            ])
            st.dataframe(cat_df, width="stretch", hide_index=True)
            st.plotly_chart(
                px.bar(cat_df, x="Matching Statements", y="Category", orientation="h", template=template, title="Gap Categories Across Papers"),
                width="stretch",
            )

            st.write("### Author-Stated Limitations & Future Directions")
            export_rows = []
            for idx, g in enumerate(all_gaps, start=1):
                page_str = f"p. {g['page']}" if g.get("page") else "Page N/A"
                with st.expander(f"{idx}. {g['paper']} ({page_str}) — {', '.join(g['categories'])}"):
                    st.write(f"**Supporting Paper & Page:** {g['paper']} ({page_str})")
                    st.write(f"**Extracted Statement:** {g['statement']}")
                    st.write("**Possible Research Directions:**")
                    for d in g["directions"]:
                        st.write(f"- {d}")

                export_rows.append({
                    "Paper": g["paper"],
                    "Page": page_str,
                    "Type": "Author-Stated Limitation / Direction",
                    "Categories": "; ".join(g["categories"]),
                    "Statement": g["statement"],
                    "Suggested Direction": " ".join(g["directions"]),
                    "Status": "Requires external literature verification",
                })

            recurring = [
                {
                    "Theme": cat,
                    "Paper Count": len(fnames),
                    "Papers": ", ".join(sorted(fnames)),
                }
                for cat, fnames in cat_papers.items()
                if len(fnames) >= 2
            ]
            if recurring:
                st.write("### Recurring Cross-Paper Challenges")
                st.dataframe(pd.DataFrame(recurring), width="stretch", hide_index=True)

            export_df = pd.DataFrame(export_rows)
            b1, b2, b3 = st.columns(3)
            if b1.button("💾 Save Detected Gaps to History", type="primary"):
                for g in all_gaps[:25]:
                    save_research_gap(
                        user_id=user.id,
                        paper_id=papers[g["paper"]]["id"],
                        paper_title=g["paper"],
                        category="; ".join(g["categories"]),
                        gap_type="Author-Stated Limitation",
                        statement=g["statement"],
                        future_direction=" ".join(g["directions"]),
                        source_papers=[g["paper"]],
                    )
                st.success("Saved detected research gaps to Research History.")

            b2.download_button("Download Gap CSV", data=dataframe_to_csv_bytes(export_df), file_name="research_gap_report.csv", mime="text/csv")
            b3.download_button(
                "Download Gap Excel",
                data=dataframe_to_excel_bytes(export_df, sheet_name="Research Gaps"),
                file_name="research_gap_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        else:
            st.warning("No matching candidate gap statements detected in uploaded papers.")

        st.write("### Potentially Underexplored Topics (in Uploaded Set)")
        st.dataframe(pd.DataFrame(underexplored), width="stretch", hide_index=True)

    with tab2:
        paper_names = list(papers.keys())
        selected_names = st.multiselect(
            "Select papers for AI synthesis (max 4)",
            options=paper_names,
            default=paper_names[:min(2, len(paper_names))],
        )
        model_name = st.text_input(
            "Ollama Model",
            value=st.session_state.get("preferred_model", DEFAULT_OLLAMA_MODEL),
        ).strip()

        if st.button(
            "Analyze / Retry Research Gaps with AI",
            type="primary",
            disabled=(not selected_names or len(selected_names) > 4 or not model_name),
        ):
            selected_dict = {name: papers[name] for name in selected_names}
            try:
                with st.spinner("AI is analyzing extracted paper passages..."):
                    report = analyze_research_gaps(selected_dict, model=model_name)
                st.session_state["ai_gap_report"] = report
                save_research_gap(
                    user_id=user.id,
                    paper_id=papers[selected_names[0]]["id"],
                    paper_title=", ".join(selected_names),
                    category="AI Deep Gap Synthesis",
                    gap_type="AI-Inferred & Grounded Synthesis",
                    statement=report[:400],
                    ai_report=report,
                    source_papers=selected_names,
                )
                st.success("AI research gap synthesis completed and saved to Research History.")
            except Exception as exc:
                st.error(
                    f"AI gap synthesis unavailable: {exc} "
                    "Configure AI_API_KEY (Groq/OpenAI/Gemini) in environment variables or start local Ollama, then click Retry."
                )

        if st.session_state.get("ai_gap_report"):
            st.markdown(st.session_state["ai_gap_report"])
            c1, c2 = st.columns(2)
            c1.download_button(
                "Download AI Gap Report (TXT)",
                data=st.session_state["ai_gap_report"],
                file_name="ai_research_gap_report.txt",
                mime="text/plain",
            )
            c2.download_button(
                "Download AI Gap Report (PDF)",
                data=text_report_to_pdf_bytes(
                    "AI Research Gap Analysis Report",
                    [{"heading": "AI Gap Synthesis", "body": st.session_state["ai_gap_report"]}],
                ),
                file_name="ai_research_gap_report.pdf",
                mime="application/pdf",
            )
