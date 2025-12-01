import streamlit as st
import tempfile
import os
from main import report_analysis

st.set_page_config(page_title="Blood Test Analysis", page_icon="🩸", layout="wide")

st.title("🩸 Blood Test Report Analysis")

uploaded_file = st.file_uploader("Upload a blood test report PDF", type=["pdf"])

if uploaded_file is not None:
    if st.button("Analyze Report"):
        with st.spinner("Analyzing blood test report... This may take a few moments."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name
            
            try:
                suggestions, source_articles = report_analysis(tmp_path)
                
                detected_issues = list(set([s.anomaly for s in suggestions]))
                
                st.success("Analysis complete!")
                st.divider()
                
                st.header("📋 Detected Medical Issues")
                if detected_issues:
                    for issue in detected_issues:
                        st.markdown(f"- **{issue}**")
                else:
                    st.info("No medical issues detected.")
                
                st.divider()
                
                st.header("💡 Suggestions for Each Issue")
                if suggestions:
                    for suggestion_obj in suggestions:
                        st.subheader(f"For: {suggestion_obj.anomaly}")
                        for suggestion in suggestion_obj.suggestion:
                            st.markdown(f"- {suggestion}")
                        st.markdown("---")
                else:
                    st.info("No suggestions available.")
                
                st.divider()
                
                st.header("📚 Source Article Titles")
                if source_articles:
                    for article in source_articles:
                        st.markdown(f"- {article}")
                else:
                    st.info("No source articles found.")
                
            except Exception as e:
                st.error(f"An error occurred during analysis: {str(e)}")
                st.exception(e)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

