import json
import os

import streamlit as st


def inject_theme(lab_name: str) -> None:
    """
    Dynamically injects lab-specific CSS design tokens into the Streamlit frontend.
    This ensures visual consistency across the LLMOps platform and provides a smooth
    transition path to React/Next.js by keeping design configurations decoupled.

    Args:
        lab_name: The identifier key for the lab (e.g., 'rag_benchmark', 'promptops').
    """
    # Resolve the absolute path to the tokens.json file within the installed package
    current_dir = os.path.dirname(os.path.abspath(__file__))
    tokens_path = os.path.join(current_dir, "tokens.json")

    try:
        with open(tokens_path, "r", encoding="utf-8") as f:
            tokens = json.load(f)

        if lab_name in tokens:
            accent_color = tokens[lab_name].get("accent", "#3B82F6")

            # Inject CSS variables into the Streamlit DOM to override default accents
            custom_css = f"""
            <style>
                :root {{
                    --primary-accent: {accent_color};
                }}
                /* Apply accent color to standard Streamlit elements */
                .stButton > button {{
                    border-color: var(--primary-accent) !important;
                    color: var(--primary-accent) !important;
                    transition: all 0.3s ease;
                }}
                .stButton > button:hover {{
                    background-color: var(--primary-accent) !important;
                    color: white !important;
                }}
                /* Thematic headers */
                h1, h2, h3 {{
                    color: var(--primary-accent) !important;
                }}
                /* Ensure sidebar highlights align with the lab theme */
                [data-testid="stSidebar"] {{
                    border-right: 3px solid var(--primary-accent);
                }}
            </style>
            """
            st.markdown(custom_css, unsafe_allow_html=True)
        else:
            st.warning(
                f"[UI Token Warning] Lab identifier '{lab_name}' not found in design tokens."
            )

    except FileNotFoundError:
        st.warning(
            "[UI Token Warning] 'tokens.json' configuration file is missing from the UI module."
        )
