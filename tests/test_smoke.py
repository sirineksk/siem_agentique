"""Smoke test: every required library can be imported."""


def test_imports():
    import pandas, numpy, pyarrow, sklearn, tensorflow
    import networkx, matplotlib, streamlit, sqlalchemy, psycopg
    import dotenv, joblib
