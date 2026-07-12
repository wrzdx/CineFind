import streamlit as st

from cinefind.search import MovieSearch


st.set_page_config(page_title="CineFind", page_icon="🎬", layout="wide")
st.title("🎬 CineFind")
st.caption("Semantic movie discovery powered by vector search")

with st.sidebar:
    index_kind = st.radio("Search engine", ["hnsw", "exact"], format_func={"hnsw": "Fast HNSW", "exact": "Exact baseline"}.get)
    count = st.slider("Results", 5, 30, 10)
    st.info("Try: “dark psychological thriller”, “family animation about friendship”, or “space adventure”.")

query = st.text_input("Describe what you want to watch", placeholder="A clever science-fiction film about time travel")
if query:
    try:
        engine = MovieSearch(index_kind)
        results = engine.search(query, count)
        for _, movie in results.iterrows():
            st.markdown(f"### {movie['title']}")
            st.write(movie["genres"].replace("|", " · "))
            st.progress(max(0.0, min(1.0, float((movie["score"] + 1) / 2))), text=f"Similarity: {movie['score']:.3f}")
    except FileNotFoundError:
        st.error("The index is not built yet. Run `uv run cinefind build --limit 60000` first.")

