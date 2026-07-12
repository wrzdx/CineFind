# System architecture

The offline pipeline downloads MovieLens, validates and stratifies the catalog, generates MiniLM
sentence embeddings, and persists two FAISS indexes. The online path embeds a user query with the
same model, applies PCA only for the optimized index, retrieves top-k vector neighbours, and joins
their row positions back to movie metadata.

The baseline uses cosine similarity implemented as inner product over L2-normalized vectors. Its
linear scan is simple and produces ground-truth neighbours for evaluating approximate indexes.
The optimized iterations learn a PCA projection and construct an HNSW proximity
graph. `efSearch` is the main quality/latency control and can be tuned without rebuilding the index.

Artifacts are deliberately separated from source control. A build is reproducible from the source
dataset, configuration, and command printed in the README.
