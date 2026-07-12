# Dataset card

**Dataset:** MovieLens 25M, GroupLens Research.

**Source:** `https://files.grouplens.org/datasets/movielens/ml-25m.zip`

**License/terms:** See the `README.txt` included in the archive and the GroupLens dataset usage
page before redistribution. Raw data is downloaded locally and is not committed.

The `movies.csv` table contains 62,423 movie records with `movieId`, `title`, and pipe-separated
genres. CineFind uses 60,000 deterministically sampled records by default, satisfying the minimum
50,000-object requirement while keeping local experiments manageable. Sampling is stratified by a
movie's primary genre to preserve rare groups better than taking the first rows.

Limitations: MovieLens contains movies, not episodic series, and its text metadata is sparse. The
prototype therefore demonstrates the retrieval system and optimization pipeline; production use
should add licensed synopsis, cast, language, and availability fields.

