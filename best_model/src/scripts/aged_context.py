"""Build feed-context feature caches for specified splits."""
import sys
from avito_ranker.threads import limit_threads
limit_threads(3, openblas_threads=1)
from avito_ranker.features import feed_context as fc  # noqa: E402
from avito_ranker.features.store import save_inputs, set_threads  # noqa: E402
from avito_ranker.paths import path  # noqa: E402
set_threads(3)
for s in sys.argv[1:]:
    print(s, save_inputs(path("data.feature_cache"), s, fc.build_feed_context(s), overwrite=True), flush=True)
