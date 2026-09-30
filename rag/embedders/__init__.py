"""층 5 — 임베딩. **청크를 벡터로 바꾸는 것만 한다.**

색인·검색은 모른다. 색인 저장소를 바꿔도 이 층의 산출물은 재사용된다.
"""

from rag.embedders.base import EmbedderBase, EmbedderError   # noqa: F401
from rag.embedders.flag import FlagEmbedder                  # noqa: F401
from rag.embedders.cache import VectorCache                     # noqa: F401
from rag.embedders.cached import CachedEmbedder                 # noqa: F401
from rag.embedders.ollama import OllamaEmbedder              # noqa: F401
from rag.embedders.sentence_tf import SentenceTransformersEmbedder   # noqa: F401
