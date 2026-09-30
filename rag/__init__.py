"""rag-kit — 비정형 문서 RAG 모듈.

진입점은 프로젝트 루트 `run.sh` 다 (D-010: CLI 로 시작한다).
이 패키지는 `schema/`(모듈 사이 계약) 와 `contract/`(실험 1건의 정의) 로 시작한다.
파서·정규화기·청커 구현은 계약이 굳은 뒤에 붙인다.
"""

__schema_version__ = "0.6.0"  # RunManifest 가 기록한다. 계약이 바뀌면 올린다
#   0.2.0 — NormalizedElement 에 confidence · description(+source) 추가 (D-015)
#   0.3.0 — 구조 정본 분리: StructureNode · DocumentStructure (D-018)
#   0.4.0 — 축 ⑦ 검색 위상(parent/level/context_span) · IndexedRepresentation[] (D-019)
