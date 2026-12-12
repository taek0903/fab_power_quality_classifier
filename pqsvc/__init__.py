"""실무형 v1 — 전력품질 이벤트 분석 서비스.

연구 코드(pq_signal, features, adaptive_rule, features3, cause_rule …)는 고치지 않고
import 해서 감싼다. 분석 중 외부 통신은 하지 않는다.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def path(*parts: str) -> str:
    """저장소 루트 기준 경로."""
    return os.path.join(ROOT, *parts)
