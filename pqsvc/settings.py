"""서비스 설정 — 환경 변수로 바꾼다 (.env.example 참고). 외부 통신 설정은 없다.

  PQ_DB_PATH          SQLite 파일             (기본 data/pqmon.db)
  PQ_MODEL_DIR        모델 폴더               (기본 models)
  PQ_REPORT_DIR       보고서 출력 폴더         (기본 reports)
  PQ_WAVEFORM_DIR     이벤트 구간 파형 폴더     (기본 data/waveforms)
  PQ_STORE_WAVEFORMS  1 이면 이벤트 구간 파형 저장 (기본 0 — 원시 파형은 저장하지 않음)
  PQ_DEFAULT_PROFILE  기본 프로파일           (기본 ieee1159_default)
  PQ_CHANNELS         채널 설정 파일           (기본 config/channels.yaml)
  PQ_CATALOG          조치 목록 파일           (기본 config/mitigation_catalog.yaml)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from . import path as _p


def _abs(v: str) -> str:
    return v if os.path.isabs(v) else _p(v)


@dataclass
class Settings:
    db_path: str
    model_dir: str
    report_dir: str
    waveform_dir: str
    store_waveforms: bool
    default_profile: str
    channels: str
    catalog: str

    @classmethod
    def from_env(cls, **override) -> "Settings":
        e = os.environ.get
        s = cls(
            db_path=_abs(e("PQ_DB_PATH", "data/pqmon.db")),
            model_dir=_abs(e("PQ_MODEL_DIR", "models")),
            report_dir=_abs(e("PQ_REPORT_DIR", "reports")),
            waveform_dir=_abs(e("PQ_WAVEFORM_DIR", "data/waveforms")),
            store_waveforms=e("PQ_STORE_WAVEFORMS", "0").strip().lower() in ("1", "true", "yes"),
            default_profile=e("PQ_DEFAULT_PROFILE", "ieee1159_default"),
            channels=_abs(e("PQ_CHANNELS", "config/channels.yaml")),
            catalog=_abs(e("PQ_CATALOG", "config/mitigation_catalog.yaml")),
        )
        for k, v in override.items():
            setattr(s, k, v)
        return s
