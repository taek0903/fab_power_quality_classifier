"""RF 모델 학습 → models/single_rf.joblib, models/cause_rf.joblib, models/metadata.json

    python scripts/train.py            # 학습 + 검증 (약 1분)
    python scripts/train.py --no-validate

학습 설정은 연구 실험 스크립트(exp_mixed_snr.py, exp_cause.py)를 그대로 따른다 (pqsvc/models.py 참고).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pqsvc import models  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RF 모델 학습")
    ap.add_argument("--out", default=models.MODEL_DIR)
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args()
    m = models.train(a.out, validate=not a.no_validate)
    print(f"저장: {a.out}  (모델 버전 {m.version})")
    if "validation" in m.meta:
        print(json.dumps(m.meta["validation"], ensure_ascii=False, indent=2))
