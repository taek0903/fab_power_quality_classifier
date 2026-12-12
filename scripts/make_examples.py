"""예시 입력 파일 생성 → examples/

    python scripts/make_examples.py

연구 생성기(pq_signal, pq3_signal)의 창을 이어 붙인 합성 기록이다. 실측 데이터가 아니다.
정격 상전압 220 V (pu → V 변환), 잡음 30 dB, seed 고정.

  pq3_motor_inrush.csv          3상 CSV 3,840 Hz — 전동기 기동, 변압기 여자돌입
  pq3_slg_recloser_ascii.cfg/.dat   3상 COMTRADE ASCII 7,680 Hz (재표본화 확인) — 1선 지락, 재폐로
  pq3_fault_harmonic_bin.cfg/.dat   3상 COMTRADE BINARY 3,840 Hz — 3상 단락, 비선형 부하
  pq1_mixed.csv                 단상 CSV — sag, interruption, swell, harmonic
"""
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pqsvc import io as IO  # noqa: E402
from pqsvc import path as P_  # noqa: E402
from pqsvc import synth  # noqa: E402

OUT = P_("examples")
VNOM = 220.0
K = np.sqrt(2) * VNOM


def _upsample(x, fs_in, fs_out):
    return IO.resample(x, fs_in, fs_out)


def main():
    os.makedirs(OUT, exist_ok=True)
    x, _ = synth.record3([0, 3, 0, 4, 0], snr=30, seed=11)
    IO.write_csv(os.path.join(OUT, "pq3_motor_inrush.csv"), np.round(x * K, 3), 3840.0)

    x, _ = synth.record3([0, 1, 0, 5, 0], snr=30, seed=12)
    IO.write_comtrade(os.path.join(OUT, "pq3_slg_recloser_ascii"), _upsample(x * K, 3840.0, 7680.0), 7680.0,
                      ft="ASCII", station="EXAMPLE_SITE", start=dt.datetime(2026, 11, 3, 9, 15, 0))

    x, _ = synth.record3([0, 2, 0, 6, 6, 0], snr=30, seed=13)
    IO.write_comtrade(os.path.join(OUT, "pq3_fault_harmonic_bin"), x * K, 3840.0, ft="BINARY",
                      station="EXAMPLE_SITE", start=dt.datetime(2026, 11, 20, 14, 2, 30))

    x, _ = synth.record1([0, 1, 0, 3, 0, 2, 0, 4, 4, 0], snr=30, seed=14)
    IO.write_csv(os.path.join(OUT, "pq1_mixed.csv"), np.round(x * K, 3), 3840.0)
    for f in sorted(os.listdir(OUT)):
        print(f"{f:36s} {os.path.getsize(os.path.join(OUT, f)) / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
