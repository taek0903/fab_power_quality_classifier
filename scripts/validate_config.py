"""기준 파일 검증 — 조치 목록, 모든 기준 프로파일, 각 프로파일의 설비 구성.

    python scripts/validate_config.py        # 하나라도 틀리면 종료 코드 1

CI 에서 push 마다 돌린다. 회사 기준 파일로 바꾼 뒤에도 서비스를 띄우기 전에 이것부터 돌린다.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pqsvc import judge, units  # noqa: E402
from pqsvc.profile import list_profiles, load_profile  # noqa: E402


def main() -> int:
    bad = 0
    try:
        cat = judge.load_catalog()
        print(f"[통과] 조치 목록 v{cat.get('version')} — 항목 {len(cat['items'])}개, 출처 {len(cat['sources'])}개")
    except Exception as e:                                   # noqa: BLE001
        print(f"[오류] 조치 목록\n{e}"); bad += 1
    pids = list_profiles()
    if not pids:
        print("[오류] config/profiles 에 프로파일이 없습니다"); bad += 1
    for pid in pids:
        try:
            p = load_profile(pid)
            emap = units.load(p)
            n_tr = len(emap.get("transformers") or {})
            print(f"[통과] 프로파일 {p.profile_id} {p.version} — 곡선 {len(p.tolerance_curves)}개, "
                  f"설비 구성 {p.operation.equipment_map_file} (변압기 {n_tr}대)")
        except Exception as e:                               # noqa: BLE001
            print(f"[오류] 프로파일 {pid}\n{e}"); bad += 1
    print("모두 통과" if not bad else f"오류 {bad}건")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
