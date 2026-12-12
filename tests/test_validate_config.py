"""scripts/validate_config.py — 정상이면 0, 깨진 프로파일이 있으면 1"""
import os
import shutil
import subprocess
import sys

from pqsvc import path as P_


def _run(env=None):
    return subprocess.run([sys.executable, P_("scripts", "validate_config.py")], capture_output=True,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}, cwd=P_())


def test_ok():
    r = _run()
    assert r.returncode == 0 and "모두 통과" in r.stdout.decode("utf-8")


def test_broken_profile_fails(tmp_path, monkeypatch):
    # 프로파일 폴더를 바꿀 수 없으므로 같은 함수를 직접 부른다
    sys.path.insert(0, P_("scripts"))
    import validate_config as V
    from pqsvc import profile as PR
    d = tmp_path / "profiles"; d.mkdir()
    for f in os.listdir(PR.PROFILE_DIR):
        shutil.copy(os.path.join(PR.PROFILE_DIR, f), d)
    t = (d / "example_site.yaml").read_text(encoding="utf-8").replace("[0.20, 0.70]", "[0.01, 0.70]", 1)
    (d / "example_site.yaml").write_text(t, encoding="utf-8")
    monkeypatch.setattr(PR, "PROFILE_DIR", str(d))
    monkeypatch.setattr(V, "list_profiles", PR.list_profiles)
    assert V.main() == 1
