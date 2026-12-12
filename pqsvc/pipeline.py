"""서비스 — 파일 → 표준화 → 검출 → 분류(1층) → 저장 → 프로파일 평가·조치(2·3층) → 보고서.

API(FastAPI)와 화면(Streamlit)은 이 클래스만 부른다. 판정 로직을 화면에 복사하지 않는다.

시작할 때 (하나라도 실패하면 서비스가 시작되지 않는다)
  - 조치 목록 validate()  — 출처 누락·없는 코드
  - 모델 읽기 (학습하지 않음)
  - 기본 프로파일 + 그 설비 구성 검증  (다른 프로파일의 오류는 health 에 표시)

로그에는 파일 해시·이벤트 id·판정만 남긴다. 원시 파형은 로그에도 DB 에도 넣지 않는다
(PQ_STORE_WAVEFORMS=1 이면 이벤트 구간만 data/waveforms/ 에 저장).
"""
from __future__ import annotations

import datetime as dt
import logging
import os

import numpy as np

from . import classify as CL
from . import io as IO
from . import judge as J
from . import models as M
from . import report as RP
from . import units as U
from .detect import SPC
from .profile import Profile, list_profiles, load_profile
from .settings import Settings
from .store import Store, cross_table, event_counts, now_iso

log = logging.getLogger("pqsvc")
WAVE_CONTEXT_CYC = 3          # 보고서·저장용 파형: 이벤트 앞뒤 3주기 (단상 판정 창과 합집합)
WAVE_MAX_S = 4.0


class Service:
    def __init__(self, settings: Settings | None = None, models: M.Models | None = None):
        self.s = settings or Settings.from_env()
        self.catalog = J.load_catalog(self.s.catalog)                    # 실패 → 시작 거부
        self.models = models or M.load(self.s.model_dir)                 # 실패 → 시작 거부
        self.channels = IO.load_channel_config(self.s.channels)
        self.profile_errors: dict[str, str] = {}
        for pid in list_profiles():
            try:
                self.profile(pid)
            except Exception as e:                                       # noqa: BLE001
                self.profile_errors[pid] = str(e)
        if self.s.default_profile in self.profile_errors:
            raise ValueError(f"기본 프로파일 오류 — 서비스를 시작하지 않습니다:\n{self.profile_errors[self.s.default_profile]}")
        self.store = Store(self.s.db_path)
        log.info("서비스 시작 model=%s catalog=%s profile=%s", self.models.version,
                 self.catalog.get("version"), self.s.default_profile)

    # ── 기준 ──
    def profile(self, profile_id: str | None = None) -> tuple[Profile, dict]:
        """프로파일과 설비 구성을 파일에서 읽는다 (파일을 고치면 다음 요청부터 반영)."""
        p = load_profile(profile_id or self.s.default_profile)
        return p, U.load(p)

    def health(self) -> dict:
        return {
            "status": "ok",
            "model": {"version": self.models.version, "trained_at": self.models.meta.get("trained_at"),
                      "validation": self.models.meta.get("validation")},
            "catalog": {"version": str(self.catalog.get("version")), "items": len(self.catalog["items"]),
                        "sources": len(self.catalog["sources"])},
            "profiles": {pid: ("ok" if pid not in self.profile_errors else self.profile_errors[pid])
                         for pid in list_profiles()},
            "default_profile": self.s.default_profile,
            "db": os.path.relpath(self.s.db_path) if self.s.db_path != ":memory:" else ":memory:",
            "store_waveforms": self.s.store_waveforms,
        }

    # ── 분석 ──
    def analyze(self, files: dict[str, bytes], profile_id: str | None = None, meter: str | None = None,
                equipment_tripped: bool = False, affected_groups: list[str] | None = None,
                breaker_tripped: bool = False, v_nominal_rms: float | None = None,
                recorded_at: dt.datetime | None = None, reanalyze: bool = False, make_report: bool = True,
                keep_waves: bool = False) -> dict:
        """keep_waves=True 면 결과에 이벤트 구간 파형(메모리)을 넣는다 — 화면 표시용. DB 에는 넣지 않는다."""
        prof, emap = self.profile(profile_id)
        w = IO.read_any(files, cfg=self.channels, v_nominal_rms=v_nominal_rms)
        old = self.store.find_file(w.sha256, meter)
        if old and not reanalyze:
            log.info("이미 분석한 파일 sha=%s file_id=%s", w.sha256[:12], old["id"])
            return {"duplicate": True, "file": old, **self._file_result(old["id"])}
        removed = []
        if old:
            removed = self.store.events(file_id=old["id"])               # 지운 이벤트 뒤의 반복 건수도 줄어야 한다
            self.store.delete_file(old["id"])

        evs, summ = CL.classify_waveform(w, prof, self.models)
        meta = w.meta()
        run_id = self.store.add_run("analyze", model_version=self.models.version, profile=prof.stamp(),
                                    catalog_version=str(self.catalog.get("version")),
                                    detail={"file": meta["name"], "sha256": w.sha256, "meter": meter,
                                            "summary": {k: v for k, v in summ.items() if k != "classification"}})
        file_id = self.store.add_file(meta, meter, summ["snr_db"])
        with self.store.lock:
            self.store.con.execute("UPDATE runs SET file_id = ? WHERE id = ?", (file_id, run_id))
            self.store.con.commit()
        base = w.start_time or recorded_at or dt.datetime.now().replace(microsecond=0)
        unit = U.resolve(emap, meter, affected_groups)

        ids, waves = [], {}
        for e in evs:
            d = e.to_dict()
            eid = self.store.add_event({
                "file_id": file_id, "run_id": run_id, "idx": e.index,
                "occurred_at": (base + dt.timedelta(seconds=e.start_s)).isoformat(timespec="milliseconds"),
                "start_s": e.start_s, "end_s": e.end_s, "duration_s": e.duration_s, "meter": meter,
                "transformer": unit["transformer"], "phase": e.phase, "detected_kind": e.detected_kind,
                "event": e.event, "cause": e.cause, "status": e.status, "reasons": e.reasons, "notes": e.notes,
                "retained_pu": e.retained_pu, "max_pu": e.max_pu, "thd": e.thd, "snr_db": e.snr_est_db,
                "guard_pu": e.guard_pu, "event_rule": e.event_rule, "event_rule_reason": e.event_rule_reason,
                "event_rf": e.event_rf, "event_rf_proba": e.event_rf_proba, "cause_rule": e.cause_rule,
                "cause_rule_path": e.cause_rule_path, "cause_rf": e.cause_rf, "cause_rf_proba": e.cause_rf_proba,
                "phase_min": e.phase_min, "features": d["features"],
                "equipment_tripped": equipment_tripped, "affected_groups": list(affected_groups or []),
                "breaker_tripped": breaker_tripped, "class_profile_id": prof.profile_id,
                "class_profile_version": prof.version, "class_thresholds": prof.classification.thresholds(),
                "window_s": [e.window[0] / w.fs, e.window[1] / w.fs]})
            ids.append(eid)
            waves[eid] = self._wave(w, e)
            if self.s.store_waveforms:
                self._save_wave(w, eid, waves[eid])
            log.info("이벤트 id=%s sha=%s event=%s cause=%s status=%s", eid, w.sha256[:12], e.event, e.cause, e.status)

        self._evaluate_ids(ids, prof, emap, run_id)
        refreshed = self._refresh_repeats([self.store.get_event(i) for i in ids] + removed, exclude=set(ids))
        reports = {}
        if make_report:
            for eid in ids:
                reports[eid] = self.write_event_report(eid, waves.get(eid))
        log.info("분석 끝 sha=%s file_id=%s events=%d", w.sha256[:12], file_id, len(ids))
        return {"duplicate": False, "file": self.store.get_file(file_id), "run_id": run_id,
                "summary": summ, "reports": reports, "repeat_updated": refreshed,
                **({"waves": waves} if keep_waves else {}), **self._file_result(file_id)}

    def _refresh_repeats(self, changed: list[dict], exclude: set[int]) -> list[int]:
        """이벤트가 새로 들어오거나 지워지면, 그 뒤 집계 기간 안의 같은 계통·같은 원인 이벤트의 반복 건수가 바뀐다.
        건수가 실제로 바뀐 이벤트만, 그 이벤트의 현재 평가 프로파일로 다시 평가한다 (실행 종류 repeat_update).
        → 파일을 올린 순서와 관계없이 DB 의 반복 건수가 같아진다."""
        if not changed:
            return []
        windows = []
        for pid in list_profiles():
            try:
                windows.append(load_profile(pid).operation.repeat_window_days)
            except Exception:                                               # noqa: BLE001
                pass
        span = dt.timedelta(days=max(windows or [30]))
        cand = {}
        for c in changed:
            t = dt.datetime.fromisoformat(c["occurred_at"])
            for e in self.store.events(start=c["occurred_at"], end=(t + span).isoformat(),
                                       transformer=c["transformer"] or "(구성 외)"):
                if e["id"] in exclude or e["cause"] != c["cause"] or (not c["cause"] and e["event"] != c["event"]):
                    continue
                if not c["transformer"] and e["meter"] != c["meter"]:
                    continue
                cand[e["id"]] = e
        todo = {}
        for eid, e in cand.items():
            cur = self.store.current_evaluation(eid)
            if cur is None:
                continue
            try:
                prof = load_profile(cur["profile_id"])
            except Exception:                                               # noqa: BLE001
                log.warning("반복 건수 갱신 건너뜀 event=%s — 프로파일 %s 를 읽지 못함", eid, cur["profile_id"])
                continue
            if self.store.count_repeat(e, prof.operation.repeat_window_days) != cur["repeat_count"]:
                todo.setdefault(prof.profile_id, []).append(eid)
        done = []
        for pid, ids in todo.items():
            prof, emap = self.profile(pid)
            run_id = self.store.add_run("repeat_update", model_version=self.models.version, profile=prof.stamp(),
                                        catalog_version=str(self.catalog.get("version")), detail={"event_ids": ids})
            self._evaluate_ids(ids, prof, emap, run_id)
            done += ids
        if done:
            log.info("반복 건수 갱신 events=%s", sorted(done))
        return sorted(done)

    def _wave(self, w: IO.Waveform, e: CL.EventResult) -> dict:
        x2 = np.atleast_2d(w.x)
        s = max(min(int(e.start_s * w.fs) - WAVE_CONTEXT_CYC * SPC, e.window[0]), 0)
        t = min(max(int(e.end_s * w.fs) + WAVE_CONTEXT_CYC * SPC, e.window[1]), x2.shape[1])
        t = min(t, s + int(WAVE_MAX_S * w.fs))
        return {"x": x2[:, s:t].astype(np.float32), "fs": w.fs, "t0_s": s / w.fs,
                "phases": "abc" if x2.shape[0] == 3 else "v"}

    def _save_wave(self, w, eid, wave):
        os.makedirs(self.s.waveform_dir, exist_ok=True)
        p = os.path.join(self.s.waveform_dir, f"{w.sha256[:12]}_{eid}.npz")
        np.savez_compressed(p, x=wave["x"], fs=wave["fs"], t0_s=wave["t0_s"], phases=wave["phases"])
        self.store.set_waveform_path(eid, p)

    def load_wave(self, ev: dict) -> dict | None:
        p = ev.get("waveform_path")
        if not p or not os.path.exists(p):
            return None
        z = np.load(p)
        return {"x": z["x"], "fs": float(z["fs"]), "t0_s": float(z["t0_s"]), "phases": str(z["phases"])}

    def _evaluate_ids(self, ids: list[int], prof: Profile, emap: dict, run_id: int, warn_class: bool = False):
        evs = sorted((self.store.get_event(i) for i in ids), key=lambda e: (e["occurred_at"], e["id"]))
        for ev in evs:                                   # 변압기는 3층(설비 구성)에서 오므로 먼저 맞춘다
            u = U.resolve(emap, ev["meter"], ev["affected_groups"])
            if u["transformer"] != ev["transformer"]:
                self.store.set_transformer(ev["id"], u["transformer"])
        out = []
        for ev in evs:
            ev = self.store.get_event(ev["id"])
            warnings = []
            if warn_class and ev["class_thresholds"] != prof.classification.thresholds():
                warnings.append(f"분류 임계값이 분석 때 프로파일({ev['class_profile_id']} {ev['class_profile_version']})과 다릅니다 — "
                                "분류는 그대로 두고 곡선·조치만 다시 계산했습니다. 분류를 바꾸려면 파일을 다시 분석하세요")
            rep = self.store.count_repeat(ev, prof.operation.repeat_window_days)
            res = J.evaluate(ev, prof, emap, self.catalog, meter=ev["meter"], affected_groups=ev["affected_groups"],
                             equipment_tripped=ev["equipment_tripped"], breaker_tripped=ev["breaker_tripped"],
                             repeat=rep)
            self.store.add_evaluation(ev["id"], run_id, res, warnings)
            out.append((ev["id"], res, warnings))
        return out

    # ── 재평가 (2·3층만) ──
    def reevaluate(self, profile_id: str, event_ids: list[int] | None = None, **filters) -> dict:
        prof, emap = self.profile(profile_id)
        evs = self.store.events(ids=event_ids, **filters) if event_ids is not None else self.store.events(**filters)
        before = {e["id"]: self.store.current_evaluation(e["id"]) for e in evs}
        run_id = self.store.add_run("reevaluate", model_version=self.models.version, profile=prof.stamp(),
                                    catalog_version=str(self.catalog.get("version")),
                                    detail={"event_ids": [e["id"] for e in evs]})
        done = self._evaluate_ids([e["id"] for e in evs], prof, emap, run_id, warn_class=True)
        changes = []
        for eid, res, warnings in done:
            b = before.get(eid)
            changes.append({
                "event_id": eid,
                "before": {"profile": f"{b['profile_id']} {b['profile_version']}", "curve": b["curve_name"],
                           "curve_status": b["curve_status"],
                           "candidates": [m["candidate_id"] for m in self.store.mitigations(b["id"])]} if b else None,
                "after": {"profile": f"{prof.profile_id} {prof.version}", "curve": res["primary_curve"]["name"],
                          "curve_status": res["primary_curve"]["status"],
                          "candidates": [c["id"] for c in res["mitigation"]["candidates"]]},
                "warnings": warnings})
        log.info("재평가 profile=%s %s events=%d run=%s", prof.profile_id, prof.version, len(done), run_id)
        return {"run_id": run_id, "profile": prof.stamp(), "count": len(done), "changes": changes}

    # ── 조회 ──
    def _file_result(self, file_id: int) -> dict:
        return {"events": [self.event_detail(e["id"], brief=True) for e in self.store.events(file_id=file_id)]}

    def event_detail(self, event_id: int, brief: bool = False) -> dict | None:
        ev = self.store.get_event(event_id)
        if ev is None:
            return None
        cur = self.store.current_evaluation(event_id)
        ev["event_ko"] = CL.EVENT_KO.get(ev["event"], ev["event"])
        ev["cause_ko"] = CL.CAUSE_KO.get(ev["cause"]) if ev["cause"] else None
        if brief:
            ev.pop("features", None)
        out = {"event": ev, "evaluation": cur["result"] if cur else None,
               "evaluation_meta": {k: cur[k] for k in ("id", "created_at", "profile_id", "profile_version",
                                                       "catalog_version", "warnings")} if cur else None,
               "decisions": self.store.mitigations(cur["id"]) if cur else []}
        if not brief:
            out["file"] = self.store.get_file(ev["file_id"])
            out["history"] = self.store.evaluations(event_id)
            out["model_version"] = self.models.version
        return out

    def list_events(self, **filters) -> list[dict]:
        rows = []
        for e in self.store.events(**filters):
            cur = self.store.current_evaluation(e["id"])
            rows.append({k: e[k] for k in ("id", "occurred_at", "meter", "transformer", "event", "cause", "status",
                                           "retained_pu", "duration_s", "reasons", "equipment_tripped")} |
                        {"event_ko": CL.EVENT_KO.get(e["event"]), "cause_ko": CL.CAUSE_KO.get(e["cause"]) if e["cause"] else None,
                         "curve_status": cur["curve_status"] if cur else None,
                         "profile": f"{cur['profile_id']} {cur['profile_version']}" if cur else None,
                         "n_candidates": len(self.store.mitigations(cur["id"])) if cur else 0})
        return rows

    def summary(self, start=None, end=None, transformer=None, by="event"):
        return event_counts(self.store.events(start, end, transformer), by)

    def cross(self, start=None, end=None, profile_id=None):
        _, emap = self.profile(profile_id)
        return cross_table(self.store.events(start, end), list((emap.get("transformers") or {}).keys()))

    def units(self, start=None, end=None, profile_id=None) -> list[dict]:
        _, emap = self.profile(profile_id)
        evs = self.store.events(start, end)
        out = U.summary(emap)
        for u in out:
            g = [e for e in evs if e["transformer"] == u["transformer"]]
            u["exposure"] = {"total": len(g),
                             "by_cause": {CL.CAUSE_KO[c]: n for c in sorted({e["cause"] for e in g if e["cause"]})
                                          if (n := sum(e["cause"] == c for e in g))},
                             "by_event": {CL.EVENT_KO[k]: n for k in sorted({e["event"] for e in g})
                                          if (n := sum(e["event"] == k for e in g))}}
        return out

    def set_decisions(self, event_id: int, items: list[dict]) -> list[dict]:
        out = [self.store.set_decision(event_id, it["candidate_id"], it.get("decision"), it.get("memo"),
                                       it.get("decided_by")) for it in items]
        log.info("담당자 판단 event=%s 후보=%s", event_id, [i["candidate_id"] for i in items])
        return out

    # ── 보고서 ──
    def write_event_report(self, event_id: int, wave: dict | None = None) -> str:
        d = self.event_detail(event_id)
        if wave is None:
            wave = self.load_wave(d["event"])
        prof = None
        try:
            prof = load_profile(d["evaluation_meta"]["profile_id"])
        except Exception:                                                   # noqa: BLE001
            pass
        html = RP.event_html(d, wave, prof, self.catalog)
        day = d["event"]["occurred_at"][:10]
        out = os.path.join(self.s.report_dir, day)
        os.makedirs(out, exist_ok=True)
        p = os.path.join(out, f"event_{event_id}.html")
        with open(p, "w", encoding="utf-8") as f:
            f.write(html)
        return p

    def write_period_report(self, start=None, end=None, transformer=None, profile_id=None) -> str:
        _, emap = self.profile(profile_id)
        evs = self.store.events(start, end, transformer)
        os.makedirs(self.s.report_dir, exist_ok=True)
        tag = f"{(start or 'all')[:10]}_{(end or 'now')[:10]}" + (f"_{transformer}" if transformer else "")
        p = os.path.join(self.s.report_dir, f"summary_{tag}.csv")
        RP.period_csv(evs, list((emap.get("transformers") or {}).keys()), p,
                      header={"기간 시작": start or "", "기간 끝": end or "", "변압기": transformer or "전체",
                              "작성": now_iso()})
        return p
