"""저장 — SQLite (data/pqmon.db). 표준 라이브러리 sqlite3 만 쓴다.

테이블
  runs         실행 메타데이터 (분석·재평가마다 한 줄: 모델·프로파일·조치 목록 버전)
  files        입력 파일 (해시·이름·형식·채널·공칭값). 원시 파형은 저장하지 않는다
  events       1층 결과 (시각·구간·계측점·변압기·특징·판정·상태·이유·정지 그룹·차단기 동작)
  evaluations  2·3층 결과 (프로파일 id·버전·곡선 결과·조치 결과 JSON). 재평가하면 새 줄, is_current 로 최신 표시
  mitigations  후보별 담당자 판단 (adopt 채택 / hold 보류 / na 해당 없음 + 메모)

id 는 AUTOINCREMENT — 재분석으로 지운 이벤트의 id·보고서 이름을 새 이벤트가 이어받지 않게.

이벤트 건수 표(event_counts)는 연구 도구 monitor.core.event_counts 와 같은 형식이다 —
일어나지 않은 유형도 0건, 맨 끝에 합계 행.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import threading

import numpy as np
import pandas as pd

from .classify import CAUSE_KO, EVENT_KO

EVENT_ROWS = ["sag", "swell", "interruption", "harmonic"]
CAUSE_ROWS = ["slg_fault", "three_phase_fault", "motor_start", "transformer_inrush",
              "recloser_interruption", "nonlinear_load"]
NO_CAUSE = "원인 미판정 (단상·짧은 기록)"
DECISIONS = {"adopt": "채택", "hold": "보류", "na": "해당 없음"}
DECISION_IN = {**{k: k for k in DECISIONS}, **{v: k for k, v in DECISIONS.items()}}
COLS = ["건수", "총 길이 (ms)", "최저 실효값 (pu)", "판정 불확실", "장비 정지"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, kind TEXT, file_id INTEGER,
  model_version TEXT, profile_id TEXT, profile_version TEXT, catalog_version TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS files (
  id INTEGER PRIMARY KEY AUTOINCREMENT, sha256 TEXT NOT NULL, meter TEXT, name TEXT, format TEXT, three_phase INTEGER,
  channels TEXT, fs_orig REAL, fs REAL, f0 REAL, v_nominal_rms REAL, n_samples INTEGER, duration_s REAL,
  start_time TEXT, snr_db REAL, notes TEXT, uploaded_at TEXT, UNIQUE (sha256, meter));
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE, run_id INTEGER,
  idx INTEGER, occurred_at TEXT, start_s REAL, end_s REAL, duration_s REAL, meter TEXT, transformer TEXT,
  phase TEXT, detected_kind TEXT, event TEXT, cause TEXT, status TEXT, reasons TEXT, notes TEXT,
  retained_pu REAL, max_pu REAL, thd REAL, snr_db REAL, guard_pu REAL,
  event_rule TEXT, event_rule_reason TEXT, event_rf TEXT, event_rf_proba REAL,
  cause_rule TEXT, cause_rule_path TEXT, cause_rf TEXT, cause_rf_proba REAL, phase_min TEXT, features TEXT,
  equipment_tripped INTEGER, affected_groups TEXT, breaker_tripped INTEGER,
  class_profile_id TEXT, class_profile_version TEXT, class_thresholds TEXT, window_s TEXT, waveform_path TEXT);
CREATE TABLE IF NOT EXISTS evaluations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE, run_id INTEGER,
  created_at TEXT, profile_id TEXT, profile_version TEXT, catalog_version TEXT,
  curve_name TEXT, curve_status TEXT, margin_pu REAL, alarm TEXT, repeat_count INTEGER,
  transformer TEXT, priority TEXT, warnings TEXT, result TEXT, is_current INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS mitigations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, evaluation_id INTEGER NOT NULL REFERENCES evaluations(id) ON DELETE CASCADE,
  event_id INTEGER NOT NULL, rank INTEGER, candidate_id TEXT, title TEXT, level INTEGER,
  decision TEXT, memo TEXT, decided_by TEXT, decided_at TEXT);
CREATE INDEX IF NOT EXISTS ix_events_time ON events(occurred_at);
CREATE INDEX IF NOT EXISTS ix_events_tr ON events(transformer, cause);
CREATE INDEX IF NOT EXISTS ix_eval_event ON evaluations(event_id, is_current);
CREATE INDEX IF NOT EXISTS ix_mit_eval ON mitigations(evaluation_id);
"""
JSON_COLS = {"channels", "notes", "reasons", "cause_rule_path", "phase_min", "features", "affected_groups",
             "class_thresholds", "window_s", "detail", "warnings", "result"}
BOOL_COLS = {"three_phase", "equipment_tripped", "breaker_tripped", "is_current"}


def now_iso() -> str:
    return dt.datetime.now().replace(microsecond=0).isoformat()


def _j(v):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    return json.dumps(v, ensure_ascii=False, default=conv)


class Store:
    def __init__(self, db_path: str):
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.path = db_path
        self.con = sqlite3.connect(db_path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)
        self.lock = threading.RLock()

    def close(self):
        self.con.close()

    # ── 공통 ──
    def _row(self, r) -> dict | None:
        if r is None:
            return None
        d = dict(r)
        for k in list(d):
            if k in JSON_COLS and d[k] is not None:
                d[k] = json.loads(d[k])
            elif k in BOOL_COLS and d[k] is not None:
                d[k] = bool(d[k])
        return d

    def _insert(self, table: str, data: dict) -> int:
        cols = list(data)
        vals = [_j(data[c]) if c in JSON_COLS else (int(data[c]) if c in BOOL_COLS and data[c] is not None else data[c])
                for c in cols]
        with self.lock:
            cur = self.con.execute(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
            self.con.commit()
            return int(cur.lastrowid)

    def q(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [self._row(r) for r in self.con.execute(sql, args).fetchall()]

    # ── 실행·파일 ──
    def add_run(self, kind: str, *, file_id=None, model_version="", profile=None, catalog_version="", detail=None) -> int:
        return self._insert("runs", {"created_at": now_iso(), "kind": kind, "file_id": file_id,
                                     "model_version": model_version,
                                     "profile_id": profile["profile_id"] if profile else None,
                                     "profile_version": profile["version"] if profile else None,
                                     "catalog_version": catalog_version, "detail": detail or {}})

    def find_file(self, sha256: str, meter: str | None) -> dict | None:
        r = self.q("SELECT * FROM files WHERE sha256 = ? AND meter IS ?", (sha256, meter))
        return r[0] if r else None

    def add_file(self, meta: dict, meter: str | None, snr_db: float) -> int:
        return self._insert("files", {
            "sha256": meta["sha256"], "meter": meter, "name": meta["name"], "format": meta["format"],
            "three_phase": meta["three_phase"], "channels": meta["channels"], "fs_orig": meta["fs_orig"],
            "fs": meta["fs"], "f0": meta["f0"], "v_nominal_rms": meta["v_nominal_rms"],
            "n_samples": meta["n_samples"], "duration_s": meta["duration_s"], "start_time": meta["start_time"],
            "snr_db": snr_db, "notes": meta["notes"], "uploaded_at": now_iso()})

    def delete_file(self, file_id: int):
        with self.lock:
            self.con.execute("DELETE FROM files WHERE id = ?", (file_id,))
            self.con.commit()

    def get_file(self, file_id: int) -> dict | None:
        r = self.q("SELECT * FROM files WHERE id = ?", (file_id,))
        return r[0] if r else None

    # ── 이벤트 ──
    def add_event(self, data: dict) -> int:
        return self._insert("events", data)

    def get_event(self, event_id: int) -> dict | None:
        r = self.q("SELECT * FROM events WHERE id = ?", (event_id,))
        return r[0] if r else None

    def set_transformer(self, event_id: int, transformer: str | None):
        with self.lock:
            self.con.execute("UPDATE events SET transformer = ? WHERE id = ?", (transformer, event_id))
            self.con.commit()

    def set_waveform_path(self, event_id: int, p: str):
        with self.lock:
            self.con.execute("UPDATE events SET waveform_path = ? WHERE id = ?", (p, event_id))
            self.con.commit()

    def events(self, start: str | None = None, end: str | None = None, transformer: str | None = None,
               event: str | None = None, cause: str | None = None, status: str | None = None,
               meter: str | None = None, file_id: int | None = None, ids: list[int] | None = None,
               limit: int | None = None) -> list[dict]:
        """필터: 기간(occurred_at, ISO 문자열 — end 는 그 시각 미만), 변압기("(구성 외)" 는 None), 유형·원인·상태·계측점"""
        w, a = [], []
        if start:
            w.append("occurred_at >= ?"); a.append(start)
        if end:
            w.append("occurred_at < ?"); a.append(end)
        if transformer:
            if transformer == "(구성 외)":
                w.append("transformer IS NULL")
            else:
                w.append("transformer = ?"); a.append(transformer)
        for col, v in (("event", event), ("cause", cause), ("status", status), ("meter", meter), ("file_id", file_id)):
            if v is not None:
                w.append(f"{col} = ?"); a.append(v)
        if ids is not None:
            if not ids:
                return []
            w.append(f"id IN ({','.join('?' * len(ids))})"); a.extend(ids)
        sql = "SELECT * FROM events" + (" WHERE " + " AND ".join(w) if w else "") + " ORDER BY occurred_at, id"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.q(sql, a)

    def count_repeat(self, ev: dict, window_days: int) -> int:
        """같은 계통(변압기, 없으면 계측점)·같은 원인(원인이 없으면 같은 유형)으로
        occurred_at 이전 window_days 일 안에 난 건수 (자기 자신 포함)."""
        t = dt.datetime.fromisoformat(ev["occurred_at"])
        t0 = (t - dt.timedelta(days=window_days)).isoformat()
        scope = ("transformer = ?", ev["transformer"]) if ev.get("transformer") else ("transformer IS NULL AND meter IS ?", ev.get("meter"))
        what = ("cause = ?", ev["cause"]) if ev.get("cause") else ("cause IS NULL AND event = ?", ev["event"])
        r = self.q(f"SELECT COUNT(*) AS n FROM events WHERE {scope[0]} AND {what[0]} AND occurred_at >= ? AND occurred_at <= ?",
                   (scope[1], what[1], t0, ev["occurred_at"]))
        return max(int(r[0]["n"]), 1)

    # ── 평가·조치 ──
    def current_evaluation(self, event_id: int) -> dict | None:
        r = self.q("SELECT * FROM evaluations WHERE event_id = ? AND is_current = 1 ORDER BY id DESC LIMIT 1", (event_id,))
        return r[0] if r else None

    def evaluations(self, event_id: int) -> list[dict]:
        return self.q("SELECT id, created_at, profile_id, profile_version, catalog_version, curve_name, curve_status, "
                      "margin_pu, alarm, repeat_count, transformer, priority, warnings, is_current "
                      "FROM evaluations WHERE event_id = ? ORDER BY id", (event_id,))

    def add_evaluation(self, event_id: int, run_id: int, res: dict, warnings: list[str] | None = None) -> int:
        """새 평가를 넣고 이전 평가는 is_current=0. 같은 후보 id 의 담당자 판단은 새 평가로 옮긴다."""
        prev = self.current_evaluation(event_id)
        old = {m["candidate_id"]: m for m in self.mitigations(prev["id"])} if prev else {}
        with self.lock:
            self.con.execute("UPDATE evaluations SET is_current = 0 WHERE event_id = ?", (event_id,))
            self.con.commit()
        pc = res["primary_curve"]
        eid = self._insert("evaluations", {
            "event_id": event_id, "run_id": run_id, "created_at": now_iso(),
            "profile_id": res["profile"]["profile_id"], "profile_version": res["profile"]["version"],
            "catalog_version": res["mitigation"]["catalog_version"], "curve_name": pc["name"],
            "curve_status": pc["status"], "margin_pu": pc["margin_pu"], "alarm": res["alarm"],
            "repeat_count": res["repeat"]["count"], "transformer": res["unit"]["transformer"],
            "priority": res["unit"]["priority"], "warnings": warnings or [], "result": res, "is_current": True})
        for rank, c in enumerate(res["mitigation"]["candidates"]):
            o = old.get(c["id"], {})
            self._insert("mitigations", {
                "evaluation_id": eid, "event_id": event_id, "rank": rank, "candidate_id": c["id"],
                "title": c["title"], "level": c["level"], "decision": o.get("decision"), "memo": o.get("memo"),
                "decided_by": o.get("decided_by"), "decided_at": o.get("decided_at")})
        return eid

    def mitigations(self, evaluation_id: int) -> list[dict]:
        rows = self.q("SELECT * FROM mitigations WHERE evaluation_id = ? ORDER BY rank", (evaluation_id,))
        for r in rows:
            r["decision_ko"] = DECISIONS.get(r["decision"]) if r["decision"] else None
        return rows

    def set_decision(self, event_id: int, candidate_id: str, decision: str | None, memo: str | None = None,
                     decided_by: str | None = None) -> dict:
        ev = self.current_evaluation(event_id)
        if ev is None:
            raise KeyError(f"이벤트 {event_id} 의 평가가 없습니다")
        code = None
        if decision is not None:
            if decision not in DECISION_IN:
                raise ValueError(f"판단은 채택/보류/해당 없음 (adopt/hold/na) 중 하나여야 합니다: {decision}")
            code = DECISION_IN[decision]
        with self.lock:
            cur = self.con.execute(
                "UPDATE mitigations SET decision = ?, memo = ?, decided_by = ?, decided_at = ? "
                "WHERE evaluation_id = ? AND candidate_id = ?",
                (code, memo, decided_by, now_iso(), ev["id"], candidate_id))
            self.con.commit()
        if cur.rowcount == 0:
            raise KeyError(f"이벤트 {event_id} 의 현재 후보에 {candidate_id} 가 없습니다")
        return next(m for m in self.mitigations(ev["id"]) if m["candidate_id"] == candidate_id)

    # ── 집계 ──
    def exposure(self, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        """변압기 계통 × 원인 건수 (노출 빈도)"""
        return cross_table(self.events(start, end))


# ── 건수 표 (순수 함수 — DB 없이도 시험 가능) ───────────────────
def event_counts(events: list[dict], by: str = "event") -> pd.DataFrame:
    """이벤트 건수 표. by="event" 행 = 유형 4종, by="cause" 행 = 원인 6종 + 원인 미판정.
    열: 건수, 총 길이 (ms), 최저 실효값 (pu), 판정 불확실, 장비 정지. 맨 끝 합계 행."""
    if by == "event":
        keys, names, label = EVENT_ROWS, [EVENT_KO[k] for k in EVENT_ROWS], "이벤트"
        key_of = lambda e: e["event"]                                             # noqa: E731
    elif by == "cause":
        keys, names, label = CAUSE_ROWS + [None], [CAUSE_KO[k] for k in CAUSE_ROWS] + [NO_CAUSE], "원인"
        key_of = lambda e: e["cause"] if e.get("cause") not in (None, "normal") else None   # noqa: E731
    else:
        raise ValueError("by 는 event 또는 cause")
    rows = []
    for k, n in zip(keys, names):
        g = [e for e in events if key_of(e) == k]
        rows.append({label: n, "건수": len(g),
                     "총 길이 (ms)": float(sum(e["duration_s"] for e in g) * 1000),
                     "최저 실효값 (pu)": float(min(e["retained_pu"] for e in g)) if g else np.nan,
                     "판정 불확실": sum(e["status"] == "uncertain" for e in g),
                     "장비 정지": sum(bool(e.get("equipment_tripped")) for e in g)})
    t = pd.DataFrame(rows, columns=[label] + COLS)
    total = {label: "합계", "건수": int(t["건수"].sum()), "총 길이 (ms)": float(t["총 길이 (ms)"].sum()),
             "최저 실효값 (pu)": t["최저 실효값 (pu)"].min() if t["건수"].sum() else np.nan,
             "판정 불확실": int(t["판정 불확실"].sum()), "장비 정지": int(t["장비 정지"].sum())}
    return pd.concat([t, pd.DataFrame([total])], ignore_index=True)


def cross_table(events: list[dict], transformers: list[str] | None = None) -> pd.DataFrame:
    """변압기 × 원인 건수 교차표 (노출 빈도). 원인이 없으면 유형으로 대신 센다."""
    trs = list(transformers or [])
    for e in events:
        t = e.get("transformer") or "(구성 외)"
        if t not in trs:
            trs.append(t)
    cols = [CAUSE_KO[c] for c in CAUSE_ROWS] + [NO_CAUSE]
    m = pd.DataFrame(0, index=trs, columns=cols, dtype=int)
    for e in events:
        t = e.get("transformer") or "(구성 외)"
        c = CAUSE_KO[e["cause"]] if e.get("cause") not in (None, "normal") else NO_CAUSE
        m.loc[t, c] += 1
    m["합계"] = m.sum(axis=1)
    m.loc["합계"] = m.sum(axis=0)
    return m.rename_axis("변압기")
