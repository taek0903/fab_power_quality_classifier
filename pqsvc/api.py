"""API (FastAPI) — 서비스(pqsvc.pipeline.Service)를 HTTP 로 연다.

    uvicorn pqsvc.api:app --host 0.0.0.0 --port 8000      # 문서: http://localhost:8000/docs

시작할 때 조치 목록·모델·기본 프로파일을 검증한다. 실패하면 서버가 뜨지 않는다.
분석 중 외부 통신은 하지 않는다. 업로드 크기는 PQ_MAX_UPLOAD_MB (기본 50 MB).
"""
from __future__ import annotations

import datetime as dt
import logging
import math
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from starlette.concurrency import run_in_threadpool

from . import schemas as SC
from .pipeline import Service
from .profile import ProfileError, list_profiles, load_profile, parse_profile

MAX_UPLOAD = int(float(os.environ.get("PQ_MAX_UPLOAD_MB", "50")) * 1024 * 1024)


def _iso(v: dt.date | dt.datetime | None, end: bool = False) -> str | None:
    """날짜만 주면 시작은 그날 0시, 끝은 다음 날 0시(그날 포함)."""
    if v is None:
        return None
    if isinstance(v, dt.datetime):
        return v.isoformat()
    return (dt.datetime.combine(v, dt.time()) + (dt.timedelta(days=1) if end else dt.timedelta())).isoformat()


def _clean(v):
    """NaN → None (JSON 에 NaN 을 넣지 않는다)"""
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def _table(df) -> tuple[list[str], list[dict]]:
    return list(df.columns), [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def _setup_logging():
    """pqsvc 로그(파일 해시·이벤트 id·판정만)를 표준 출력으로. 수준은 PQ_LOG_LEVEL (기본 INFO)."""
    lg = logging.getLogger("pqsvc")
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        lg.addHandler(h)
        lg.setLevel(os.environ.get("PQ_LOG_LEVEL", "INFO").upper())
        lg.propagate = False


def create_app(service: Service | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _setup_logging()
        app.state.svc = service or Service()          # 실패하면 예외 → 서버 시작 안 됨
        yield
        app.state.svc.store.close()

    app = FastAPI(title="전력품질 이벤트 분석 서비스 (실무형 v1)", version="1.0",
                  description="파형 파일 → 이벤트 분류 → 기준 프로파일 판정 → 조치 후보(검토 후보 — 최종 판단은 담당 엔지니어). "
                              "합성 데이터로 만들고 검증한 1차 선별 도구.",
                  lifespan=lifespan)

    def svc(request: Request) -> Service:
        return request.app.state.svc

    def _err(e: Exception):
        if isinstance(e, ProfileError):
            raise HTTPException(422, detail={"message": "기준 프로파일 오류", "problems": e.problems})
        if isinstance(e, FileNotFoundError):
            raise HTTPException(404, detail=str(e))
        if isinstance(e, KeyError):
            raise HTTPException(404, detail=str(e.args[0]) if e.args else "없음")
        if isinstance(e, ValueError):
            raise HTTPException(422, detail=str(e))
        raise e

    # ── 분석 ──
    @app.post("/analyze", response_model=SC.AnalyzeResponse, tags=["분석"],
              summary="파일 업로드 → 이벤트 분류·판정·조치 후보")
    async def analyze(files: list[UploadFile] = File(..., description="CSV 하나 또는 COMTRADE .cfg + .dat"),
                      profile_id: str | None = Form(None),
                      meter: str | None = Form(None, description="계측점 (설비 구성의 meter)"),
                      equipment_tripped: bool = Form(False, description="장비 정지 보고"),
                      affected_groups: list[str] = Form([], description="정지 보고된 부하 그룹 (여러 번 또는 쉼표로)"),
                      breaker_tripped: bool = Form(False, description="변압기 차단기 동작"),
                      v_nominal_rms: float | None = Form(None, description="정격 상전압 실효값 [V] (없으면 설정값)"),
                      recorded_at: dt.datetime | None = Form(None, description="파일에 시각이 없을 때 기록 시작 시각"),
                      reanalyze: bool = Form(False, description="같은 파일을 이미 분석했어도 다시 분석"),
                      make_report: bool = Form(True),
                      s: Service = Depends(svc)):
        blobs, total = {}, 0
        for f in files:
            b = await f.read()
            total += len(b)
            if total > MAX_UPLOAD:
                raise HTTPException(413, detail=f"업로드가 너무 큽니다 (최대 {MAX_UPLOAD // 1024 // 1024} MB)")
            blobs[f.filename or "upload"] = b
        groups = [g.strip() for x in affected_groups for g in x.split(",") if g.strip()]
        try:
            # 분석은 CPU 를 쓰는 동기 작업 → 스레드 풀에서 돌려 그동안 다른 요청(조회 등)을 막지 않는다
            r = await run_in_threadpool(
                s.analyze, blobs, profile_id=profile_id, meter=meter or None, equipment_tripped=equipment_tripped,
                affected_groups=groups, breaker_tripped=breaker_tripped, v_nominal_rms=v_nominal_rms,
                recorded_at=recorded_at.replace(tzinfo=None) if recorded_at else None,
                reanalyze=reanalyze, make_report=make_report)
        except Exception as e:                                              # noqa: BLE001
            _err(e)
        r["reports"] = {k: os.path.relpath(v) for k, v in r.get("reports", {}).items()}
        return r

    # ── 이벤트 ──
    @app.get("/events", response_model=list[SC.EventRow], tags=["이벤트"], summary="이벤트 목록 (필터)")
    def events(start: dt.date | dt.datetime | None = None, end: dt.date | dt.datetime | None = None,
               transformer: str | None = Query(None, description='변압기. 구성에 없는 계측점은 "(구성 외)"'),
               event: SC.EventCode | None = None, cause: SC.CauseCode | None = None,
               status: SC.Status | None = None, meter: str | None = None,
               limit: int = Query(500, ge=1, le=10000), s: Service = Depends(svc)):
        return s.list_events(start=_iso(start), end=_iso(end, True), transformer=transformer, event=event,
                             cause=cause, status=status, meter=meter, limit=limit)

    @app.get("/events/{event_id}", response_model=SC.EventDetail, tags=["이벤트"],
             summary="이벤트 상세 (판정 이유, 곡선, 조치 후보, 담당자 판단, 평가 이력)")
    def event_detail(event_id: int, s: Service = Depends(svc)):
        d = s.event_detail(event_id)
        if d is None:
            raise HTTPException(404, detail=f"이벤트 {event_id} 가 없습니다")
        return d

    @app.get("/events/{event_id}/report", response_class=HTMLResponse, tags=["보고서"], summary="이벤트 HTML 보고서")
    def event_report(event_id: int, s: Service = Depends(svc)):
        if s.store.get_event(event_id) is None:
            raise HTTPException(404, detail=f"이벤트 {event_id} 가 없습니다")
        return HTMLResponse(open(s.write_event_report(event_id), encoding="utf-8").read())

    @app.patch("/events/{event_id}/mitigations", response_model=list[SC.DecisionOut], tags=["이벤트"],
               summary="조치 후보에 담당자 판단 기록 (채택/보류/해당 없음 + 메모)")
    def decisions(event_id: int, body: SC.DecisionsIn, s: Service = Depends(svc)):
        if s.store.get_event(event_id) is None:
            raise HTTPException(404, detail=f"이벤트 {event_id} 가 없습니다")
        try:
            return s.set_decisions(event_id, [i.model_dump() for i in body.items])
        except Exception as e:                                              # noqa: BLE001
            _err(e)

    @app.post("/events/reevaluate", response_model=SC.ReevaluateOut, tags=["이벤트"],
              summary="프로파일을 바꿔 2·3층(곡선·우선순위·조치)만 재평가 — 분류는 그대로")
    def reevaluate(body: SC.ReevaluateIn, s: Service = Depends(svc)):
        try:
            if body.event_ids is not None:
                return s.reevaluate(body.profile_id, event_ids=body.event_ids)
            return s.reevaluate(body.profile_id, start=_iso(body.start), end=_iso(body.end, True),
                                transformer=body.transformer)
        except Exception as e:                                              # noqa: BLE001
            _err(e)

    # ── 집계 ──
    @app.get("/summary", response_model=SC.SummaryOut, tags=["집계"],
             summary="이벤트 건수 표 (유형·원인별 건수, 총 길이, 최저 실효값, 판정 불확실, 장비 정지, 합계)")
    def summary(start: dt.date | dt.datetime | None = None, end: dt.date | dt.datetime | None = None,
                transformer: str | None = None, by: Literal["event", "cause"] = "event",
                cross: bool = Query(False, description="변압기 × 원인 교차표 함께"), s: Service = Depends(svc)):
        cols, rows = _table(s.summary(_iso(start), _iso(end, True), transformer, by))
        out = {"by": by, "filters": {"start": _iso(start), "end": _iso(end, True), "transformer": transformer},
               "columns": cols, "rows": rows}
        if cross:
            ct = s.cross(_iso(start), _iso(end, True))
            out["cross"] = {"columns": list(ct.columns),
                            "rows": [{"변압기": i, **{k: int(v) for k, v in r.items()}} for i, r in ct.iterrows()]}
        return out

    @app.get("/summary.csv", response_class=FileResponse, tags=["보고서"], summary="기간 요약 CSV")
    def summary_csv(start: dt.date | dt.datetime | None = None, end: dt.date | dt.datetime | None = None,
                    transformer: str | None = None, s: Service = Depends(svc)):
        p = s.write_period_report(_iso(start), _iso(end, True), transformer)
        return FileResponse(p, media_type="text/csv; charset=utf-8", filename=os.path.basename(p))

    @app.get("/units", response_model=list[SC.UnitOut], tags=["기준"],
             summary="변압기별 부하 그룹·우선순위·협조 메모·노출 빈도")
    def units(start: dt.date | dt.datetime | None = None, end: dt.date | dt.datetime | None = None,
              profile_id: str | None = None, s: Service = Depends(svc)):
        try:
            return s.units(_iso(start), _iso(end, True), profile_id)
        except Exception as e:                                              # noqa: BLE001
            _err(e)

    # ── 기준 ──
    @app.get("/profiles", response_model=list[SC.ProfileOut], tags=["기준"], summary="프로파일 목록과 검증 상태")
    def profiles():
        out = []
        for pid in list_profiles():
            try:
                p = load_profile(pid)
                out.append({"profile_id": pid, "status": "ok", "version": p.version, "owner": p.owner,
                            "source_note": p.source_note, "classification": p.classification.model_dump(),
                            "curves": [c.model_dump() for c in p.tolerance_curves],
                            "operation": p.operation.model_dump()})
            except Exception as e:                                          # noqa: BLE001
                out.append({"profile_id": pid, "status": str(e)})
        return out

    @app.post("/profiles/validate", response_model=SC.ProfileValidateOut, tags=["기준"],
              summary="프로파일 YAML 검증 (저장하지 않음)")
    def profiles_validate(body: SC.ProfileValidateIn):
        try:
            p = parse_profile(body.text, "요청")
            return {"ok": True, "profile_id": p.profile_id, "version": p.version}
        except ProfileError as e:
            return {"ok": False, "problems": e.problems}

    @app.get("/catalog", response_model=SC.CatalogOut, tags=["기준"], summary="조치 목록 버전·항목·출처")
    def catalog(s: Service = Depends(svc)):
        c = s.catalog
        return {"version": str(c.get("version")), "updated": str(c.get("updated", "")) or None,
                "disclaimer": c.get("disclaimer"), "note": c.get("rules", {}).get("output_note", ""),
                "rules": c.get("rules", {}), "items": c["items"], "sources": c["sources"]}

    @app.get("/health", response_model=SC.HealthOut, tags=["기준"], summary="모델·프로파일·조치 목록 로딩 상태")
    def health(s: Service = Depends(svc)):
        return s.health()

    return app


app = create_app()
