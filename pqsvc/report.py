"""보고서 — 이벤트별 HTML, 기간 요약 CSV.

HTML 은 그림을 base64 로 넣은 파일 하나다 (외부 자원·스크립트를 불러오지 않는다 — 사내망 오프라인).
조치 후보는 수치마다 종류(규격값·사례값·제조사값·논문값)를 함께 적고, 출처 없는 항목은 '작성자 판단'으로 표시한다.
"""
from __future__ import annotations

import base64
import csv
import io
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from jinja2 import Environment  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

import adaptive_rule as AR  # noqa: E402

from .classify import CAUSE_KO, EVENT_KO  # noqa: E402
from .store import DECISIONS, cross_table, event_counts  # noqa: E402

_FONTS = ["Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "AppleGothic", "UnDotum"]
_have = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((f for f in _FONTS if f in _have), None)
if KFONT:
    plt.rcParams["font.family"] = KFONT
plt.rcParams["axes.unicode_minus"] = False
# 한글 글꼴이 없으면(일부 컨테이너) 그림 글자만 영어로 쓴다. HTML 본문은 항상 한국어.
L = (lambda ko, en: ko) if KFONT else (lambda ko, en: en)
STATUS_KO = {"inside": "안쪽", "outside": "바깥", "undefined": "규정 없음"}
STATE_KO = {"confirmed": "확정", "uncertain": "판정 불확실"}


def _png(fig) -> str:
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def wave_figure(wave: dict, ev: dict) -> str:
    x, fs, t0 = np.atleast_2d(wave["x"]).astype(float), wave["fs"], wave["t0_s"]
    t = t0 + np.arange(x.shape[1]) / fs
    th = ev.get("class_thresholds") or {}
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    colors = ["#2b6cb0", "#c05621", "#2f855a"]
    for i, ph in enumerate(wave["phases"]):
        ax[0].plot(t, x[i], lw=0.8, color=colors[i % 3], label=ph)
        r = AR.moving_rms(x[i], 32)
        ax[1].plot(t[16:16 + len(r)], r, lw=1.2, color=colors[i % 3], label=ph)
    for a in ax:
        a.axvspan(ev["start_s"], ev["end_s"], color="#fbd38d", alpha=0.35, lw=0)
        a.grid(alpha=0.3)
    for k, ls in (("sag_pu", "--"), ("swell_pu", "--"), ("interruption_pu", ":")):
        if k in th:
            ax[1].axhline(th[k], color="#718096", ls=ls, lw=0.9)
    ax[0].set_ylabel(L("순시값 (pu)", "Instantaneous (pu)"))
    ax[1].set_ylabel(L("반주기 실효값 (pu)", "Half-cycle RMS (pu)"))
    ax[1].set_xlabel(L("기록 시작부터 시각 (s)", "Time from record start (s)"))
    ax[0].legend(loc="upper right", fontsize=8, ncol=3)
    ax[0].set_title(L("파형과 실효값 — 노란 띠가 이벤트 구간", "Waveform and RMS — shaded = event"))
    return _png(fig)


def curve_figure(prof, curve_name: str | None, ev: dict) -> str | None:
    if prof is None or not curve_name:
        return None
    c = prof.curve(curve_name)
    if c is None or ev["event"] not in c.applies_to:
        return None
    lo, hi = c.undefined_outside
    xs, ys = [], []
    pts = [p for p in c.points if p[0] <= hi]
    for i, (d, v) in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else hi
        xs += [max(d, lo), nxt]; ys += [v, v]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(xs, ys, color="#2d3748", lw=1.6, label=c.name)
    ax.fill_between(xs, ys, 1.05, color="#c6f6d5", alpha=0.5, step=None)
    d, r = ev["duration_s"], ev["retained_pu"]
    ax.scatter([d], [r], s=60, color="#c53030", zorder=5, label=L("이 이벤트", "this event"))
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))      # mathtext 10^-1 대신 숫자로
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(lo, d) * 0.5, max(hi, d) * 2)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(L("지속시간 (s, 로그)", "Duration (s, log)"))
    ax.set_ylabel(L("잔존전압 (pu)", "Retained voltage (pu)"))
    ax.set_title(L("허용 곡선 위치 — 초록 영역이 곡선 안쪽", "Tolerance curve — green = inside"))
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    return _png(fig)


TEMPLATE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>이벤트 #{{ e.id }} — {{ e.event_ko }}</title>
<style>
body{font-family:"Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1a202c;line-height:1.55}
h1{font-size:1.45rem;margin-bottom:4px} h2{font-size:1.1rem;border-bottom:1px solid #cbd5e0;padding-bottom:4px;margin-top:28px}
table{border-collapse:collapse;width:100%;font-size:.92rem;margin:8px 0} th,td{border:1px solid #e2e8f0;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f7fafc;width:22%} .muted{color:#718096;font-size:.88rem} .tag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:.82rem;margin-right:4px}
.ok{background:#c6f6d5}.warn{background:#fefcbf}.bad{background:#fed7d7}.kind{background:#e2e8f0}.case{background:#feebc8}.author{background:#e9d8fd}
.note{border-left:4px solid #dd6b20;background:#fffaf0;padding:8px 12px;font-weight:600}
img{max-width:100%} .cand{border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;margin:10px 0}
.cand h3{font-size:1rem;margin:0 0 4px} ul{margin:4px 0 4px 20px;padding:0}
</style></head><body>
<h1>이벤트 #{{ e.id }} — {{ e.event_ko }}{% if e.cause_ko %} · {{ e.cause_ko }}{% endif %}</h1>
<div class="muted">{{ e.occurred_at }} · 계측점 {{ e.meter or "—" }} · 변압기 {{ u.transformer or "구성 외" }} ·
파일 {{ f.name }} (sha256 {{ f.sha256[:12] }}…)</div>

<h2>판정</h2>
<table>
<tr><th>판정 상태</th><td><span class="tag {{ 'ok' if e.status == 'confirmed' else 'warn' }}">{{ state_ko[e.status] }}</span>
{% for r in e.reasons %}<div>· {{ r }}</div>{% endfor %}</td></tr>
<tr><th>단상 이벤트</th><td>{{ e.event_ko }} — 규칙: {{ ev_ko.get(e.event_rule, e.event_rule) }} ({{ e.event_rule_reason }}),
RF: {{ ev_ko.get(e.event_rf, e.event_rf) }} (확률 {{ '%.2f'|format(e.event_rf_proba) }})</td></tr>
<tr><th>3상 원인</th><td>{% if e.cause %}{{ e.cause_ko }} — 규칙: {{ c_ko.get(e.cause_rule, e.cause_rule) }}, RF: {{ c_ko.get(e.cause_rf, e.cause_rf) }}
(확률 {{ '%.2f'|format(e.cause_rf_proba) }})<ul>{% for p in e.cause_rule_path %}<li>{{ p }}</li>{% endfor %}</ul>
{% else %}판정 안 함 (단상 기록 또는 20주기 미만){% endif %}</td></tr>
<tr><th>구간</th><td>{{ '%.3f'|format(e.start_s) }}–{{ '%.3f'|format(e.end_s) }} s (지속 {{ '%.1f'|format(e.duration_s*1000) }} ms),
최저 실효값 {{ '%.3f'|format(e.retained_pu) }} pu, 최고 {{ '%.3f'|format(e.max_pu) }} pu, 가장 크게 벗어난 상 {{ e.phase }}</td></tr>
<tr><th>계측</th><td>계측 SNR {{ '%.1f'|format(e.snr_db) }} dB, 잡음 보호대 {{ '%.3f'|format(e.guard_pu) }}</td></tr>
{% if e.notes %}<tr><th>참고</th><td>{% for n in e.notes %}<div>· {{ n }}</div>{% endfor %}</td></tr>{% endif %}
</table>
{% if wave_png %}<img src="data:image/png;base64,{{ wave_png }}" alt="파형과 실효값">{% else %}
<p class="muted">파형 그림 없음 — 원시 파형은 기본 저장하지 않습니다 (PQ_STORE_WAVEFORMS=1 이면 이벤트 구간 저장).</p>{% endif %}

<h2>기준 프로파일 평가 — {{ ev.profile.profile_id }} {{ ev.profile.version }}</h2>
{% for w in warnings %}<p class="note">{{ w }}</p>{% endfor %}
<table>
<tr><th>대표 곡선</th><td>{{ pc.name or "—" }} — {{ status_ko.get(pc.status, pc.status) }}
{% if pc.margin_pu is not none %} (여유 {{ '%+.3f'|format(pc.margin_pu) }} pu, 곡선 {{ pc.curve_pu }} pu){% endif %}
<div class="muted">{{ pc.reason }}</div></td></tr>
{% for c in ev.curves %}<tr><th>{{ c.curve }}</th><td><span class="tag {{ 'ok' if c.status=='inside' else ('bad' if c.status=='outside' else 'kind') }}">{{ status_ko.get(c.status) }}</span>
{{ c.reason }}<div class="muted">{{ c.source }}</div></td></tr>{% endfor %}
<tr><th>경보 등급</th><td>{{ ev.alarm or "—" }}</td></tr>
<tr><th>설비 단위</th><td>변압기 {{ u.transformer or "구성 외" }} / 차단기 {{ u.breaker or "—" }} / 영향 그룹 우선순위 {{ u.priority or "—" }}
<div class="muted">{{ u.priority_basis }}</div>
정지 보고 그룹: {{ ev.inputs.affected_groups|join(", ") or "없음" }} · 장비 정지 {{ "예" if ev.inputs.equipment_tripped else "아니오" }}
· 차단기 동작 {{ "예" if ev.inputs.breaker_tripped else "아니오" }}</td></tr>
<tr><th>보호 협조 (담당자 입력)</th><td>계전기 여자돌입 억제: {{ u.relay_inrush_restraint }}<br>{{ u.coordination_note or "—" }}
<div class="muted">도구는 보호 협조를 계산하지 않습니다. 담당자가 적은 내용을 그대로 보여 줍니다.</div></td></tr>
<tr><th>반복</th><td>{{ ev.repeat.scope or "—" }} 에서 같은 원인 {{ ev.repeat.count }}건 (최근 {{ ev.repeat.window_days }}일, 이 이벤트 포함)</td></tr>
</table>
{% if curve_png %}<img src="data:image/png;base64,{{ curve_png }}" alt="허용 곡선 위치">{% endif %}

<h2>조치 후보</h2>
<p class="note">{{ m.note }}</p>
<div class="muted">조치 목록 v{{ m.catalog_version }}{% if m.basis %} · 조정 근거: {{ m.basis|join(" / ") }}{% endif %}</div>
{% for c in m.candidates %}<div class="cand">
<h3>{{ c.id }} · {{ c.title }} <span class="tag kind">단계 {{ c.level }} {{ c.level_ko }}</span>
{% if c.author_judgment %}<span class="tag author">작성자 판단</span>{% endif %}
{% if dec.get(c.id) and dec[c.id].decision %}<span class="tag ok">담당자: {{ dec_ko[dec[c.id].decision] }}</span>{% endif %}</h3>
<div>{{ c.summary }}</div>
{% if c['values'] %}<ul>{% for v in c['values'] %}<li>{{ v.text }} <span class="tag {{ 'case' if v.kind == 'case' else 'kind' }}">{{ v.kind_ko }}</span>
<span class="muted">{{ v.source }} — {{ v.kind_hint }}</span></li>{% endfor %}</ul>{% endif %}
{% if c.site_checks %}<div class="muted">현장 확인</div><ul>{% for s in c.site_checks %}<li>{{ s }}</li>{% endfor %}</ul>{% endif %}
<div class="muted">근거: {{ c.sources|join(", ") if c.sources else "출처 없음 (작성자 판단)" }}</div>
{% if dec.get(c.id) and dec[c.id].memo %}<div>메모: {{ dec[c.id].memo }} ({{ dec[c.id].decided_by or "" }} {{ dec[c.id].decided_at or "" }})</div>{% endif %}
</div>{% else %}<p>후보 없음</p>{% endfor %}

<h2>출처</h2>
<table>{% for sid, s in m.sources.items() %}<tr><th>{{ sid }}</th><td>{{ s.title }}{% if s.authors %} — {{ s.authors }}{% endif %}
<div class="muted">{{ s.publisher or "" }}{% if s.year %}, {{ s.year }}{% endif %} · {{ s.kind }}{% if s.url %} · {{ s.url }}{% endif %}</div></td></tr>{% endfor %}</table>

<p class="muted">모델 {{ d.model_version }} · 프로파일 {{ ev.profile.profile_id }} {{ ev.profile.version }} · 조치 목록 v{{ m.catalog_version }} ·
평가 {{ d.evaluation_meta.created_at }}<br>합성 파형으로 만들고 검증한 1차 선별 도구입니다. 진단이 아니며 최종 판단은 담당 엔지니어가 합니다.</p>
</body></html>"""

_env = Environment(autoescape=True)
_tpl = _env.from_string(TEMPLATE)


def event_html(d: dict, wave: dict | None, prof, catalog: dict) -> str:
    e, ev = d["event"], d["evaluation"]
    wave_png = wave_figure(wave, e) if wave is not None else None
    curve_png = curve_figure(prof, ev["primary_curve"]["name"], e)
    return _tpl.render(d=d, e=e, f=d["file"], ev=ev, u=ev["unit"], pc=ev["primary_curve"], m=ev["mitigation"],
                       warnings=d["evaluation_meta"].get("warnings") or [],
                       dec={x["candidate_id"]: x for x in d["decisions"]}, dec_ko=DECISIONS,
                       wave_png=wave_png, curve_png=curve_png, status_ko=STATUS_KO, state_ko=STATE_KO,
                       ev_ko=EVENT_KO, c_ko=CAUSE_KO)


def period_csv(events: list[dict], transformers: list[str], path: str, header: dict | None = None):
    """기간 요약 CSV — 변압기 계통별·유형별 / 원인별 건수, 변압기 × 원인 교차표, 반복 원인 상위."""
    trs = ["전체"] + list(transformers) + (["(구성 외)"] if any(not e.get("transformer") for e in events) else [])
    with open(path, "w", newline="", encoding="utf-8-sig") as f:          # Excel 에서 한글이 깨지지 않게 BOM
        w = csv.writer(f)
        for k, v in (header or {}).items():
            w.writerow([k, v])
        w.writerow([])
        cols = ["건수", "총 길이 (ms)", "최저 실효값 (pu)", "판정 불확실", "장비 정지"]
        w.writerow(["구분", "변압기", "항목"] + cols)
        for tr in trs:
            g = events if tr == "전체" else [e for e in events if (e.get("transformer") or "(구성 외)") == tr]
            for by, name in (("event", "유형"), ("cause", "원인")):
                t = event_counts(g, by)
                for _, r in t.iterrows():
                    w.writerow([name, tr, r.iloc[0]] + [("" if (isinstance(r[c], float) and np.isnan(r[c]))
                                                          else (round(r[c], 3) if isinstance(r[c], float) else r[c]))
                                                         for c in cols])
        w.writerow([])
        w.writerow(["변압기 × 원인 교차표 (건수)"])
        ct = cross_table(events, list(transformers))
        w.writerow(["변압기"] + list(ct.columns))
        for idx, r in ct.iterrows():
            w.writerow([idx] + [int(v) for v in r.values])
        w.writerow([])
        w.writerow(["반복 원인 상위 (변압기 계통·원인별 건수 내림차순)"])
        w.writerow(["순위", "변압기", "원인", "건수", "처음", "마지막"])
        groups = {}
        for e in events:
            key = (e.get("transformer") or "(구성 외)", CAUSE_KO.get(e.get("cause")) if e.get("cause") else EVENT_KO[e["event"]] + " (원인 미판정)")
            groups.setdefault(key, []).append(e["occurred_at"])
        top = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:10]
        for i, ((tr, c), ts) in enumerate(top, 1):
            w.writerow([i, tr, c, len(ts), min(ts), max(ts)])
