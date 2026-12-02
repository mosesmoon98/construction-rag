"""
6단계 (2/2): 답변(generation) 평가 — LLM 을 호출하므로 느리다

[이 스크립트가 답하는 질문]
  "검색된 근거를 주면, LLM 이 정답을 제대로 뽑아내는가?"
  "문서에 답이 없을 때, 지어내지 않고 모른다고 하는가?"

[eval_retrieval.py 와의 관계]
  검색 평가는 "정답 chunk 를 찾았는지"만 본다. 이 스크립트는 그 위에서
  "찾은 근거로 올바른 답을 만들었는지"를 본다. 두 결과를 교차시키면
  실패 원인을 검색 탓과 생성 탓으로 나눌 수 있다. 그 교차표가 이 평가의 핵심이다.

      검색 성공 + 답 통과  -> 정상
      검색 성공 + 답 실패  -> 생성 실패. 모델이나 프롬프트를 고쳐야 함
      검색 실패 + 답 실패  -> 검색 실패. 청킹·k·검색 방식을 고쳐야 함
      검색 실패 + 답 통과  -> 운. 근거 없이 맞춘 것이므로 의심해야 한다

[판정 규칙은 scoring.py 에 있다]
  답할 수 있는 질문 : 정답 / 오답 / 과도거절 / 날조
  답이 없는 질문     : 거절성공 / 흐린거절 / 환각 / 날조
  통과로 세는 것은 '정답'과 '거절성공'뿐이다.
  왜 이렇게 나눴는지, 이전 채점기가 왜 틀렸는지는 scoring.py 의 설명 참고.

[재현성 — 기본값이 temperature 0 + seed 42 인 이유]
  temperature 가 0 이 아니면 같은 질문에 매번 다른 답이 나온다. 그러면
  "정답률이 87.5% -> 93.8% 로 올랐다"가 실제 개선인지 실행마다 생기는 잡음인지
  구분할 수 없다 (실제로 변동폭이 최대 26.7%p 였다). 그래서 이 스크립트는
  `.env` 의 LLM_TEMPERATURE 와 무관하게 temperature=0, seed=42 로 돌린다.
  챗봇 실사용 설정(0.2)과는 다르다 — 평가는 재현성이, 실사용은 자연스러움이
  중요하기 때문이다. `--repeat` 로 변동폭을 직접 확인할 수 있다.

실행 (먼저 Ollama 가 실행 중이어야 함):
  python eval_answer.py                            # 전체 문항
  python eval_answer.py --limit 5                  # 앞 5문항만 빠르게
  python eval_answer.py --k 8                      # 검색 개수를 바꿔서
  python eval_answer.py --show                     # 답변 전문도 출력
  python eval_answer.py --golden eval/holdout.jsonl
  python eval_answer.py --repeat 3                 # 변동폭 측정
  python eval_answer.py --label qwen2.5-3b         # 결과 파일에 메모 남기기
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from eval_retrieval import GOLDEN_SET, RESULTS_DIR, load_golden_set, resolve_gold_chunks
from rag import RagPipeline
from scoring import judge


@dataclass
class Row:
    qid: str
    category: str
    question: str
    answerable: bool
    answer: str
    elapsed: float
    retrieval_ok: bool              # 정답 chunk 를 전부 가져왔나
    verdict: str
    ok: bool
    refused: bool
    canonical: bool
    fabricated: list[str] = field(default_factory=list)
    grounded: list[str] = field(default_factory=list)
    missing: list[list[str]] = field(default_factory=list)
    route: str = ""                 # 라우팅 사용 시 어느 경로로 답했는지


def run_once(pipeline: RagPipeline, items: list[dict], gold: dict) -> list[Row]:
    """평가셋 전체를 한 바퀴 돌려 채점 결과를 돌려준다."""
    rows: list[Row] = []
    for i, item in enumerate(items, start=1):
        qid = item["id"]
        print(f"  ({i}/{len(items)}) {qid} {item['question'][:36]}", end="", flush=True)

        started = time.perf_counter()
        try:
            result = pipeline.ask(item["question"])
        except RuntimeError as e:
            sys.exit(f"\n[중단] LLM 호출 실패\n{e}")
        elapsed = time.perf_counter() - started

        answer = result.answer.strip()

        # 검색이 정답 chunk 를 전부 가져왔는지 (교차 분석용)
        retrieved = {f"{h['source']}::{h['chunk_index']}" for h in result.sources}
        groups = gold[qid]
        retrieval_ok = bool(groups) and all(bool(g & retrieved) for g in groups)

        v = judge(
            answer=answer,
            question=item["question"],
            answerable=item.get("answerable", True),
            answer_keys=item.get("answer_keys", []),
            source_texts=[h["text"] for h in result.sources],
        )

        rows.append(
            Row(
                route=getattr(result, "route", ""),
                qid=qid,
                category=item.get("category", "-"),
                question=item["question"],
                answerable=item.get("answerable", True),
                answer=answer,
                elapsed=elapsed,
                retrieval_ok=retrieval_ok,
                verdict=v["verdict"],
                ok=v["ok"],
                refused=v["refused"],
                canonical=v["canonical"],
                fabricated=v["fabricated"],
                grounded=v["grounded"],
                missing=v["missing"],
            )
        )
        print(f"  -> {v['verdict']}  ({elapsed:.1f}s)")
    return rows


def summarize(rows: list[Row]) -> dict:
    """핵심 지표만 뽑는다 (반복 실행·모델 비교용)."""
    ans = [r for r in rows if r.answerable]
    una = [r for r in rows if not r.answerable]
    ref = [r for r in rows if r.refused]
    n = len(rows)

    def share(count, total):
        return (count / total) if total else None

    return {
        "accuracy": share(sum(r.verdict == "정답" for r in ans), len(ans)),
        "over_refusal": share(sum(r.verdict == "과도거절" for r in ans), len(ans)),
        "abstention": share(sum(r.verdict == "거절성공" for r in una), len(una)),
        "vague_refusal": share(sum(r.verdict == "흐린거절" for r in una), len(una)),
        "hallucination": share(sum(r.verdict == "환각" for r in una), len(una)),
        "refusal_failure": share(
            sum(r.verdict in ("흐린거절", "환각", "날조") for r in una), len(una)),
        "fabrication": share(sum(r.verdict == "날조" for r in rows), n),
        "canonical": share(sum(r.canonical for r in ref), len(ref)),
        "overall_pass": share(sum(r.ok for r in rows), n),
    }


METRIC_LABELS = {
    "accuracy": "정답률",
    "over_refusal": "과도한 거절률",
    "abstention": "거절 정확도",
    "vague_refusal": "흐린 거절률",
    "hallucination": "환각률",
    "refusal_failure": "거절 실패율",
    "fabrication": "날조율",
    "canonical": "지시 준수율",
    "overall_pass": "전체 통과율",
}


def pct(x: float | None) -> str:
    return "   -  " if x is None else f"{x * 100:5.1f}%"


def detailed_report(rows: list[Row], model: str, k: int, show: bool) -> dict:
    ans = [r for r in rows if r.answerable]
    una = [r for r in rows if not r.answerable]
    s = summarize(rows)

    print()
    print("=" * 70)
    print(f"  답변 평가 결과  (k={k}, 모델 {model}, 문항 {len(rows)}개)")
    print("=" * 70)

    def line(key, count, total, note=""):
        print(f"  {METRIC_LABELS[key]:<14}{pct(s[key])}   {count}/{total}   {note}")

    if ans:
        line("accuracy", sum(r.verdict == "정답" for r in ans), len(ans))
        line("over_refusal", sum(r.verdict == "과도거절" for r in ans), len(ans),
             "<- 답이 있는데 모른다고 함")
    if una:
        print()
        line("abstention", sum(r.verdict == "거절성공" for r in una), len(una),
             "<- 모른다고만 말함 (바람직)")
        line("vague_refusal", sum(r.verdict == "흐린거절" for r in una), len(una),
             "<- 모른다고는 했지만 다른 내용도 제시")
        line("hallucination", sum(r.verdict == "환각" for r in una), len(una),
             "<- 모른다고 하지 않고 답해버림")
        line("refusal_failure",
             sum(r.verdict in ("흐린거절", "환각", "날조") for r in una), len(una),
             "<- 위 셋의 합. 사용자가 오해할 수 있는 비율")
    print()
    line("fabrication", sum(r.verdict == "날조" for r in rows), len(rows),
         "<- 자료에도 질문에도 없는 값 (전체 기준)")
    ref = [r for r in rows if r.refused]
    line("canonical", sum(r.canonical for r in ref), len(ref),
         "<- 거절한 답변 중 지시한 문장 형식")
    print()
    line("overall_pass", sum(r.ok for r in rows), len(rows),
         "<- 정답 + 거절성공. 한 숫자로 보는 성적")

    print(f"\n  문항당 평균 시간  {sum(r.elapsed for r in rows) / len(rows):.1f}초")

    if any(r.route for r in rows):
        print()
        print("  [라우팅] 경로별 결과")
        print(f"  {'-' * 64}")
        names = {
            "primary": "기본 모델이 답함",
            "escalated": "큰 모델로 승격 (답 채택)",
            "escalation-rejected": "승격했으나 기각 (거절 유지)",
        }
        for key, label in names.items():
            grp = [r for r in rows if r.route == key]
            if not grp:
                continue
            print(f"  {label:<26} {len(grp):>2}건  통과 "
                  f"{pct(sum(r.ok for r in grp) / len(grp))}")
            print(f"      {', '.join(r.qid for r in grp)}")

    # ── 유형별 ────────────────────────────────────────────────────
    print()
    print(f"  {'유형':<12} {'문항':>4} {'통과':>7}   판정 분포")
    print(f"  {'-' * 64}")
    for cat in dict.fromkeys(r.category for r in rows):
        grp = [r for r in rows if r.category == cat]
        dist: dict[str, int] = {}
        for r in grp:
            dist[r.verdict] = dist.get(r.verdict, 0) + 1
        label = " · ".join(f"{v} {c}" for v, c in sorted(dist.items(), key=lambda x: -x[1]))
        print(f"  {cat:<12} {len(grp):>4} "
              f"{pct(sum(r.ok for r in grp) / len(grp)):>7}   {label}")

    # ── 교차 분석 ─────────────────────────────────────────────────
    if ans:
        print()
        print("  [교차 분석] 답이 있는 문항의 실패 원인 분리")
        print(f"  {'-' * 64}")
        buckets = [
            ("검색 성공 + 통과", [r for r in ans if r.retrieval_ok and r.ok], "정상"),
            ("검색 성공 + 실패", [r for r in ans if r.retrieval_ok and not r.ok],
             "생성 실패 -> 모델·프롬프트"),
            ("검색 실패 + 실패", [r for r in ans if not r.retrieval_ok and not r.ok],
             "검색 실패 -> 청킹·k·검색방식"),
            ("검색 실패 + 통과", [r for r in ans if not r.retrieval_ok and r.ok],
             "근거 없이 맞춤 -> 의심 대상"),
        ]
        for label, group, diag in buckets:
            ids = ", ".join(r.qid for r in group) or "-"
            print(f"  {label}  {len(group):>2}건   {diag}")
            print(f"      {ids}")

    # ── 문항별 ────────────────────────────────────────────────────
    print()
    print(f"  {'ID':<5} {'유형':<10} {'판정':<8} {'검색':<5} 질문")
    print(f"  {'-' * 78}")
    for r in rows:
        ret = "O" if r.retrieval_ok else ("-" if not r.answerable else "X")
        q = r.question if len(r.question) <= 30 else r.question[:29] + "…"
        print(f"  {r.qid:<5} {r.category:<10} {r.verdict:<8} {ret:<5} {q}")

    # ── 실패 상세 ─────────────────────────────────────────────────
    failures = [r for r in rows if not r.ok]
    if failures:
        print()
        print("-" * 70)
        print(f"  실패한 문항 {len(failures)}개")
        print("-" * 70)
        for r in failures:
            if not r.answerable:
                ret = "해당없음"
            else:
                ret = "정답 chunk 확보" if r.retrieval_ok else "정답 chunk 누락"
            print(f"\n  [{r.qid}] {r.question}")
            print(f"    판정: {r.verdict}   검색: {ret}")
            if r.fabricated:
                print(f"    자료에 없는 값: {', '.join(r.fabricated)}")
            if r.missing:
                need = " / ".join("(" + " 또는 ".join(g) + ")" for g in r.missing)
                print(f"    빠진 채점 키: {need}")
            print(f"    답변: {' '.join(r.answer.split())[:260]}")

    if show:
        print()
        print("-" * 70)
        print("  전체 답변")
        print("-" * 70)
        for r in rows:
            print(f"\n  [{r.qid}] ({r.verdict}) {r.question}")
            print(f"  {' '.join(r.answer.split())}")

    print()
    return s


def variance_report(runs: list[list[Row]], model: str, temperature: float,
                    seed: int | None) -> dict:
    """같은 조건으로 여러 번 돌린 결과의 변동폭.

    temperature 가 0 이 아니면 같은 질문에도 매번 다른 답이 나온다. 그러면
    '정답률이 올랐다'가 실제 개선인지 잡음인지 구분할 수 없다. 개선을 측정하려면
    먼저 잡음의 크기를 알아야 한다.
    """
    summaries = [summarize(rows) for rows in runs]
    n = len(runs)

    print()
    print("=" * 70)
    print(f"  변동폭 측정  ({n}회 반복, 모델 {model}, temperature {temperature}, "
          f"seed {seed if seed is not None else '고정 안 함'})")
    print("=" * 70)
    print("  " + f"{'지표':<14}" + "".join(f"{f'{i}회':>9}" for i in range(1, n + 1))
          + f"{'변동폭':>9}")
    print("  " + "-" * (14 + 9 * n + 9))

    spreads = {}
    for key, label in METRIC_LABELS.items():
        vals = [s[key] for s in summaries]
        if any(v is None for v in vals):
            continue
        spread = max(vals) - min(vals)
        spreads[key] = spread
        cells = "".join(f"{v * 100:8.1f}%" for v in vals)
        print(f"  {label:<14}{cells}{spread * 100:8.1f}%")

    print()
    verdicts: dict[str, list[str]] = {}
    for rows in runs:
        for r in rows:
            verdicts.setdefault(r.qid, []).append(r.verdict)
    unstable = {q: v for q, v in verdicts.items() if len(set(v)) > 1}

    if unstable:
        print(f"  판정이 흔들린 문항 {len(unstable)}개 — 이 문항들의 결과는 신뢰할 수 없다")
        print("  " + "-" * 58)
        for qid, vs in unstable.items():
            print(f"    {qid}  {' / '.join(vs)}")
    else:
        print("  판정이 흔들린 문항 없음 — 이 조건은 재현된다.")
        print("  (앞으로 이 조건에서 지표가 움직이면 실제 변화로 해석할 수 있다)")

    worst = max(spreads.values()) if spreads else 0.0
    print()
    if worst == 0:
        print("  => 변동폭 0%. 이 조건을 평가 기준으로 쓸 수 있다.")
    else:
        print(f"  => 최대 변동폭 {worst * 100:.1f}%. 이보다 작은 차이는 개선으로 "
              f"해석하면 안 된다.")
    print()

    return {"repeat": n, "per_run": summaries, "spreads": spreads,
            "unstable_questions": unstable}


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 답변 평가 (Ollama 또는 Claude 필요)")
    parser.add_argument("--k", type=int, default=4, help="질문당 검색할 chunk 개수")
    parser.add_argument("--limit", type=int, default=0, help="앞 N문항만 평가 (0=전체)")
    parser.add_argument("--show", action="store_true", help="실제 답변 전문도 출력")
    parser.add_argument("--no-save", action="store_true", help="결과 파일 저장 안 함")
    # 평가는 재현 가능해야 한다. 재현되지 않으면 '개선'과 '잡음'을 구분할 수 없다.
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="LLM 무작위성 (기본 0 = 재현 가능)")
    parser.add_argument("--seed", type=int, default=42,
                        help="난수 고정값. -1 이면 고정하지 않음 (Ollama 전용)")
    parser.add_argument("--repeat", type=int, default=1,
                        help="같은 조건으로 N회 반복해 변동폭 측정")
    # 관측된 실패를 보고 고친 뒤 '같은' 평가셋으로 재면 그 평가셋에만 맞춰진
    # 개선일 수 있다(train/test leakage). 일반화는 holdout 으로 확인한다.
    parser.add_argument("--golden", default=str(GOLDEN_SET),
                        help="평가셋 jsonl 경로 (holdout 세트를 돌릴 때 사용)")
    parser.add_argument("--label", default="",
                        help="결과 파일에 남길 메모 (예: 모델 비교용 이름)")
    # 같은 평가셋을 여러 모델로 돌려 비교하기 위한 옵션.
    # .env 를 고치지 않아야 비교 작업이 번거롭지 않다.
    parser.add_argument("--model", default=None,
                        help="LLM 모델 이름 (.env 의 OLLAMA_MODEL 보다 우선)")
    # 7단계 두 모델 라우팅. 기본 모델로 먼저 답하고, 판단·비교형 질문에서
    # 거절했을 때만 큰 모델로 승격한다. 자세한 설계는 router.py 참고.
    parser.add_argument("--route", action="store_true",
                        help="두 모델 라우팅 사용 (router.py)")
    parser.add_argument("--primary", default="qwen2.5:3b", help="라우팅 기본 모델")
    parser.add_argument("--escalate-to", default="llama3.1:8b", help="라우팅 승격 모델")
    args = parser.parse_args()

    seed = None if args.seed is not None and args.seed < 0 else args.seed

    items = load_golden_set(Path(args.golden))
    gold = resolve_gold_chunks(items)
    if args.limit:
        items = items[: args.limit]

    if args.route:
        from router import RoutedPipeline
        pipeline = RoutedPipeline(
            primary_model=args.primary, escalation_model=args.escalate_to,
            k=args.k, temperature=args.temperature, seed=seed,
        )
        print(f"[LLM] 라우팅 / {pipeline.route_label}")
    else:
        pipeline = RagPipeline(k=args.k, temperature=args.temperature, seed=seed,
                               model=args.model)
        print(f"[LLM] {type(pipeline.llm).__name__} / 모델 {pipeline.llm.model}")
    print(f"[설정] k={args.k}  temperature={args.temperature}  "
          f"seed={seed if seed is not None else '고정 안 함'}")
    print(f"[평가셋] {args.golden}")
    print(f"[평가] 문항 {len(items)}개 × {args.repeat}회\n")

    runs: list[list[Row]] = []
    for attempt in range(1, args.repeat + 1):
        if args.repeat > 1:
            print(f"  --- {attempt}/{args.repeat}회 ---")
        runs.append(run_once(pipeline, items, gold))

    meta = {
        "ran_at": datetime.now().isoformat(timespec="seconds"),
        "label": args.label,
        "provider": type(pipeline.llm).__name__,
        "model": getattr(pipeline, "route_label", None) or pipeline.llm.model,
        "routed": bool(args.route),
        "k": args.k,
        "temperature": args.temperature,
        "seed": seed,
        "golden_set": args.golden,
        "n_items": len(items),
    }

    if args.repeat > 1:
        var = variance_report(runs, pipeline.llm.model, args.temperature, seed)
        payload = {**meta, **var}
        name = "variance"
    else:
        s = detailed_report(runs[0], pipeline.llm.model, args.k, args.show)
        payload = {
            **meta,
            "summary": s,
            "rows": [
                {
                    "id": r.qid, "category": r.category, "answerable": r.answerable,
                    "verdict": r.verdict, "ok": r.ok, "retrieval_ok": r.retrieval_ok,
                    "refused": r.refused, "canonical": r.canonical,
                    "fabricated": r.fabricated, "route": r.route,
                    "elapsed_sec": round(r.elapsed, 2), "answer": r.answer,
                }
                for r in runs[0]
            ],
        }
        name = "answer"

    if not args.no_save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"_{args.label.replace(':', '-').replace('/', '-')}" if args.label else ""
        out = RESULTS_DIR / f"{name}{tag}_{stamp}.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[저장] {out}")


if __name__ == "__main__":
    main()
