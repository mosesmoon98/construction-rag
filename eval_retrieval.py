"""
6단계 (1/2): 검색(retrieval) 평가 — LLM 없이 돌아가므로 빠르다

[이 스크립트가 답하는 질문]
  "질문을 던졌을 때, 정답이 들어있는 chunk 가 상위 k개 안에 들어오는가?"

[왜 LLM 을 안 쓰나]
  RAG 에서 답이 틀리는 원인은 두 군데다.
    ① 검색이 관련 chunk 를 못 찾았다      -> 이 스크립트가 측정
    ② 찾았는데 LLM 이 잘못 읽었다          -> eval_answer.py 가 측정
  둘을 섞어서 재면 어디를 고쳐야 할지 알 수 없다. 그래서 분리한다.
  또 검색만 재면 LLM 호출이 없어서 몇 초 만에 끝난다. 청크 크기나 k 를
  바꿔가며 수십 번 돌려야 하는 튜닝 작업에는 이게 필수다.

[정답을 어떻게 표시했나 — locator 방식]
  golden_set.jsonl 의 각 질문에는 "locators" 가 있다. 정답이 실제로 적혀 있는
  원문의 짧은 문구다. (예: "1000분의 0.5")
  이 스크립트는 전체 chunk 를 훑어서 그 문구를 포함한 chunk 를 찾아내고,
  그것을 '정답 chunk'로 삼는다.

  파일 단위("정답이 계약서에 있다")로 채점하지 않는 이유: 문서가 3개뿐이라
  k=4 면 거의 항상 맞아서 지표가 아무것도 알려주지 않는다. chunk 단위로
  채점해야 '제5조를 가져왔는지' 같은 실제 검색 품질이 드러난다.

  overlap 때문에 같은 문구가 이웃 chunk 2개에 들어있을 수 있다. 그 경우
  둘 중 하나만 검색돼도 성공으로 센다.

[지표]
  recall@k  : 정답 chunk 가 상위 k 안에 들어온 질문의 비율
              (locator 가 여러 개면 '하나라도' 기준 / '전부' 기준을 따로 낸다)
  MRR       : 정답 chunk 가 몇 번째로 나왔나. 1위=1.0, 2위=0.5, 4위=0.25
              -> recall@k 는 "들어왔냐"만 보지만 MRR 은 "얼마나 위에 있냐"를 본다.
                 나중에 reranker 를 넣으면 recall 은 그대로인데 MRR 만 오른다.

실행:
  python eval_retrieval.py                # k=4 로 평가
  python eval_retrieval.py --k 2,4,8      # 여러 k 를 한 번에 비교
  python eval_retrieval.py --failures     # 실패한 질문의 검색 결과를 자세히 출력
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from chunker import chunk_directory
from vector_store import VectorStore

GOLDEN_SET = Path("eval") / "golden_set.jsonl"
RESULTS_DIR = Path("eval") / "results"
DATA_DIR = Path("data")


# ──────────────────────────────────────────────────────────────────────
# 1. 평가셋 읽기
# ──────────────────────────────────────────────────────────────────────
def load_golden_set(path: Path) -> list[dict]:
    """jsonl(한 줄 = 질문 하나)을 읽어 리스트로."""
    if not path.exists():
        sys.exit(f"[오류] 평가셋이 없습니다: {path}")

    items: list[dict] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw or raw.startswith("//"):
            continue
        try:
            items.append(json.loads(raw))
        except json.JSONDecodeError as e:
            sys.exit(f"[오류] {path}:{lineno} JSON 파싱 실패 — {e}")
    return items


# ──────────────────────────────────────────────────────────────────────
# 2. locator -> 정답 chunk id 로 변환
# ──────────────────────────────────────────────────────────────────────
def resolve_gold_chunks(items: list[dict]) -> dict[str, list[set[str]]]:
    """각 질문의 locator 들을 '정답 chunk id 집합'의 리스트로 바꾼다.

    돌려주는 모양:
        { "Q01": [ {"sample_03_contract.txt::3"} ],          # locator 1개
          "Q14": [ {"...::4"}, {"...::0", "...::1"} ] }      # locator 2개

    locator 하나당 집합 하나. 집합 안의 chunk 중 '하나라도' 검색되면
    그 locator 는 찾은 것으로 본다(overlap 때문에 여러 개일 수 있음).
    """
    chunks = chunk_directory(DATA_DIR)
    if not chunks:
        sys.exit(f"[오류] {DATA_DIR} 에서 chunk 를 만들 수 없습니다.")

    # chunk id -> 본문
    corpus = {f"{c.source}::{c.chunk_index}": c.text for c in chunks}

    resolved: dict[str, list[set[str]]] = {}
    problems: list[str] = []

    for item in items:
        if not item.get("answerable", True):
            resolved[item["id"]] = []
            continue

        groups: list[set[str]] = []
        for loc in item.get("locators", []):
            matched = {cid for cid, text in corpus.items() if loc in text}
            if not matched:
                problems.append(
                    f"  {item['id']}: locator 가 어느 chunk 에도 없음 -> {loc!r}"
                )
            groups.append(matched)
        resolved[item["id"]] = groups

    # locator 오타는 평가 자체를 무의미하게 만들므로 여기서 멈춘다.
    if problems:
        print("[오류] locator 를 원문에서 찾지 못했습니다. 문구를 확인하세요:")
        print("\n".join(problems))
        sys.exit(1)

    print(f"[평가셋] 질문 {len(items)}개 / 색인 대상 chunk {len(corpus)}개 / locator 검증 통과")
    return resolved


# ──────────────────────────────────────────────────────────────────────
# 3. 질문 하나 채점
# ──────────────────────────────────────────────────────────────────────
@dataclass
class Scored:
    qid: str
    category: str
    question: str
    hit_ids: list[str]          # 검색된 chunk id (순위 순)
    top_similarity: float
    found_any: bool             # locator 중 하나라도 찾았나
    found_all: bool             # locator 전부 찾았나
    first_rank: int | None      # 정답 chunk 가 처음 나온 순위 (1부터), 없으면 None
    n_locators: int

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.first_rank if self.first_rank else 0.0


def score_one(item: dict, hits: list[dict], gold_groups: list[set[str]]) -> Scored:
    hit_ids = [f"{h['source']}::{h['chunk_index']}" for h in hits]
    retrieved = set(hit_ids)

    found_flags = [bool(g & retrieved) for g in gold_groups]

    # 정답 chunk 가 처음 등장한 순위 — MRR 계산용
    first_rank = None
    all_gold = set().union(*gold_groups) if gold_groups else set()
    for rank, cid in enumerate(hit_ids, start=1):
        if cid in all_gold:
            first_rank = rank
            break

    return Scored(
        qid=item["id"],
        category=item.get("category", "-"),
        question=item["question"],
        hit_ids=hit_ids,
        top_similarity=hits[0]["similarity"] if hits else 0.0,
        found_any=any(found_flags),
        found_all=bool(found_flags) and all(found_flags),
        first_rank=first_rank,
        n_locators=len(gold_groups),
    )


# ──────────────────────────────────────────────────────────────────────
# 4. 리포트
# ──────────────────────────────────────────────────────────────────────
def pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def report(k: int, scored: list[Scored], unanswerable: list[Scored], show_failures: bool) -> dict:
    n = len(scored)
    recall_any = sum(s.found_any for s in scored) / n
    recall_all = sum(s.found_all for s in scored) / n
    mrr = sum(s.reciprocal_rank for s in scored) / n

    print()
    print(f"{'=' * 62}")
    print(f"  검색 평가 결과  (k = {k})")
    print(f"{'=' * 62}")
    print(f"  recall@{k} (하나라도)  {pct(recall_any)}   "
          f"{sum(s.found_any for s in scored)}/{n} 질문")
    print(f"  recall@{k} (전부)      {pct(recall_all)}   "
          f"{sum(s.found_all for s in scored)}/{n} 질문  <- 문서간연결 질문의 실제 성적")
    print(f"  MRR                   {mrr:5.3f}   (1.000 = 항상 1위로 나옴)")

    # ── 유형별 ──────────────────────────────────────────────────────
    print()
    print(f"  {'유형':<12} {'질문수':>5} {'recall(전부)':>13} {'MRR':>7}")
    print(f"  {'-' * 42}")
    for cat in dict.fromkeys(s.category for s in scored):
        grp = [s for s in scored if s.category == cat]
        g_recall = sum(s.found_all for s in grp) / len(grp)
        g_mrr = sum(s.reciprocal_rank for s in grp) / len(grp)
        print(f"  {cat:<12} {len(grp):>5} {pct(g_recall):>13} {g_mrr:>7.3f}")

    # ── 질문별 ──────────────────────────────────────────────────────
    print()
    print(f"  {'ID':<5} {'유형':<10} {'판정':<6} {'1위순위':>7} {'top유사도':>9}  질문")
    print(f"  {'-' * 92}")
    for s in scored:
        if s.found_all:
            verdict = "통과"
        elif s.found_any:
            verdict = "부분"
        else:
            verdict = "실패"
        rank = str(s.first_rank) if s.first_rank else "-"
        q = s.question if len(s.question) <= 34 else s.question[:33] + "…"
        print(f"  {s.qid:<5} {s.category:<10} {verdict:<6} {rank:>7} "
              f"{s.top_similarity:>9.3f}  {q}")

    # ── 답 없는 질문: 유사도 분포 ───────────────────────────────────
    if unanswerable:
        ans_sim = sum(s.top_similarity for s in scored) / len(scored)
        una_sim = sum(s.top_similarity for s in unanswerable) / len(unanswerable)
        print()
        print(f"  [참고] 답이 있는 질문 top-1 평균 유사도  {ans_sim:.3f}")
        print(f"         답이 없는 질문 top-1 평균 유사도  {una_sim:.3f}")
        print(f"         차이 {ans_sim - una_sim:+.3f}  "
              f"-> 차이가 작으면 유사도 임계값만으로 '모름'을 판단할 수 없다는 뜻")

    # ── 실패 상세 ──────────────────────────────────────────────────
    failures = [s for s in scored if not s.found_all]
    if show_failures and failures:
        print()
        print(f"{'-' * 62}")
        print("  실패/부분 질문의 검색 결과")
        print(f"{'-' * 62}")
        for s in failures:
            print(f"\n  [{s.qid}] {s.question}")
            print(f"    locator {s.n_locators}개 중 "
                  f"{'일부만' if s.found_any else '전부'} 못 찾음")
            for rank, cid in enumerate(s.hit_ids, start=1):
                print(f"      {rank}위  {cid}")

    print()
    return {
        "k": k,
        "recall_any": recall_any,
        "recall_all": recall_all,
        "mrr": mrr,
        "n_answerable": n,
        "per_question": [
            {
                "id": s.qid,
                "category": s.category,
                "found_all": s.found_all,
                "found_any": s.found_any,
                "first_rank": s.first_rank,
                "top_similarity": round(s.top_similarity, 4),
            }
            for s in scored
        ],
    }


# ──────────────────────────────────────────────────────────────────────
# 5. main
# ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 검색 평가 (LLM 불필요)")
    parser.add_argument("--k", default="4",
                        help="검색 개수. 쉼표로 여러 개 비교 가능 (예: 2,4,8)")
    parser.add_argument("--failures", action="store_true",
                        help="실패한 질문의 검색 결과를 자세히 출력")
    parser.add_argument("--no-save", action="store_true",
                        help="결과 파일을 저장하지 않음")
    parser.add_argument("--golden", default=str(GOLDEN_SET),
                        help="평가셋 jsonl 경로 (holdout 세트를 돌릴 때 사용)")
    args = parser.parse_args()

    k_values = sorted({int(v) for v in args.k.split(",") if v.strip()})
    if not k_values:
        sys.exit("[오류] --k 값이 비어 있습니다.")
    max_k = max(k_values)

    items = load_golden_set(Path(args.golden))
    gold = resolve_gold_chunks(items)

    store = VectorStore()
    indexed = store.collection.count()
    if indexed == 0:
        sys.exit("[오류] 벡터 DB가 비어 있습니다. 먼저 `python step3_index.py` 를 실행하세요.")
    print(f"[벡터DB] 색인된 chunk {indexed}개")

    # 검색은 max_k 로 한 번만 하고, 작은 k 는 앞에서 잘라 쓴다.
    print(f"[검색] 질문 {len(items)}개 × top-{max_k} 검색 중...")
    searched = {item["id"]: store.search(item["question"], k=max_k) for item in items}

    runs = []
    for k in k_values:
        scored, unanswerable = [], []
        for item in items:
            hits = searched[item["id"]][:k]
            s = score_one(item, hits, gold[item["id"]])
            (scored if item.get("answerable", True) else unanswerable).append(s)
        runs.append(report(k, scored, unanswerable, args.failures))

    if len(k_values) > 1:
        print(f"{'=' * 62}")
        print("  k 비교")
        print(f"{'=' * 62}")
        print(f"  {'k':>3} {'recall(전부)':>13} {'recall(하나라도)':>17} {'MRR':>7}")
        for r in runs:
            print(f"  {r['k']:>3} {pct(r['recall_all']):>13} "
                  f"{pct(r['recall_any']):>17} {r['mrr']:>7.3f}")
        print()

    if not args.no_save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = RESULTS_DIR / f"retrieval_{stamp}.json"
        out.write_text(
            json.dumps(
                {
                    "ran_at": datetime.now().isoformat(timespec="seconds"),
                    "embedding_model": store.embedder.model_name,
                    "indexed_chunks": indexed,
                    "runs": runs,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[저장] {out}")


if __name__ == "__main__":
    main()
