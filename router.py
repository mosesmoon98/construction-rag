"""
7단계: 두 모델 라우팅 — 질문 유형에 따라 다른 모델을 쓴다

[왜 필요한가 — 6단계 측정 결과]
  같은 평가셋(40문항, k=8, temperature 0 + seed 42)에서 유형별 통과율:

      유형          문항   llama3.2   qwen2.5:3b   llama3.1:8b
      단일사실         8      100%         75%         100%
      함정           5      100%         80%         100%
      문서간연결        7       29%         14%          71%
      답없음         20       30%         85%          40%
      환각률          -       35%         10%          30%

  두 능력이 서로 다른 축이고, **어느 모델도 둘 다 잘하지 못한다.**
    qwen2.5:3b  : 모른다고 말하는 건 잘한다(거절 정확도 85%). 그런데 문서 두 개를
                  합치는 추론을 못 하고(14%), 그 대가로 과도한 거절률이 45% 다.
    llama3.1:8b : 문서 간 추론은 이 모델만 풀었다(71%). 대신 환각률 30% 다.
  유형별 최고치를 합치면 통과율 83% 가 되는데 단일 모델 최고는 67% 였다.
  그래서 둘을 조합하는 문제다.

[왜 '거절하면 무조건 큰 모델로' 가 아닌가 — 설계에서 버린 안]
  qwen 은 답없음 20문항 중 17개를 올바르게 거절한다. 거절을 전부 8b 로 넘기면
  그 17개도 넘어가고, 8b 의 거절 정확도는 40% 라서 거기서 10개쯤 환각이 난다.
  **qwen 을 쓴 이유 자체가 사라진다.** 그래서 넘기는 조건을 좁혀야 한다.

[그래서 3단계로 한다]
  1. 기본 모델(qwen)에게 먼저 묻는다.
  2. 거절하지 않았으면 그 답을 쓴다. (단일사실·함정은 여기서 끝난다)
  3. 거절했을 때만, 아래 두 관문을 통과하는 경우에 한해 큰 모델에게 다시 묻는다.
       관문 A — 질문이 '판단·비교'를 요구하는 형태인가 (아래 CROSS_DOC_CUES)
                단순 조회형 질문("~는 얼마인가")은 넘기지 않는다. 그런 질문에서
                기본 모델이 거절했다면 대개 정말 문서에 없기 때문이다.
       관문 B — 큰 모델의 답이 '근거에 있는 값'만 쓰는가 (날조 검사)
                답변의 숫자·고유명사가 검색된 자료에도 질문에도 없으면 버리고
                기본 모델의 거절을 유지한다. 코드로 하는 결정론적 검사라서
                모델의 협조가 필요 없다.

[한계]
  관문 A 가 규칙 기반이다. 문서간연결 7문항 중 Q32 는 조회형으로 쓰여 있어
  넘어가지 않는다. 반대로 답없음 중 "~할 수 있는가" 형태 2문항은 넘어간다.
  관문 B 가 그중 날조는 걸러주지만, 자료에 있는 값으로 엉뚱하게 답하는 경우는
  통과한다. 더 정확한 분류가 필요하면 LLM 분류기를 쓸 수 있지만, 호출이
  한 번 더 늘고 그 분류기 자체가 틀릴 수 있어서 규칙으로 시작했다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag import RagPipeline
from scoring import classify_values, is_refusal
from vector_store import VectorStore

# ──────────────────────────────────────────────────────────────────────
# 관문 A: 판단·비교를 요구하는 질문인가
#
# 평가셋의 문서간연결 문항에서 실제로 쓰인 표현을 모았다.
#   "~에 해당하는가" "~와 일치하는가" "~을 만족하는가" "비교하면" "~할 수 있는가"
# 일반적인 의문 형태("~인가", "~해야 하는가")는 넣지 않았다. 너무 넓어서
# 단순 조회 질문까지 큰 모델로 넘기게 되고, 그러면 환각이 늘어난다.
# ──────────────────────────────────────────────────────────────────────
CROSS_DOC_CUES = (
    "비교", "일치", "부합", "만족", "충족", "적합",
    "해당하는", "해당되는", "해당하나", "해당합",
    "초과", "미달", "대비",
    "맞는가", "같은가", "되는가", "할 수 있는가", "사유인가",
)


def needs_escalation(question: str) -> bool:
    """질문이 '판단·비교'를 요구하는 형태인지 (관문 A)."""
    return any(cue in question for cue in CROSS_DOC_CUES)


def is_grounded(answer: str, question: str, source_texts: list[str]) -> bool:
    """답변이 근거에 있는 값만 쓰는지 (관문 B).

    숫자·단위·가려진 고유명사·대문자 로마자 낱말을 뽑아, 질문에도 검색된 자료에도
    없는 값이 하나라도 있으면 근거 없는 답으로 본다. 판정 규칙은 scoring.py 와
    같은 것을 쓴다 — 평가에 쓰는 기준과 런타임 기준이 어긋나면 안 되기 때문이다.
    """
    return not classify_values(answer, question, source_texts)["fabricated"]


@dataclass
class RoutedAnswer:
    """RagAnswer 와 같은 모양에 라우팅 정보를 더한 것."""

    question: str
    answer: str
    sources: list[dict]
    route: str                      # primary | escalated | escalation-rejected
    model: str                      # 최종 답을 만든 모델
    primary_answer: str = ""        # 기본 모델이 내놓았던 답 (승격된 경우 기록)
    notes: list[str] = field(default_factory=list)


class RoutedPipeline:
    """기본 모델로 먼저 답하고, 필요할 때만 큰 모델로 승격한다."""

    def __init__(
        self,
        primary_model: str = "qwen2.5:3b",
        escalation_model: str = "llama3.1:8b",
        k: int = 8,
        temperature: float | None = None,
        seed: int | None = None,
        store: VectorStore | None = None,
    ) -> None:
        # 임베딩 모델 로딩이 느리므로 벡터 저장소는 하나만 만들어 공유한다.
        self.store = store or VectorStore()
        self.primary = RagPipeline(
            store=self.store, k=k, temperature=temperature, seed=seed, model=primary_model
        )
        self.escalation = RagPipeline(
            store=self.store, k=k, temperature=temperature, seed=seed, model=escalation_model
        )
        self.k = k
        # eval_answer.py 가 pipeline.llm.model 을 출력하므로 호환을 맞춘다.
        self.llm = self.primary.llm
        self.route_label = f"{primary_model} -> {escalation_model}"
        self.stats = {"primary": 0, "escalated": 0, "escalation-rejected": 0}

    def ask(self, question: str) -> RoutedAnswer:
        first = self.primary.ask(question)
        notes: list[str] = []

        # 2단계 — 거절하지 않았으면 그대로 쓴다.
        if not is_refusal(first.answer):
            self.stats["primary"] += 1
            return RoutedAnswer(
                question=question, answer=first.answer, sources=first.sources,
                route="primary", model=self.primary.llm.model,
            )

        # 3단계 관문 A — 판단·비교형 질문이 아니면 거절을 유지한다.
        if not needs_escalation(question):
            notes.append("관문 A 미통과: 조회형 질문이라 승격하지 않음")
            self.stats["primary"] += 1
            return RoutedAnswer(
                question=question, answer=first.answer, sources=first.sources,
                route="primary", model=self.primary.llm.model, notes=notes,
            )

        # 큰 모델에게 다시 묻는다.
        second = self.escalation.ask(question)
        source_texts = [h["text"] for h in second.sources]

        # 관문 B — 근거에 없는 값을 쓰면 버리고 기본 모델의 거절을 유지한다.
        if is_refusal(second.answer):
            notes.append("승격했으나 큰 모델도 거절")
            self.stats["escalation-rejected"] += 1
            return RoutedAnswer(
                question=question, answer=second.answer, sources=second.sources,
                route="escalation-rejected", model=self.escalation.llm.model,
                primary_answer=first.answer, notes=notes,
            )
        if not is_grounded(second.answer, question, source_texts):
            bad = sorted(classify_values(second.answer, question, source_texts)["fabricated"])
            notes.append(f"관문 B 미통과: 자료에 없는 값 {bad} -> 기본 모델의 거절 유지")
            self.stats["escalation-rejected"] += 1
            return RoutedAnswer(
                question=question, answer=first.answer, sources=first.sources,
                route="escalation-rejected", model=self.primary.llm.model,
                primary_answer=first.answer, notes=notes,
            )

        notes.append("승격 성공: 큰 모델의 답을 채택")
        self.stats["escalated"] += 1
        return RoutedAnswer(
            question=question, answer=second.answer, sources=second.sources,
            route="escalated", model=self.escalation.llm.model,
            primary_answer=first.answer, notes=notes,
        )
