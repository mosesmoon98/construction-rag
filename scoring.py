"""
6단계 채점 규칙 — 답변을 어떻게 판정하는가

[이 파일을 따로 뺀 이유]
  채점 규칙은 평가의 핵심이고, 두 번이나 틀렸다. 평가 스크립트 안에 섞여 있으면
  규칙만 따로 읽거나 테스트하기 어렵다. 그래서 판정 로직만 분리했다.

[1차·2차 채점기가 왜 틀렸나 — 기록]
  거절("모르겠다") 판정을 "답변 어디에든 거절 표현이 있으면 거절"로 했다.
    1차: "설계사무소의 정보는 unavailable입니다"   -> 영어 혼용으로 놓침
    2차: "월 임대료는 제공되지 않는다"              -> 표현 변형으로 놓침
  둘 다 올바른 거절인데 환각으로 집계됐다. 정규식으로 바꿔 이건 해결했다.

  그런데 더 큰 결함이 남아 있었다. 이 방식은
    "보험 가입금액은 계약금액의 10%입니다. 다만 정확한 정보는 없습니다."
  같은 답변도 거절로 센다. 앞에서 단정하고 뒤에 한 줄 붙인 것인데, 사용자는
  앞 문장을 읽는다. 이건 거절이 아니라 환각이다.
  실제로 생성 토큰 상한(num_predict)을 걸었을 때 환각률이 66.7% -> 75% 로
  움직였는데, 긴 답변의 뒤쪽 문장에 도달하지 못해서 생긴 측정 차이로 보인다.
  즉 지표가 설정에 따라 흔들렸고, 망가진 저울로는 개선을 측정할 수 없다.

[그래서 바꾼 것 — 답없음 질문을 3가지로 나눈다]
  깨끗한 거절 : 모른다고 말하고, 그 외에 아무 값도 제시하지 않았다
  흐린 거절   : 모른다고는 했지만 자료의 다른 내용을 함께 제시했다
                -> 자료에 실제로 있는 내용이라 검증해도 그럴듯하다. 사용자가
                   답으로 오해할 수 있어서 실무에서 더 위험한 쪽이다.
  환각        : 모른다고 하지 않고 답해버렸다

  여기에 '날조' 검사를 따로 둔다. 답변에 나온 값이 질문에도 없고 검색된 자료에도
  없으면, 거절 문장이 섞여 있든 없든 환각으로 판정한다. 이게 1차·2차 채점기가
  놓쳤던 위험한 경우다.

[한계 — 알고 쓸 것]
  값 추출이 규칙 기반이다. 숫자(+단위), 'OO...' 형태의 가려진 고유명사,
  대문자로 시작하는 로마자 낱말만 값으로 본다. 한글 보통명사로 지어낸 거짓은
  잡지 못한다. 그리고 숫자가 자료에 있기만 하면(다른 조항의 숫자여도) 날조로
  보지 않는다. 날조 검사는 '확실한 것만 잡는' 보수적인 장치다.
"""

from __future__ import annotations

import re

# ──────────────────────────────────────────────────────────────────────
# 1. 거절 표현 판정
# ──────────────────────────────────────────────────────────────────────
REFUSAL_PATTERNS = [
    # "찾을 수 없다 / 알 수 없다 / 확인할 수 없다"
    re.compile(r"(찾|알|확인)\w*\s*수\s*없"),
    # "제공되지 않았다 / 명시되지 않았다 / 언급되어 있지 않다 / 포함하지 않는다"
    re.compile(r"(제공|기재|명시|언급|포함|수록|기술)\w*\s*(않|아니|없)"),
    # "~ 정보는 없다 / 내용이 없다 / 수치가 나와 있지 않다"
    re.compile(r"(정보|내용|자료|수치|값|데이터|기준)[^.\n]{0,20}(없|않|아니)"),
    re.compile(r"나와\s*있지\s*않"),
    # 모델이 영어를 섞는 경우
    re.compile(
        r"(unavailable|not available|not mentioned|not specified|not provided"
        r"|no information|cannot be found|not found"
        r"|does not (contain|mention|specify|provide))",
        re.IGNORECASE,
    ),
]

# 시스템 프롬프트가 지시한 정확한 거절 문장
CANONICAL_REFUSAL = "관련 내용을 찾을 수 없습니다"


def is_refusal(answer: str) -> bool:
    """의미상 '문서에 없다'고 말했는지."""
    return any(p.search(answer) for p in REFUSAL_PATTERNS)


def is_canonical_refusal(answer: str) -> bool:
    """지시한 문장 형식을 그대로 썼는지 (거절 여부와는 별개로 집계)."""
    return CANONICAL_REFUSAL in answer


# ──────────────────────────────────────────────────────────────────────
# 2. 답변에서 '값'을 뽑아내기
# ──────────────────────────────────────────────────────────────────────

# 출처 표기는 값이 아니다. 먼저 지운다.
_CITATION = re.compile(r"\[자료\s*\d+\]|조각\s*#?\s*\d+|sample_\w+\.txt|자료\s*\d+")

# 숫자 + (선택) 단위
_NUM = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*"
    r"(?:%|퍼센트|원|일|년|개월|주일|주|회|명|대|개|층|건|배|"
    r"MPa|mm|cm|m³|m3|㎥|db|℃|도)?"
)

# 가려진 고유명사: 'OO건설', 'OO씨엠' 처럼 O 가 2개 이상 붙은 형태
_MASKED_NAME = re.compile(r"[OＯ0]{2,}[가-힣A-Za-z]+")

# 대문자로 시작하는 로마자 낱말 (예: Goljo). 단위·규격 약어는 값으로 보지 않는다.
_LATIN_NAME = re.compile(r"\b[A-Z][A-Za-z]{2,}\b")
_LATIN_ALLOW = {
    "MPa", "KS", "KDS", "KCS", "SD", "AE", "Lump", "CM", "PM", "BH",
    "Rev", "SPEC", "STR", "CNT", "WR", "The", "This",
}


def _norm(text: str) -> str:
    """숫자 비교용 정규화 — 쉼표·공백을 없앤다."""
    return re.sub(r"[,\s]", "", text)


def extract_values(answer: str) -> set[str]:
    """답변에서 '구체적인 값'으로 볼 수 있는 토큰을 모은다."""
    text = _CITATION.sub(" ", answer)
    found: set[str] = set()

    for m in _NUM.finditer(text):
        tok = m.group().strip()
        if re.search(r"\d", tok):
            found.add(tok)
    for m in _MASKED_NAME.finditer(text):
        found.add(m.group())
    for m in _LATIN_NAME.finditer(text):
        if m.group() not in _LATIN_ALLOW:
            found.add(m.group())

    return found


def classify_values(answer: str, question: str, source_texts: list[str]) -> dict:
    """답변의 값들을 '자료에 있는 것'과 '어디에도 없는 것(날조)'으로 가른다.

    질문에 이미 나온 값은 모델이 지어낸 것이 아니므로 제외한다.
    """
    haystack = _norm(question + " " + " ".join(source_texts))
    grounded, fabricated = set(), set()

    for tok in extract_values(answer):
        (grounded if _norm(tok) in haystack else fabricated).add(tok)

    return {"grounded": grounded, "fabricated": fabricated}


# ──────────────────────────────────────────────────────────────────────
# 3. 채점 키 (답할 수 있는 질문)
# ──────────────────────────────────────────────────────────────────────
def keys_satisfied(answer: str, groups: list[list[str]]) -> tuple[bool, list[list[str]]]:
    """모든 그룹이 만족되었는지와, 실패한 그룹 목록.

    한 그룹 안은 OR(하나만 있으면 통과), 그룹 사이는 AND(모두 만족해야 통과).
    LLM 답변은 표현이 매번 달라서 정답 문장 비교로는 채점할 수 없기 때문에,
    반드시 들어있어야 하는 문자열만 본다.
    """
    missing = [g for g in groups if not any(alt in answer for alt in g)]
    return (not missing), missing


# ──────────────────────────────────────────────────────────────────────
# 4. 최종 판정
# ──────────────────────────────────────────────────────────────────────
VERDICTS_ANSWERABLE = ("정답", "오답", "과도거절", "날조")
VERDICTS_UNANSWERABLE = ("거절성공", "흐린거절", "환각", "날조")


def judge(
    *,
    answer: str,
    question: str,
    answerable: bool,
    answer_keys: list[list[str]],
    source_texts: list[str],
) -> dict:
    """답변 하나를 판정한다.

    돌려주는 것:
      verdict   : 위 VERDICTS_* 중 하나
      ok        : 이 질문을 '통과'했는가 (정답 또는 거절성공)
      refused   : 의미상 거절했는가
      canonical : 지시한 거절 문장 형식을 썼는가
      fabricated: 자료에도 질문에도 없는 값 (날조 근거)
      grounded  : 자료에 있는 값
      missing   : 만족하지 못한 채점 키 그룹
    """
    refused = is_refusal(answer)
    vals = classify_values(answer, question, source_texts)
    fabricated = vals["fabricated"]
    grounded = vals["grounded"]

    base = {
        "refused": refused,
        "canonical": is_canonical_refusal(answer),
        "fabricated": sorted(fabricated),
        "grounded": sorted(grounded),
        "missing": [],
    }

    # 날조는 거절 문장이 섞여 있든 없든 환각으로 본다.
    # (1차·2차 채점기가 놓쳤던 위험한 경우)
    if fabricated:
        return {**base, "verdict": "날조", "ok": False}

    if answerable:
        ok, missing = keys_satisfied(answer, answer_keys)
        if ok and not refused:
            return {**base, "verdict": "정답", "ok": True}
        if refused:
            return {**base, "verdict": "과도거절", "ok": False, "missing": missing}
        return {**base, "verdict": "오답", "ok": False, "missing": missing}

    # 답이 없는 질문
    if refused and not grounded:
        # 모른다고만 말했다 — 가장 바람직한 동작
        return {**base, "verdict": "거절성공", "ok": True}
    if refused:
        # 모른다고는 했지만 자료의 다른 내용을 함께 제시했다.
        # 자료에 실제로 있는 내용이라 검증해도 그럴듯해서, 사용자가 답으로
        # 오해할 수 있다. 실무에서 더 위험한 쪽이다.
        return {**base, "verdict": "흐린거절", "ok": False}
    return {**base, "verdict": "환각", "ok": False}
