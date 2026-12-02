"""
LLM 교체 계층 (provider abstraction)

목적: "어떤 LLM을 쓰는지"를 이 파일 한 곳에서만 정한다.
     step1_summarize.py 같은 나머지 코드는 provider가 Ollama든 Claude든
     신경 쓰지 않고 llm.chat(system=..., prompt=...) 만 호출한다.

provider 선택은 .env 의 LLM_PROVIDER 값으로 한다 (ollama | claude). 기본값은 ollama.

    from llm import get_llm
    llm = get_llm()
    answer = llm.chat(system="너는 ...", prompt="...")
"""

import os
import time
from abc import ABC, abstractmethod

from dotenv import load_dotenv


class LLMClient(ABC):
    """모든 provider가 따라야 하는 공통 형태(인터페이스).

    이 클래스를 직접 쓰지는 않는다. 아래 OllamaClient / ClaudeClient 가
    이 형태(= chat 메서드 하나)를 똑같이 구현하기 때문에, 바깥 코드는
    둘 중 무엇을 받든 동일하게 사용할 수 있다.
    """

    model: str              # provider가 실제 사용하는 모델 이름 (출력/로그용)
    temperature: float      # 답변의 무작위성 (0 = 가장 일관됨)
    seed: int | None        # 난수 고정값. None 이면 매번 다름 (Ollama 전용)

    @abstractmethod
    def chat(self, system: str, prompt: str) -> str:
        """system 지침과 사용자 prompt를 받아 답변 문자열을 돌려준다."""
        raise NotImplementedError


class OllamaClient(LLMClient):
    """로컬 PC에서 도는 Ollama 서버를 사용한다. 완전 무료, 인터넷 불필요."""

    # 한 번의 답변에서 생성할 최대 토큰 수.
    # 상한이 없으면 모델이 같은 문장을 반복하는 degeneration 에 빠졌을 때 끝없이
    # 토큰을 뽑아낸다. 실제로 6단계 평가에서 한 질문이 다른 질문의 수십 배 시간을
    # 썼고, 실사용에서도 응답이 멈춘 것처럼 보인다. 근거 기반 답변은 길 필요가
    # 없으므로 넉넉하게 상한을 둔다.
    MAX_TOKENS = 512

    def __init__(self, model: str, temperature: float = 0.2, seed: int | None = None) -> None:
        # 지연 import: Claude만 쓰는 사람은 ollama 패키지가 없어도 되도록
        # 파일 맨 위가 아니라 여기서 import 한다.
        import ollama

        self._ollama = ollama
        self.model = model
        self.temperature = temperature
        self.seed = seed

    # 일시적 실패를 한 번 다시 시도한다.
    # 두 모델을 번갈아 쓰면(7단계 라우팅) GPU 가 모델을 올리고 내리는 과정에서
    # "model runner has unexpectedly stopped" / ROCm launch failure 가 간헐적으로
    # 났다. 바로 다시 호출하면 대개 성공한다. 재시도가 없으면 40문항 평가가
    # 1번 문항에서 죽어서 측정 자체를 못 한다.
    RETRIES = 2
    RETRY_WAIT_SEC = 3.0

    def chat(self, system: str, prompt: str) -> str:
        last_error: Exception | None = None
        for attempt in range(self.RETRIES):
            try:
                return self._chat_once(system, prompt)
            except RuntimeError as e:
                last_error = e
                if attempt + 1 < self.RETRIES:
                    time.sleep(self.RETRY_WAIT_SEC)
        raise last_error  # type: ignore[misc]

    def _chat_once(self, system: str, prompt: str) -> str:
        try:
            response = self._ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                options={
                    # temperature 낮게 = 매번 비슷하고 사실 위주의 답 (요약·RAG에 적합)
                    "temperature": self.temperature,
                    # 컨텍스트 창 크기(토큰). Ollama 기본값(2048~4096)은 RAG 에서
                    # 검색된 참고자료가 잘릴 수 있어 넉넉히 키운다.
                    "num_ctx": 8192,
                    # 생성 토큰 상한 (degeneration 방어)
                    "num_predict": self.MAX_TOKENS,
                    # repeat_penalty 는 올리지 않는다.
                    #   반복 루프를 막으려고 1.15 로 올려봤다가 환각률이 66.7% -> 83.3%
                    #   로 나빠졌다. 이 설정은 '이미 나온 토큰을 다시 쓰는 것'에 벌점을
                    #   주는데, 근거 기반 답변이 원하는 것은 정반대다. 문서의 표현을
                    #   그대로 옮겨야 하고, 지시한 거절 문장도 프롬프트에 있는 표현을
                    #   그대로 반복하는 것이다. 벌점을 올리면 모델이 그 문장을 피하고
                    #   대신 지어낸다. 반복 루프는 num_predict 상한으로만 막는다.
                    # seed 를 고정하면 같은 입력에 같은 답이 나온다. 평가에 필수:
                    # 재현되지 않으면 '개선'과 '실행마다 생기는 잡음'을 구분할 수 없다.
                    # None 이면 키를 넣지 않아 Ollama 기본값(매번 다름)을 쓴다.
                    **({"seed": self.seed} if self.seed is not None else {}),
                },
            )
        except Exception as e:
            raise RuntimeError(
                "Ollama 호출 실패. 아래를 확인하세요:\n"
                "  1) Ollama가 실행 중인가? (작업표시줄 아이콘 확인, 없으면 터미널에서 `ollama serve`)\n"
                f"  2) 모델을 받아뒀는가?  ->  `ollama pull {self.model}`\n"
                f"[원본 오류] {e}"
            ) from e

        return response["message"]["content"]


class ClaudeClient(LLMClient):
    """Anthropic Claude API를 사용한다. 유료. 나중에 답변 품질 비교용."""

    def __init__(self, model: str, temperature: float = 0.2) -> None:
        import anthropic  # 지연 import (Ollama만 쓰면 이 패키지 없어도 됨)

        self._client = anthropic.Anthropic()  # .env 의 ANTHROPIC_API_KEY 자동 사용
        self.model = model
        self.temperature = temperature
        # Claude API 에는 seed 옵션이 없다. 그래서 Claude 로 평가할 때는
        # temperature=0 으로도 Ollama 만큼의 재현성을 기대할 수 없다.
        self.seed = None

    def chat(self, system: str, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=2000,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "\n".join(b.text for b in response.content if b.type == "text")


def get_llm(
    temperature: float | None = None,
    seed: int | None = None,
    model: str | None = None,
) -> LLMClient:
    """.env 설정을 읽어 알맞은 provider 객체를 만들어 돌려준다.

    temperature / seed / model 을 넘기면 .env 값보다 우선한다.
      - temperature, seed : 평가 스크립트가 재현 가능한 조건을 강제할 때
      - model             : 같은 평가셋을 여러 모델로 돌려 비교할 때
                            (.env 를 고치지 않고 바꿀 수 있어야 비교가 편하다)
    """
    load_dotenv()

    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    temp = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.2"))

    if provider == "ollama":
        return OllamaClient(
            model=model or os.getenv("OLLAMA_MODEL", "llama3.2"),
            temperature=temp,
            seed=seed,
        )
    if provider == "claude":
        return ClaudeClient(
            model=model or os.getenv("CLAUDE_MODEL", "claude-opus-5"),
            temperature=temp,
        )

    raise ValueError(
        f"알 수 없는 LLM_PROVIDER: {provider!r}  (ollama 또는 claude 만 가능)"
    )
