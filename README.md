
<div id="top"> <!-- HEADER STYLE: CLASSIC --> <div align="center">

# AI 서비스

<em>BEGA 플랫폼의 지능형 기능</em>

<!-- BADGES --> <img src="https://img.shields.io/github/last-commit/rkdansdlf/bega_AI?style=flat&logo=git&logoColor=white&color=0080ff" alt="last-commit"> <img src="https://img.shields.io/github/languages/top/rkdansdlf/bega_AI?style=flat&color=0080ff" alt="repo-top-language"> <img src="https://img.shields.io/github/languages/count/rkdansdlf/bega_AI?style=flat&color=0080ff" alt="repo-language-count">

<em>사용된 기술 스택:</em>

<img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=Python&logoColor=white" alt="Python"> <img src="https://img.shields.io/badge/FastAPI-009688.svg?style=flat&logo=FastAPI&logoColor=white" alt="FastAPI"> <img src="https://img.shields.io/badge/OpenAI-412991.svg?style=flat&logo=OpenAI&logoColor=white" alt="OpenAI"> <img src="https://img.shields.io/badge/Docker-2496ED.svg?style=flat&logo=Docker&logoColor=white" alt="Docker"> </div> <br>

----------

## 목차

-   [개요](#%EA%B0%9C%EC%9A%94)
-   [주요 기능](#%EC%A3%BC%EC%9A%94-%EA%B8%B0%EB%8A%A5)
-   [프로젝트 구조](#%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8-%EA%B5%AC%EC%A1%B0)
-   [아키텍처](#%EC%95%84%ED%82%A4%ED%85%8D%EC%B2%98)
-   [시작하기](#%EC%8B%9C%EC%9E%91%ED%95%98%EA%B8%B0)
    -   [사전 요구사항](#%EC%82%AC%EC%A0%84-%EC%9A%94%EA%B5%AC%EC%82%AC%ED%95%AD)
    -   [설치](#%EC%84%A4%EC%B9%98)
    -   [환경 설정](#%ED%99%98%EA%B2%BD-%EC%84%A4%EC%A0%95)
    -   [실행](#%EC%8B%A4%ED%96%89)
-   [API 문서](#api-%EB%AC%B8%EC%84%9C)
-   [RAG 흐름](#rag-%ED%9D%90%EB%A6%84)
-   [벡터 스키마 및 데이터 수집](#%EB%B2%A1%ED%84%B0-%EC%8A%A4%ED%82%A4%EB%A7%88-%EB%B0%8F-%EB%8D%B0%EC%9D%B4%ED%84%B0-%EC%88%98%EC%A7%91)
-   [배포](#%EB%B0%B0%ED%8F%AC)

----------

## 개요

AI 서비스는 BEGA(Baseball Guide) 플랫폼의 지능형 기능을 지원하는 벡터 기반 RAG(검색 증강 생성) 서비스입니다. KBO 데이터베이스 위에 최신 LLM 제공자(OpenRouter 또는 Google Gemini)를 계층화하여, pgvector 저장소, SSE 스트리밍 채팅, 경량 의도 라우터를 통해 야구 정보를 제공합니다.

### 야구 데이터 운영 원칙

- 외부 야구 웹 조회나 크롤링은 사용하지 않습니다.
- 야구 데이터는 내부 DB와 정적 문서만 사용합니다.
- 경기 메타데이터가 부족하거나 정합성이 깨지면 `MANUAL_BASEBALL_DATA_REQUIRED` 페이로드로 운영자 데이터를 요청합니다.

**AI 서비스인 이유**

이 마이크로서비스는 다음을 통해 사용자 경험을 향상시킵니다:

-   🎤 **음성-텍스트 변환:** OpenAI Whisper 기반 한국어 음성 인식
-   🤖 **RAG 기반 챗봇:** 검색 증강 생성으로 정확한 야구 정보 제공
-   🔍 **하이브리드 검색:** pgvector + FTS(전문 검색) 결합
-   📊 **세이버메트릭스:** ERA-, wRC+ 등 고급 야구 지표 계산
-   ⚡ **SSE 스트리밍:** 실시간 응답 스트리밍
-   🧠 **의도 라우팅:** 질문 의도에 따른 최적화된 답변 생성

----------

## 주요 기능

### RAG 시스템

-   **검색 증강 생성 (RAG)**
    
    -   HyDE(Hypothetical Document Embeddings) 기법 적용
    -   pgvector 벡터 유사도 검색
    -   FTS(전문 검색) 키워드 검색
    -   하이브리드 검색으로 정확도 향상
-   **의도 라우팅**
    
    -   규칙 기반 질문 의도 분류
    -   통계 조회, 순위 질문, 용어 설명 등 분류
    -   의도별 최적화된 검색 전략
-   **컨텍스트 생성**
    
    -   원본 데이터를 LLM 친화적 텍스트로 변환
    -   세이버메트릭스 지표 동적 계산 (ERA-, wRC+ 등)
    -   선수별 순위 및 비교 분석

### AI 기능

-   **음성-텍스트 변환**
    
    -   OpenAI Whisper API 통합
    -   한국어 음성 인식
    -   다양한 오디오 포맷 지원
-   **챗봇**
    
    -   OpenRouter / Google Gemini LLM 지원
    -   SSE 스트리밍 실시간 응답
    -   대화 기록 관리
    -   컨텍스트 인식 답변

### 데이터 서비스

-   **운영자 요청형 야구 데이터 처리**
    
    -   외부 웹 조회 비활성화
    -   내부 DB 기반 분석 유지
    -   부족 데이터는 운영자 제공 데이터로 보완
-   **벡터 데이터베이스**
    
    -   pgvector 확장 기능 활용
    -   다양한 임베딩 프로바이더 지원
    -   효율적인 청크 관리

----------

## 프로젝트 구조

```
AI/
├── app/
│   ├── main.py                 # FastAPI 팩토리
│   ├── config.py               # 설정 (LLM/임베딩, DB)
│   ├── deps.py                 # 의존성 헬퍼
│   ├── core/                   # RAG 구성 요소
│   │   ├── chunking.py         # 텍스트 분할
│   │   ├── embeddings.py       # 임베딩 생성
│   │   ├── kbo_metrics.py      # 세이버메트릭스 계산
│   │   ├── prompts.py          # 프롬프트 템플릿
│   │   ├── rag.py              # RAG 파이프라인
│   │   ├── retrieval.py        # 검색 로직
│   │   └── renderers/          # 데이터 렌더러
│   ├── ml/
│   │   └── intent_router.py    # 의도 분류기
│   ├── routers/                # API 라우터
│   │   ├── chat_stream.py      # 채팅 엔드포인트
│   │   ├── search.py           # 검색 엔드포인트
│   │   └── ingest.py           # 데이터 수집 API
│   ├── agents/
│   │   ├── baseball_agent.py
│   │   └── tool_caller.py
│   ├── db/                     # DB 스키마
│   │   ├── schema.sql
│   │   └── queries.sql
│   └── tools/
│       ├── database_query.py
│       ├── game_query.py
│       └── regulation_query.py
├── scripts/
│   └── ingest_from_kbo.py      # 대량 데이터 수집
├── docs/
│   ├── kbo_metrics_explained.md
│   └── kbo_regulations/
├── requirements.txt
├── Dockerfile
└── .env.example

```

----------

## 아키텍처

### 기술 스택

-   **프레임워크:** FastAPI
-   **언어:** Python 3.14
-   **AI/ML:** OpenAI API (Whisper), OpenRouter, Google Gemini
-   **임베딩:** OpenRouter, Gemini, OpenAI
-   **야구 데이터 정책:** 외부 웹 조회 비활성화, 내부 DB/정적 문서만 사용
-   **데이터베이스:** PostgreSQL + pgvector
-   **스트리밍:** sse-starlette
-   **웹 진입:** OCI 운영 인스턴스의 Caddy/Backend BFF 경로
-   **배포:** OCI 인스턴스 + Docker Compose
-   **컨테이너화:** Docker

### 시스템 설계

```
클라이언트 요청
    ↓ HTTPS
Caddy / Backend BFF (OCI:443)
    ↓
FastAPI 애플리케이션 (8001)
    ↓
├── 의도 라우터
├── RAG 파이프라인
│   ├── HyDE 쿼리 생성
│   ├── 하이브리드 검색 (pgvector + FTS)
│   ├── 컨텍스트 생성 (렌더러)
│   └── LLM 답변 생성
├── OpenRouter / Gemini API
└── PostgreSQL + pgvector
    └── rag_chunks (벡터 저장소)

```

----------

## 시작하기

### 사전 요구사항

이 프로젝트는 다음 종속성을 필요로 합니다:

-   **Python:** 3.14
-   **패키지 매니저:** pip
-   **데이터베이스:** PostgreSQL 14+ (pgvector 확장 필요)
-   **컨테이너 런타임:** Docker (선택사항)

### 설치

소스에서 AI 서비스를 빌드하고 종속성을 설치합니다:

1.  **저장소 클론:**
    
    ```sh
    ❯ git clone https://github.com/rkdansdlf/bega_AI.git
    ```
    
2.  **프로젝트 디렉토리로 이동:**
    
    ```sh
    ❯ cd bega_AI
    ```
    
3.  **가상 환경 생성 및 활성화:**
    
    ```sh
    ❯ python -m venv .venv
    ❯ source .venv/bin/activate  # Windows: .venv\Scripts\activate
    ```
    
4.  **종속성 설치:**
    
    ```sh
    ❯ pip install -r requirements.txt
    ❯ pip install -r requirements-dev  # 로컬 개발: black/flake8/pytest
    ```
    

### 환경 설정

1.  **로컬 `.env` 파일 생성:**
    
    `.env.example` 파일을 복사하여 실제 값으로 채워주세요:
    
    ```env
    # --- LLM/임베딩 프로바이더 선택 ---
    LLM_PROVIDER=openrouter          # openrouter(기본), gemini
    EMBED_PROVIDER=openrouter        # openrouter(기본), gemini, hf, local, openai
    EMBED_DIM=1536
    
    # --- OpenRouter 설정 (기본) ---
    OPENROUTER_API_KEY=sk-or-...
    OPENROUTER_MODEL=openrouter/free
    OPENROUTER_EMBED_MODEL=perplexity/pplx-embed-v1-4b
    OPENROUTER_REFERER=https://begabaseball.xyz
    OPENROUTER_APP_TITLE=BEGA 챗봇
    
    # --- Google Gemini 설정 (선택) ---
    # GEMINI_API_KEY=...
    # GEMINI_MODEL=gemini-1.5-flash
    # GEMINI_EMBED_MODEL=text-embedding-004
    
    # --- OpenAI 설정 (선택) ---
    # OPENAI_API_KEY=sk-...
    # OPENAI_EMBED_MODEL=text-embedding-3-small
    
    # --- 데이터베이스 ---
    POSTGRES_DB_URL=postgresql://user:pass@host:5432/db
    # Optional fallback for ops scripts
    # OCI_DB_URL=postgresql://user:pass@host:5432/db

    # --- Backend와 공유하는 내부 인증 / CORS ---
    AI_INTERNAL_TOKEN=local-dev-ai-internal-token
    # JSON 배열 또는 CSV 둘 다 허용
    CORS_ORIGINS=["http://localhost:5176","http://127.0.0.1:5176","http://localhost:5177","http://127.0.0.1:5177"]

    # --- 공통 설정 ---
    DEFAULT_SEARCH_LIMIT=15
    MAX_OUTPUT_TOKENS=1024
    ```

2.  **Docker/prod-style `.env.prod` 파일 생성:**

    repo 루트에서 `.env.prod.example`을 `.env.prod`로 복사하고 실제 값을 채워주세요.
    `.env.prod`는 로컬 운영자 파일이며 Git에 커밋하지 않습니다.
    
3.  **pgvector 확장 설치:**
    
    PostgreSQL에서 pgvector 확장을 활성화합니다:
    
    ```sql
    CREATE EXTENSION IF NOT EXISTS vector;
    ```
    

### 실행

프로젝트를 실행합니다:

**Python 사용:**

```sh
❯ PYTHONPATH=. .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

**Docker Compose 사용:**

AI 서비스는 단독 공개 컨테이너가 아니라 monorepo 통합 스택의 일부입니다.
저장소 루트의 `docker-compose.local.yml`을 사용하세요. Compose의 AI 서비스는
`LOCAL_AI_DB_SCHEMA_MODE`를 읽으며 기본값은 `managed`입니다. 새 DB volume에서 AI를
시작하기 전에 `bega_AI/app/db/schema.sql`, `bega_AI/scripts/migrate_ai_runtime_schema.sh`,
`bega_AI/scripts/validate_ai_runtime_schema.py` 순서로 로컬 DB를 준비하세요.
통합 스택 실행과 포트는 [`../docs/PORTS.md`](../docs/PORTS.md)를 참고하세요.

루트 `.env`의 `PGVECTOR_URL`을 로컬 Backend와 AI의 읽기 전용 야구 데이터 경로로
사용하려면 저장소 루트에서 `python3 scripts/local_docker_stack.py`로 시작하세요.
이 런처는 Spring용 JDBC URL과 AI용 PostgreSQL URL을 분리해 전달합니다. 일반
`docker compose -f docker-compose.local.yml up`은 격리된 로컬 PostgreSQL을 사용합니다.

----------

## 챗봇 검증 자동화

PR 차단 게이트와 실서비스 스모크를 분리한 하이브리드 검증 전략을 사용합니다.

### 1) PR 게이트 (오프라인/모킹)

외부 LLM/OpenRouter 호출 없이 API 구조와 핵심 필드를 검증합니다.
기본 pytest 게이트는 외부 LLM/API 호출 없이 실행합니다. 실제 PostgreSQL+pgvector
테스트는 `TEST_PGVECTOR_URL`로 별도 disposable DB를 지정해야 실행됩니다.

- `test_batch_coach_matchup_cache.py` — lazy import 리팩터로 `--ignore` 불필요
- `test_observability_metrics.py` — `pytest.importorskip` 적용 완료 → prometheus_client 미설치 시 graceful SKIP

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```

### 2) 실서비스 스모크 (수동 실행)

배포 직전 또는 운영 점검 시 실호출 스모크를 실행합니다.

```bash
PYTHONPATH=. .venv/bin/python scripts/smoke_chatbot.py \
  --base-url http://127.0.0.1:8001 \
  --season-year 2025 \
  --timeout 30 \
  --output logs/live_smoke_report.json
```

### Python 3.14 신기능 적용 정책

- 기본 런타임 정책은 **Python 3.14 단일 지원**입니다.
- 저장소의 기본 Docker 이미지와 로컬 런타임은 GIL이 활성화된 표준 빌드를 사용합니다. free-threaded 실험 이미지는 제거했으며 운영 기준으로 채택하지 않았습니다.
- ingest subinterpreter 엔진은 제거했습니다. 로컬과 Docker 런타임 모두 현재 `pydantic_core` 확장이 subinterpreter에서 로드되지 않아 thread 엔진으로 fallback됐습니다.
- t-string(PEP 750)과 PEP 758 무괄호 `except` 문법은 런타임에서 지원되지만 현재 코드에 채택하지 않습니다.
- 2026-12-16 감사: 로컬 Python 3.14.10과 재빌드한 AI 서비스 Python 3.14.11 모두 GIL 활성화입니다. 두 런타임의 PEP 750/758 probe와 기능 사용 횟수는 일치했습니다(스캔 파일 수: 로컬 196, 컨테이너 194). free-threaded 및 subinterpreter 실험은 채택하지 않았고, AI `/ready`는 모든 구성 요소 `UP`을 반환했습니다.
- 코드 스타일은 기존 `except (TypeError, ValueError):` 형태를 유지합니다.

#### 1) 3.14 기능 감사 리포트 생성

```bash
PYTHONPATH=. .venv/bin/python scripts/verify_py314_features.py \
  --format json \
  --output reports/python314_audit_local.json
```

Docker 런타임도 동일 스크립트로 별도 출력 파일에 저장하여 비교합니다.

#### 2) 실서비스 품질/지연시간 요약 리포트

```bash
PYTHONPATH=. .venv/bin/python scripts/smoke_chatbot_quality.py \
  --base-url http://127.0.0.1:8001 \
  --chat-batch-size 100 \
  --output reports/smoke_chatbot_quality_full.json \
  --summary-output reports/smoke_chatbot_quality_summary.json
```

`--summary-output`에는 endpoint 별 `p50/p95/p99`, `error_rate`, `timeout_rate`가 포함됩니다.
CI `AI Smoke Regression` QA 요약에는 `regulations_20`, `llm_canary_20`, `regmix_100`, `coach` 단계별 실행 시간(초)도 포함되어 다음 실행에서 병목 단계를 비교할 수 있습니다.

두 번 이상 실행한 summary 결과를 baseline으로 고정하려면:

```bash
PYTHONPATH=. .venv/bin/python scripts/build_smoke_latency_baseline.py \
  --inputs reports/smoke_chatbot_quality_summary_run1.json reports/smoke_chatbot_quality_summary_run2.json \
  --output reports/smoke_chatbot_quality_baseline.json
```

baseline 대비 후보 실행 결과를 자동 비교하려면:

```bash
PYTHONPATH=. .venv/bin/python scripts/evaluate_smoke_candidate.py \
  --baseline reports/smoke_chatbot_quality_baseline.json \
  --candidate reports/smoke_chatbot_quality_summary_candidate.json \
  --output reports/smoke_chatbot_quality_candidate_eval.json
```

기본 판정 기준:
- p95가 baseline 대비 5% 이상 악화되면 실패
- error_rate 증가가 0.5%p 초과면 실패
- timeout_rate 증가가 0.5%p 초과면 실패
- 메모리 기준(`--baseline-memory-mb`, `--candidate-memory-mb`)을 넣었을 때 10% 초과 증가면 실패

#### 3) ingest 전처리

```bash
PYTHONPATH=. .venv/bin/python scripts/ingest_from_kbo.py \
  --tables player_season_batting player_season_pitching \
  --parallel-engine thread \
  --workers 4
```

- `--parallel-engine`은 현재 `thread`만 지원합니다.

검증 대상:
- `GET /health`
- `POST /ai/chat/completion`
- `POST /ai/chat/stream`
- `POST /coach/analyze`

### 트러블슈팅

- `coach/analyze`는 `league_context.season_year`가 필요합니다.
- 실서비스 스모크 실패 시 환경변수(`OPENROUTER_API_KEY`, `LLM_PROVIDER`)를 먼저 확인합니다.
- 장애 진단 순서는 `health -> completion -> stream -> coach`를 권장합니다.

### Coach 캐시 운영 정책

- 런타임 `POST /coach/analyze`는 자동 재생성을 수행하지 않습니다.
- 캐시 상태가 `PENDING`이면 기존 작업 완료를 짧게 대기하며, 신선한 `PENDING`에는 중복 생성이 금지됩니다.
- 캐시 상태가 `FAILED`이면 런타임 재생성을 막고, 수동 배치로만 갱신합니다.
- `auto_brief` 모드에서 `question_signature`는 질문 문구와 무관하게 `auto`로 고정되고, `manual_detail`은 질문 문구 변경 시 캐시 키가 분기되는지 확인합니다.

운영 상수:

- `PENDING_STALE_SECONDS = 300`
- `PENDING_WAIT_TIMEOUT_SECONDS = 10`
- `PENDING_WAIT_POLL_MS = 300`

`/coach/analyze` 응답 메타에는 운영 해석용 필드가 포함됩니다.

- `cache_state`: `HIT`, `PENDING_WAIT`, `PENDING_STALE_TAKEOVER`, `FAILED_LOCKED`, `MISS_GENERATE`
- `in_progress`: 동일 요청 대기 중이면 `true`, 최종 응답이면 `false`
- `cache_key_version`: 현재 캐시 스키마 버전
- `resolved_focus`, `focus_signature`, `question_signature`: 디버깅/감시용

또한 응답 메타에는 다음 필드도 포함될 수 있습니다.

- `focus_section_missing`: 누락된 focus 섹션 존재 여부
- `missing_focus_sections`: 누락된 focus 목록

운영 로그 예시:

- `[Coach] Cache HIT ...`
- `[Coach] Cache PENDING_WAIT ...`
- `[Coach] Cache PENDING_STALE_TAKEOVER ...`
- `[Coach] Cache FAILED_LOCKED ...`

예: 자동 분석이 이미 진행 중일 때는 `cache_state=PENDING_WAIT`, `in_progress=true`로 오며
`cached`는 `false`입니다. 재요청이 금지된 `FAILED` 상태는 `cache_state=FAILED_LOCKED`로 반환됩니다.

수동 매치업 캐시 생성/갱신:

```bash
# 2025 정규시즌 매치업 캐시 생성(이미 존재하면 cache hit로 skip)
PYTHONPATH=. .venv/bin/python scripts/batch_coach_matchup_cache.py \
  --years 2025 \
  --league-type REGULAR

# 실행 결과 확인 예시:
# - 1회차: generated > 0 (신규 채움)
# - 2회차: generated == 0, skipped == cases
# - 실패 항목은 failed로 누적되고 reason 기준으로 재시도 대상 분류

# 대상 키 삭제 후 강제 재생성
PYTHONPATH=. .venv/bin/python scripts/batch_coach_matchup_cache.py \
  --years 2025 \
  --league-type REGULAR \
  --force-rebuild

# 수동/상세 모드(기존 스크립트 방식)으로 갱신
PYTHONPATH=. .venv/bin/python scripts/batch_coach_matchup_cache.py \
  --years 2025 \
  --league-type REGULAR \
  --mode manual_detail \
  --focus recent_form,bullpen
```

재시작 후 검증 포인트:
- 같은 매치업 재조회 시 서버 로그에 `cache_state=HIT` 또는 `cache_state=PENDING_WAIT`가 즉시 출력되는지 확인
- 로그 키워드 검증: `Cache HIT`, `Cache PENDING_WAIT`, `Cache FAILED_LOCKED`
- 동일 조건으로 `batch_coach_matchup_cache.py`를 연속 실행했을 때 2회차 `generated`가 0인지 확인
- 강제 재생성이 필요한 경우에만 `--force-rebuild`를 사용

권장 점검 예시:

- `cache_state` 값이 `PENDING_WAIT`이면서 `in_progress=true`인 응답은 정상 대기 응답
- `cache_state`가 `PENDING_WAIT`이면서 `in_progress=false`, `cached=true`라면 대기 종료 후 결과 반영 완료
- `cache_state=FAILED_LOCKED`는 기본 설정에서 잠긴 상태로 유지됩니다. `COACH_FAILED_RECOVERY_ENABLED=true`는 재시도 가능 코드에 쿨다운과 사이클 상한을 적용해 캐시를 해제합니다. 런타임에서 즉시 재생성 가능한 `stream_cancelled`는 제외합니다. 실제 재생성은 다음 분석 요청에서 일어납니다. [복구 경로와 주의 사항](docs/coach-failed-cache-recovery.md)을 확인하세요.
- 재기동 직후 대표 게임 1건 기준으로 `cached`가 즉시 `true`로 돌아오면 재생성 없는 상태로 판단

Prometheus의 `CoachFailedLockedCacheBacklogDetected`는 backlog가 5분 지속되면 경고하고,
poll 실패와 3분 이상 지난 스냅샷도 각각 경고합니다. 알림을 받으면
`ai_coach_failed_locked_cache_entries`의 제한된 `failure_reason`과 poll 상태를 먼저 확인한 뒤,
원인 해소 후 승인된 운영 배치로 복구합니다. 운영 Prometheus 설정은 host Alertmanager를
대상으로 하지만, host 수신 경로의 실제 전달 검증은 별도 운영 점검 항목입니다.
매 60초 backlog 집계는 `coach_analysis_cache`의 실패 행만 읽도록 부분 인덱스를 사용합니다.
managed DB에는 배포 전에 `scripts/migrate_ai_runtime_schema.sh`의 `011` 마이그레이션을 적용하세요.
실패 사유별 점검과 복구 경로는 [Coach 캐시 실패 대응](docs/coach-failed-cache-recovery.md)을 참고하세요.

----------

### Chat 응답 캐시 운영/보안

- `POST /ai/chat/stream`는 `history=null` 이고 실시간 키워드(`오늘`, `지금`, `어제`)가 없을 때만 캐시를 사용합니다.
- 캐시 HIT 응답의 `event:meta`에는 `cached=true`, MISS 응답에는 `cached=false`가 포함됩니다.
- 캐시 TTL은 intent 기반이며 대표값은 `stats_lookup=6h`, `player_profile=48h`, `recent_form=3h`입니다.
- 만료 키로 재요청이 들어오면 `chat_response_cache`는 UPSERT로 갱신되고 `hit_count`는 `0`으로 리셋됩니다.

관리 API(내부 전용):

- `GET /ai/chat/cache/stats`
- `DELETE /ai/chat/cache?intent=...`
- `DELETE /ai/chat/cache/{cache_key}`

보호 정책:

- 기본값 `CHAT_CACHE_ADMIN_ENABLED=false`일 때 모든 관리 API는 `404`
- `CHAT_CACHE_ADMIN_ENABLED=true`인데 `CHAT_CACHE_ADMIN_TOKEN` 미설정이면 `503`
- 토큰 불일치 또는 미전달 시 `401`
- 정상 토큰은 `X-Cache-Admin-Token` 헤더로 전달

운영 체크 포인트:

- 로그 키워드: `[ChatCache] HIT`, `[ChatCache] SAVED`
- 관리 API 접근 로그의 `401/404` 비율 점검
- `503` 발생 시 설정 누락(`enabled=true` + token 미설정) 여부를 즉시 확인

----------

## API 문서

### 현재 엔드포인트 계약

프론트엔드는 Backend BFF를 사용합니다. AI 서비스 직접 호출은 내부
토큰을 가진 backend/운영 경로에서만 허용합니다.

```
POST /api/ai/chat/completion  Backend BFF JSON 완료 응답
POST /api/ai/chat/stream      Backend BFF SSE 채팅
POST /api/ai/coach/analyze    Backend BFF SSE Coach 분석
POST /ai/chat/completion      AI 내부 JSON 완료 응답
POST /ai/chat/stream          AI 내부 SSE 채팅
POST /ai/coach/analyze        AI 내부 SSE Coach 분석
GET  /health                  기본 헬스 체크
```

채팅 요청의 canonical 필드는 `question`, `history`, `filters`, `style`이며
`message`/`conversation_id`는 현재 계약의 필드가 아닙니다.

```json
{
  "question": "2024년 LG에서 OPS가 가장 높은 선수 5명 알려줘",
  "history": null,
  "filters": null,
  "style": "markdown"
}
```

SSE v2가 필요하면 `X-AI-Event-Version: 2`를 전송합니다. 버전 협상과
이벤트 목록은 통합 저장소의 `docs/ai-service-api-contract.md`와
`contracts/ai-stream-v2.openapi.json`을 기준으로 합니다.

완료 응답은 `answer`, `data_sources`, `verified`, `strategy`, `cached`,
`error`, `perf` 필드를 포함합니다.
### 데이터 요청 정책
``` 
데이터 부족 시 MANUAL_BASEBALL_DATA_REQUIRED 페이로드 반환
```

 ### 임베딩 
 ``` 
 embeddings.py 
 ```

### cURL 예시

내부 API 호출에는 로컬에 설정한 `AI_INTERNAL_TOKEN`이 필요합니다.
운영에서는 Backend BFF를 통해 호출합니다.

```bash
# 채팅 완성 요청
curl -X POST http://localhost:8001/ai/chat/completion \
  -H "X-Internal-Api-Key: ${AI_INTERNAL_TOKEN:?set local token}" \
  -H "Content-Type: application/json" \
  -d '{"question":"2024년 LG에서 OPS가 가장 높은 선수 5명 알려줘"}'

# 내부 검색 진단
curl --get http://localhost:8001/ai/search/ \
  -H "X-Internal-Api-Key: ${AI_INTERNAL_TOKEN:?set local token}" \
  --data-urlencode 'q=야구 규정' --data-urlencode 'limit=5'

# 헬스 체크
curl http://localhost:8001/health

```

----------

## RAG 흐름

BEGA AI 서비스의 RAG(검색 증강 생성) 파이프라인은 다음 4단계로 구성됩니다:

### 1. 의도 라우팅

`app/ml/intent_router.py`의 규칙 기반 분류기가 사용자 질문의 의도를 파악합니다:

-   단순 통계 조회
-   순위 질문
-   용어 설명
-   비교 분석

### 2. 검색

**HyDE(Hypothetical Document Embeddings) 기법:**

-   질문과 관련된 가상의 문서를 생성하여 검색 품질 향상

**하이브리드 검색:**

-   **벡터 검색**: pgvector를 사용한 의미론적 유사도 검색
-   **FTS 검색**: 전문 검색을 통한 키워드 매칭
-   두 방식을 결합하여 정확도 최대화

검색 대상:

-   KBO 데이터베이스의 통계 데이터
-   `docs/kbo_metrics_explained.md` 등 정적 문서

### 3. 컨텍스트 생성

`app/core/renderers/`의 렌더러를 통해 검색된 데이터를 LLM 친화적 텍스트로 변환:

**예시:**

```python
# 원본 데이터
{"player": "김도영", "avg": 0.350, "hr": 20}

# 렌더링 후
"2024년 김도영은 0.350의 타율과 20개의 홈런을 기록했습니다."

```

**세이버메트릭스 계산:**

-   `app/core/kbo_metrics.py`를 사용하여 고급 지표 계산
-   ERA-, wRC+, OPS+ 등
-   선수별 순위 자동 산출

### 4. 답변 생성

최종 프롬프트 구성:

-   시스템 프롬프트 (`app/core/prompts.py`)
-   이전 대화 기록
-   생성된 컨텍스트

선택된 LLM(OpenRouter/Gemini)이 답변을 생성하고 `sse-starlette`를 통해 실시간 스트리밍

----------

## 벡터 스키마 및 데이터 수집

### 스키마 설정

새 로컬 DB는 아래 [로컬 통합 Docker Compose](#로컬-통합-docker-compose) 절차에 따라
`app/db/schema.sql`, 런타임 마이그레이션, 스키마 검증 순서로 준비합니다.
운영 DB에는 배포 절차의 승인된 migration role을 사용하세요.

### 초기 데이터 수집

`scripts/ingest_from_kbo.py` 스크립트는 내부 DB와 정적 문서를 벡터 데이터베이스에 적재합니다:

```bash
# AI 디렉토리에서 실행
PYTHONPATH=. .venv/bin/python scripts/ingest_from_kbo.py \
  --tables player_season_batting player_season_pitching kbo_metrics_explained
```

**스크립트 기능:**

1.  통계 데이터를 LLM 친화적 텍스트로 변환
2.  텍스트를 적절한 크기의 청크로 분할
3.  각 청크의 임베딩 생성
4.  `rag_chunks` 테이블에 업서트

### 오프라인 개발

임베딩 API 호출 없이 개발하려면:

```env
EMBED_PROVIDER=local
```

로컬 모드에서는 결정론적인 의사(pseudo) 벡터를 사용합니다.

----------

## 배포

### 현재 운영 배포 기준

운영 AI는 별도 공개 앱 서버가 아니라 OCI 운영 인스턴스의 Docker Compose
스택에서 실행됩니다. 프론트엔드는 Backend BFF를 호출하고, AI 서비스는
내부 토큰으로 보호된 내부 경로에서만 호출됩니다.

AI runtime cache 스키마는 애플리케이션 시작 시 DDL을 수행하지 않습니다.
운영자는 DDL 권한이 있는 migration role로 먼저 다음 migration을 실행하고,
검증이 끝난 뒤 `AI_DB_SCHEMA_MODE=managed`로 기동해야 합니다.

```bash
AI_SCHEMA_DB_URL='postgresql://...' \
  ./scripts/migrate_ai_runtime_schema.sh
export AI_DB_SCHEMA_MODE=managed
```

내부 KBO 데이터 동기화의 단일 JobRunr 스케줄러, 내구성 실행 상태,
수동 복구, 관측 지표 및 롤백 절차는
[`docs/data-sync-orchestration-runbook.md`](docs/data-sync-orchestration-runbook.md)를 따릅니다.

`vector` extension은 DB/DBA 사전 조건이며 위 migration이 설치하지 않습니다.
운영 스키마 계약 검증은 `scripts/validate_ai_runtime_schema.py`를 사용합니다.

### 로컬 통합 Docker Compose

로컬 전체 스택의 source of truth는 monorepo 루트의 `docker-compose.local.yml`입니다.
서비스 포트는 loopback에만 바인딩됩니다. 새 DB volume을 사용할 때는 AI를 managed 모드로
기동하기 전에 다음 순서로 스키마를 준비하세요.

```bash
# monorepo 루트에서
LOCAL_AI_DB_SCHEMA_MODE=managed LOCAL_EMBED_PROVIDER=local \
  docker compose --env-file /dev/null -f docker-compose.local.yml up -d postgres redis

docker compose --env-file /dev/null -f docker-compose.local.yml exec -T postgres \
  psql -v ON_ERROR_STOP=1 -U postgres -d bega_backend < bega_AI/app/db/schema.sql

AI_SCHEMA_DB_URL=postgresql://postgres:postgres@localhost:55437/bega_backend \
  ./bega_AI/scripts/migrate_ai_runtime_schema.sh
PYTHONPATH=./bega_AI \
AI_SCHEMA_DB_URL=postgresql://postgres:postgres@localhost:55437/bega_backend \
  ./bega_AI/.venv/bin/python bega_AI/scripts/validate_ai_runtime_schema.py

LOCAL_AI_DB_SCHEMA_MODE=managed LOCAL_EMBED_PROVIDER=local \
  docker compose --env-file /dev/null -f docker-compose.local.yml up -d ai-chatbot backend frontend
```

`55437`은 기본 로컬 PostgreSQL 포트입니다. 포트를 바꿨다면 `AI_SCHEMA_DB_URL`도 함께
바꾸세요. 운영체제/운영 DB에 migrations를 직접 적용하지 말고, 운영 배포 절차는
[`../docs/deploy-playbook.md`](../docs/deploy-playbook.md)와
[`../docker-compose.prod.yml`](../docker-compose.prod.yml)을 따르세요.

managed 모드는 시작 시 DDL을 수행하지 않습니다. 빈 RAG corpus는 `/ready`를 503으로
유지합니다. 내부 승인 데이터나 운영자 제공 데이터가 준비되기 전까지 임의 사실을 넣어
readiness를 통과시키지 마세요.

### 2026-12-16 로컬 통합 확인

- disposable PostgreSQL 16 + pgvector DB에서 RAG lifecycle, 물리 embedding generation 공존/롤백, Coach cache metrics 통합 테스트 28건 통과, `validate_ai_runtime_schema.py`는 `AI_SCHEMA_CONTRACT_OK`를 반환했습니다.
- Docker AI는 `AI_DB_SCHEMA_MODE=managed`, `EMBED_PROVIDER=local`로 기동했습니다. 저장소의 정적 지표 설명 문서를 공식 ingest 경로로 24개 청크 적재한 뒤 `/health`와 `/ready`가 모두 200이고 readiness 구성 요소가 모두 `UP`인 것을 확인했습니다. 적재 전 `RAG_CORPUS_EMPTY`가 503으로 보고된 동작도 유지됩니다.
- 같은 Compose 스택에서 프론트 `/home`은 200, 백엔드 홈 bootstrap은 경기일 3건과 실패/타임아웃 섹션 0건, 비시즌 날짜는 경기 0건을 반환했습니다.
- 공식 로컬 Docker 런처로 루트 `.env`의 `PGVECTOR_URL`을 Backend와 AI에 읽기 전용으로 연결했습니다. AI pool의 `SELECT 1`은 `default_transaction_read_only=on`으로 통과했고, 프론트 Vite 프록시의 `/api/matches/bounds`는 `hasData=true`, 경기 범위 `1982-03-28`–`2026-11-11`을 반환했습니다. Backend readiness HTTP 200, AI `/ready` `UP`, 프론트 HTTP 200을 확인했습니다.
- Canonical Guard `outside_regression` 로컬 읽기 전용 프로파일은 720개 operation에 14.17초가 걸렸습니다. `team_summary` p95는 43.5–45 ms, `team_advanced_metrics`는 31.8–34.3 ms, `team_last_game_date`는 12.4–12.6 ms였습니다. GitHub Actions가 쓰는 별도 비밀 DB 경로에서의 실제 nightly 시간은 아직 측정되지 않았습니다.
- Nightly JSON과 GitHub 단계 요약에는 모드별 지연 분포와 가장 느린 호출 10개의 연산·연도·팀을 기록합니다. 이 정보로 지연이 집중되는 사례를 확인할 수 있습니다.

### 성능 최적화

-   **캐싱:** 빈번한 쿼리 결과를 캐싱
-   **비동기 처리:** FastAPI의 비동기 기능 활용
-   **배치 임베딩:** 여러 청크를 한 번에 임베딩 생성
-   **연결 풀링:** PostgreSQL 연결 풀 최적화
-   **모니터링:**
    -   로깅: Python logging 모듈

### 프로덕션 체크리스트

-   [x] 운영 ingress TLS 구성: Cloudflare Origin 인증서를 Caddy가 사용하며, host 인증서 파일은 release preflight에서 확인
-   [x] 컨테이너 로그 로테이션: `json-file`, 파일당 10 MiB, 최대 3개
-   [x] AI HTTP 요청 rate limit: 채팅/Coach/음성/vision/debug별 한도 적용. 기본은 프로세스별이며 전용 Redis 공유 제한을 선택할 수 있음. [설정과 제한 범위](docs/ai-rate-limits.md)
-   [x] Prometheus 규칙 구성: AI p95, 5xx, queue, 비용 및 Coach `auto_brief`/`manual_detail` `FAILED_LOCKED` 알림 규칙 등록
-   [x] Coach `FAILED_LOCKED` 자동 복구 경로 구현: 기본 비활성, 운영 env로 opt-in, 쿨다운 및 사이클 상한 적용
-   [x] 일반 Coach matchup cache (`coach_analysis_cache`)의 `FAILED_LOCKED` backlog를 Prometheus gauge로 노출: metrics가 활성화된 경우 매 60초 기존 분류 로직으로 집계하고, 실패 사유는 allowlist/`unknown`으로 제한하며, 실패 시 마지막 정상 스냅샷·성공 시각을 보존. 다중 AI 프로세스는 Prometheus에서 최근 3분 이내에 성공한 가장 최신 인스턴스의 스냅샷 하나를 선택해 중복 합산을 방지함. poll 실패와 3분 이상 stale 상태도 별도 alert로 감지
-   [ ] 운영 secret 분리 배포: 중앙 source에서 backend/AI 런타임 파일을 생성하고 host release preflight 통과
-   [ ] 운영 규모 pgvector HNSW/IVFFlat 파라미터와 대표 쿼리 기준선 실측. [인덱스 보고서](docs/benchmarks/pgvector-index-comparison-20261216.md), [검색 경로 보고서](docs/benchmarks/rag-query-plans-20261216.md), [inline 인덱스 복구 절차](docs/inline-vector-index-recovery.md) 참조
-   [ ] PostgreSQL/Oracle 운영 백업 및 실제 복원 리허설 확인. [격리 PostgreSQL 리허설과 운영 절차](docs/backup-restore-rehearsal.md)
-   [ ] Alertmanager 운영 알림 수신 경로를 host에서 확인
-   [ ] 외부 LLM 기준 p95, timeout, 오류율을 수집해 SSE 타임아웃 값 조정 ([점검 절차](docs/ai-stream-timeouts.md))
-   [x] 다중 AI 프로세스용 Redis 공유 제한 구현 및 격리 검증. 운영 활성화에는 전용 Redis와 ACL 확인 필요
-   [x] Coach `auto_brief` 캐시 키(`question_signature="auto"`) 충돌 여부 점검
-   [x] Coach `auto` 모드 `COACH_BRIEF_MAX_OUTPUT_TOKENS` 적용 여부 점검
-   [x] 예측 페이지 요청 경로 전환 확인: `/api/predictions/my-vote/*` 미사용, `/api/predictions/my-votes` 사용

### 릴리즈 노트 (운영 반영)

-   **예측 페이지 AI 최적화(코치 연동)**
    -   핵심 경기/포스트시즌 경기만 `request_mode: auto_brief`로 자동 브리핑을 요청하고, 비핵심 경기에서는 AI 분석은 시작 시 자동 호출하지 않고 `AI 분석 요청` 버튼으로 진입형 요청으로 전환.
    -   자동/수동 브리핑 모두 `cache_state`, `request_mode`, `focus_signature`, `question_signature`를 메타로 노출해 캐시 관측을 고정.
    -   legacy 단건 투표 조회 API(`/api/predictions/my-vote/*`) 사용을 중단하고, 단건 경로 재출현을 운영 알람 대상으로 모니터링.
    -   예측 페이지는 단건 조회(`/api/predictions/my-vote/*`)를 더 이상 호출하지 않고 `POST /api/predictions/my-votes`로 교체.

### 참고 사항

-   **내부 데이터 동기화**: 승인된 내부 DB/sync 경로만 사용하며 외부 크롤링이나 야구 API 수집을 추가하지 않습니다. 데이터가 부족하면 `MANUAL_BASEBALL_DATA_REQUIRED`로 운영자 제공 데이터를 요청합니다.
-   **오프라인 개발**: `EMBED_PROVIDER=local`로 설정하여 API 호출 없이 개발 가능
-   **SSE 프록시**: 현재 배포의 ingress/proxy 설정에서 버퍼링과 타임아웃을 함께 점검
-   **임베딩 프로바이더**: 용도에 맞게 OpenRouter, Gemini, OpenAI 중 선택

----------

<div align="left"><a href="#top">⬆ 돌아가기</a></div>

----------
