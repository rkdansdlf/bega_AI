# RAG 검색을 `pgvector-db`로 전환하는 절차

챗봇의 문서 검색(RAG)을 외부 DB PC에서 운영 서버의 `pgvector-db`로 옮긴다.
SQL은 `app/db/pgvector_cutover/`에 있다. **각 단계는 운영자가 승인한 뒤 실행한다.**

## 배경 (2026-12-24 읽기 전용 조회)

| 항목 | `pgvector-db` | DB PC |
|---|---|---|
| `rag_chunks` | 220,966행 | 380,833행 |
| HNSW 인덱스 | 유효 (`vector`, 1.7GB) | 무효 |
| 벡터 검색 | 처음 0.3~0.9초, 반복 3ms | 8초 제한 초과 |
| 최신 경기 자료 | 2026-08-27 | 2026-12-21 |
| pgvector | 0.5.1 (`halfvec` 없음) | 0.8.6 |

`pgvector-db`에는 `content_tsv` 컬럼이 없어 키워드 검색이 실패한다.
`AI_DB_SCHEMA_MODE=managed`인 새 릴리스는 이 컬럼이 없으면 시작하지 않는다.
따라서 이 작업은 RAG 주소를 바꾸지 않더라도 다음 배포 전에 필요하다.

## 마이그레이션 005를 바로 실행하지 않는 이유

`content_tsv` 추가가 테이블과 모든 인덱스를 다시 만들고, 이어지는 두 UPDATE가
220,966행을 각각 다시 쓴다. 그동안 테이블이 잠긴다. 새 테이블을 옆에 만들어
교체하면 기존 테이블이 그대로 남고, 이후 005는 바꿀 행이 거의 없다.

로컬 비교(PostgreSQL 15, pgvector 0.5.1, 6,000행, CPU 1개): 005 직접 실행 10.2초,
새 테이블 생성 2.0초와 교체 0.1초.

## 알려진 한계

- 2026-08-28 이후 자료와 `game_summary`, `game_inning_scores` 등이 없다.
  크롤러가 `pgvector-db`에도 쓰도록 바꾸는 일은 크롤러 담당자의 작업이다.
- 야구 기록 조회(`AI_BASEBALL_DB_URL`)는 계속 DB PC를 쓴다.
- `embedding_model`이 기록돼 있지 않다. 이 절차는 값을 추정해 채우지 않는다.

## 1. 사전 점검

모든 항목을 만족해야 시작한다.

- [ ] 최근 백업이 있고 별도 DB에 복원해 봤다.
- [ ] 디스크 여유 8GB 이상 (새 테이블 약 3GB와 WAL).
- [ ] 메모리 `available` 3GB 이상.
- [ ] 크롤러와 수집 작업이 `pgvector-db`에 쓰지 않는다.
- [ ] `rag_chunks_next`, `rag_chunks_before_cutover`, `rag_chunks_after_cutover`가 없다.
- [ ] 임베딩 호환: 두 DB에서 `content_hash`가 같은 문서 20개 이상을 비교해 코사인
      유사도가 0.99 이상이다. (2026-12-24에는 2개만 비교했고 약 0.999였다.)

```bash
df -h / && free -m
```

```bash
docker exec "$(docker ps -q --filter label=com.docker.compose.service=pgvector-db)" psql -X -U postgres -d bega_backend -c "SELECT relname, relkind FROM pg_class WHERE relname LIKE 'rag_chunks%' AND relkind = 'r'"
```

## 2. 새 테이블 만들기

기존 테이블은 계속 읽을 수 있다. 서버 CPU가 1개라 백엔드가 느려질 수 있으므로
사용자가 적은 시간에 실행한다. 운영 소요 시간은 측정하지 않았다.

HNSW를 메모리에서 만들려면 행당 약 6.8KB, 전체 약 1.5GB가 필요하다. 컨테이너
한도가 768MB라 먼저 늘린다. 재시작은 필요 없다. **한도를 늘리지 않고
`build_mem`만 키우면 DB가 강제 종료될 수 있다.**

```bash
docker update --memory 2560m --memory-swap 2560m "$(docker ps -q --filter label=com.docker.compose.service=pgvector-db)"
```

SSH가 끊겨도 계속되도록 `tmux` 등에서 실행한다.

```bash
docker exec -i "$(docker ps -q --filter label=com.docker.compose.service=pgvector-db)" psql -X -U postgres -d bega_backend -v ON_ERROR_STOP=1 -v build_mem=1600MB < 01_build.sql
```

- 마지막 줄의 `rows`, `embedded`, `with_tsv`가 모두 같아야 한다.
- `hnsw graph no longer fits`가 나오면 메모리가 부족한 것이다. 실패는 아니지만 훨씬 느리다.
- 메모리 `available`이 500MB 밑으로 내려가거나 백엔드가 `unhealthy`가 되면 중단한다.
- 실패하면 `rag_chunks_next`만 확인 후 삭제하고 처음부터 다시 한다.

끝나면 한도를 되돌린다.

```bash
docker update --memory 768m --memory-swap 1536m "$(docker ps -q --filter label=com.docker.compose.service=pgvector-db)"
```

## 3. 교체

```bash
docker exec -i "$(docker ps -q --filter label=com.docker.compose.service=pgvector-db)" psql -X -U postgres -d bega_backend -v ON_ERROR_STOP=1 < 02_swap.sql
```

빌드 뒤 행이 추가·변경됐거나 인덱스가 준비되지 않았으면 `CUTOVER_ABORTED`로
멈추고 아무것도 바꾸지 않는다. 이때는 쓰는 작업을 멈추고 2단계를 다시 한다.
기존 테이블은 `rag_chunks_before_cutover`로 남는다.

## 4. 설정 변경

운영자가 서버의 환경 파일에서 직접 바꾼다. 값을 채팅이나 저장소에 남기지 않는다.
**되돌릴 수 있도록 이전 값을 안전한 곳에 보관한다.**

| 키 | 값 |
|---|---|
| `AI_RAG_DB_URL` | `POSTGRES_DB_URL`과 같은 `pgvector-db`의 `bega_backend` |
| `RAG_BACKEND` | `postgres` |
| `AI_VECTOR_INDEX` | `hnsw` |
| `AI_VECTOR_QUANTIZATION` | `none` |

`AI_BASEBALL_DB_URL`은 바꾸지 않는다. `ai-chatbot`만 다시 만든 뒤 확인한다.
이 절차는 최신 `main`으로 시험했다. 이전 릴리스에서 먼저 바꾸려면 따로 시험한다.

## 5. 확인

- [ ] `/ready`가 200이고 `rag_index`가 `UP`이다.
- [ ] 키워드 검색과 벡터 검색이 결과를 돌려준다.
- [ ] 로그에 `dropped ... stale row`가 반복되지 않는다. (표본 12,410건 중 1건만 해시 불일치)
- [ ] 이전 답변이 재사용되지 않도록 챗봇 응답 캐시를 비웠다. 별도 승인이 필요하다.

## 6. AI 스키마 마이그레이션

5단계가 끝난 뒤 다음 배포 전에 `scripts/migrate_ai_runtime_schema.sh`를 실행하고
`scripts/validate_ai_runtime_schema.py`가 `AI_SCHEMA_CONTRACT_OK`인지 확인한다.
005의 `metadata`와 `embedding_dim` UPDATE는 새 테이블에서 바꿀 행이 거의 없다.

## 되돌리기

| 시점 | 방법 |
|---|---|
| 교체 전 | `rag_chunks_next`를 삭제한다. |
| 교체 후, 6단계 전 | 4단계 설정을 되돌리고 필요하면 `03_rollback.sql`을 실행한다. |
| 6단계 후 | **설정만** 되돌린다. `03_rollback.sql`은 `ROLLBACK_REFUSED`로 거부한다. |

설정을 되돌리면 DB PC를 다시 쓴다. HNSW가 무효이므로 검색이 느리고 `/ready`는
503이다. `03_rollback.sql`은 교체 후 쓰인 행을 `rag_chunks_after_cutover`에 남긴다.

## 정리

며칠간 문제가 없으면 별도 승인을 받아 `rag_chunks_before_cutover`(약 2.7GB)를
삭제한다. 삭제하면 테이블 되돌리기는 할 수 없다.

## 시험 기록

2026-12-24 로컬 임시 DB에서 운영과 같은 테이블 정의, `extensions` 스키마,
PostgreSQL 15 + pgvector 0.5.1, 합성 데이터 6,000행으로 확인했다.

- 교체 전에는 키워드 검색이 실패하고, 교체 후에는 두 검색과 준비 상태 판정이 정상이다.
- 빌드 뒤 행이 바뀌면 교체가 중단되고 기존 테이블이 유지된다.
- 새 id 발급과 `(source_table, source_row_id)` upsert가 동작한다.
- 6단계 전에는 되돌리기가 동작하고, 후에는 거부된다.
- 6단계 전체와 스키마 검증이 통과한다.

운영 규모의 빌드 시간과 메모리 사용량, 이전 릴리스와의 조합은 시험하지 않았다.
