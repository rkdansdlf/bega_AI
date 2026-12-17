# Inline 벡터 인덱스 복구 절차

`RAG_EMBEDDING_STORE=inline`, `AI_VECTOR_QUANTIZATION=halfvec` 환경에서 `/ready`의 `rag_index`만 `RAG_VECTOR_INDEX_NOT_READY`이면 아래 순서로 확인한다. 운영 DB 변경은 승인된 운영자가 수행한다.

## 사전 확인

1. AI `/ready`에서 스토리지·스키마·벡터가 모두 UP인지 확인한다. 세대별 저장소를 사용한다면 이 절차를 적용하지 않고 세대 인덱스 절차를 따른다.
2. 대상 DB의 pgvector 버전이 0.7 이상이고 `rag_chunks.embedding` 차원이 설정과 같은지 확인한다. 현재 인덱스의 소유 테이블, 접근 방식, 연산자 클래스, 유효성을 확인한다.
3. 최근 운영 백업의 복원 성공을 격리 대상에서 확인한다. DB 서버의 여유 공간, 복제 지연, I/O 및 장기 트랜잭션을 확인하고 변경 시간과 중단 기준을 승인받는다. AI 런타임 계정보다 별도 운영 마이그레이션 역할을 사용한다.
4. 동일 이름의 인덱스가 이미 있으면 정의와 `indisvalid`, `indisready`를 먼저 확인한다. 무효 인덱스가 남아 있으면 `IF NOT EXISTS`가 복구를 건너뛸 수 있으므로 별도 검토한다.

카탈로그 확인 예시는 다음과 같다.

```sql
SELECT extversion FROM pg_extension WHERE extname = 'vector';
SELECT am.amname, op.opcname, i.indisvalid, i.indisready,
       pg_get_indexdef(i.indexrelid)
FROM pg_index i
JOIN pg_class x ON x.oid = i.indexrelid
JOIN pg_am am ON am.oid = x.relam
JOIN pg_opclass op ON op.oid = i.indclass[0]
WHERE i.indrelid = to_regclass('rag_chunks')
  AND am.amname IN ('hnsw', 'ivfflat');
```

## 생성과 검증

승인과 사전 확인이 끝나면 `app/db/create_halfvec_hnsw_index.sql`을 명시적 트랜잭션 밖에서 실행한다. 기존 IVFFlat 인덱스는 유지한다. `pg_stat_progress_create_index`와 DB 부하를 관찰하고 승인된 중단 기준을 따른다.

현재 `scripts/create_vector_index.py`는 일반 런타임 DB 설정을 사용한다. RAG DB가 분리된 환경에서는 이 스크립트를 복구 명령으로 사용하지 않는다. SQL 실행 전에 대상 연결이 실제 RAG PostgreSQL인지 운영자가 확인한다.

생성 후 카탈로그에서 `idx_rag_chunks_embedding_halfvec_hnsw`의 유효성과 준비 상태를 확인한다. 대표 검색의 `EXPLAIN`과 승인된 범위의 지연 측정을 확인하고 AI `/ready`가 200인지 확인한다. 작은 테이블에서는 플래너가 순차 조회를 선택할 수 있다.

## 복구

빌드 실패 시 기존 인덱스와 데이터는 유지한다. 무효 또는 신규 인덱스의 제거가 필요하면 소유와 사용 경로를 확인한 뒤 별도 승인을 받아 해당 신규 인덱스만 `DROP INDEX CONCURRENTLY`로 제거한다. 기존 인덱스 제거와 런타임 설정 변경은 별도 변경으로 검토한다.
