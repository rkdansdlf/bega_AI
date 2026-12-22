# Inline RAG halfvec HNSW 인덱스 복구 절차

## 적용 조건

AI의 PostgreSQL inline 검색이 `AI_VECTOR_QUANTIZATION=halfvec`와
`AI_VECTOR_INDEX=hnsw`를 사용하고 `/ready`에서
`RAG_VECTOR_INDEX_NOT_READY`가 확인될 때 적용한다. 현재 검색 인덱스는 유지한다.
물리 세대 저장소나 다른 차원을 사용하는 환경에는 이 SQL을 적용하지 않는다.

운영 DB 담당자가 대상 DB와 스키마, 실제 저장소 여유 공간, 인덱스 생성 부하,
최근 백업의 격리 복원 성공 기록을 확인하고 변경을 승인해야 한다.
DB 크기나 호스트 디스크 여유 공간만으로 대상 DB의 여유 공간을 판단하지 않는다.
기존 인덱스 크기와 격리 빌드 결과를 참고해 추가 인덱스, 임시 공간, WAL 및
복제 여유를 산정한다. 필요한 증빙이 없으면 작업을 중단한다.

## 읽기 전용 사전 점검

대상 DB에 연결하도록 운영자가 미리 설정한 PostgreSQL 서비스 연결을 사용한다.
접속 문자열과 비밀번호는 명령 기록이나 보고서에 남기지 않는다.
다음 SQL은 대상 스키마가 검색 경로에 있는 세션에서 실행한다.

```sql
BEGIN READ ONLY;
SELECT current_database(), current_schema(), current_setting('server_version');
SELECT extversion FROM pg_extension WHERE extname = 'vector';
SELECT format_type(atttypid, atttypmod) AS embedding_type
FROM pg_attribute
WHERE attrelid = to_regclass('rag_chunks') AND attname = 'embedding'
  AND NOT attisdropped;
SELECT pg_size_pretty(pg_database_size(current_database())) AS database_size,
       pg_size_pretty(pg_total_relation_size('rag_chunks'::regclass)) AS table_total;
SELECT c.relname, i.indisvalid, i.indisready,
       pg_size_pretty(pg_relation_size(c.oid)) AS index_size,
       pg_get_indexdef(c.oid) AS definition
FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
WHERE i.indrelid = to_regclass('rag_chunks')
ORDER BY c.relname;
SELECT phase FROM pg_stat_progress_create_index
WHERE relid = to_regclass('rag_chunks');
SELECT current_setting('archive_mode') AS archive_mode,
       archived_count, failed_count, last_archived_time, last_failed_time
FROM pg_stat_archiver;
COMMIT;
```

`vector(1536)`, 확장 지원 버전, 기존 인덱스 유효성을 확인한다.
같은 이름의 무효 인덱스나 진행 중인 빌드가 있으면 중단하고 DBA에게 전달한다.
`IF NOT EXISTS`는 무효 인덱스를 복구하지 않는다.
별도 운영 백업·복원 증빙, 공간 산정, 부하 한도, 중단 담당자와 변경 시간대를 기록한다.
WAL 아카이브 통계는 외부 스냅샷이나 복원 성공을 증명하지 않는다.
대상 DB 운영 시스템에서 최근 백업 식별자, 격리 복원 성공 시각과 검증 결과,
실제 가용 공간 및 인덱스 빌드 예상 소요 공간을 별도로 확인한다.

분리된 RAG DB에서는 `scripts/create_vector_index.py`가 일반 런타임 DB를
사용할 수 있다. 대상 연결을 확인하고 AI 런타임 계정보다 별도 마이그레이션
역할을 사용한다. pgvector 0.7 이상인지 확인한다.

## 승인 후 생성

대상 DB와 검색 경로가 사전 점검과 일치하는지 재확인한다.
저장소 루트에서 운영자가 설정한 `PGSERVICE`를 사용해 다음 파일을 실행한다.
명시적 트랜잭션 안에서는 실행하지 않는다.

```sh
psql -X --set ON_ERROR_STOP=1 --file bega_AI/app/db/create_halfvec_hnsw_index.sql
```

빌드 중에는 `pg_stat_progress_create_index`, DB 저장소·복제 지연,
서비스 지연과 오류율을 관찰한다. 승인된 한도를 넘으면 DBA가 빌드 중단 여부를
판단한다. 기존 인덱스를 제거하는 옵션이나 전체 스키마 마이그레이션을 실행하지 않는다.

## 검증과 복구

사전 점검 SQL을 다시 실행해 신규 인덱스의 `indisvalid`와 `indisready`가
모두 참인지, 표현식과 연산자 클래스가 halfvec(1536)과 일치하는지 확인한다.
기존 인덱스도 유효해야 한다. 다음은 실행 없는 계획 점검 예시다.
실제 검색 조건은 승인된 조회에서 별도로 확인한다.

```sql
EXPLAIN
SELECT id FROM rag_chunks
WHERE embedding IS NOT NULL
ORDER BY (embedding::halfvec(1536)) <=>
  (array_prepend(1::real, array_fill(0::real, ARRAY[1535]))::vector)::halfvec(1536)
LIMIT 10;
```

AI의 `/ready`에서 `rag_index`가 UP인지 확인하고 검색 지연과 오류율을
기준선과 비교한다. 인덱스가 유효해도 플래너가 사용하지 않으면 실제 검색 SQL과
통계를 검토한다. 운영 검증 결과를 기록하기 전에는 복구 완료로 표시하지 않는다.

생성이 실패하면 기존 인덱스와 서비스 설정을 유지하고 상태를 기록한다.
무효 신규 인덱스 정리나 유효 신규 인덱스 제거는 DBA가 영향과 복구 계획을
검토해 별도 승인한 후 수행한다. 데이터 변경과 기존 인덱스 제거는 이 절차에 포함하지 않는다.
