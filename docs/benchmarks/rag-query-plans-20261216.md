# RAG 검색 실행 계획 측정

실제 PostgreSQL `similarity_search`를 호출해 필터와 혼합 검색의 지연시간 및 실행 계획을 비교한다. 운영 DB에는 연결하지 않는다.

## 재현

로컬에 `pgvector/pgvector:pg16`과 AI 의존성이 설치된 `kbo-platform-local-ai-chatbot:latest` 이미지가 필요하다. 이미지는 내려받지 않는다.

```bash
bega_AI/.venv/bin/python bega_AI/scripts/benchmark_rag_query_plans.py --rows 50000 > rag-query-plans.json
```

기본 10,000건이며 1,000~100,000건을 지정할 수 있다. 임시 PostgreSQL은 tmpfs와 네트워크가 없는 컨테이너에서 실행된다. AI 측정 컨테이너는 해당 컨테이너의 네트워크 네임스페이스만 공유한다. 데이터와 인덱스는 종료 시 제거된다. 크기에 따라 메모리와 CPU가 상당히 필요하다.

## 측정 방법

- 합성 벡터와 가상 필터 값만 사용한다. 활성·오래된 행, 해시 불일치 및 비활성 세대 일부를 포함한다.
- 필터 없음, 시즌·팀, 시즌·팀·선수·출처, 시즌·팀 혼합 검색을 실행한다. 각 조건에서 서로 다른 쿼리 8개를 사용한다.
- 실제 검색 결과를 인덱스 스캔과 비트맵 스캔을 비활성화한 동일 검색의 결과와 비교한다. 일치율은 정확 검색 상위 결과에 대한 ID 교집합 비율이다.
- 기본 플래너와 진단용 `enable_sort=off`를 각각 측정한다. 반복 탐색 진단에서는 `hnsw.iterative_scan=strict_order`와 `hnsw.max_scan_tuples=20000`도 적용한다. 후자는 인덱스 선택 가능성과 비용을 확인하는 실험이며 운영 설정으로 사용하지 않는다.
- p50과 p95는 Python 검색 호출 전체의 순차 경과시간이다. 첫 쿼리의 `EXPLAIN (ANALYZE, BUFFERS)`에서 인덱스와 노드, 실행시간, 버퍼 수를 별도로 기록한다. 준비된 SQL 계획 재사용은 비활성화한다.

혼합 검색의 동점과 후보 순서는 계획에 따라 달라질 수 있다. 합성 벡터와 필터 분포, 순차 단일 세션은 운영 검색의 의미 품질, 동시성 또는 실제 데이터 분포를 대표하지 않는다. 운영 파라미터 변경 전 대표 쿼리와 실제 분포에서 재측정해야 한다.

## 50,000건 측정 결과

PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1), pgvector 1.0.0, 쿼리 조건별 8개 표본이다. ef_search=100 결과를 요약했다.

| 조건 | 플래너 | p95 ms | 정확 검색 일치율 | 첫 계획 HNSW |
| --- | --- | ---: | ---: | --- |
| unfiltered | default | 158.1133 | 1.0 | 아니요 |
| unfiltered | sort_disabled | 4.5013 | 0.125 | 예 |
| unfiltered | sort_disabled_iterative | 4.8751 | 0.125 | 예 |
| season_team | default | 11.6337 | 1.0 | 아니요 |
| season_team | sort_disabled | 65.2971 | 0.1125 | 예 |
| season_team | sort_disabled_iterative | 65.2003 | 0.1125 | 예 |
| entity_filtered | default | 2.5465 | 1.0 | 아니요 |
| entity_filtered | sort_disabled | 68.2637 | 0.3375 | 예 |
| entity_filtered | sort_disabled_iterative | 70.6439 | 0.3375 | 예 |
| hybrid_filtered | default | 8.2582 | 1.0 | 아니요 |
| hybrid_filtered | sort_disabled | 266.977 | 0.1125 | 예 |
| hybrid_filtered | sort_disabled_iterative | 257.4691 | 0.1125 | 예 |

기본 플래너는 첫 쿼리에서 필터 인덱스 또는 정렬을 선택했다. 정렬 비용을 진단용으로 조정하면 HNSW가 선택됐지만 일부 조건에서 정확 검색과의 일치율이 낮았고 혼합 검색 지연도 증가했다. 반복 탐색을 추가한 진단에서도 이 표본의 일치율은 개선되지 않았다. 이 결과로 운영 설정을 변경하지 않았다.

전체 설정과 버퍼 수는 [1만 건](rag-query-plans-20261216.json), [5만 건](rag-query-plans-50000-20261216.json) 결과에 있다. 실제 운영 데이터 규모와 분포는 확인하지 못했다.

## 운영 검색 계획 관측

운영 AI 이미지의 검색 SQL을 읽기 전용 트랜잭션에서 `EXPLAIN (FORMAT JSON)`으로 확인했다. 벡터 SQL이 실행되기 전에 커서에서 EXPLAIN으로 바꾸는 방식을 격리 PostgreSQL에서 먼저 검증했다. 합성 단위 벡터와 시즌·팀 필터, 혼합 검색 키워드를 사용했다. [관측 결과와 이미지 식별자](rag-production-plan-observation.json)를 참고한다.

- 필터 없음과 시즌·팀 검색은 병렬 순차 스캔과 정렬을 선택했다. 벡터 인덱스는 선택되지 않았다.
- 혼합 검색은 텍스트 인덱스와 기본 키 인덱스를 사용했으며 벡터 경로는 순차 스캔이었다.
- 계획은 실행 시간, 검색 정확도, 동시 부하를 입증하지 않는다. 운영 HNSW 인덱스 생성과 파라미터 조정은 별도 변경 절차와 백업 확인이 필요하다.
- 최초 두 번의 점검은 운영 코드의 실행 경계를 잘못 가정해 읽기 전용 검색을 시도했다. 두 번째는 2초 제한으로 취소됐다. 이후 격리 환경에서 커서 차단을 검증하고 EXPLAIN만 실행했다. 운영 데이터 변경은 수행하지 않았다.
