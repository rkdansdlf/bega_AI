# pgvector 인덱스 비교

PostgreSQL 16과 pgvector에서 네트워크가 차단된 임시 컨테이너로 측정했습니다. 운영 DB에는 접속하지 않았습니다.

## 재현

저장소 루트에서 로컬에 캐시된 `pgvector/pgvector:pg16` 이미지와 Docker를 사용합니다.

```bash
bega_AI/.venv/bin/python bega_AI/scripts/benchmark_pgvector_indexes.py > pgvector-results.json
```

컨테이너는 네트워크와 영속 볼륨 없이 실행됩니다. 데이터 생성과 인덱스 빌드에 CPU와 메모리가 필요합니다.

## 측정 조건

서로 다른 합성 1,536차원 벡터 10,000개와 별도 쿼리 20개를 사용했습니다. 원본 vector 코사인 거리의 정확한 상위 10개를 기준으로 halfvec 검색 recall@10을 계산했습니다. 지연은 SQL 실행 시간을 포함한 순차 단일 세션 측정입니다. 각 설정의 첫 쿼리에 대해 EXPLAIN ANALYZE와 BUFFERS를 확인했습니다.

HNSW는 m=16, ef_construction=64, 빌드 10.056초, 40968192바이트였습니다. IVFFlat은 lists=100, 빌드 1.126초, 41549824바이트였습니다.

| 설정 | p50 ms | p95 ms | recall@10 | 첫 쿼리 계획 |
| --- | ---: | ---: | ---: | --- |
| hnsw.ef_search=40 | 1.1865 | 2.5827 | 0.19 | Limit → Index Scan |
| hnsw.ef_search=100 | 1.726 | 1.9983 | 0.38 | Limit → Index Scan |
| hnsw.ef_search=200 | 2.82 | 3.4117 | 0.57 | Limit → Index Scan |
| hnsw.ef_search=400 | 4.193 | 4.4074 | 0.835 | Limit → Index Scan |
| hnsw.ef_search=800 | 26.2135 | 29.2049 | 1 | Limit → Sort → Seq Scan |
| ivfflat.probes=1 | 0.2545 | 0.3701 | 0.02 | Limit → Index Scan |
| ivfflat.probes=5 | 0.4345 | 0.5547 | 0.12 | Limit → Index Scan |
| ivfflat.probes=10 | 0.5565 | 0.7236 | 0.215 | Limit → Index Scan |
| ivfflat.probes=20 | 0.932 | 1.3027 | 0.38 | Limit → Index Scan |
| ivfflat.probes=50 | 22.689 | 28.0883 | 1 | Limit → Sort → Seq Scan |
| ivfflat.probes=100 | 26.1495 | 26.4209 | 1 | Limit → Sort → Seq Scan |

버퍼 수와 실행 계획 시간은 [측정 결과](pgvector-index-comparison-20261216.json)에 기록했습니다.

균일 난수 벡터의 분포는 실제 임베딩과 다릅니다. 작은 표본에서 측정한 수치로 운영 파라미터를 결정하지 않습니다. 높은 탐색 설정에서는 플래너가 순차 스캔을 선택했습니다. 운영 데이터의 대표 쿼리, 필터, 동시성 및 허용 recall을 확인한 뒤 설정을 결정해야 합니다.
