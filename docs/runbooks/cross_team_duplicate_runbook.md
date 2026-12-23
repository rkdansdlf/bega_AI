# BEGA AI 교차 팀 중복 선수-시즌(72쌍) 정리 운영 런북

`bega_AI` PR #62(`feat/ai-data-integrity-and-coach-split`) 머지 이후, 스테이징 및 프로덕션 환경에서 교차 팀 중복 시즌 행을 안전하게 퇴출하고 DB 재유입 방지 트리거와 Nightly CI 감사를 활성화하기 위한 실행·롤백 런북입니다.

## 1. 배경 및 대상 범위

사전 감사 기준 중복 72쌍(144행, `ACTIVE` RAG 청크 156개)은 아래 4개 버킷으로 분류됩니다.

| 버킷 | 쌍 수 | 기본 처리 정책 |
| --- | ---: | --- |
| `same_franchise` | 30 | 구단 별칭(예: `OB`→`DB`) 중 현대 코드 행 유지, 통계 무손실(`EXACT`/`SURVIVOR_SUPERSET`)일 때만 자동 퇴출 |
| `one_game_team` | 2 | 정규시즌 경기 기록(`game_stats`)에 출장 기록이 있는 팀 행 유지 |
| `multi_game_team` | 4 | 시즌 중 트레이드 정상 데이터로 양쪽 유지 (`KEEP_BOTH_TRADE`, 통계 완전 동일 시 `REVIEW_REQUIRED`) |
| `no_evidence` | 36 | 출장 근거 없음 → `UNRESOLVED` 유지 (선택적 외부 공식 기록 보강 후 처리 가능) |

> **원칙**: `stat_diff_status`가 `EXACT` 또는 `SURVIVOR_SUPERSET`이 아닌 행, 3행 이상 중복 그룹, 가상/대표 선수(`타자대표_1983` 등)는 자동 퇴출되지 않고 `REVIEW_REQUIRED`로 격리됩니다.

## 2. 사전 준비 및 환경 변수

### 2-1. 코드 동기화 및 로컬 테스트 확인

PR #62가 `main`에 머지된 상태에서 실행합니다.

```bash
git checkout main
git pull --ff-only origin main

pytest tests/test_cross_team_duplicate_workflow.py \
       tests/test_resolve_unresolved_cross_team_csv.py
```

### 2-2. 환경 변수 설정

단일 DB 환경이면 `AI_RAG_DB_URL`을 생략할 수 있으며(`AI_BASEBALL_DB_URL`로 폴백), 분리 DB 환경이면 두 URL을 각각 지정합니다.

```bash
export AI_BASEBALL_DB_URL="postgresql://<user>:<pass>@<host>:<port>/<baseball_db>"
export AI_RAG_DB_URL="postgresql://<user>:<pass>@<host>:<port>/<rag_db>"
export RUN_TS="$(date +%Y%m%d_%H%M%S)"
export BACKUP_DIR="reports/cross_team_backup_${RUN_TS}"
mkdir -p reports "${BACKUP_DIR}"
```

> **스테이징 선행 원칙**: 프로덕션 실행 전 스테이징(또는 프로덕션 스냅샷 복원 DB)에서 **Phase 1 → Phase 2(dry-run & apply) → 롤백 리허설 → 재적용 → Phase 3 → Phase 4**를 최소 1회 완주한 뒤 프로덕션에 적용합니다.

> **크롤러 선행 조율**: 시즌 테이블은 크롤러 소유입니다. Phase 2 `--apply` 전에 크롤러 writer를 현대 팀 코드로 맞추지 않으면 퇴출한 구코드 행이 다시 적재될 수 있습니다.

> **실행 값 기록**: `RUN_TS`와 `BACKUP_DIR`은 작업 기록에 남깁니다. 셸을 새로 열면 다시 `export`해야 하며, 새 `date` 값을 쓰면 기존 백업을 가리키지 못합니다.

## 3. Phase 1: 읽기 전용 Decision CSV 생성 (Step 1)

`generate_cross_team_decision_csv.py`는 읽기 전용 트랜잭션(`default_transaction_read_only=on`)으로만 동작합니다.

```bash
python scripts/generate_cross_team_decision_csv.py \
  --baseball-db-url "${AI_BASEBALL_DB_URL}" \
  --rag-db-url "${AI_RAG_DB_URL}" \
  --output "reports/cross_team_duplicate_decisions_${RUN_TS}.csv"
```

### 검수 체크리스트

* \[ \] CSV 생성 종료 코드 `0` 확인
* \[ \] `REVIEW_REQUIRED` 행이 있다면 통계 차이(`stat_diff_status`)와 선수명을 직접 확인
* \[ \] `rag_action` 컬럼에서 생존 행의 `ACTIVE` 청크가 `0`인(검색 공백 위험) 쌍이 있는지 확인
* \[ \] **1차 운영 권장**: 외부 기록 보강 없이 확실한 `same_franchise`/`one_game_team` 쌍부터 먼저 정리하고, `UNRESOLVED` 36쌍은 Phase 1.5로 후속 처리 가능

## 4. Phase 1.5 (선택): `UNRESOLVED` 36쌍 외부 공식 기록 보강

DB와 네트워크를 전혀 사용하지 않는 순수 CSV 도구로 `UNRESOLVED` 쌍을 해소합니다.

```bash
# 1) 운영자 입력용 템플릿 추출
python scripts/resolve_unresolved_cross_team_csv.py export-template \
  --decision-csv "reports/cross_team_duplicate_decisions_${RUN_TS}.csv" \
  --output "reports/unresolved_external_lookup_template_${RUN_TS}.csv"
```

추출된 템플릿에서 아래 3개 컬럼을 채워 `unresolved_external_lookup_filled_${RUN_TS}.csv`로 저장합니다.

* `official_team_codes`: 해당 정규시즌 공식 소속 팀 코드(복수 팀 트레이드 시 `LG|SSG`처럼 `|` 구분)
* `source_url`: KBO 공식 기록 페이지 등 근거 URL
* `reviewer_note`: 검토 메모(선택)

```bash
# 2) 보강 결과 병합
python scripts/resolve_unresolved_cross_team_csv.py merge \
  --decision-csv "reports/cross_team_duplicate_decisions_${RUN_TS}.csv" \
  --external-csv "reports/unresolved_external_lookup_filled_${RUN_TS}.csv" \
  --output "reports/cross_team_duplicate_decisions_enriched_${RUN_TS}.csv"
```

Phase 1.5를 수행했다면 아래 Phase 2의 `DECISION_CSV`에 `*_enriched_*.csv` 경로를 지정합니다.

```bash
export DECISION_CSV="reports/cross_team_duplicate_decisions_${RUN_TS}.csv"
# 보강 CSV 사용 시 위 줄 대신 아래 줄 사용:
# export DECISION_CSV="reports/cross_team_duplicate_decisions_enriched_${RUN_TS}.csv"
```

## 5. Phase 2: 중복 행 퇴출 및 RAG 청크 3단계 전이 (Step 2)

`retire_cross_team_duplicates.py`는 `--apply`를 명시하지 않으면 항상 **Dry-run**으로 동작합니다. 실제 적용 시 변경 직전 `backup_manifest.json`을 `${BACKUP_DIR}`에 기록한 뒤 `DELETE_PENDING → 시즌 행 삭제 → DELETED` 순으로 전이합니다.

### 5-1. Dry-run 실행 (필수)

```bash
python scripts/retire_cross_team_duplicates.py apply \
  --baseball-db-url "${AI_BASEBALL_DB_URL}" \
  --rag-db-url "${AI_RAG_DB_URL}" \
  --decision-csv "${DECISION_CSV}" \
  --backup-dir "${BACKUP_DIR}"
```

Dry-run 출력에서 퇴출 예정 행 수, 전이 예정 `rag_chunks` 수, RAG 검색 공백으로 차단(blocked)된 쌍이 있는지 확인합니다.

### 5-2. RAG 검색 공백(Search Gap) 대응 옵션

생존 행에 `ACTIVE` RAG 청크가 없는 쌍이 탐지되면 기본적으로 해당 쌍은 안전하게 차단됩니다. 상황에 맞게 옵션을 선택합니다.

* **권장(재인덱싱 연계)**: `--reindex-cmd`로 생존 행 재인덱싱 명령을 연결 (사용 가능 플레이스홀더: `{table}`, `{player_id}`, `{season}`, `{survivor_row_id}`, `{survivor_team}`)
* **보수적 분리 실행**: `--skip-blocked`를 붙여 검색 공백이 없는 쌍만 먼저 퇴출하고, 차단된 쌍은 재인덱싱 후 재실행
* **예외 허용**: 검색 공백을 감수하고 강제 진행할 때만 `--allow-rag-gap` 사용

`--reindex-cmd`는 `--apply`에서만 실행되므로 Dry-run에는 해당 쌍이 차단으로 표시됩니다.

### 차단·검토 대상 처리

Phase 4 감사는 `same_franchise`/`one_game_team` 쌍이 **하나라도 남으면 실패**합니다. `--skip-blocked`로 건너뛴 쌍과 이 두 버킷의 `REVIEW_REQUIRED` 쌍을 모두 해소한 뒤 Phase 3\~4로 넘어갑니다.

* `REVIEW_REQUIRED`: 검토 후 승인하는 행만 CSV의 `decision`을 `RETIRE_ROW_A`/`RETIRE_ROW_B`로 바꾸고, `survivor_row_id`/`retire_row_id`/`survivor_team`/`retire_team`이 그 결정과 일치하는지 확인합니다(비어 있으면 채웁니다).
* 차단 해소 후 재실행: `apply`는 `backup_manifest.json`이 이미 있는 디렉터리를 거부하므로 **새 `BACKUP_DIR`**을 지정하고 Decision CSV를 다시 생성합니다.
* 배치를 나눠 실행했다면 `finalize-pending`, `rollback`, `audit --backup-dir`를 **백업 디렉터리마다** 실행합니다.

### 5-3. 실제 적용 (`--apply`)

2단계 검증(`DELETE_PENDING` 상태에서 검색 결과 스모크 테스트 후 `DELETED` 확정)을 권장합니다.

```bash
# 1단계: 백업 매니페스트 작성 + RAG 청크 DELETE_PENDING 전환 + 중복 시즌 행 삭제
python scripts/retire_cross_team_duplicates.py apply \
  --baseball-db-url "${AI_BASEBALL_DB_URL}" \
  --rag-db-url "${AI_RAG_DB_URL}" \
  --decision-csv "${DECISION_CSV}" \
  --backup-dir "${BACKUP_DIR}" \
  --skip-blocked \
  --stop-at-delete-pending \
  --apply
```

> `010_rag_chunks_index_status.sql` 계약에 따라 `DELETE_PENDING` 상태 청크는 즉시 검색에서 제외됩니다. 이 시점에서 주요 선수 질의 스모크 테스트를 수행하고, 이상이 없으면 `finalize-pending`으로 확정합니다.

```bash
# 2단계: finalize-pending Dry-run 확인 후 실제 확정 (DELETE_PENDING -> DELETED)
python scripts/retire_cross_team_duplicates.py finalize-pending \
  --rag-db-url "${AI_RAG_DB_URL}" \
  --backup-dir "${BACKUP_DIR}"

python scripts/retire_cross_team_duplicates.py finalize-pending \
  --rag-db-url "${AI_RAG_DB_URL}" \
  --backup-dir "${BACKUP_DIR}" \
  --apply
```

### 5-4. 후속 갱신

`apply` 출력의 `FOLLOW-UP for seasons [...]`에 나온 시즌마다 `populate_stat_rankings.py`와 `populate_team_derived_aggregates.py`를 `--season`으로 재실행하고, `coach_analysis_cache`와 챗 캐시를 무효화합니다.

> **백업 보관**: `${BACKUP_DIR}/backup_manifest.json`은 롤백 및 사후 감사에 필요하므로 프로덕션 안정화 확인 전까지 삭제하지 말고 안전한 저장소에 보관합니다.

## 6. Phase 3: 재유입 방지 DB 트리거 활성화 (Step 3)

### 사전 확인

* \[ \] Phase 2 중복 행 퇴출 및 `finalize-pending` 완료
* \[ \] 크롤러/적재 배치가 구단 구코드(`OB` 등) 대신 현대 팀 코드로 기록하도록 반영됨

### 6-1. 마이그레이션 012 적용

`012` 파일만 직접 적용합니다(`lock_timeout = '5s'`, 재실행 가능).

```bash
psql "${AI_BASEBALL_DB_URL}" --set ON_ERROR_STOP=1 \
  --file app/db/migrations/012_cross_team_duplicate_guard.sql
```

분리 DB 환경이면 RAG DB에도 적용해 `trg_guard_rag_chunks_retired_season_source`를 설치합니다.

```bash
psql "${AI_RAG_DB_URL}" --set ON_ERROR_STOP=1 \
  --file app/db/migrations/012_cross_team_duplicate_guard.sql
```

> **`migrate_ai_runtime_schema.sh` 주의**: 이 스크립트는 `CROSS_TEAM_DUPLICATE_GUARD_ENABLED=true`일 때 `012`를 포함하지만, `001`\~`011` AI 런타임 마이그레이션도 대상 DB에 모두 실행합니다. 야구 DB에는 사용하지 않습니다. AI DB의 배포 절차에서 이 스크립트를 쓰는 환경은 가드를 계속 유지하려면 해당 변수를 설정해 둡니다.

> **분리 DB 환경의 한계**: RAG DB에 시즌 테이블이 없으면 RAG 트리거는 설치되어도 검사를 건너뜁니다. 이 경우 고아 청크는 Nightly 감사로만 탐지됩니다.

### 6-2. 트리거 설치 확인

```bash
psql "${AI_BASEBALL_DB_URL}" -c "
SELECT event_object_table, trigger_name, action_timing, event_manipulation
FROM information_schema.triggers
WHERE trigger_name IN (
  'trg_guard_psb_same_franchise_dup',
  'trg_guard_psp_same_franchise_dup',
  'trg_guard_rag_chunks_retired_season_source'
)
ORDER BY event_object_table, trigger_name;
"
```

### 6-3. 통제된 백필 시 일시 우회 방법

관리 목적의 마이그레이션이나 백필 트랜잭션에서 트리거를 일시 우회해야 할 때는 해당 트랜잭션 내부에서만 아래 설정을 사용합니다.

```sql
BEGIN;
SET LOCAL bega.skip_duplicate_guard = 'on';
-- 통제된 백필 SQL 실행
COMMIT;
```

## 7. Phase 4: 사후 감사 및 Nightly CI 게이트 활성화 (Step 4)

### 7-1. 즉시 사후 재감사 실행

```bash
python scripts/audit_cross_team_duplicates.py \
  --baseball-db-url "${AI_BASEBALL_DB_URL}" \
  --rag-db-url "${AI_RAG_DB_URL}" \
  --max-unresolved 36 \
  --fail-on-delete-pending \
  --require-db-guards \
  --backup-dir "${BACKUP_DIR}" \
  --output "reports/cross_team_reaudit_${RUN_TS}.json"
```

종료 코드 `0`을 확인합니다. 리포트의 `pairs_by_bucket`에 `same_franchise`/`one_game_team`이 없고, `rag.delete_pending_total`과 `rag.orphan_active_chunks_total`이 `0`, `db_guards`가 모두 `true`여야 합니다. 이번 작업과 무관한 기존 고아 `ACTIVE` 청크가 있어도 감사는 실패합니다.

### 7-2. GitHub Actions Nightly 게이트 활성화

`.github/workflows/canonical-guard-nightly.yml`의 `cross-team-duplicate-reaudit` 잡은 Repository Variable로 제어됩니다.

1. GitHub 저장소 **Settings → Secrets and variables → Actions → Variables** 이동
2. 아래 변수 등록/수정:
   * `CROSS_TEAM_REAUDIT_ENABLED` = `true`
   * `CROSS_TEAM_MAX_UNRESOLVED` = `36` *(Phase 1.5로 `UNRESOLVED`를 줄일 때마다 남은 건수에 맞춰 하향 조정)*
3. **Secrets** 탭 확인
   * 야구 DB: `CANONICAL_GUARD_DB_URL_RO` → `POSTGRES_DB_URL` → `DB_URL` 순으로 사용
   * RAG DB: `POSTGRES_DB_URL` → `DB_URL` 순으로 사용(둘 다 없으면 야구 DB URL로 폴백)
   * 분리 DB 환경이면 `CANONICAL_GUARD_DB_URL_RO`(야구)와 `POSTGRES_DB_URL`(RAG)을 **둘 다** 설정
4. Actions 탭에서 `Canonical Guard Nightly` 워크플로를 `workflow_dispatch`로 수동 1회 실행해 `Cross-team Duplicate Re-audit` 잡이 그린인지 검증

## 8. 비상 롤백 절차

### 시나리오 A: Phase 2 퇴출 행 및 RAG 청크 원복

`backup_manifest.json`을 이용해 삭제된 시즌 행과 `rag_chunks.index_status`를 원복합니다.

```bash
# 1) 롤백 Dry-run 확인
python scripts/retire_cross_team_duplicates.py rollback \
  --baseball-db-url "${AI_BASEBALL_DB_URL}" \
  --rag-db-url "${AI_RAG_DB_URL}" \
  --backup-dir "${BACKUP_DIR}"

# 2) 실제 롤백 실행
python scripts/retire_cross_team_duplicates.py rollback \
  --baseball-db-url "${AI_BASEBALL_DB_URL}" \
  --rag-db-url "${AI_RAG_DB_URL}" \
  --backup-dir "${BACKUP_DIR}" \
  --apply
```

> **Phase 3 이후 롤백**: `rollback`은 복구 트랜잭션에서 `bega.skip_duplicate_guard`를 켜므로 트리거를 해제할 필요가 없습니다. 다만 복구하면 중복이 다시 생기므로 `CROSS_TEAM_REAUDIT_ENABLED`를 `false`로 전환합니다.

> **리허설 후 재적용**: 같은 `BACKUP_DIR`로는 `apply`할 수 없으므로 새 디렉터리를 지정합니다.

### 시나리오 B: `012` 트리거가 정상 적재 배치를 차단할 때 긴급 해제

크롤러가 예상치 못한 구코드로 적재를 시도해 배치가 중단되면 아래 SQL로 트리거만 즉시 비활성화(제거)합니다.

```bash
psql "${AI_BASEBALL_DB_URL}" -v ON_ERROR_STOP=1 -c "
SET lock_timeout = '5s';
DROP TRIGGER IF EXISTS trg_guard_psb_same_franchise_dup ON public.player_season_batting;
DROP TRIGGER IF EXISTS trg_guard_psp_same_franchise_dup ON public.player_season_pitching;
DROP TRIGGER IF EXISTS trg_guard_rag_chunks_retired_season_source ON public.rag_chunks;
RESET lock_timeout;
"
```

분리 DB 환경이면 `AI_RAG_DB_URL`에서도 `DROP TRIGGER IF EXISTS trg_guard_rag_chunks_retired_season_source ON public.rag_chunks;`를 실행합니다. 또한 트리거 해제 기간 동안 Nightly CI 실패를 막으려면 GitHub Repository Variable `CROSS_TEAM_REAUDIT_ENABLED`를 일시적으로 `false`로 전환하고, 크롤러 수정 후 Phase 3\~4를 재실행합니다.

## 9. 최종 완료 체크리스트

* \[ \] 스테이징 드라이런·적용·롤백 리허설 통과
* \[ \] 프로덕션 `backup_manifest.json` 안전 보관 확인
* \[ \] 프로덕션 `apply` 및 `finalize-pending` 완료 (`DELETE_PENDING` 0건)
* \[ \] `012_cross_team_duplicate_guard.sql` 트리거 3종 설치 확인
* \[ \] `audit_cross_team_duplicates.py --require-db-guards --fail-on-delete-pending` 종료 코드 `0`
* \[ \] GitHub Actions `CROSS_TEAM_REAUDIT_ENABLED=true` 설정 및 수동 워크플로 통과