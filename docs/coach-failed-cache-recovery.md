# Coach 캐시 실패 대응

## 감지

Prometheus의 `CoachFailedLockedCacheBacklogDetected`는 실패 잠금이 5분 지속되면 경고합니다. `CoachFailedLockedCacheMetricsPollFailed`와 `CoachFailedLockedCacheMetricsSnapshotStale`이 발생하면 먼저 AI 런타임 DB 연결과 스키마를 확인합니다. 스냅샷이 오래되면 backlog 값만으로 현재 상태를 판단하지 않습니다.

`ai_coach_failed_locked_cache_entries`의 `failure_reason`은 허용된 코드와 `unknown`만 표시합니다. 여러 AI 인스턴스가 같은 DB를 조회하므로 경보 규칙은 최근 3분 이내 성공한 최신 스냅샷 하나를 사용합니다. 실제 수신 경로 점검은 플랫폼 저장소의 `docs/operations/ai-alert-delivery.md`를 참고합니다.

## 원인별 조치

| 상태 | 조치 |
| --- | --- |
| LLM 시간 초과, 빈 응답, JSON 파싱 실패 등 재시도 가능 오류 | 공급자와 응답 형식을 확인합니다. 원인 해소 후 승인된 제한 범위에서 재시도합니다. |
| `stream_cancelled` | 런타임이 다음 요청에서 재생성을 허용합니다. 자동 복구 SQL은 이 코드를 제외합니다. |
| 근거 검증 실패, 재시도 불가 오류, `unknown` | 자동 재시도를 늘리지 않습니다. 운영자가 원인과 필요한 내부 데이터를 확인합니다. 데이터가 없으면 `MANUAL_BASEBALL_DATA_REQUIRED`로 처리합니다. |
| `PENDING` | 활성 lease를 유지합니다. 오래된 작업은 기존 lease 판정과 운영 절차에 따라 확인합니다. |

## 복구 경로

자동 복구는 기본 비활성입니다. `COACH_FAILED_RECOVERY_ENABLED`를 활성화하면 AI 프로세스 내부 루프가 실행됩니다. 기본 주기는 1,800초, 쿨다운은 3,600초, 사이클당 상한은 50행입니다. 해제된 행은 다음 분석 요청에서 재생성됩니다. 프로세스가 여러 개면 사이클 상한은 프로세스별로 적용됩니다. 운영 활성화 전 분류, 예상 모델 비용, 인스턴스 수와 DB 권한을 확인하고 변경 승인을 받습니다.

설정 이름은 `COACH_FAILED_RECOVERY_INTERVAL_SECONDS`,
`COACH_FAILED_RECOVERY_COOLDOWN_SECONDS`,
`COACH_FAILED_RECOVERY_MAX_ROWS_PER_CYCLE`입니다. 기본 Compose와 운영
Compose는 AI 서비스에 지정된 `env_file`을 전달합니다. 현재 운영 Compose는
공유 시크릿 파일을 참조하므로 파일 변경 시 백엔드에도 같은 키가 전달됩니다.
루트 `.env`나 셸에만 값을 넣으면 해당 키가 자동 전달되지 않습니다. 로컬
Compose는 이 네 키를 명시적으로 전달하지 않습니다. 활성화 전 배포 파일과
실제 컨테이너 설정의 키 이름을 확인하고 값을 로그에 출력하지 않습니다.

활성화 후 첫 사이클은 설정된 주기가 지난 뒤 시작합니다.
로그의 `[CoachRecovery]` 시작 및 해제 건수와 backlog 스냅샷의 성공 시각을
확인합니다. 해제 건수는 재생성 완료 건수가 아닙니다. 비활성화해도 이미
해제한 행은 복원되지 않으므로, 운영 복구는 별도 승인과 복구 계획을 따릅니다.

수동 배치는 `scripts/batch_coach_matchup_cache.py`의 `--years`, `--limit`, `--cache-state-filter FAILED`로 대상을 제한할 수 있습니다. `--retry-failures-from-report`는 실패 키가 없으면 대상을 조회하지 않고 종료합니다. `--dry-run`은 API 호출 없이 대상을 점검합니다. `--force-rebuild`는 캐시를 삭제하므로 별도 승인 없이 사용하지 않습니다. 인증값은 기존 시크릿 전달 경로를 사용하고 명령 기록에 남기지 않습니다.

`coach_auto_brief_recover.sh`는 별도의 auto-brief 사전 생성과 운영 게이트를 실행합니다. 일반 매치업 실패 캐시 전체의 정기 재시도 스케줄을 대신하지 않습니다. 운영 배포에서 실제 스케줄과 수신 여부는 별도로 확인합니다.

`POST /ai/coach/cache/reset`은 인증된 운영 경로입니다. 가능한 경우 단일 `cache_key`와 `include_stale_pending=false`를 사용합니다. `retryable_only` 기본값은 `false`이므로 범위를 명시합니다. reset은 캐시 행을 삭제하고 다음 요청의 재생성을 허용합니다. 운영 DB 변경 전 승인과 복구 절차를 확인합니다.

조치 후 poll 성공 시각, backlog 변화, 대상 요청의 `cache_state`와 `stream.done`을 확인합니다. 자동 복구를 중지하려면 설정을 이전 값으로 되돌리는 배포 절차를 사용합니다. 이미 삭제된 캐시 행은 설정 복원으로 돌아오지 않습니다.
