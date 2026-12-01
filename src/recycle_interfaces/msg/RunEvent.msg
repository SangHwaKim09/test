# 상태 머신이 단계마다 발행하는 기록 한 줄
string run_id
string environment   # real | sim
string stage         # 상태 이름 (PARSE, SEGMENT, SELECT ...)
string status        # enter | ok | retry | fail | hold | done
string detail
string raw_output    # 그 단계 모델 원출력
int32 retry
builtin_interfaces/Time stamp
