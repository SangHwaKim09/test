# LLM이 명령 문장을 해석해 검증까지 마친 작업 내용
string run_id
string action        # pick_and_sort
string target        # can | pet | carton | all
int32 count          # 1 이상, -1 = 전부(all)
bool valid
string reason        # valid가 false인 이유
string raw_output    # LLM 원출력 (가공 전 문자열)
