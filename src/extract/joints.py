"""공통 48관절의 순서와 MediaPipe, OpenPose 번호 대응.

관절 번호는 이 파일에만 적고, 다른 코드는 여기서 불러 쓴다.
왼쪽과 오른쪽은 수어하는 사람 기준이다.

확인 상태
- MediaPipe 몸 11~16: mediapipe 1.2.3 패키지의 PoseLandmark 이름으로 확인
- OpenPose BODY_25 2~7: OpenPose 공식 문서(doc/02_output.md)로 확인
- 손 21점의 순서가 두 형식에서 같은지: 아직 미확인. 실제 파일의 관절 그림으로 확인할 것
"""

N_JOINTS = 48
N_HAND = 21

# 공통 0~5: 왼/오른 어깨, 왼/오른 팔꿈치, 왼/오른 손목
MEDIAPIPE_BODY = (11, 12, 13, 14, 15, 16)
OPENPOSE_BODY = (5, 2, 6, 3, 7, 4)

LEFT_SHOULDER = 0
RIGHT_SHOULDER = 1
LEFT_HAND = slice(6, 27)
RIGHT_HAND = slice(27, 48)

# 팀 촬영 원좌표 raw (T, 75, 3) = MediaPipe 몸 33 + 왼손 21 + 오른손 21
MP_N_POSE = 33
MP_RAW_POINTS = 75
MP_RAW_LEFT_HAND = slice(33, 54)
MP_RAW_RIGHT_HAND = slice(54, 75)

OPENPOSE_N_BODY = 25

# 그림을 그릴 때 잇는 선
COMMON_ARM_EDGES = ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5))  # 공통 번호
HAND_EDGES = tuple(  # 손 21점 안의 번호. 손목(0)에서 손가락 끝까지
    edge for finger in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                        (13, 14, 15, 16), (17, 18, 19, 20))
    for edge in zip((0,) + finger[:-1], finger)
)
