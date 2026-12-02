"""
AI Hub 웹 다운로드(download.tar) 안의 조각(.zip.partNNN)을 이어 붙여 zip으로 만든다.
tar를 따로 풀지 않고 바로 읽어서, 추가로 필요한 공간은 zip 크기만큼이다.

실행 (sign-in-bank 폴더에서):
    python merge_aihub_tar.py download.tar있는경로 [결과폴더]
    예) python merge_aihub_tar.py data/raw/aihub/download.tar data/raw/aihub

조각 이름 뒤 숫자는 원래 zip에서 몇 번째 바이트부터인지라, 그 순서대로 붙이고
빠진 조각이 없는지 확인한다. 끝나면 zip이 정상으로 열리는지 검사한다.
tar 원본은 지우지 않는다 (확인 후 직접 지우기).
"""
import os
import re
import sys
import tarfile
import zipfile
from collections import defaultdict

PART_RE = re.compile(r"^(?P<name>.+\.zip)\.part(?P<offset>\d+)$")
CHUNK = 16 * 1024 * 1024


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    tar_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(tar_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    # 1. 조각 목록 확인 (tar가 끝까지 있는지도 여기서 드러남)
    parts = defaultdict(list)
    try:
        with tarfile.open(tar_path) as tf:
            for m in tf:
                base = os.path.basename(m.name)
                mt = PART_RE.match(base)
                if m.isfile() and mt:
                    parts[mt["name"]].append((int(mt["offset"]), m.name, m.size))
    except tarfile.ReadError as e:
        print(f"tar를 끝까지 읽지 못했어요 ({e}). 다운로드나 업로드가 덜 된 파일이에요. 다시 받아 주세요.")
        return

    if not parts:
        print("tar 안에 .zip.part 조각이 없어요.")
        return

    for zip_name, items in parts.items():
        items.sort()
        expected = 0
        for offset, _, size in items:
            if offset != expected:
                print(f"{zip_name}: {expected}바이트 위치의 조각이 빠졌어요. 다시 받아 주세요.")
                return
            expected += size
        print(f"{zip_name}: 조각 {len(items)}개, 합계 {expected / 1e9:.2f} GB")

        # 2. 순서대로 이어 붙이기
        out_path = os.path.join(out_dir, zip_name)
        if os.path.exists(out_path):
            print(f"이미 있어요: {out_path} (지우고 다시 실행하세요)")
            return
        with tarfile.open(tar_path) as tf, open(out_path, "wb") as out:
            members = {m.name: m for m in tf.getmembers()}
            for i, (offset, member_name, size) in enumerate(items, 1):
                src = tf.extractfile(members[member_name])
                while True:
                    buf = src.read(CHUNK)
                    if not buf:
                        break
                    out.write(buf)
                print(f"  붙이는 중 {i}/{len(items)}")

        # 3. zip이 정상인지 확인
        if os.path.getsize(out_path) != expected:
            print("합친 크기가 맞지 않아요.")
            return
        try:
            with zipfile.ZipFile(out_path) as zf:
                n = sum(1 for i in zf.infolist() if not i.is_dir())
            print(f"완료: {out_path} (안에 파일 {n:,}개, zip 정상)")
        except zipfile.BadZipFile:
            print(f"합쳤지만 zip이 열리지 않아요: {out_path}. 원본이 덜 받아졌을 수 있어요.")
            return

    print("확인이 끝나면 tar 원본은 지워도 돼요.")


if __name__ == "__main__":
    main()
