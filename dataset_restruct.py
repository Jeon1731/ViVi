import os
import json
from glob import glob
from PIL import Image

def main():
    # 원본 데이터셋 루트
    root_dir = "aihub_dataset/Training"
    # 대상 디렉토리
    img_out = "dataset/images"
    label_out = "dataset/labels"

    os.makedirs(img_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)

    # 모든 crop 이미지 경로 수집
    pattern = os.path.join(root_dir, "*", "*", "*", "*", "*", "*", "color", "image", "*.jpg")
    all_paths = sorted(glob(pattern))

    print(f"총 {len(all_paths)}개 이미지 발견")

    processed_count = 0
    for path in all_paths:
        source_label_path = os.path.splitext(path)[0] + ".json"
        try:
            with open(source_label_path, "r", encoding="utf-8") as f:
                bbox = json.load(f)["bbox"]
            left = int(bbox["left"])
            top = int(bbox["top"])
            right = int(bbox["right"])
            bottom = int(bbox["bottom"])
        except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            print(f"건너뜀: {path} (bbox를 읽을 수 없음: {error})")
            continue

        with Image.open(path) as image:
            left = max(0, min(left, image.width))
            top = max(0, min(top, image.height))
            right = max(0, min(right, image.width))
            bottom = max(0, min(bottom, image.height))
            if right <= left or bottom <= top:
                print(f"건너뜀: {path} (유효하지 않은 bbox)")
                continue

            processed_count += 1
            # bbox 영역을 잘라 새 이미지로 저장
            new_img_name = f"{processed_count:06d}.jpg"
            new_img_path = os.path.join(img_out, new_img_name)
            image.crop((left, top, right, bottom)).save(new_img_path)

        # path 파싱
        parts = path.split(os.sep)
        # 예시: 0006/Galaxy S10/Light_01_High/real_01_tablet/color/crop/001.jpg
        person_id = parts[-7]   # 사람식별코드
        device = parts[-6]      # 카메라 모델명
        light_code = parts[-5]  # Light_01_High
        attack_code = parts[-4] # real_01_tablet or attack_01_...
        frame_no = os.path.splitext(parts[-1])[0]  # 001~030

        # light 추출 (High/Mid/Low → 소문자)
        light = light_code.split("_")[-1].lower()

        # attack 유형 판별
        if attack_code.startswith("real"):
            attack_type = "real"
        elif attack_code.startswith("attack_"):
            attack_number = attack_code.split("_", maxsplit=2)[1]
            if attack_number not in {"01", "02", "03", "04"}:
                raise ValueError(f"지원하지 않는 attack 번호: {attack_code} ({path})")
            attack_type = f"attack{int(attack_number)}"
        else:
            raise ValueError(f"알 수 없는 attack 코드: {attack_code} ({path})")

        # 라벨 JSON 생성
        label = {
            "id": person_id,
            "device": device,
            "light": light,
            "attack": attack_type,
            "frame_no": frame_no
        }

        # 라벨 저장
        label_path = os.path.join(label_out, new_img_name.replace(".jpg", ".json"))
        with open(label_path, "w", encoding="utf-8") as f:
            json.dump(label, f, ensure_ascii=False, indent=2)

    print(f"총 {processed_count}개 이미지와 라벨 생성 완료!")

if __name__ == "__main__":
    main()
