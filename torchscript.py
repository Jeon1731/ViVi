from pathlib import Path

import torch

from vivi import mobilefacenetv3_large


checkpoint_path = Path("checkpoints/best.pt")
output_path = Path("checkpoints/vivi_torchscript.pt")

checkpoint = torch.load(checkpoint_path, map_location="cpu")
model_config = checkpoint["model_config"]

if model_config["variant"] != "large":
    raise ValueError(f"지원하지 않는 모델 variant: {model_config['variant']}")

model = mobilefacenetv3_large(
    num_classes=model_config["num_classes"],
    embedding_dim=model_config["embedding_dim"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

height, width = model_config["image_size"]
example_input = torch.zeros(1, 3, height, width)

with torch.inference_mode():
    scripted_model = torch.jit.trace(
        model,
        example_input,
        check_trace=True,
    )

    # 변환한 모델의 출력을 원본 모델과 비교합니다.
    original_outputs = model(example_input)
    scripted_outputs = scripted_model(example_input)
    for original, scripted in zip(original_outputs, scripted_outputs):
        torch.testing.assert_close(original, scripted)

output_path.parent.mkdir(parents=True, exist_ok=True)
torch.jit.save(scripted_model, str(output_path))
print(f"TorchScript 모델 저장 완료: {output_path}")