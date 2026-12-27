from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from pathlib import Path


if __name__ == "__main__":

    # Create a directory for pretrained weights
    model_dir = Path(__file__).parent / "gpt2_weights"

    # Download GPT-2 pretrained weights
    weights_path = hf_hub_download(
        repo_id="openai-community/gpt2",
        filename="model.safetensors",
        local_dir=model_dir
    )

    # Download model configuration
    config_path = hf_hub_download(
        repo_id="openai-community/gpt2",
        filename="config.json",
        local_dir=model_dir
    )

    # Load pretrained weights into PyTorch tensors
    weights = load_file(weights_path, device="cpu")

    print("Weights downloaded successfully")
    print("Number of tensors:", len(weights))

    # Inspect parameter names and dimensions
    for name, tensor in weights.items():
        print(name, tensor.shape)