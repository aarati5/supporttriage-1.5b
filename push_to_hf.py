from huggingface_hub import HfApi

REPO = "Aaratitd/supporttriage-1.5b-lora"
api = HfApi()
api.create_repo(REPO, repo_type="model", exist_ok=True)
api.upload_folder(folder_path="adapter", repo_id=REPO, repo_type="model")
print("Done: https://huggingface.co/" + REPO)