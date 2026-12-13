from huggingface_hub import HfApi

REPO = "Aaratitd/supporttriage-1.5b-demo"
api = HfApi()
api.create_repo(REPO, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path="space", repo_id=REPO, repo_type="space")
print("Done: https://huggingface.co/spaces/" + REPO)