"""Bakes Hunyuan3D-2 weights into the Modal image at build time.

Must stay free of project imports: Modal imports this module alone inside the
image builder, where sibling modules (routing, validation) are not mounted.
"""

HUNYUAN_REPOS = (
    "tencent/Hunyuan3D-2",
    "tencent/Hunyuan3D-2mini",
    "tencent/Hunyuan3D-2mv",
)


def download_weights() -> None:
    from huggingface_hub import snapshot_download

    for repo in HUNYUAN_REPOS:
        snapshot_download(repo)
