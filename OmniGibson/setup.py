# read the contents of your README file
from os import path

from setuptools import find_packages, setup

this_directory = path.abspath(path.dirname(__file__))
with open(path.join(this_directory, "README.md"), encoding="utf-8") as f:
    lines = f.readlines()

# remove images from README
lines = [x for x in lines if ".png" not in x]
long_description = "".join(lines)

setup(
    name="omnigibson",
    version="3.9.3",
    author="Stanford University",
    long_description_content_type="text/markdown",
    long_description=long_description,
    url="https://github.com/StanfordVL/BEHAVIOR-1K",
    zip_safe=False,
    packages=find_packages(),
    install_requires=[
        "huggingface-hub[cli]>=0.34.4",
        "gymnasium>=0.28.1",
        "numpy>=2.0.0",
        "scipy>=1.10.1",
        "GitPython>=3.1.40",
        "transforms3d>=0.4.1",
        "networkx>=3.2.1",
        "PyYAML>=6.0.1",
        "addict>=2.4.0",
        "ipython>=8.20.0",
        "future>=0.18.3",
        "trimesh>=4.0.8",
        "h5py>=3.10.0",
        "cryptography>=41.0.7",
        "bddl~=3.7.0",
        "opencv-python>=4.8.1",
        "nest_asyncio>=1.5.6",
        "imageio>=2.33.1",
        "imageio-ffmpeg>=0.4.9",
        "termcolor>=2.4.0",
        "progressbar>=2.5",
        "pymeshlab>=2023.12",
        "click>=8.1.3",
        "aenum>=3.1.15",
        "rtree>=1.2.0",
        "graphviz>=0.20",
        "matplotlib>=3.0.0",
        "lxml>=5.2.2",
        "numba>=0.59.1",
        "cffi==1.17.1",
        "pillow>=11.0.0",
        "websockets>=15.0.1",
        "omegaconf>=2.3.0",
        # release/b1k: Python 3.12 / NumPy 2.x compatible Isaac Sim 6 release.
        "lerobot[dataset] @ git+https://github.com/wensi-ai/lerobot@bcbfa2e33eba607279ebdf472c4181a2123bed34",
    ],
    extras_require={
        "dev": [
            "pytest>=6.2.3",
            "pytest-cov>=3.0.0",
            "pytest_rerunfailures",
            "pyright>=1.1.390",
            "mkdocs",
            "mkdocs-autorefs",
            "mkdocs-gen-files",
            "mkdocs-material",
            "mkdocs-material-extensions",
            "mkdocstrings[python]",
            "mkdocs-section-index",
            "mkdocs-literate-nav",
            "mkdocs-redirects",
            "mkdocs-include-markdown-plugin",
            "telemoma~=0.3.0",
            "gspread>=6.2.1",
        ],
        "primitives": [
            "ninja~=1.13.0",
            "warp-lang==1.12.0",
            "nvidia-curobo @ git+https://github.com/StanfordVL/curobo@78612f45cef52c3fa0298de243a54cd7ca614414",
        ],
        "eval": [
            "dm_tree>=0.1.9",
            "hydra-core>=1.3.2",
            "msgpack>=1.1.0",
            "gspread>=6.2.1",
            "open3d>=0.19.0",
        ],
        # isaacsim-core pins an older newton[sim]; setup.sh/setup.ps1 install this after Isaac Sim to override it
        "newton": [
            "newton[sim]==1.7.0",
        ],
        # Newton-side render backends (gm.RENDER_BACKEND = "gl", "warp" or "ovrtx"). The warp backend also needs the
        # CUDA OIDN library, which setup.sh downloads (see render_backends/warp_renderer/oidn_denoising.py).
        "renderers": [
            "pyglet>=2.1.6,<3",
            "OpenEXR>=3.3,<4",
            "ovrtx==0.4.1.364340",
            "ovstage==0.1.1.355824",
        ],
    },
    tests_require=[],
    python_requires=">=3",
    include_package_data=True,
)  # yapf: disable
