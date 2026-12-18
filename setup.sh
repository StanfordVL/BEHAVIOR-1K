#!/bin/bash
set -e

# Bump whenever a change to this script requires rebuilding existing envs (Python/Isaac Sim/torch/CUDA
# pins, conda packages, ...). CI rebuilds its env from scratch when this differs from the image's env.
BEHAVIOR_ENV_VERSION=2

# Parse arguments
HELP=false
NEW_ENV=false
NEW_ENV_NAME="behavior"
OMNIGIBSON=false
BDDL=false
JOYLO=false
DATASET=false
PRIMITIVES=false
EVAL=false
ASSET_PIPELINE=false
DEV=false
CUDA_VERSION="12.8"
ACCEPT_CONDA_TOS=false
ACCEPT_NVIDIA_EULA=false
ACCEPT_DATASET_TOS=false
CONFIRM_NO_CONDA=false

[ "$#" -eq 0 ] && HELP=true

while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help) HELP=true; shift ;;
        --new-env)
            NEW_ENV=true
            # support: --new-env NAME or just --new-env (use default)
            if [[ -n "$2" && ! "$2" =~ ^- ]]; then
                NEW_ENV_NAME="$2"
                shift 2
            else
                NEW_ENV_NAME="behavior"
                shift 1
            fi
            ;;
        --omnigibson) OMNIGIBSON=true; shift ;;
        --bddl) BDDL=true; shift ;;
        --joylo) JOYLO=true; shift ;;
        --dataset) DATASET=true; shift ;;
        --primitives) PRIMITIVES=true; shift ;;
        --eval) EVAL=true; shift ;;
        --asset-pipeline) ASSET_PIPELINE=true; shift ;;
        --dev) DEV=true; shift ;;
        --cuda-version) CUDA_VERSION="$2"; shift 2 ;;
        --accept-conda-tos) ACCEPT_CONDA_TOS=true; shift ;;
        --accept-nvidia-eula) ACCEPT_NVIDIA_EULA=true; shift ;;
        --accept-dataset-tos) ACCEPT_DATASET_TOS=true; shift ;;
        --confirm-no-conda) CONFIRM_NO_CONDA=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Validate CUDA_VERSION is a valid numeric version string
if ! [[ "$CUDA_VERSION" =~ ^[0-9]+\.[0-9]+$ ]]; then
    echo "ERROR: Invalid CUDA_VERSION '$CUDA_VERSION'. Must be in format X.Y (e.g., 12.8)"
    exit 1
fi

if [ "$HELP" = true ]; then
    cat << EOF
BEHAVIOR-1K Installation Script (Linux)
Usage: ./setup.sh [OPTIONS]

Options:
  -h, --help              Display this help message
  --new-env NEW_ENV_NAME  Create a new conda environment 'NEW_ENV_NAME' (default: behavior)
  --omnigibson            Install OmniGibson (core physics simulator)
  --bddl                  Install BDDL (Behavior Domain Definition Language)
  --joylo                 Install JoyLo (teleoperation interface)
  --dataset               Download BEHAVIOR datasets (requires --omnigibson)
  --primitives            Install OmniGibson with primitives support
  --eval                  Install evaluation dependencies
  --asset-pipeline        Install the 3D scene and object asset pipeline
  --dev                   Install development dependencies
  --cuda-version VERSION  Specify CUDA version (default: 12.8)
  --accept-conda-tos      Automatically accept Conda Terms of Service
  --accept-nvidia-eula    Automatically accept NVIDIA Isaac Sim EULA
  --accept-dataset-tos    Automatically accept BEHAVIOR Dataset Terms
  --confirm-no-conda      Skip confirmation prompt when not in a conda environment

Example (core components): ./setup.sh --new-env --omnigibson --bddl --dataset
Example (full customization): ./setup.sh --new-env my_env --omnigibson --bddl --dataset --joylo --eval --primitives --cuda-version 12.6
Example (non-interactive): ./setup.sh --new-env --omnigibson --dataset --accept-conda-tos --accept-nvidia-eula --accept-dataset-tos
EOF
    exit 0
fi

# Validate dependencies
[ "$OMNIGIBSON" = true ] && [ "$BDDL" = false ] && { echo "ERROR: --omnigibson requires --bddl"; exit 1; }
[ "$PRIMITIVES" = true ] && [ "$OMNIGIBSON" = false ] && { echo "ERROR: --primitives requires --omnigibson"; exit 1; }
[ "$EVAL" = true ] && [ "$OMNIGIBSON" = false ] && { echo "ERROR: --eval requires --omnigibson"; exit 1; }
[ "$EVAL" = true ] && [ "$JOYLO" = false ] && { echo "ERROR: --eval requires --joylo"; exit 1; }
[ "$NEW_ENV" = true ] && [ "$CONFIRM_NO_CONDA" = true ] && { echo "ERROR: --new-env and --confirm-no-conda are mutually exclusive"; exit 1; }

WORKDIR=$(pwd)
ARCH=$(uname -m)

# Check conda environment condition early (unless creating new environment)
if [ "$NEW_ENV" = false ]; then
    if [ -z "$CONDA_PREFIX" ]; then
        if [ "$CONFIRM_NO_CONDA" = false ]; then
            echo ""
            echo "WARNING: You are not in a conda environment."
            echo "Currently using Python from: $(which python)"
            echo ""
            echo "Continue? [y/n] (or rerun with --confirm-no-conda to skip this prompt)"
            read -r response
            if [[ ! "$response" =~ ^[Yy]$ ]]; then
                echo "Installation cancelled."
                exit 1
            fi
        fi
        echo "Proceeding without conda environment..."
    fi
fi

# Function to prompt for terms acceptance
prompt_for_terms() {
    echo ""
    echo "=== TERMS OF SERVICE AND LICENSING AGREEMENTS ==="
    echo ""

    # Check what terms need to be accepted
    NEEDS_CONDA_TOS=false
    NEEDS_NVIDIA_EULA=false
    NEEDS_DATASET_TOS=false

    if [ "$NEW_ENV" = true ] && [ "$ACCEPT_CONDA_TOS" = false ]; then
        NEEDS_CONDA_TOS=true
    fi

    if [ "$OMNIGIBSON" = true ] && [ "$ACCEPT_NVIDIA_EULA" = false ]; then
        NEEDS_NVIDIA_EULA=true
    fi

    if [ "$DATASET" = true ] && [ "$ACCEPT_DATASET_TOS" = false ]; then
        NEEDS_DATASET_TOS=true
    fi

    # If nothing needs acceptance, return early
    if [ "$NEEDS_CONDA_TOS" = false ] && [ "$NEEDS_NVIDIA_EULA" = false ] && [ "$NEEDS_DATASET_TOS" = false ]; then
        return 0
    fi

    echo "This installation requires acceptance of the following terms:"
    echo ""

    if [ "$NEEDS_CONDA_TOS" = true ]; then
        cat << EOF
1. CONDA TERMS OF SERVICE
   - Required for creating conda environment
   - By accepting, you agree to Anaconda's Terms of Service
   - See: https://legal.anaconda.com/policies/en/

EOF
    fi

    if [ "$NEEDS_NVIDIA_EULA" = true ]; then
        cat << EOF
2. NVIDIA ISAAC SIM EULA
   - Required for OmniGibson installation
   - By accepting, you agree to NVIDIA Isaac Sim End User License Agreement
   - See: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/licenses-isaac-sim.html

EOF
    fi

    if [ "$NEEDS_DATASET_TOS" = true ]; then
        cat << EOF
3. BEHAVIOR DATA BUNDLE END USER LICENSE AGREEMENT
    Last revision: December 8, 2022
    This License Agreement is for the BEHAVIOR Data Bundle (“Data”). It works with OmniGibson (“Software”) which is a software stack licensed under the MIT License, provided in this repository: https://github.com/StanfordVL/BEHAVIOR-1K.
    The license agreements for OmniGibson and the Data are independent. This BEHAVIOR Data Bundle contains artwork and images (“Third Party Content”) from third parties with restrictions on redistribution.
    It requires measures to protect the Third Party Content which we have taken such as encryption and the inclusion of restrictions on any reverse engineering and use.
    Recipient is granted the right to use the Data under the following terms and conditions of this License Agreement (“Agreement”):
        1. Use of the Data is permitted after responding "Yes" to this agreement. A decryption key will be installed automatically.
        2. Data may only be used for non-commercial academic research. You may not use a Data for any other purpose.
        3. The Data has been encrypted. You are strictly prohibited from extracting any Data from OmniGibson or reverse engineering.
        4. You may only use the Data within OmniGibson.
        5. You may not redistribute the key or any other Data or elements in whole or part.
        6. THE DATA AND SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
            IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE DATA OR SOFTWARE OR THE USE OR OTHER DEALINGS IN THE DATA OR SOFTWARE.

EOF
    fi

    echo "Do you accept ALL of the above terms? (y/N)"
    read -r response

    if [[ ! "$response" =~ ^[Yy]$ ]]; then
        echo "Terms not accepted. Installation cancelled."
        echo "You can bypass these prompts by using --accept-conda-tos, --accept-nvidia-eula, and --accept-dataset-tos flags."
        exit 1
    fi

    # Set acceptance flags
    [ "$NEEDS_CONDA_TOS" = true ] && ACCEPT_CONDA_TOS=true
    [ "$NEEDS_NVIDIA_EULA" = true ] && ACCEPT_NVIDIA_EULA=true
    [ "$NEEDS_DATASET_TOS" = true ] && ACCEPT_DATASET_TOS=true

    echo ""
    echo "✓ All terms accepted. Proceeding with installation..."
    echo ""
}

# Prompt for terms acceptance at the beginning
prompt_for_terms

# If primitives requested, ensure a matching system CUDA is available
if [ "$PRIMITIVES" = true ]; then
    NVCC_OK=false
    if command -v nvcc >/dev/null 2>&1; then
        if nvcc -V 2>&1 | grep -q "$CUDA_VERSION"; then
            NVCC_OK=true
        fi
    fi

    if [ "$NVCC_OK" = false ]; then
        echo ""
        echo "ERROR: Primitives support requires CUDA Toolkit $CUDA_VERSION and a matching 'nvcc' in PATH."
        echo "Please install the correct CUDA toolkit system-wide (for example /usr/local/cuda-$CUDA_VERSION) or ensure your PATH provides an nvcc that reports $CUDA_VERSION, then re-run this script."
        exit 1
    fi
fi

# Create conda environment
if [ "$NEW_ENV" = true ]; then
    echo "Creating conda environment '$NEW_ENV_NAME'..."
    command -v conda >/dev/null || { echo "ERROR: Conda not found"; exit 1; }

    # Set auto-accept environment variable if user agreed to TOS
    if [ "$ACCEPT_CONDA_TOS" = true ]; then
        export CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes
        echo "✓ Conda TOS auto-acceptance enabled"
    fi

    source "$(conda info --base)/etc/profile.d/conda.sh"

    # Check if environment already exists and exit with instructions
    if conda env list | grep -q "^$NEW_ENV_NAME "; then
        echo ""
        echo "ERROR: Conda environment '$NEW_ENV_NAME' already exists!"
        echo ""
        echo "Please remove or rename the existing environment and re-run this script."
        echo ""
        exit 1
    fi

    # Create environment with Python 3.12 and packaging tools used by this script
    conda create -n "$NEW_ENV_NAME" python=3.12 pip "setuptools>=71,<81" wheel -c conda-forge -y
    conda activate "$NEW_ENV_NAME"

    [[ "$CONDA_DEFAULT_ENV" != "$NEW_ENV_NAME" ]] && { echo "ERROR: Failed to activate environment '$NEW_ENV_NAME'"; exit 1; }

fi

# Install PyTorch via pip with CUDA support
echo "Installing PyTorch with CUDA $CUDA_VERSION support..."

# Determine the CUDA version string for pip URL (e.g., cu128, cu126, etc.)
CUDA_VER_SHORT=$(echo "$CUDA_VERSION" | sed 's/\.//g')  # e.g. convert 12.8 to 128

if [ "$ARCH" = "aarch64" ]; then
    # Isaac Sim 6.2 requires torch 2.11.0. Install it from the cu${CUDA_VER_SHORT} index now, so the Isaac Sim install
    # keeps it. Otherwise pip pulls the PyPI build, which targets CUDA 13 and needs driver 580 or newer.
    # torchcodec 0.5 has no Linux aarch64 wheel, so it is not pinned here.
    TORCH_PACKAGES="torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0"
else
    TORCH_PACKAGES="torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 torchcodec==0.5"
fi

python -m pip install $TORCH_PACKAGES --index-url https://download.pytorch.org/whl/cu${CUDA_VER_SHORT}

echo "✓ PyTorch installation completed"

# Install BDDL
if [ "$BDDL" = true ]; then
    echo "Installing BDDL..."
    [ ! -d "bddl3" ] && { echo "ERROR: bddl directory not found"; exit 1; }
    python -m pip install -e "$WORKDIR/bddl3"
fi

# Install OmniGibson with Isaac Sim
if [ "$OMNIGIBSON" = true ]; then
    echo "Installing OmniGibson..."
    [ ! -d "OmniGibson" ] && { echo "ERROR: OmniGibson directory not found"; exit 1; }

    # Check Python version
    PYTHON_VERSION=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    [ "$PYTHON_VERSION" != "3.12" ] && { echo "ERROR: Python 3.12 required, found $PYTHON_VERSION"; exit 1; }

    # Check for conflicting environment variables
    if [[ -n "$EXP_PATH" || -n "$CARB_APP_PATH" || -n "$ISAAC_PATH" ]]; then
        echo "ERROR: Found existing Isaac Sim environment variables."
        echo "Please unset EXP_PATH, CARB_APP_PATH, and ISAAC_PATH and restart."
        exit 1
    fi

    # Build extras
    EXTRAS=""
    if [ "$DEV" = true ]; then
        EXTRAS="${EXTRAS}dev,"
    fi
    if [ "$PRIMITIVES" = true ]; then
        EXTRAS="${EXTRAS}primitives,"
    fi
    if [ "$EVAL" = true ]; then
        EXTRAS="${EXTRAS}eval,"
    fi
    # Remove trailing comma, if any, and add brackets only if EXTRAS is not empty
    if [ -n "$EXTRAS" ]; then
        EXTRAS="[${EXTRAS%,}]"
    fi

    python -m pip install -e "$WORKDIR/OmniGibson$EXTRAS" --no-build-isolation

    # Install pre-commit for dev setup
    if [ "$DEV" = true ]; then
        echo "Setting up pre-commit..."
        # Installed via pip, not conda: conda's own dependency resolver doesn't know about the
        # packages pip just installed above (e.g. typing_extensions), so `conda install` here can
        # silently downgrade/replace one of them with a version other already-installed pip packages
        # don't expect (seen breaking typeguard's `from typing_extensions import NoExtraItems`).
        python -m pip install pre-commit
        cd "$WORKDIR/OmniGibson"
        pre-commit install || true  # Ignore errors here in case the directory is not a git repo
        cd "$WORKDIR"
    fi

    # Isaac Sim installation via pip
    if [ "$ACCEPT_NVIDIA_EULA" = true ]; then
        export OMNI_KIT_ACCEPT_EULA=YES
    else
        echo "ERROR: NVIDIA EULA not accepted. Cannot install Isaac Sim."
        exit 1
    fi

    # On aarch64, "import isaacsim" fails unless libgomp is preloaded. Save it in the conda env for later runs too.
    if [ "$ARCH" = "aarch64" ]; then
        LIBGOMP=$(ls /lib/*/libgomp.so.1 2>/dev/null | paste -sd:)
        if [ -z "$LIBGOMP" ]; then
            echo "WARNING: libgomp.so.1 not found in /lib/*/. Install libgomp or set LD_PRELOAD, or 'import isaacsim' will fail."
        else
            export LD_PRELOAD="$LD_PRELOAD:$LIBGOMP"
            [ -z "$CONDA_PREFIX" ] || conda env config vars set LD_PRELOAD="$LD_PRELOAD"
        fi
    fi

    # Check if already installed
    if python -c "import isaacsim" 2>/dev/null; then
        echo "Isaac Sim already installed, skipping..."
    else
        echo "Installing Isaac Sim via pip..."

        # For aarch, do alternative install via direct one-liner
        if [ "$ARCH" = "aarch64" ]; then
            python -m pip install isaacsim[all,extscache]==6.2.0.0 --extra-index-url https://pypi.nvidia.com
        else
            # Helper functions
            check_glibc_old() {
                ldd --version 2>&1 | grep -qE "2\.(31|32|33|34)"
            }

            install_isaac_packages() {
                local temp_dir=$(mktemp -d)
                local packages=(
                    "omniverse_kit-110.4.0.386251"
                    "isaacsim_kernel-6.2.0.0"
                    "isaacsim_app-6.2.0.0"
                    "isaacsim_core-6.2.0.0"
                    "isaacsim_gui-6.2.0.0"
                    "isaacsim_utils-6.2.0.0"
                    "isaacsim_storage-6.2.0.0"
                    "isaacsim_asset-6.2.0.0"
                    "isaacsim_sensor-6.2.0.0"
                    "isaacsim_robot_motion-6.2.0.0"
                    "isaacsim_robot-6.2.0.0"
                    "isaacsim_benchmark-6.2.0.0"
                    "isaacsim_code_editor-6.2.0.0"
                    "isaacsim_ros1-6.2.0.0"
                    "isaacsim_example-6.2.0.0"
                    "isaacsim_replicator-6.2.0.0"
                    "isaacsim_rl-6.2.0.0"
                    "isaacsim_robot_setup-6.2.0.0"
                    "isaacsim_ros2-6.2.0.0"
                    "isaacsim_template-6.2.0.0"
                    "isaacsim_test-6.2.0.0"
                    "isaacsim-6.2.0.0"
                    "isaacsim_extscache_physics-6.2.0.0"
                    "isaacsim_extscache_kit-6.2.0.0"
                    "isaacsim_extscache_kit_sdk-6.2.0.0"
                )

                # --fail keeps an HTTP error page from being saved under a .whl name;
                # --speed-limit/--speed-time abort a transfer that stalls without erroring.
                local curl_opts=(-sS --location --fail --connect-timeout 30 --speed-limit 1024 --speed-time 60)

                local wheel_files=()
                for pkg in "${packages[@]}"; do
                    local pkg_name=${pkg%-*}
                    local filename="${pkg}-cp312-none-manylinux_2_35_${ARCH}.whl"
                    local url="https://pypi.nvidia.com/${pkg_name//_/-}/$filename"
                    local filepath="$temp_dir/$filename"
                    local attempt

                    echo "Downloading $pkg..."
                    if ! curl -sL --fail --retry 5 --retry-all-errors --retry-connrefused "$url" -o "$filepath"; then
                        echo "ERROR: Failed to download $pkg"
                        rm -rf "$temp_dir"
                        return 1
                    fi

                    # Rename for older GLIBC
                    if check_glibc_old; then
                        local new_filepath="${filepath/manylinux_2_35/manylinux_2_31}"
                        mv "$filepath" "$new_filepath"
                        filepath="$new_filepath"
                    fi

                    wheel_files+=("$filepath")
                done

                echo "Installing Isaac Sim packages..."
                python -m pip install "${wheel_files[@]}" --extra-index-url https://pypi.nvidia.com
                rm -rf "$temp_dir"

                # Verify installation
                if ! python -c "import isaacsim" 2>/dev/null; then
                    echo "ERROR: Isaac Sim installation verification failed"
                    return 1
                fi
            }

            install_isaac_packages || { echo "ERROR: Isaac Sim installation failed"; exit 1; }
        fi

        # Extract ISAAC_PATH from isaacsim module
        ISAAC_PATH=$(python -c "import isaacsim, os; print(os.environ.get('ISAAC_PATH', ''))" 2>/dev/null)

        # Fix websockets conflict - remove any pip_prebundle/websockets under extscache
        if [ -n "$ISAAC_PATH" ] && [ -d "$ISAAC_PATH/extscache" ]; then
            echo "Fixing websockets conflict..."
            find "$ISAAC_PATH/extscache" -type d -name "websockets" -path "*/pip_prebundle/*" -exec rm -rf {} + 2>/dev/null || true
        fi

        # Fix packaging conflict - remove conflicting version
        # There is a conflict where isaacsim enforces 23.0 but omni kit ships with 25.0
        for pip_archive_packaging in "$CONDA_PREFIX"/lib/python3.*/site-packages/isaacsim/extscache/omni.services.pip_archive-*/pip_prebundle/packaging; do
            if [ -d "$pip_archive_packaging" ]; then
                echo "Fixing packaging conflict..."
                rm -rf "$pip_archive_packaging"
            fi
        done
    fi

    # Force reinstall cffi 1.17.1 to resolve compatibility issues with Isaac Sim extensions
    python -m pip install --force-reinstall cffi==1.17.1

    # isaacsim-kernel 6.2.0 pins llvmlite==0.46 and websockets<15, which break numba (needs llvmlite 0.48;
    # numba pins one llvmlite minor per release, so pin numba alongside it -- 0.66 <-> llvmlite 0.48)
    # and omnigibson.eval (needs websockets>=13 for websockets.asyncio.server). Re-upgrade them.
    python -m pip install --force-reinstall -U "coverage>=7.5" "llvmlite>=0.48,<0.49" "numba>=0.66,<0.67" "websockets>=15.0.1"

    # Override isaacsim-core's older newton pin; keep in sync with extras_require["newton"] in OmniGibson/setup.py
    # newton 1.9 needs warp-lang >= 1.19, newer than the omni.warp.core Kit bundles (1.17.0)
    # Its mujoco-core shares the mujoco/ package dir with the older newton's mujoco, so remove that one first
    python -m pip uninstall -y mujoco
    python -m pip install "newton[sim]==1.9.0" "warp-lang==1.19.0"

    # Packages the Newton-side render backends need (gm.RENDER_BACKEND = "gl", "warp" or "ovrtx"); keep in sync with
    # extras_require["renderers"] in OmniGibson/setup.py. ovstage must match ovrtx's build: a mismatched pair segfaults
    # while loading the stage, and ovstage>=0.3 renamed an open_usd argument newton still passes.
    python -m pip install "pyglet>=2.1.6,<3" "OpenEXR>=3.3,<4" "ovrtx==0.4.1.364340" "ovstage==0.1.1.355824"

    # CUDA build of Intel Open Image Denoise for the warp render backend, at the path warp_renderer/oidn_denoising.py
    # loads by default (sys.prefix/opt; override with OIDN_LIBRARY). Optional: only the warp denoiser needs it, so a
    # non-writable prefix (e.g. a system Python without a venv) or a failed download warns instead of aborting setup.
    PY_PREFIX="$(python -c 'import sys; print(sys.prefix)')"
    OIDN_DIR="$PY_PREFIX/opt"
    if [ "$(uname -m)" = "x86_64" ] && [ ! -f "$OIDN_DIR/oidn-2.5.1.x86_64.linux/lib/libOpenImageDenoise.so.2" ]; then
        if [ ! -w "$PY_PREFIX" ]; then
            echo "WARNING: $PY_PREFIX is not writable; skipping Open Image Denoise (the warp render backend will run" \
                 "without denoising unless OIDN_LIBRARY points to libOpenImageDenoise.so.2)"
        else
            echo "Installing Open Image Denoise 2.5.1 to $OIDN_DIR..."
            if ! { mkdir -p "$OIDN_DIR" && \
                   curl -fsSL https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x86_64.linux.tar.gz \
                       | tar -xz -C "$OIDN_DIR"; }; then
                echo "WARNING: could not install Open Image Denoise to $OIDN_DIR; the warp render backend will run" \
                     "without denoising unless OIDN_LIBRARY points to libOpenImageDenoise.so.2"
            fi
        fi
    fi

    echo "OmniGibson installation completed successfully!"
fi

# Install JoyLo
if [ "$JOYLO" = true ]; then
    echo "Installing JoyLo..."
    [ ! -d "joylo" ] && { echo "ERROR: joylo directory not found"; exit 1; }
    python -m pip install -e "$WORKDIR/joylo"
fi

# Install Eval
if [ "$EVAL" = true ]; then
    # get torch version via pip and install corresponding torch-cluster
    TORCH_VERSION=$(python -m pip show torch | grep Version | cut -d " " -f 2)
    # torch-cluster's prebuilt wheel index (data.pyg.org) lags behind the newest torch releases, so
    # a matching wheel may not exist yet for TORCH_VERSION. This is optional: omnigibson.eval already
    # falls back to `fps = None` when torch_cluster isn't importable, so don't hard-fail setup here.
    python -m pip install torch-cluster -f https://data.pyg.org/whl/torch-${TORCH_VERSION}.html || \
        echo "WARNING: No torch-cluster wheel found for torch ${TORCH_VERSION}; skipping (optional, eval fps support will be unavailable)."
fi

# Install asset pipeline
if [ "$ASSET_PIPELINE" = true ]; then
    echo "Installing asset pipeline..."
    [ ! -d "asset_pipeline" ] && { echo "ERROR: asset_pipeline directory not found"; exit 1; }
    python -m pip install -r "$WORKDIR/asset_pipeline/requirements.txt"
fi

# Install datasets
if [ "$DATASET" = true ]; then
    python -c "import omnigibson" || {
        echo "ERROR: OmniGibson import failed, please make sure you have omnigibson installed before downloading datasets"
        exit 1
    }

    echo "Installing datasets..."

    # Determine if we should accept dataset license automatically
    DATASET_ACCEPT_FLAG=""
    if [ "$ACCEPT_DATASET_TOS" = true ]; then
        DATASET_ACCEPT_FLAG="True"
    else
        DATASET_ACCEPT_FLAG="False"
    fi

    export OMNI_KIT_ACCEPT_EULA=YES

    echo "Downloading OmniGibson robot assets..."
    python -c "from omnigibson.utils.asset_utils import download_omnigibson_robot_assets; download_omnigibson_robot_assets()" || {
        echo "ERROR: OmniGibson robot assets installation failed"
        exit 1
    }

    echo "Downloading BEHAVIOR-1K assets..."
    python -c "from omnigibson.utils.asset_utils import download_behavior_1k_assets; download_behavior_1k_assets(accept_license=${DATASET_ACCEPT_FLAG})" || {
        echo "ERROR: Dataset installation failed"
        exit 1
    }

    echo "Downloading 2026 BEHAVIOR Challenge Task Instances..."
    python -c "from omnigibson.utils.asset_utils import download_2026_challenge_task_instances; download_2026_challenge_task_instances()" || {
        echo "ERROR: 2026 BEHAVIOR Challenge Task Instances installation failed"
        exit 1
    }
fi

# Record which env version this env was built for (read by CI, see .github/workflows/tests.yml)
if [ -n "$CONDA_PREFIX" ]; then echo "$BEHAVIOR_ENV_VERSION" > "$CONDA_PREFIX/.behavior_env_version"; fi

echo ""
echo "=== Installation Complete! ==="
if [ "$NEW_ENV" = true ]; then echo "✓ Created conda environment '$NEW_ENV_NAME'"; fi
if [ "$OMNIGIBSON" = true ]; then echo "✓ Installed OmniGibson + Isaac Sim"; fi
if [ "$BDDL" = true ]; then echo "✓ Installed BDDL"; fi
if [ "$JOYLO" = true ]; then echo "✓ Installed JoyLo"; fi
if [ "$PRIMITIVES" = true ]; then echo "✓ Installed OmniGibson with primitives support"; fi
if [ "$EVAL" = true ]; then echo "✓ Installed evaluation support"; fi
if [ "$DATASET" = true ]; then echo "✓ Downloaded datasets"; fi
echo ""
if [ "$NEW_ENV" = true ]; then echo "To activate: conda activate '$NEW_ENV_NAME'"; fi
