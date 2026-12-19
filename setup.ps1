# setup.ps1 - BEHAVIOR-1K Installation Script (Windows)
param(
    [switch]$Help,
    [switch]$NewEnv,
    [string]$NewEnvName = "behavior",
    [switch]$OmniGibson,
    [switch]$BDDL,
    [switch]$JoyLo,
    [switch]$Dataset,
    [switch]$Primitives,
    [switch]$Eval,
    [switch]$AssetPipeline,
    [switch]$Dev,
    [string]$CudaVersion = "12.8",
    [switch]$AcceptCondaTos,
    [switch]$AcceptNvidiaEula,
    [switch]$AcceptDatasetTos,
    [switch]$ConfirmNoConda
)

# Set error action preference to stop on errors
$ErrorActionPreference = "Stop"

# Show help if no parameters or help requested
if ($Help -or $PSBoundParameters.Count -eq 0) {
    Write-Host @"
BEHAVIOR-1K Installation Script (Windows)
Usage: .\setup.ps1 [OPTIONS]

Options:
  -Help                   Display this help message
  -NewEnv                 Create a new conda environment (use -NewEnvName to specify name, default: behavior)
  -NewEnvName NAME        Specify conda environment name (default: behavior)
  -OmniGibson             Install OmniGibson (core physics simulator)
  -BDDL                   Install BDDL (Behavior Domain Definition Language)
  -JoyLo                  Install JoyLo (teleoperation interface)
  -Dataset                Download BEHAVIOR datasets (requires -OmniGibson)
  -Primitives             Install OmniGibson with primitives support
  -Eval                   Install evaluation dependencies
  -AssetPipeline          Install the 3D scene and object asset pipeline
  -Dev                    Install development dependencies
  -CudaVersion VERSION    Specify CUDA version (default: 12.8)
  -AcceptCondaTos         Automatically accept Conda Terms of Service
  -AcceptNvidiaEula       Automatically accept NVIDIA Isaac Sim EULA
  -AcceptDatasetTos       Automatically accept BEHAVIOR Dataset Terms
  -ConfirmNoConda         Skip confirmation prompt when not in a conda environment

Example: .\setup.ps1 -NewEnv -OmniGibson -BDDL -JoyLo -Dataset
Example (full customization): .\setup.ps1 -NewEnv -NewEnvName my_env -OmniGibson -BDDL -Dataset -JoyLo -Eval -Primitives -CudaVersion 12.6
Example (non-interactive): .\setup.ps1 -NewEnv -OmniGibson -Dataset -AcceptCondaTos -AcceptNvidiaEula -AcceptDatasetTos
"@
    exit 0
}

# Validate dependencies
if ($OmniGibson -and -not $BDDL) {
    Write-Error "ERROR: -OmniGibson requires -BDDL"
    exit 1
}

# Validate CudaVersion is a valid numeric version string
if ($CudaVersion -notmatch '^[0-9]+\.[0-9]+$') {
    Write-Error "ERROR: Invalid CudaVersion '$CudaVersion'. Must be in format X.Y (e.g., 12.8)"
    exit 1
}

if ($Primitives -and -not $OmniGibson) {
    Write-Error "ERROR: -Primitives requires -OmniGibson"
    exit 1
}

if ($Eval -and -not $OmniGibson) {
    Write-Error "ERROR: -Eval requires -OmniGibson"
}

if ($Eval -and -not $JoyLo) {
    Write-Error "ERROR: -Eval requires -JoyLo"
}

if ($NewEnv -and $ConfirmNoConda) {
    Write-Error "ERROR: -NewEnv and -ConfirmNoConda are mutually exclusive"
    exit 1
}

$WorkDir = Get-Location

# Check conda environment condition early (unless creating new environment)
if (-not $NewEnv) {
    if (-not $env:CONDA_PREFIX) {
        if (-not $ConfirmNoConda) {
            Write-Host ""
            Write-Host "WARNING: You are not in a conda environment."
            Write-Host "Currently using Python from: $(Get-Command python | Select-Object -ExpandProperty Source)"
            Write-Host ""
            Write-Host "Continue? [y/n] (or rerun with -ConfirmNoConda to skip this prompt)"
            $response = Read-Host
            if ($response -notmatch '^[Yy]$') {
                Write-Host "Installation cancelled."
                exit 1
            }
        }
        Write-Host "Proceeding without conda environment..."
    }
}

# Function to prompt for terms acceptance
function Prompt-ForTerms {
    Write-Host ""
    Write-Host "=== TERMS OF SERVICE AND LICENSING AGREEMENTS ==="
    Write-Host ""
    
    # Check what terms need to be accepted
    $script:NeedsCondaTos = $false
    $script:NeedsNvidiaEula = $false
    $script:NeedsDatasetTos = $false
    
    if ($NewEnv -and -not $AcceptCondaTos) {
        $script:NeedsCondaTos = $true
    }
    
    if ($OmniGibson -and -not $AcceptNvidiaEula) {
        $script:NeedsNvidiaEula = $true
    }
    
    if ($Dataset -and -not $AcceptDatasetTos) {
        $script:NeedsDatasetTos = $true
    }
    
    # If nothing needs acceptance, return early
    if (-not $script:NeedsCondaTos -and -not $script:NeedsNvidiaEula -and -not $script:NeedsDatasetTos) {
        return
    }
    
    Write-Host "This installation requires acceptance of the following terms:"
    Write-Host ""
    
    if ($script:NeedsCondaTos) {
        Write-Host @"
1. CONDA TERMS OF SERVICE
   - Required for creating conda environment
   - By accepting, you agree to Anaconda's Terms of Service
   - See: https://legal.anaconda.com/policies/en/

"@
    }
    
    if ($script:NeedsNvidiaEula) {
        Write-Host @"
2. NVIDIA ISAAC SIM EULA
   - Required for OmniGibson installation
   - By accepting, you agree to NVIDIA Isaac Sim End User License Agreement
   - See: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/licenses-isaac-sim.html

"@
    }
    
    if ($script:NeedsDatasetTos) {
        Write-Host @"
3. BEHAVIOR DATA BUNDLE END USER LICENSE AGREEMENT
    Last revision: December 8, 2022
    This License Agreement is for the BEHAVIOR Data Bundle ("Data"). It works with OmniGibson ("Software") which is a software stack licensed under the MIT License, provided in this repository: https://github.com/StanfordVL/BEHAVIOR-1K. 
    The license agreements for OmniGibson and the Data are independent. This BEHAVIOR Data Bundle contains artwork and images ("Third Party Content") from third parties with restrictions on redistribution. 
    It requires measures to protect the Third Party Content which we have taken such as encryption and the inclusion of restrictions on any reverse engineering and use. 
    Recipient is granted the right to use the Data under the following terms and conditions of this License Agreement ("Agreement"):
        1. Use of the Data is permitted after responding "Yes" to this agreement. A decryption key will be installed automatically.
        2. Data may only be used for non-commercial academic research. You may not use a Data for any other purpose.
        3. The Data has been encrypted. You are strictly prohibited from extracting any Data from OmniGibson or reverse engineering.
        4. You may only use the Data within OmniGibson.
        5. You may not redistribute the key or any other Data or elements in whole or part.
        6. THE DATA AND SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. 
            IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE DATA OR SOFTWARE OR THE USE OR OTHER DEALINGS IN THE DATA OR SOFTWARE.

"@
    }
    
    Write-Host "Do you accept ALL of the above terms? (y/N)"
    $response = Read-Host
    
    if ($response -notmatch '^[Yy]$') {
        Write-Host "Terms not accepted. Installation cancelled."
        Write-Host "You can bypass these prompts by using -AcceptCondaTos, -AcceptNvidiaEula, and -AcceptDatasetTos flags."
        exit 1
    }
    
    # Set acceptance flags
    if ($script:NeedsCondaTos) { $script:AcceptCondaTos = $true }
    if ($script:NeedsNvidiaEula) { $script:AcceptNvidiaEula = $true }
    if ($script:NeedsDatasetTos) { $script:AcceptDatasetTos = $true }
    
    Write-Host ""
    Write-Host "All terms accepted. Proceeding with installation..."
    Write-Host ""
}

# Prompt for terms acceptance at the beginning
Prompt-ForTerms

# Helper function to check if conda environment exists
function Test-CondaEnvironment {
    param([string]$EnvName)
    $envList = conda env list 2>$null | Out-String
    $escapedEnvName = [regex]::Escape($EnvName)
    return $envList -match "^\s*\*?\s*$escapedEnvName\s"
}

# Helper function to activate conda environment
function Invoke-CondaActivate {
    param([string]$EnvName)
    
    # Get conda base path
    $condaInfo = conda info --base 2>$null
    if (-not $condaInfo) {
        Write-Error "ERROR: Failed to get conda info"
        exit 1
    }
    
    # Source conda initialization
    $condaHook = "$condaInfo\shell\condabin\conda-hook.ps1"
    if (Test-Path $condaHook) {
        & $condaHook
    }
    
    conda activate $EnvName
    
    if ($env:CONDA_DEFAULT_ENV -ne $EnvName) {
        Write-Error "ERROR: Failed to activate environment '$EnvName'"
        exit 1
    }
}

# Create conda environment
if ($NewEnv) {
    Write-Host "Creating conda environment '$NewEnvName'..."
    
    # Check if conda is available
    try {
        conda --version | Out-Null
    }
    catch {
        Write-Error "ERROR: Conda not found"
        exit 1
    }
    
    # Set auto-accept environment variable if user agreed to TOS
    if ($AcceptCondaTos) {
        $env:CONDA_PLUGINS_AUTO_ACCEPT_TOS = "yes"
        Write-Host "Conda TOS auto-acceptance enabled"
    }
    
    # Check if environment already exists and exit with instructions
    if (Test-CondaEnvironment $NewEnvName) {
        Write-Host ""
        Write-Host "ERROR: Conda environment '$NewEnvName' already exists!"
        Write-Host ""
        Write-Host "Please remove or rename the existing environment and re-run this script."
        Write-Host ""
        exit 1
    }

    # Create environment with only Python 3.12
    conda create -n $NewEnvName python=3.12 -c conda-forge -y

    # Activate environment
    Invoke-CondaActivate $NewEnvName
    
    # Install PyTorch via pip with CUDA support
    Write-Host "Installing PyTorch with CUDA $CudaVersion support..."
    
    # Determine the CUDA version string for pip URL (e.g., cu124, cu118, etc.)
    $CudaVerShort = $CudaVersion -replace '\.', ''  # Convert 12.4 to 124
    
    # Install numpy <2 to avoid conflicts
    Write-Host "Installing numpy..."
    pip install "numpy<2"
    
    pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url "https://download.pytorch.org/whl/cu$CudaVerShort"
    
    Write-Host "PyTorch installation completed"
}

# Find Isaac Sim installation
function Find-IsaacSimPath {
    $basePath = Join-Path $env:USERPROFILE "AppData\Local\ov\pkg"
    
    if (-not (Test-Path $basePath)) {
        return $null
    }
    
    $isaacDirs = Get-ChildItem -Path $basePath -Directory -Name "isaac*" | Sort-Object
    if ($isaacDirs.Count -eq 0) {
        return $null
    }
    
    return Join-Path $basePath $isaacDirs[-1]
}

# Install BDDL
if ($BDDL) {
    Write-Host "Installing BDDL..."
    
    if (-not (Test-Path "bddl3")) {
        Write-Error "ERROR: bddl directory not found"
        exit 1
    }
    
    pip install -e "$WorkDir\bddl3"
}

# Install OmniGibson with Isaac Sim
if ($OmniGibson) {
    Write-Host "Installing OmniGibson..."
    
    if (-not (Test-Path "OmniGibson")) {
        Write-Error "ERROR: OmniGibson directory not found"
        exit 1
    }
    
    # Check Python version
    $pythonVersion = (& python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')") -join "`n"
    $pythonVersion = $pythonVersion.Trim()
    if ($pythonVersion -ne "3.12") {
        Write-Error "ERROR: Python 3.12 required, found $pythonVersion"
        exit 1
    }
    
    # Check for conflicting environment variables
    if ($env:EXP_PATH -or $env:CARB_APP_PATH -or $env:ISAAC_PATH) {
        Write-Error @"
ERROR: Found existing Isaac Sim environment variables.
Please unset EXP_PATH, CARB_APP_PATH, and ISAAC_PATH and restart.
"@
        exit 1
    }
    
    # Build extras string
$extrasList = @()

if ($Dev) { $extrasList += "dev" }
if ($Primitives) { $extrasList += "primitives" }
if ($Eval) { $extrasList += "eval" }

if ($extrasList.Count -gt 0) {
    $extras = "[" + ($extrasList -join ",") + "]"
} else {
    $extras = ""
}
    
    pip install -e "${WorkDir}\OmniGibson${extras}"
    
    # Install pre-commit for dev setup
    if ($Dev) {
        Write-Host "Setting up pre-commit..."
        conda install -c conda-forge pre-commit -y
        Push-Location "$WorkDir\OmniGibson"
        pre-commit install
        Pop-Location
    }
    
    # Isaac Sim installation via pip
    if ($AcceptNvidiaEula) {
        $env:OMNI_KIT_ACCEPT_EULA = "YES"
    }
    else {
        Write-Error "ERROR: NVIDIA EULA not accepted. Cannot install Isaac Sim."
        exit 1
    }
    
    # Check if already installed
    $isaacInstalled = $false
    try {
        & python -c "import isaacsim" *> $null -ErrorAction Stop
        if ($LASTEXITCODE -eq 0) {
            $isaacInstalled = $true
            Write-Host "Isaac Sim already installed, skipping..."
        }
    }
    catch {
        Write-Host "Installing Isaac Sim via pip..."
    }
    
    if (-not $isaacInstalled) {
        # Isaac Sim packages to install
        $packages = @(
            "omniverse_kit-110.4.0.386251", "isaacsim_kernel-6.2.0.0", "isaacsim_app-6.2.0.0",
            "isaacsim_core-6.2.0.0", "isaacsim_gui-6.2.0.0", "isaacsim_utils-6.2.0.0",
            "isaacsim_storage-6.2.0.0", "isaacsim_asset-6.2.0.0", "isaacsim_sensor-6.2.0.0",
            "isaacsim_robot_motion-6.2.0.0", "isaacsim_robot-6.2.0.0", "isaacsim_benchmark-6.2.0.0",
            "isaacsim_code_editor-6.2.0.0", "isaacsim_ros1-6.2.0.0",
            "isaacsim_example-6.2.0.0", "isaacsim_replicator-6.2.0.0", "isaacsim_rl-6.2.0.0",
            "isaacsim_robot_setup-6.2.0.0", "isaacsim_ros2-6.2.0.0", "isaacsim_template-6.2.0.0",
            "isaacsim_test-6.2.0.0", "isaacsim-6.2.0.0", "isaacsim_extscache_physics-6.2.0.0",
            "isaacsim_extscache_kit-6.2.0.0", "isaacsim_extscache_kit_sdk-6.2.0.0"
        )
                
        $tempDir = New-TemporaryFile | ForEach-Object { Remove-Item $_; New-Item -ItemType Directory -Path $_ }
        $wheelFiles = @()
        
        try {
            foreach ($pkg in $packages) {
                $pkgParts = $pkg -split "-"
                $pkgName = ($pkgParts[0..($pkgParts.Length-2)] -join "-").Replace("_", "-")
                $filename = "$pkg-cp312-none-win_amd64.whl"
                $url = "https://pypi.nvidia.com/$pkgName/$filename"
                $filepath = Join-Path $tempDir $filename
                
                Write-Host "Downloading $pkg..."
                try {
                    # Disable the progress bar - this makes things 50x faster.
                    $ProgressPreference = 'SilentlyContinue'

                    # Download.
                    Invoke-WebRequest -Uri $url -OutFile $filepath -UseBasicParsing

                    # Re-enable the progress bar for the rest of your script
                    $ProgressPreference = 'Continue'
                    
                    $wheelFiles += $filepath
                }
                catch {
                    Write-Error "ERROR: Failed to download $pkg"
                    exit 1
                }
            }
            
            Write-Host "Installing Isaac Sim packages..."
            pip install $wheelFiles --extra-index-url https://pypi.nvidia.com
            
            # Verify installation
            try {
                & python -c "import isaacsim" *> $null -ErrorAction Stop
            }
            catch {
                Write-Error "ERROR: Isaac Sim installation verification failed"
                exit 1
            }
        }
        finally {
            Remove-Item -Path $tempDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        
        # Extract ISAAC_PATH from isaacsim module
        $IsaacPath = python -c "import isaacsim, os; print(os.environ.get('ISAAC_PATH', ''))" 2>$null
        $IsaacPath = ($IsaacPath -split "`n")[-1].Trim()
        
        if ($IsaacPath) {
            # Fix websockets conflict - remove any extscache/**/pip_prebundle/websockets
            $extscacheRoot = Join-Path $IsaacPath "extscache"
            if (Test-Path $extscacheRoot) {
                Get-ChildItem -Path $extscacheRoot -Directory -Recurse -Force -ErrorAction SilentlyContinue |
                    Where-Object { $_.FullName -like "*\pip_prebundle\websockets" } |
                    ForEach-Object {
                        Write-Host "Removing websockets prebundle at $($_.FullName)..."
                        Remove-Item -Path $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
                    }
            }
        }
    }
    
    # Force reinstall cffi 1.17.1 to resolve compatibility issues with Isaac Sim extensions
    pip install --force-reinstall cffi==1.17.1

    # Override isaacsim-core's older newton pin; keep in sync with extras_require["newton"] in OmniGibson/setup.py
    # Its mujoco-core shares the mujoco/ package dir with the older newton's mujoco, so remove that one first
    pip uninstall -y mujoco
    pip install "newton[sim]==1.9.0" "warp-lang==1.19.0"

    # Packages the Newton-side render backends need (gm.RENDER_BACKEND = "gl", "warp" or "ovrtx"); keep in sync with
    # extras_require["renderers"] in OmniGibson/setup.py. ovstage must match ovrtx's build.
    pip install "pyglet>=2.1.6,<3" "OpenEXR>=3.3,<4" "ovrtx==0.4.1.364340" "ovstage==0.1.1.355824"

    Write-Host "OmniGibson installation completed successfully!"
}

# Install JoyLo
if ($Joylo) {
    Write-Host "Installing JoyLo..."
    
    if (-not (Test-Path "joylo")) {
        Write-Error "ERROR: joylo directory not found"
        exit 1
    }
    
    pip install -e "$WorkDir\joylo"
}

# Install Eval
if ($Eval) {
    Write-Host "Installing evaluation dependencies..."

    # get torch version via pip
    $TorchVersion = (pip show torch | Select-String "Version" | ForEach-Object { $_.ToString().Split(" ")[-1] })
    pip install torch-cluster -f "https://data.pyg.org/whl/torch-$TorchVersion.html"
    conda install av "numpy<2" -c conda-forge -y
}

# Install asset pipeline
if ($AssetPipeline) {
    Write-Host "Installing asset pipeline..."
    
    if (-not (Test-Path "asset_pipeline")) {
        Write-Error "ERROR: asset_pipeline directory not found"
        exit 1
    }
    
    pip install -r "$WorkDir\asset_pipeline\requirements.txt"
}

# Install datasets
if ($Dataset) {

    python -c "import omnigibson"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: OmniGibson import failed, please make sure you have omnigibson installed before downloading datasets"
        exit 1
    }

    Write-Host "Installing datasets..."
    
    # Determine if we should accept dataset license automatically
    $DatasetAcceptFlag = "False"
    if ($AcceptDatasetTos) {
        $DatasetAcceptFlag = "True"
    }
    
    $env:OMNI_KIT_ACCEPT_EULA = "YES"

    Write-Host "Downloading OmniGibson robot assets..."
    python -c "from omnigibson.utils.asset_utils import download_omnigibson_robot_assets; download_omnigibson_robot_assets()"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: OmniGibson robot assets installation failed"
        exit 1
    }

    Write-Host "Downloading BEHAVIOR-1K assets..."
    python -c "from omnigibson.utils.asset_utils import download_behavior_1k_assets; download_behavior_1k_assets(accept_license=$DatasetAcceptFlag)"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Dataset installation failed"
        exit 1
    }

    Write-Host "Downloading 2026 BEHAVIOR Challenge Task Instances..."
    python -c "from omnigibson.utils.asset_utils import download_2026_challenge_task_instances; download_2026_challenge_task_instances()"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: 2026 BEHAVIOR Challenge Task Instances installation failed"
        exit 1
    }
}

# Installation summary
Write-Host ""
Write-Host "=== Installation Complete! ==="
if ($NewEnv) { Write-Host "Created conda environment '$NewEnvName'" }
if ($OmniGibson) { Write-Host "Installed OmniGibson + Isaac Sim" }
if ($BDDL) { Write-Host "Installed BDDL" }
if ($JoyLo) { Write-Host "Installed JoyLo" }
if ($Primitives) { Write-Host "Installed primitives support" }
if ($Eval) { Write-Host "Installed evaluation support" }
if ($AssetPipeline) { Write-Host "Installed asset pipeline" }
if ($Dataset) { Write-Host "Downloaded datasets" }
Write-Host ""
if ($NewEnv) { Write-Host "To activate: conda activate $NewEnvName" }
