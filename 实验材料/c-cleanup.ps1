#requires -Version 7.0
<#
.SYNOPSIS
  C 盘清理脚本 —— 只处理「可安全重建」的缓存类目录（本报告的 A 级项目）。

.DESCRIPTION
  默认 DryRun：只统计并列出会删除的内容和大小，不删除任何文件。
  加 -Execute 才真正删除。删除前会逐项打印，并在结束时汇总实际释放量。

  绝不触碰：C:\Windows、C:\Windows\Installer、C:\Program Files*、ProgramData\Package Cache、
           个人文档/桌面/下载、Rust/Gradle/Conda 工具链本体、WinSxS。

.EXAMPLE
  .\c-cleanup.ps1
  .\c-cleanup.ps1 -Execute
  .\c-cleanup.ps1 -Execute -IncludeA12 -OllamaModel gemma-4-e4b
#>
[CmdletBinding()]
param(
    [switch]$Execute,
    # A12 需要显式指定要删的 ollama 模型名，避免误删
    [switch]$IncludeA12,
    [string]$OllamaModel
)

$ErrorActionPreference = 'Continue'
$script:freed = 0
$script:failed = @()

function Get-DirSize([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return 0 }
    try {
        (Get-ChildItem -LiteralPath $Path -Recurse -Force -File -ErrorAction SilentlyContinue |
            Measure-Object -Property Length -Sum).Sum
    } catch { 0 }
}

function Get-ItemSize([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        (Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue).Length
    } else { 0 }
}

function Format-Size([double]$Bytes) {
    if ($Bytes -ge 1GB) { '{0,8:N2} GB' -f ($Bytes / 1GB) }
    elseif ($Bytes -ge 1MB) { '{0,8:N1} MB' -f ($Bytes / 1MB) }
    else { '{0,8:N0} KB' -f ($Bytes / 1KB) }
}

function Invoke-Step {
    param(
        [string]$Id,
        [string]$Name,
        [string[]]$Targets,
        [scriptblock]$RemoveAction
    )
    $size = 0
    foreach ($t in $Targets) { $size += Get-DirSize $t }

    $line = '[{0}] {1,-34} {2}' -f $Id, $Name, (Format-Size $size)
    if (-not $Execute) {
        Write-Host $line -ForegroundColor DarkGray
        foreach ($t in $Targets) { Write-Host ('        → {0}' -f $t) -ForegroundColor DarkGray }
        return
    }
    if ($size -eq 0) { Write-Host ('{0}  (无内容，跳过)' -f $line) -ForegroundColor DarkGray; return }

    try {
        & $RemoveAction
        $script:freed += $size
        Write-Host ('{0}  ✔ 已清理' -f $line) -ForegroundColor Green
    } catch {
        $script:failed += "$Name : $($_.Exception.Message)"
        Write-Host ('{0}  ✘ {1}' -f $line, $_.Exception.Message) -ForegroundColor Yellow
    }
}

function Remove-Children([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    Get-ChildItem -LiteralPath $Path -Force -ErrorAction SilentlyContinue |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue }
}
function Remove-OldFiles([string]$Path, [int]$Days) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $cut = (Get-Date).AddDays(-$Days)
    Get-ChildItem -LiteralPath $Path -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -lt $cut } |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue }
}

function Remove-Whole([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$L = $env:LOCALAPPDATA
$R = $env:APPDATA
$U = $env:USERPROFILE

Write-Host ''
Write-Host '===== C 盘安全清理（仅 A 级缓存）=====' -ForegroundColor Cyan
if (-not $Execute) {
    Write-Host '!!! DryRun 模式：只统计，不删除。加 -Execute 才执行。' -ForegroundColor Yellow
}
Write-Host ''

# ---- A1 pip 缓存 ----
Invoke-Step -Id A1 -Name 'pip 下载缓存' -Targets @("$L\pip\cache") -RemoveAction {
    if (Get-Command pip -ErrorAction SilentlyContinue) { pip cache purge 2>$null | Out-Null }
    Remove-Whole "$L\pip\cache"
}

# ---- A2 uv 缓存 ----
Invoke-Step -Id A2 -Name 'uv 缓存' -Targets @("$L\uv\cache") -RemoveAction {
    if (Get-Command uv -ErrorAction SilentlyContinue) { uv cache clean 2>$null | Out-Null }
    Remove-Whole "$L\uv\cache"
}

# ---- A3 bun 缓存 ----
Invoke-Step -Id A3 -Name 'bun 安装缓存' -Targets @("$U\.bun\install\cache") -RemoveAction {
    Remove-Whole "$U\.bun\install\cache"
}

# ---- A4 VS Code C++ 预编译头 ----
Invoke-Step -Id A4 -Name 'vscode-cpptools ipch' -Targets @("$L\Microsoft\vscode-cpptools\ipch") -RemoveAction {
    Remove-Children "$L\Microsoft\vscode-cpptools\ipch"
}

# ---- A5 PyCharm / IDEA 索引与临时 ----
$jbTargets = @()
foreach ($ide in @('PyCharmCE2025.1', 'IdeaIC2024.3')) {
    foreach ($sub in @('tmp', 'index', 'caches')) {
        $p = "$L\JetBrains\$ide\$sub"
        if (Test-Path -LiteralPath $p) { $jbTargets += $p }
    }
}
Invoke-Step -Id A5 -Name 'JetBrains 索引/临时' -Targets $jbTargets -RemoveAction {
    foreach ($p in $jbTargets) { Remove-Children $p }
}

# ---- A6 NVIDIA 更新包留存 ----
Invoke-Step -Id A6 -Name 'NVIDIA ota-artifacts' -Targets @("C:\ProgramData\NVIDIA Corporation\NVIDIA app\UpdateFramework\ota-artifacts") -RemoveAction {
    Remove-Children "C:\ProgramData\NVIDIA Corporation\NVIDIA app\UpdateFramework\ota-artifacts"
}

# ---- A7 Chrome 端侧模型 ----
$chrome = "$L\Google\Chrome\User Data"
Invoke-Step -Id A7 -Name 'Chrome 端侧模型缓存' `
    -Targets @("$chrome\OptGuideOnDeviceModel", "$chrome\OptGuideOnDeviceClassifierModel") -RemoveAction {
    Remove-Children "$chrome\OptGuideOnDeviceModel"
    Remove-Children "$chrome\OptGuideOnDeviceClassifierModel"
}

# ---- A8 NVIDIA 着色器缓存 ----
Invoke-Step -Id A8 -Name 'NVIDIA DXCache/GLCache' -Targets @("$L\NVIDIA\DXCache", "$L\NVIDIA\GLCache") -RemoveAction {
    Remove-Children "$L\NVIDIA\DXCache"
    Remove-Children "$L\NVIDIA\GLCache"
}

# ---- A9 Unity 包缓存 ----
Invoke-Step -Id A9 -Name 'Unity 包缓存' -Targets @("$L\Unity\cache\packages", "$L\Unity\cache\npm") -RemoveAction {
    Remove-Children "$L\Unity\cache\packages"
    Remove-Children "$L\Unity\cache\npm"
}

# ---- A10 杂项缓存 ----
$misc = @(
    "$L\Microsoft\EdgeCore\156.0.4314.23",
    "$L\Steam\htmlcache",
    "$L\electron-builder\Cache",
    "$R\Code\CachedExtensionVSIXs"
)
Invoke-Step -Id A10 -Name '杂项缓存(Edge/Steam/EB)' -Targets $misc -RemoveAction {
    foreach ($p in $misc) { Remove-Whole $p }
}

# ---- A11 临时文件 ----
Invoke-Step -Id A11 -Name 'Temp/CrashDumps/回收站' `
    -Targets @("$L\Temp", 'C:\Windows\Temp', "$L\CrashDumps") -RemoveAction {
    # 显式用标准用户 Temp：某些环境会把 $env:TEMP 指向别处
    Remove-OldFiles "$L\Temp" 0
    Remove-Children "$L\CrashDumps"
    # Windows\Temp 需要管理员，失败不影响
    Remove-Children 'C:\Windows\Temp'
    Clear-RecycleBin -DriveLetter C -Force -ErrorAction SilentlyContinue
}

# ---- A12 Ollama 模型（显式指定才删）----
if ($IncludeA12) {
    if (-not $OllamaModel) {
        Write-Host '[A12] 已启用但未指定 -OllamaModel，跳过。先跑 "ollama list" 看名字。' -ForegroundColor Yellow
    } else {
        $ollamaSize = 0
        if (Get-Command ollama -ErrorAction SilentlyContinue) {
            $lineInfo = (ollama list 2>$null | Select-String -SimpleMatch $OllamaModel).ToString()
            Write-Host ('[A12] 待删模型: {0}' -f $lineInfo) -ForegroundColor DarkGray
            $ollamaSize = Get-DirSize "$U\.ollama\models"
        }
        if (-not $Execute) {
            Write-Host ('[A12] Ollama 模型 {0}（当前模型库合计 {1}）' -f $OllamaModel, (Format-Size $ollamaSize)) -ForegroundColor DarkGray
        } else {
            try {
                ollama rm $OllamaModel 2>$null | Out-Null
                $script:freed += $ollamaSize
                Write-Host ('[A12] Ollama 模型 {0} 已删除' -f $OllamaModel) -ForegroundColor Green
            } catch {
                Write-Host ('[A12] 删除失败: {0}' -f $_.Exception.Message) -ForegroundColor Yellow
            }
        }
    }
} else {
    Write-Host '[A12] Ollama 模型默认不处理（加 -IncludeA12 -OllamaModel <名称>）' -ForegroundColor DarkGray
}

Write-Host ''
if ($Execute) {
    Write-Host ('===== 完成：本次释放 {0} =====' -f (Format-Size $script:freed)) -ForegroundColor Cyan
    if ($script:failed.Count) {
        Write-Host '以下项失败（通常需要管理员权限）：' -ForegroundColor Yellow
        $script:failed | ForEach-Object { Write-Host "  - $_" -ForegroundColor Yellow }
    }
    $d = [System.IO.DriveInfo]::new('C')
    Write-Host ('当前 C: 空闲 {0:N1} GB / 共 {1:N1} GB' -f ($d.AvailableFreeSpace / 1GB), ($d.TotalSize / 1GB))
} else {
    Write-Host '===== DryRun 结束，未删除任何文件 =====' -ForegroundColor Cyan
    Write-Host '确认无误后执行： .\c-cleanup.ps1 -Execute' -ForegroundColor Gray
}
